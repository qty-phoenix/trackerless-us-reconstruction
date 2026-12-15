"""Exercise the upstream PLPPI model with a small FairBench IO adapter on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "references/plppi"
DATA = ROOT / "data/tus-rec2024"
MANIFESTS = DATA / "preprocessed/fairbench_v1"
CACHE = DATA / "preprocessed/two_frame_cnn_fairbench_120x160"
SIZE = (120, 160)
WINDOW = 6
BATCH = 2
sys.path[:0] = [str(ROOT), str(UPSTREAM)]

from datasets.longterm import LongTermDataset, collate_longterm
from geometry import ScanPrediction, calibration_tensors, global_from_labels, score_scan
from inference import read_window
from options.train_options import TrainOptions
from utils.loader import Dataset as UpstreamDataset
from utils.network import build_model
from utils.plot_functions import read_calib_matrices, reference_image_points
from utils.transform import LabelTransform, PredictionTransform, Transform2Transform


def audit_manifests():
    metadata = json.loads((MANIFESTS / "metadata.json").read_text())["splits"]
    scopes = {"train": range(40), "val": range(40, 45),
              "internal_test": range(45, 50), "external_val": range(50, 53)}
    summary = {}
    for split, scope in scopes.items():
        manifest = (MANIFESTS / f"{split}.jsonl").read_bytes()
        digest = hashlib.sha256(manifest).hexdigest()
        rows = [json.loads(line) for line in manifest.splitlines()]
        assert digest == metadata[split]["sha256"]
        assert len(rows) == len({r["id"] for r in rows}) == len(scope) * 24
        assert {r["subject"] for r in rows} == {f"{n:03d}" for n in scope}
        assert all((DATA / r[k]).is_file() for r in rows
                   for k in ("frames_path", "tforms_path", "landmarks_path"))
        assert all((CACHE / k / f'{r["id"]}.npy').is_file()
                   for r in rows for k in ("frames", "tforms"))
        summary[split] = {"scans": len(rows), "sha256": digest}
    return summary


def expect_error(fn, error_type, match):
    try:
        fn()
    except error_type as error:
        assert match in str(error), str(error)
        return str(error)
    raise AssertionError(f"Expected {error_type.__name__} containing {match!r}")


def compose(edges):
    trajectory = [torch.eye(4, dtype=edges.dtype)]
    for edge in edges:
        trajectory.append(trajectory[-1] @ edge)
    return torch.stack(trajectory)


def check_model_and_train(train_loader):
    options = TrainOptions()
    options.initialize()
    defaults = options.parser.parse_args([])
    missing_option_error = expect_error(
        lambda: build_model(defaults, in_frames=2, pred_dim=6), AttributeError, "model_layer")

    # ResNet-50, six frames and K=21 follow the challenge report. The public
    # demo does not specify its missing rdropout option. Use its 0.2 default.
    config = SimpleNamespace(model_name="s5resnet", model_layer="resnet50",
                             rdropout=0.2, local_k=21)
    model = build_model(config, in_frames=WINDOW, pred_dim=(WINDOW - 1) * 6)
    loaded_frames, loaded_poses, _, _ = UpstreamDataset(
        str(DATA / "train/frames_transfs"), WINDOW, WINDOW, [(0, 0)])[0]
    assert loaded_frames.shape == (WINDOW, 480, 640) and loaded_frames.dtype == np.uint8
    assert loaded_poses.shape == (WINDOW, 4, 4)
    native_frames = torch.from_numpy(loaded_frames).float()[None].div_(255)
    with torch.no_grad():
        native_output = model.eval()(native_frames)
        assert native_output.shape == (1, 30) and torch.isfinite(native_output).all()

    batch = collate_longterm([train_loader[i] for i in range(BATCH)])
    frames, tforms = batch["frames"], batch["tforms"]
    assert frames.shape == (BATCH, WINDOW, *SIZE) and frames.dtype == torch.float32
    assert 0 <= frames.min() <= frames.max() <= 1 and torch.isfinite(tforms).all()
    with torch.no_grad():
        five_dimensional_error = expect_error(
            lambda: model(frames.unsqueeze(2)), RuntimeError, "Expected 3D")
        fixed_pool_error = expect_error(
            lambda: model(frames[:1]), RuntimeError, "Output size is too small")

    model.avgpool = nn.AdaptiveAvgPool2d(1)
    calib_path = DATA / "calib_matrix.csv"
    # Use double precision at the calibrated-geometry boundary to check
    # sub-millimetre agreement between independently ordered operations.
    scale, spatial = calibration_tensors(calib_path, size=SIZE, dtype=torch.float64)
    source_scale, source_spatial, _ = read_calib_matrices(calib_path)
    torch.testing.assert_close(source_scale, calibration_tensors(calib_path)[0])
    torch.testing.assert_close(source_spatial, spatial.float())
    pairs = torch.stack((torch.arange(WINDOW - 1), torch.arange(1, WINDOW)), dim=1)
    points = reference_image_points(SIZE, 2).double()
    geometry = dict(image_points=points, tform_image_to_tool=spatial @ scale,
                    tform_image_mm_to_tool=spatial, tform_image_pixel_to_mm=scale)
    labels = LabelTransform("point", pairs, **geometry)
    decode_points = PredictionTransform("parameter", "point", num_pairs=len(pairs), **geometry)
    decode_edges = Transform2Transform("parameter", num_pairs=len(pairs), **geometry)
    tforms = tforms.double()
    gt_edges = torch.linalg.solve(tforms[:, :-1], tforms[:, 1:])
    image_edges = torch.linalg.solve(spatial, gt_edges @ spatial)
    gt_points = labels(tforms, None)
    torch.testing.assert_close(gt_points, (image_edges @ (scale @ points))[:, :, :3],
                               atol=1e-8, rtol=1e-8)
    gt_params = LabelTransform("parameter", pairs, **geometry)(tforms, None)
    roundtrip = decode_edges(gt_params).detach()
    torch.testing.assert_close(roundtrip, image_edges, atol=5e-5, rtol=2e-5)
    expected_tool_global = global_from_labels(tforms[0])
    recovered_tool_global = spatial @ compose(roundtrip[0]) @ torch.linalg.inv(spatial)
    torch.testing.assert_close(recovered_tool_global, expected_tool_global, atol=2e-4, rtol=4e-5)

    correlation = {}

    def observe_correlation(module, inputs, result):
        correlation["shape"] = list(result.shape)
        correlation["active_offsets"] = int(result.detach().abs().amax(dim=(0, 3, 4)).count_nonzero())

    observer = model.corr.register_forward_hook(observe_correlation)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    before = model.conv1a.weight.detach().clone()
    started = perf_counter()
    prediction = model(frames)
    loss = F.mse_loss(decode_points(prediction.double()), gt_points)
    assert torch.isfinite(loss)
    loss.backward()
    grad = model.conv1a.weight.grad
    assert grad is not None and grad.isfinite().all() and grad.abs().max() > 0
    correlation["stem_grad_l2"] = grad.norm().item()
    nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
    optimizer.step()
    assert not torch.equal(before, model.conv1a.weight)
    observer.remove()

    result = {
        "missing_option_error": missing_option_error,
        "five_dimensional_error": five_dimensional_error,
        "fixed_pool_error": fixed_pool_error,
        "native_image_shape": list(native_frames.shape),
        "training_shape": list(frames.shape),
        "prediction_shape": list(prediction.reshape(BATCH, WINDOW - 1, 6).shape),
        "selection_windows": 16,
        "training_scans": batch["scan_id"],
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "correlation": correlation,
        "training_steps": 1,
        "training_step_seconds": perf_counter() - started,
        "pose_roundtrip_max_abs_diff": (roundtrip - image_edges).abs().max().item(),
        "tool_trajectory_roundtrip_max_abs_diff": (recovered_tool_global - expected_tool_global).abs().max().item(),
    }
    return model.eval(), decode_edges, result


@torch.inference_mode()
def scan_smoke(model, decode_edges, row):
    started = perf_counter()
    with h5py.File(DATA / row["frames_path"], "r") as source:
        frames = read_window(source["frames"], 0, row["num_frames"], SIZE, "cpu", quantize=True)
    cached = np.load(CACHE / "frames" / f'{row["id"]}.npy', mmap_mode="r")
    assert np.array_equal(frames.mul(255).round().byte().numpy(), cached)
    windows = frames.unfold(0, WINDOW, 1).movedim(-1, 1)
    n_edges = len(frames) - 1
    count = torch.zeros(n_edges, dtype=torch.int64)
    sums = torch.zeros(n_edges, 6, dtype=torch.float64)
    for start in range(0, len(windows), 8):
        prediction = model(windows[start:start + 8].contiguous()).reshape(-1, WINDOW - 1, 6)
        edge_indices = (torch.arange(start, start + len(prediction))[:, None]
                        + torch.arange(WINDOW - 1)).flatten()
        sums.index_add_(0, edge_indices, prediction.double().flatten(0, 1))
        count.index_add_(0, edge_indices, torch.ones_like(edge_indices))
    assert count.min() == 1 and count.max() == WINDOW - 1 and torch.isfinite(sums).all()
    average = sums / count[:, None]
    steps = decode_edges.param_to_transform(average[None])[0]
    pixel, spatial = calibration_tensors(DATA / "calib_matrix.csv", dtype=torch.float64)
    tool = spatial @ compose(steps) @ torch.linalg.inv(spatial)
    torch.testing.assert_close(tool[0], torch.eye(4, dtype=tool.dtype))
    prediction = ScanPrediction(tool, pixel, spatial)
    inference_seconds = perf_counter() - started

    started = perf_counter()
    with h5py.File(DATA / row["tforms_path"], "r") as source:
        gt = source["tforms"][:]
    with h5py.File(DATA / row["landmarks_path"], "r") as source:
        landmarks = source[row["landmarks_key"]][:]
    metrics, details = score_scan(prediction, gt, landmarks, chunk_size=65536, return_details=True)
    assert len(details["local_pixel_error_per_frame_mm"]) == n_edges
    assert len(details["global_landmark_errors_mm"]) == len(landmarks) == 20
    assert all(np.isfinite(v) for v in metrics.values())
    return {
        "scan_id": row["id"],
        "trajectory_shape": list(tool.shape),
        "windows": len(windows),
        "edges_covered": n_edges,
        "observations_per_edge": [int(count.min()), int(count.max())],
        "scorer": list(metrics),
        "local_pixel_frames": n_edges,
        "landmarks": len(landmarks),
        "inference_seconds": inference_seconds,
        "scoring_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    result = {
        "upstream": subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "manifests": audit_manifests(),
    }
    kwargs = dict(preprocessed=MANIFESTS, num_samples=WINDOW, sample_range=WINDOW,
                  size=SIZE, val_windows=16, frame_cache=CACHE)
    train = LongTermDataset(DATA, "train", **kwargs)
    val = LongTermDataset(DATA, "val", **kwargs)
    try:
        assert len(train) == 960 and len(val) == 1920
        assert val[0]["indices"].tolist() == list(range(WINDOW))
        row = val.rows[0]
        assert row["subject"] == "040"
        model, decode_edges, result["training_smoke"] = check_model_and_train(train)
        print("CPU forward and one optimizer step passed. Scoring one selection scan.", file=sys.stderr, flush=True)
        result["scan_smoke"] = scan_smoke(model, decode_edges, row)
    finally:
        train.close()
        val.close()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
