"""Measure native-resolution texture after alignment by frozen Long-Term predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from scipy.ndimage import binary_fill_holes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "speckle-decorrelation"))
from measure import (BASIS, CALIB, DATA, GRID_INDEX, MIN_TEXTURE, normalize_patches, remap, texture,
                     validate_coordinates, warp_coordinates)

LONGTERM = ROOT / "runs/fairbench_v1_formal/seed_0/longterm/longterm"
CHECKPOINT = LONGTERM / "training/best.pt"
ARCHIVES = {
    "val": ROOT / "runs/cat_local_pair_formal_seed0/selection/longterm",
    "internal_test": LONGTERM / "internal_test",
    "external_val": LONGTERM / "external_val",
}
CALIBRATION_SUBJECTS = tuple(f"{i:03}" for i in range(0, 40, 4))
CACHE = HERE / "measurements"
TRAIN_PAIRS = 80


def load_rows(roles):
    rows = []
    for role in roles:
        manifest = DATA / "preprocessed/fairbench_v1" / f"{role}.jsonl"
        source = [dict(json.loads(line), role=role) for line in manifest.read_text().splitlines()]
        if role == "train":
            selected = []
            for row in source:
                subject = row["subject"]
                if subject not in CALIBRATION_SUBJECTS:
                    continue
                arm, _, _, travel = row["scan"].split("_")
                # Alternate both arm/travel combinations across subjects.
                parity = int(arm == "RH") ^ int(travel == "PtD")
                if parity == CALIBRATION_SUBJECTS.index(subject) % 2:
                    selected.append(row)
            assert len(selected) == 12 * len(CALIBRATION_SUBJECTS)
            source = selected
        rows.extend(source)
    return rows


def cache_path(row):
    return CACHE / row["role"] / f"{row['id']}.npz"


def check_archives(roles):
    for role in roles:
        if role in ARCHIVES:
            path = ARCHIVES[role] / "metrics.json"
            archive = json.loads(path.read_text())
            if archive["method"] != "longterm" or Path(archive["checkpoint"]).resolve() != CHECKPOINT.resolve():
                raise ValueError(f"Archive checkpoint mismatch for {role}")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def predict_cpu(frames):
    # Replicate Predictor.predict_scan with batched windows and the original stitcher.
    import torch
    from inference import _window_starts, read_window, stitch_windows
    from models_longterm import euler_xyz_to_matrix, pair_samples

    with torch.inference_mode():
        n = len(frames)
        reduced = read_window(frames, 0, n, (120, 160), "cpu")
        starts = _window_starts(n, 10, 9)
        windows = []
        for start in starts:
            window = reduced[start:start + 10]
            windows.append(torch.cat([window, window[-1:].expand(10 - len(window), -1, -1)])
                           if len(window) < 10 else window)
        matrices = euler_xyz_to_matrix(torch.cat([
            MODEL(batch.contiguous(memory_format=torch.channels_last))
            for batch in torch.stack(windows).split(32)
        ]))[:, pair_samples()[:, 0] == 0]
        outputs = {start: torch.cat([torch.eye(4)[None], m]) for start, m in zip(starts, matrices)}
        return stitch_windows(n, 10, lambda start, stop: outputs[start][:stop - start]).numpy()


def initializer(run_model, inner_threads):
    global MODEL
    cv2.setNumThreads(1)
    if run_model:
        import torch
        from models_longterm import LongTermEfficientNet

        torch.set_num_threads(inner_threads)
        torch.set_num_interop_threads(1)
        # This local archive is the formal Long-Term checkpoint produced by this project.
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        if saved["config"]["seed"] != 0 or saved["config"]["num_samples"] != 10:
            raise ValueError("Unexpected Long-Term model")
        MODEL = LongTermEfficientNet().to(memory_format=torch.channels_last).eval()
        MODEL.load_state_dict(saved["model"])


def image_edges(tool_global):
    image_global = tool_global @ BASIS
    return np.linalg.solve(image_global[:-1], image_global[1:])


def texture_pair(first, second, warp, field, native_valid):
    coordinates = warp_coordinates(warp)
    valid = native_valid & (remap(field, coordinates, cv2.INTER_LINEAR) == 255).all(axis=1)
    reference, both_reference = normalize_patches(first[GRID_INDEX])
    unaligned, sd_native = normalize_patches(second[GRID_INDEX])
    aligned, sd_aligned = normalize_patches(remap(second, coordinates, cv2.INTER_LINEAR))
    valid &= (both_reference >= MIN_TEXTURE) & (sd_native >= MIN_TEXTURE) & (sd_aligned >= MIN_TEXTURE)
    before = (reference * unaligned).mean(axis=1)
    after = (reference * aligned).mean(axis=1)
    return np.where(valid, np.stack([before, after]), np.nan)


def manifest_indices(n, role):
    edges = n - 1
    if role != "train":
        return np.arange(edges)
    count = min(edges, TRAIN_PAIRS)
    return ((np.arange(count) + .5) * edges / count).astype(int)


def measure_scan(row):
    role = row["role"]
    with h5py.File(DATA / row["frames_path"], "r") as source:
        frames = source["frames"][:]
    n = len(frames)
    if frames.shape != (row["num_frames"], 480, 640):
        raise ValueError(f"Unexpected B-mode shape for {row['id']}")

    if role == "train":
        pred = predict_cpu(frames)
    else:
        with np.load(ARCHIVES[role] / row["id"] / "prediction.npz") as data:
            pred = data["tool_global"]
            np.testing.assert_array_equal(data["pixel_to_mm"], CALIB["pixel_to_mm"])
            np.testing.assert_array_equal(data["image_mm_to_tool"], CALIB["image_mm_to_tool"])
    if pred.shape != (n, 4, 4) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid Long-Term trajectory for {row['id']}")

    edges = image_edges(pred)
    normal = edges[:, 2, 3]
    tilt = np.degrees(np.arctan2(np.linalg.norm(edges[:, 2, :2], axis=1), edges[:, 2, 2]))
    planar = np.linalg.norm(edges[:, :2, 3], axis=1)
    idx = manifest_indices(n, role)
    field = np.logical_or.reduce([frames[i] > 0 for i in (0, n // 2, n - 1)])
    field = cv2.erode(binary_fill_holes(field).astype(np.uint8) * 255,
                      np.ones((15, 15), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    native = (field[GRID_INDEX] == 255).all(axis=1)
    warps = np.linalg.inv(edges[idx])
    zncc = np.empty((len(idx), 2, 30), dtype=np.float32)
    last, second = -2, None
    for k, i in enumerate(idx):
        first = second if i == last + 1 else texture(frames[i].astype(np.float32))
        second = texture(frames[i + 1].astype(np.float32))
        zncc[k] = texture_pair(first, second, warps[k], field, native)
        last = i

    # Tracking labels enter after the image-only measurements.
    with h5py.File(DATA / row["tforms_path"], "r") as source:
        truth = source["tforms"][:].astype(np.float64)
    if truth.shape != pred.shape or not np.isfinite(truth).all():
        raise ValueError(f"Unexpected tracking labels for {row['id']}")
    true_normal = image_edges(truth)[:, 2, 3]
    target = cache_path(row)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, scan_id=row["id"], role=role, idx=idx, initial=pred, truth=truth,
                            normal=normal, true_normal=true_normal, tilt=tilt, planar=planar, zncc=zncc)
    temporary.replace(target)
    return row["id"], n, len(idx)


def validate_cpu():
    row = load_rows(("val",))[0]
    with h5py.File(DATA / row["frames_path"], "r") as source:
        frames = source["frames"][:]
    actual = predict_cpu(frames)
    with np.load(ARCHIVES["val"] / row["id"] / "prediction.npz") as data:
        archived = data["tool_global"]
    rotation_max = float(np.max(np.abs(actual[:, :3, :3] - archived[:, :3, :3])))
    translation_max = float(np.max(np.abs(actual[:, :3, 3] - archived[:, :3, 3])))
    if rotation_max > 1e-4 or translation_max > .005:
        raise ValueError(f"CPU replay mismatch {rotation_max}, {translation_max} mm")
    return dict(scan=row["id"], rotation_matrix_max=rotation_max, translation_max_mm=translation_max)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=["train", *ARCHIVES])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--inner-threads", type=int, default=2)
    args = parser.parse_args()
    check_archives([*args.roles, "val"] if "train" in args.roles else args.roles)
    cv2.setNumThreads(1)
    validate_coordinates()
    rows = load_rows(args.roles)
    CACHE.mkdir(exist_ok=True)
    checkpoint_id = sha256(CHECKPOINT)
    provenance = CACHE / "provenance.json"
    if provenance.exists():
        recorded = json.loads(provenance.read_text())
        if recorded["checkpoint_sha256"] != checkpoint_id:
            raise ValueError("Existing cache was created with a different frozen checkpoint")
    else:
        recorded = {"checkpoint_sha256": checkpoint_id, "seed": 0, "train_pairs_per_scan": TRAIN_PAIRS,
                    "calibration_subjects": CALIBRATION_SUBJECTS}
    if "train" in args.roles and "cpu_replay" not in recorded:
        # Validate in a subprocess to keep the parent free of initialized PyTorch thread pools.
        with ProcessPoolExecutor(max_workers=1, initializer=initializer,
                                 initargs=(True, args.inner_threads)) as worker:
            recorded["cpu_replay"] = worker.submit(validate_cpu).result()
        print(f"CPU Long-Term replay: {recorded['cpu_replay']}", flush=True)
    provenance.write_text(json.dumps(recorded, indent=2) + "\n")
    todo = [row for row in rows if not cache_path(row).exists()]
    print(f"{len(rows)-len(todo)} reused; measuring {len(todo)} scans", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initializer,
                             initargs=("train" in args.roles, args.inner_threads)) as workers:
        for i, _ in enumerate(workers.map(measure_scan, todo, chunksize=1), start=1):
            if i == len(todo) or i % 15 == 0:
                print(f"{i}/{len(todo)} scans measured", flush=True)


if __name__ == "__main__":
    main()
