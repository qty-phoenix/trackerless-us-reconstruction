"""Repeat the same controlled image perturbations across frozen backbones."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict

import cv2
import h5py
import numpy as np
import torch

from compare import apply, image_edges, predict_delta, restore, summarize, write_csv, write_json
import prepare
from cross_backbone import (BACKBONES, CONTRASTS, DATA, DCL_WINDOW, FrozenLocal, GRID_INDEX, OUTPUT,
                            archived, image_field, load_probes, provenance, with_positions)
from inference import _window_starts, read_window
from models_longterm import euler_xyz_to_matrix, pair_samples
from perturb import IDENTITY, chosen_scans, measurement, transform, warp_image
from prepare import texture, texture_pair
from run import load_scan

CASES = (("clean", 0.), ("shift_mm", .2), ("shift_mm", 1.), ("yaw_deg", .1), ("yaw_deg", 1.))
CLIP = 16


def initialize(threads):
    global LOCAL
    prepare.initializer(True, threads)
    LOCAL = {name: FrozenLocal(name) for name in BACKBONES[1:]}


def cache_path(row):
    return OUTPUT / "perturbed_features" / f"{row['id']}.npz"


@torch.inference_mode()
def dcl_variants(scaled, pivot):
    dcl = LOCAL["dcl_net"]
    starts = np.arange(scaled.shape[1]-DCL_WINDOW+1)
    affected = starts[(starts <= pivot) & (starts + DCL_WINDOW > pivot)]
    base = dcl.dcl_windows(scaled[0], starts)
    index = affected[:, None] + np.arange(DCL_WINDOW)
    values = scaled[1:, index].flatten(0, 1)
    updates = torch.cat([dcl.model(group)[0] for group in values.split(16)])
    updates = (updates * dcl.scale + dcl.mean).reshape(len(scaled)-1, len(affected), 6)
    cases = base.expand(len(scaled), -1, -1).clone()
    cases[1:, affected] = updates
    return [dcl.dcl_edges(windows) for windows in cases]


@torch.inference_mode()
def predict(variants, start, lt_start, index):
    # Reuse the official Long-Term anchor windows and the full context of the local methods.
    im = torch.stack([read_window(im, 0, CLIP, (120, 160), "cpu") for im in variants])
    quantized_cnn = im.mul(255).round_().div_(255)
    lt_offset = lt_start - start
    longterm = im[:, lt_offset:lt_offset+10].contiguous(memory_format=torch.channels_last)
    transforms = euler_xyz_to_matrix(prepare.MODEL(longterm))[:, pair_samples()[:, 0] == 0].numpy()
    local = {"longterm": (lt_start, [image_edges(np.concatenate([IDENTITY[None], r])) for r in transforms]),
             "two_frame_cnn": (start, [LOCAL["two_frame_cnn"].two_frame(image) for image in quantized_cnn])}
    quantized_dcl = torch.stack([read_window(im, 0, CLIP, (120, 160), "cpu", quantize=True) for im in variants])
    local["dcl_net"] = (start, dcl_variants(quantized_dcl, index-start))
    return local


def measure_scan(job):
    j, row = job
    path = cache_path(row)
    if path.exists():
        return
    scan = load_scan(row)
    truth = image_edges(scan["truth"])
    n = len(truth) + 1
    manifest = [s for s in _window_starts(n, 10, 9) if s % 9 == 0]
    starts = [manifest[s] for s in np.linspace(0, len(manifest)-1, 6, dtype=int)]
    assert len(set(starts)) == 6
    archive = {name: image_edges(archived(row, name)) for name in BACKBONES}
    data = dict(index=np.array(starts) + 4)
    with h5py.File(DATA / row["frames_path"], "r") as source:
        frames = source["frames"]
        field = image_field(frames)
        for s, lt_start in enumerate(starts):
            index = lt_start + 4
            start = max(0, min(n-CLIP, index-7))
            pivot = index - start
            assert 0 <= lt_start - start <= CLIP - 10
            current = frames[start:start+CLIP]
            transforms = [IDENTITY] + [transform(k, level, j+lt_start//9) for k, level in CASES[1:]]
            variants = [current]
            common = field.copy()
            for warp in transforms[1:]:
                changed = current.copy()
                changed[pivot] = warp_image(current[pivot], warp)
                variants.append(changed)
                common[warp_image(field, warp) != 255] = 0
            np.testing.assert_array_equal(warp_image(current[pivot], IDENTITY), current[pivot])
            target = np.stack(transforms) @ truth[index]
            np.testing.assert_allclose(target[:, 2], np.broadcast_to(truth[index, 2], target[:, 2].shape),
                                       rtol=0, atol=1e-12)
            data[f"{s}_truth"] = target
            data[f"{s}_warps"] = transforms
            native = (common[GRID_INDEX] == 255).all(1)
            textures = [(texture(variant[pivot].astype(np.float32)), texture(variant[pivot+1].astype(np.float32)))
                        for variant in variants]
            for name, (offset, edges) in predict(variants, start, lt_start, index).items():
                i = index-offset
                assert i-4 >= 0 and i+4 < len(edges[0])
                features = []
                for edge, pair in zip(edges, textures):
                    patch = texture_pair(*pair, np.linalg.inv(edge[i]), common, native)
                    features.append(with_positions(edge, np.array([index]), patch[None], offset, n-1)[0])
                predicted = np.stack([edge[i] for edge in edges])
                assert np.isfinite(predicted).all()
                data[f"{s}_{name}_obs"] = features
                data[f"{s}_{name}_edges"] = predicted
                data[f"{s}_{name}_replay"] = np.abs(predicted[0] - archive[name][index])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, **data)
    path.with_suffix(".tmp").replace(path)


def extract(workers, threads):
    jobs = [(j, r) for j, r in enumerate(chosen_scans()) if not cache_path(r).exists()]
    if jobs:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(threads,)) as pool:
            for i, _ in enumerate(pool.map(measure_scan, jobs), 1):
                if i % 6 == 0 or i == len(jobs):
                    print(f"Perturbation inference {i}/{len(jobs)} scans", flush=True)


def score():
    probes = load_probes()
    origin = provenance()
    assert all(meta["provenance"] == origin for meta, _ in probes.values())
    # Evaluate the original Long-Term heads with identical warp support and CPU inference.
    probes["longterm_9600"] = restore()
    replay = {name: np.zeros(2) for name in BACKBONES}
    output = []
    for row in chosen_scans():
        with np.load(cache_path(row)) as data:
            for s, index in enumerate(data["index"]):
                target, warps = data[f"{s}_truth"], data[f"{s}_warps"]
                for name, (meta, models) in probes.items():
                    source = "longterm" if name == "longterm_9600" else name
                    edge, features = data[f"{s}_{source}_edges"], data[f"{s}_{source}_obs"]
                    error = data[f"{s}_{source}_replay"]
                    replay[source] = np.maximum(replay[source], [error[:3, 3].max(), error[:3, :3].max()])
                    poses = {("frozen", None): edge} | {key: apply(edge, predict_delta(model, features, meta))
                                                       for key, model in models.items()}
                    for (layout, seed), estimates in poses.items():
                        for i, (kind, value) in enumerate(CASES):
                            output.append(dict(backbone=name, kind=kind, strength=value, scan=row["id"],
                                               subject=row["subject"], edge=int(index), layout=layout, seed=seed,
                                               **measurement(estimates[i], estimates[0], target[i], warps[i])))
    keys = ("backbone", "kind", "strength", "layout", "seed", "scan", "subject")
    scans = defaultdict(list)
    for row in output:
        scans[tuple(row[k] for k in keys)].append(row)
    scan_means = [dict(zip(keys, key)) | {
        metric: float(np.mean([r[metric] for r in rows]))
        for metric in rows[0] if metric not in (*keys, "edge")
    } for key, rows in scans.items()]
    diag = {name: dict(translation_mm=float(err[0]), rotation=float(err[1])) for name, err in replay.items()}
    write_csv(OUTPUT / "perturbation_per_edge.csv", output)
    write_json(OUTPUT / "perturbation.json", dict(replay=diag, pairs=180,
               **summarize(scan_means, ("backbone", "kind", "strength", "layout"), CONTRASTS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "score"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "extract":
        extract(args.workers, args.threads)
    else:
        torch.set_num_threads(args.threads)
        score()
