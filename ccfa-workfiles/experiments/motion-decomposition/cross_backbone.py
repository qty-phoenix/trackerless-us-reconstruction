"""Repeat equal-capacity motion-decomposition probes on three frozen backbones."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.ndimage import binary_fill_holes
import torch
from torch.nn import functional as F

import compare
import prepare
from archive_audit import METHODS
from compare import (LAYOUTS, ROLES, SEEDS, TWO_FRAME, Head, apply, component_pixels, image_edges, measures,
                     motion_groups, observations, predict_delta, residual, restore, subgroup_records, summarize, trajectory,
                     write_csv, write_json)
from prepare import CALIB, DATA, GRID_INDEX, load_rows, sha256, texture, texture_pair
from run import load_scan, scorer_for, verify_archived_score
from summarize import interval
from routing import CENTER, FRAME_CACHE
from inference import Predictor, read_window
from baselines.recon.models import dof_to_matrix

OUTPUT = compare.OUTPUT / "cross_backbone"
BACKBONES = ("longterm", "two_frame_cnn", "dcl_net")
CHECKPOINTS = {
    "longterm": prepare.CHECKPOINT, "two_frame_cnn": TWO_FRAME / "training/best.pt",
    "dcl_net": METHODS["dcl_net"]["internal_test"].parent / "training/best.pt",
}
PAIRS_PER_TRAIN_SCAN = 32
CONTEXT = 4
DCL_WINDOW = 5
MARGIN = CONTEXT + DCL_WINDOW - 2
EPOCHS = 20
CONTRASTS = (("geometric", "joint"), ("geometric", "mixed"), ("mixed", "joint"))


def train_indices(row):
    count = row["num_frames"] - 1
    slots = count - PAIRS_PER_TRAIN_SCAN - 2*MARGIN + 1
    assert slots > 0
    seed = int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:4], "little")
    start = MARGIN + np.random.default_rng(seed).integers(slots)
    return start + np.arange(PAIRS_PER_TRAIN_SCAN)


def centered_motion(motion, invert=False):
    raw = dof_to_matrix(torch.cat((motion[..., :3], torch.deg2rad(motion[..., 3:])), dim=-1))
    if invert:
        raw = torch.linalg.inv(raw)
    return np.linalg.solve(CENTER, raw.detach().cpu().numpy().astype(np.float64) @ CENTER)


class FrozenLocal:
    def __init__(self, name):
        self.predictor = Predictor(CHECKPOINTS[name], device="cpu", method=name)
        self.model = self.predictor.model.to(memory_format=(
            torch.channels_last_3d if name == "dcl_net" else torch.channels_last))
        assert self.predictor.config["seed"] == 0 and self.predictor.size == (120, 160)
        if name == "dcl_net":
            config = self.predictor.config
            assert config["num_samples"] == DCL_WINDOW and config["frame_cache"]
            self.scale = torch.tensor(config["motion_scale"])
            self.mean = torch.tensor(config["motion_mean"])

    @torch.inference_mode()
    def two_frame(self, frames):
        index = np.arange(len(frames)-1)[:, None] + [0, 1]
        values = self.model(frames[index].contiguous(memory_format=torch.channels_last))
        return centered_motion(values)

    @torch.inference_mode()
    def dcl_windows(self, frames, starts):
        values = frames[starts[:, None] + np.arange(DCL_WINDOW)]
        return torch.cat([self.model(group)[0] for group in values.split(16)]) * self.scale + self.mean

    @staticmethod
    def dcl_edges(windows):
        # Follow Predictor._predict_mean_motion: average the contributing motions, then invert.
        edge = torch.zeros(len(windows) + DCL_WINDOW - 2, 6)
        count = torch.zeros(len(edge), 1)
        for start, motion in enumerate(windows):
            edge[start:start+DCL_WINDOW-1] += motion
            count[start:start+DCL_WINDOW-1] += 1
        return centered_motion(edge / count, invert=True)


def local_replay(model, row):
    idx = row["num_frames"] // 2
    with h5py.File(DATA / row["frames_path"], "r") as source:
        clip = source["frames"][idx-7:idx+9]
    reduced = read_window(clip, 0, len(clip), (120, 160), "cpu", quantize=True)
    name = model.predictor.method
    if name == "dcl_net":
        fast = model.dcl_edges(model.dcl_windows(reduced, np.arange(len(reduced)-DCL_WINDOW+1)))
    else:
        fast = model.two_frame(reduced)
    reference = image_edges(model.predictor.predict_scan(clip, DATA / "calib_matrix.csv").tool_global.numpy())
    error = np.abs(fast - reference)
    tolerance = dict(translation_mm=float(error[:, :3, 3].max()), rotation=float(error[:, :3, :3].max()))
    assert tolerance["translation_mm"] < .003 and tolerance["rotation"] < 1.e-5, tolerance
    return tolerance


def archived(row, name):
    path = METHODS[name][row["role"]] / row["id"] / "prediction.npz"
    with np.load(path) as source:
        np.testing.assert_array_equal(source["image_mm_to_tool"], CALIB["image_mm_to_tool"])
        np.testing.assert_array_equal(source["pixel_to_mm"], CALIB["pixel_to_mm"])
        return source["tool_global"]


def image_field(frames):
    n = len(frames)
    field = np.logical_or.reduce([frames[i] > 0 for i in (0, n//2, n-1)])
    return cv2.erode(binary_fill_holes(field).astype(np.uint8)*255, np.ones((15,15), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)


def with_positions(edges, indices, zncc, start, num_edges):
    data = observations(edges, indices-start, zncc)
    data[:, -2] = indices % 9 / 8
    data[:, -1] = indices / max(num_edges-1, 1)
    return data


def cache_path(row):
    return OUTPUT / "features" / row["role"] / f"{row['id']}.npz"


def initialize(training, threads):
    global LOCAL
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    LOCAL = {name: FrozenLocal(name) for name in BACKBONES[1:]} if training else {}


def prepare_scan(row):
    path = cache_path(row)
    if path.is_file():
        return
    scan = load_scan(row)
    training = row["role"] == "train"
    count = len(scan["truth"]) - 1
    idx = train_indices(row) if training else np.arange(count)
    first = int(idx[0]) - MARGIN if training else 0
    last = int(idx[-1]) + MARGIN + 2 if training else count + 1
    with h5py.File(DATA / row["frames_path"], "r") as source:
        field = image_field(source["frames"])
        frames = source["frames"][first:last]
    native = (field[GRID_INDEX] == 255).all(1)
    if training:
        cache = FRAME_CACHE / "frames" / f"{row['id']}.npy"
        reduced = torch.from_numpy(np.load(cache, mmap_mode="r")[first:last].copy()).float().div_(255)
        dcl = LOCAL["dcl_net"]
        edges = dict(longterm=image_edges(scan["initial"][first:last]),
                     two_frame_cnn=LOCAL["two_frame_cnn"].two_frame(reduced),
                     dcl_net=dcl.dcl_edges(dcl.dcl_windows(reduced, np.arange(len(reduced)-DCL_WINDOW+1))))
    else:
        edges = {name: image_edges(archived(row, name)) for name in BACKBONES}
    patches = {name: np.empty((len(idx), 2, 30), dtype=np.float32) for name in BACKBONES}
    warps = {name: np.linalg.inv(edge[idx-first]) for name, edge in edges.items()}
    current = texture(frames[int(idx[0])-first].astype(np.float32))
    for i, index in enumerate(idx):
        following = texture(frames[index+1-first].astype(np.float32))
        for name in BACKBONES:
            patches[name][i] = texture_pair(current, following, warps[name][i], field, native)
        current = following
    data = dict(index=idx, start=first)
    for name in BACKBONES:
        data[f"{name}_obs"] = with_positions(edges[name], idx, patches[name], first, count)
        if training:
            data[f"{name}_edges"] = edges[name][idx-first]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(file, **data)
    path.with_suffix(".tmp").replace(path)


def prepare_features(roles, workers, threads):
    rows = load_rows(roles)
    todo = [r for r in rows if not cache_path(r).is_file()]
    if todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize,
                                 initargs=("train" in roles, threads)) as pool:
            for i, _ in enumerate(pool.map(prepare_scan, todo), 1):
                if i % 12 == 0 or i == len(todo):
                    print(f"{'/'.join(roles)} features {i}/{len(todo)}", flush=True)
    print(f"{'/'.join(roles)} features ready for {len(rows)} scans", flush=True)


def provenance():
    info = {}
    for name in BACKBONES:
        path = CHECKPOINTS[name]
        for archive in METHODS[name].values():
            meta = json.loads((archive / "metrics.json").read_text())
            assert meta["method"] == name and Path(meta["checkpoint"]).resolve() == path.resolve()
        info[name] = sha256(path)
    return dict(checkpoints_sha256=info,
                frame_cache_metadata_sha256=sha256(FRAME_CACHE / "metadata.json"),
                longterm_measurements_sha256=sha256(prepare.CACHE / "provenance.json"))


def load_probes():
    result = {}
    for name in BACKBONES:
        result[name] = restore(OUTPUT / name)
    return result


def fit():
    origin = provenance()
    training = {name: ([], []) for name in BACKBONES}
    for row in load_rows(("train",)):
        truth = image_edges(load_scan(row)["truth"])
        with np.load(cache_path(row)) as data:
            idx = data["index"]
            np.testing.assert_array_equal(idx, train_indices(row))
            for name, (x, y) in training.items():
                x.append(data[f"{name}_obs"])
                y.append(residual(data[f"{name}_edges"], truth[idx]))
    for name, (x, y) in training.items():
        x, y = np.concatenate(x), np.concatenate(y)
        assert x.shape == (3840, 68)
        scale = np.maximum(np.sqrt(np.mean(y*y, axis=0)), [.02]*3 + [.0002]*3)
        meta = dict(mean=x.mean(axis=0), std=x.std(axis=0).clip(min=1e-5), scale=scale,
                    dim=x.shape[1], train_pairs=len(x), epoch=EPOCHS, seeds=SEEDS, provenance=origin,
                    cache_provenance_sha256=origin["longterm_measurements_sha256"])
        xt = compare.normalize(x, meta)
        yt = torch.from_numpy((y / scale).astype(np.float32))
        output = OUTPUT / name
        output.mkdir(parents=True, exist_ok=True)
        params = {}
        for layout in LAYOUTS:
            for seed in SEEDS:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                head = Head(x.shape[1], layout)
                params[layout] = sum(p.numel() for p in head.parameters())
                optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.001)
                for _ in range(EPOCHS):
                    for idx in np.array_split(rng.permutation(len(xt)), 30):
                        loss = F.smooth_l1_loss(head(xt[idx]), yt[idx])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                torch.save(head.state_dict(), output / f"{layout}_{seed}.pt")
        assert set(params.values()) == {4674}
        write_json(output / "selection.json", meta | dict(parameters=params))
        print(f"Fitted {name}, {len(x)} training pairs, three seeds", flush=True)


def evaluate():
    probes = load_probes()
    origin = provenance()
    assert all(meta["provenance"] == origin for meta, _ in probes.values())
    metrics, subsets = [], []
    archives = {}
    for name in BACKBONES:
        archives[name] = {}
        for role, path in METHODS[name].items():
            entries = [json.loads(line) for line in (path / "per_scan.jsonl").read_text().splitlines()]
            archives[name][role] = {entry["scan_id"]: entry for entry in entries}
    rows = load_rows(ROLES)
    for number, row in enumerate(rows, 1):
        scan = load_scan(row)
        scorer = scorer_for(row, scan)
        truth = image_edges(scan["truth"])
        groups = motion_groups(truth)
        with np.load(cache_path(row)) as data:
            for name, (meta, models) in probes.items():
                base = archived(row, name)
                edges = image_edges(base)
                features = data[f"{name}_obs"]
                assert len(features) == len(truth)
                candidates = [("frozen", None, edges, base)]
                for (layout, seed), head in models.items():
                    updated = apply(edges, predict_delta(head, features, meta))
                    candidates.append((layout, seed, updated, trajectory(updated, base[0])))
                for layout, seed, edge, pose in candidates:
                    metric = scorer.metrics(pose)
                    pixels = component_pixels(edge, truth)
                    if layout == "frozen":
                        verify_archived_score(row, metric, archives[name])
                    metrics.append(dict(backbone=name, role=row["role"], scan=row["id"], subject=row["subject"],
                                        layout=layout, seed=seed, **measures(edge, truth, pixels=pixels), **metric))
                    subsets.extend({"backbone": name, **s} for s in
                                   subgroup_records(row, layout, seed, edge, truth, groups=groups, pixels=pixels))
        if number % 12 == 0:
            print(f"Scored {number}/{len(rows)} scans across three backbones", flush=True)
    write_csv(OUTPUT / "test_per_scan.csv", metrics)
    write_csv(OUTPUT / "motion_subgroups.csv", subsets)
    write_json(OUTPUT / "test.json", summarize(metrics, ("backbone", "role", "layout"), CONTRASTS))
    write_json(OUTPUT / "motion_subgroups.json",
               summarize(subsets, ("backbone", "role", "subset", "layout"), CONTRASTS))


def condition_effects():
    """Test whether the normal-error gain differs for plane-dominant and mixed motion."""
    with (OUTPUT / "motion_subgroups.csv").open() as file:
        rows = list(csv.DictReader(file))
    paired = defaultdict(dict)
    for row in rows:
        if row["subset"] in ("plane_dominant", "mixed_motion") and row["layout"] in LAYOUTS:
            key = (row["backbone"], row["role"], row["subject"], row["scan"], row["seed"])
            paired[key][row["subset"], row["layout"]] = float(row["normal_pixel_mm"])
    result = []
    for name in BACKBONES:
        for role in ROLES:
            for reference in ("joint", "mixed"):
                scans, subjects = set(), defaultdict(list)
                for (backbone, split, subject, scan, _), values in paired.items():
                    if (backbone, split) != (name, role) or len(values) != 2 * len(LAYOUTS):
                        continue
                    plane = values["plane_dominant", "geometric"] - values["plane_dominant", reference]
                    mixed = values["mixed_motion", "geometric"] - values["mixed_motion", reference]
                    scans.add(scan)
                    subjects[subject].append(plane - mixed)
                result.append(dict(backbone=name, role=role, reference=reference,
                                   scans=len(scans), interaction_mm=interval([np.mean(d) for d in subjects.values()])))
    write_json(OUTPUT / "condition_effects.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare-train", "prepare-test", "replay", "fit", "test", "condition-effects"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage in ("prepare-train", "prepare-test"):
        prepare_features(("train",) if args.stage == "prepare-train" else ROLES, args.workers, args.threads)
    elif args.stage == "replay":
        row = load_rows(("val",))[0]
        replay = {name: local_replay(FrozenLocal(name), row) for name in BACKBONES[1:]}
        OUTPUT.mkdir(parents=True, exist_ok=True)
        write_json(OUTPUT / "predictor_replay.json", dict(scan=row["id"], **replay))
        print(replay)
    elif args.stage == "fit":
        fit()
    elif args.stage == "test":
        evaluate()
    else:
        condition_effects()
