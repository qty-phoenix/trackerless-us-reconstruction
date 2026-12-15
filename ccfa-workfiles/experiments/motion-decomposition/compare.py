"""Fit equal-capacity 6-DoF heads using the existing Long-Term measurements."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "longterm-decorrelation-correction"
sys.path.insert(0, str(PREVIOUS))
from prepare import BASIS, CACHE, ROOT, image_edges, load_rows, sha256
from correction import texture_summary
from run import load_scan, reference_rows, scorer_for, verify_archived_score, write_csv, write_json
from scoring import AXIS_X, AXIS_Y, pixel_distances
from summarize import interval

OUTPUT = HERE / "results"
ROLES = ("internal_test", "external_val")
SEEDS = (0, 1, 2)
EPOCHS = (5, 10, 20, 40)
LAYOUTS = {"joint": None, "mixed": (0, 2, 3, 1, 4, 5), "geometric": (0, 1, 5, 2, 3, 4)}
CENTER_MM = np.array([320.5 * AXIS_X, 240.5 * AXIS_Y])
BASIS_INV = np.linalg.inv(BASIS)
TWO_FRAME = ROOT / "runs/fairbench_v1_formal/seed_0/two_frame_cnn/two_frame_cnn"
SIGN_MIN_MM = .02


def motion_features(edges):
    return np.column_stack([edges[:, :3, 3], Rotation.from_matrix(edges[:, :3, :3]).as_rotvec()])


def observations(edges, index, zncc):
    motion = motion_features(edges)
    context = np.clip(index[:, None] + np.arange(-4, 5), 0, len(edges) - 1)
    before, _ = texture_summary(zncc[:, 0])
    after, counts = texture_summary(zncc[:, 1])
    has_texture = counts >= 4
    cue = np.column_stack([np.nan_to_num(before), np.nan_to_num(after), counts/10, has_texture])
    return np.column_stack([motion[context].reshape(len(index), -1), cue,
                            index % 9 / 8, index / max(len(edges)-1, 1)]).astype(np.float32)


def residual(edges, target):
    rotation = target[:, :3, :3] @ np.linalg.inv(edges[:, :3, :3])
    return np.column_stack([target[:, :3, 3] - edges[:, :3, 3], Rotation.from_matrix(rotation).as_rotvec()])


def apply(edges, delta):
    result = edges.copy()
    result[:, :3, 3] += delta[:, :3]
    result[:, :3, :3] = Rotation.from_rotvec(delta[:, 3:]).as_matrix() @ result[:, :3, :3]
    return result


def trajectory(edges, first):
    local_tool = BASIS @ edges @ BASIS_INV
    pred = np.empty((len(edges)+1, 4, 4))
    pred[0] = first
    for i, increment in enumerate(local_tool, start=1):
        pred[i] = pred[i-1] @ increment
    return pred


def geometry_terms(edge, target):
    difference = edge - target
    # pixel_distances uses one-based non-centered pixel coordinates.
    difference[:, :3, 3] -= difference[:, :3, :2] @ CENTER_MM
    planar, normal = difference.copy(), difference.copy()
    planar[:, 2, :] = 0
    normal[:, :2, :] = 0
    return planar, normal


def component_pixels(edge, target, native=True):
    size = (480, 640) if native else (24, 32)
    return tuple(pixel_distances(v, *size) for v in geometry_terms(edge, target))


def measures(edge, target, native=True, pixels=None):
    p, z = component_pixels(edge, target, native=native) if pixels is None else pixels
    angle = Rotation.from_matrix(edge[:, :3, :3] @ np.linalg.inv(target[:, :3, :3])).as_rotvec()
    normal = edge[:, :3, 2]
    normal_true = target[:, :3, 2]
    tilt_error = np.arctan2(np.linalg.norm(np.cross(normal, normal_true), axis=1),
                            np.sum(normal * normal_true, axis=1))
    delta = edge[:, :3, 3] - target[:, :3, 3]
    true_z = target[:, 2, 3]
    valid = np.abs(true_z) >= SIGN_MIN_MM
    return dict(plane_pixel_mm=float(p.mean()), normal_pixel_mm=float(z.mean()),
                plane_translation_mm=float(np.linalg.norm(delta[:, :2], axis=1).mean()),
                signed_normal_mm=float(np.abs(delta[:, 2]).mean()),
                amplitude_mm=float(np.abs(np.abs(edge[:, 2, 3]) - np.abs(true_z)).mean()),
                yaw_deg=float(np.rad2deg(np.abs(angle[:, 2]).mean())),
                tilt_deg=float(np.rad2deg(tilt_error.mean())),
                sign_count=int(valid.sum()),
                sign_fraction=float(np.sum(valid & (np.sign(edge[:, 2, 3]) == np.sign(true_z))) /
                                    max(valid.sum(), 1)))


class Head(nn.Module):
    def __init__(self, dim, layout):
        super().__init__()
        self.common = nn.Sequential(nn.Linear(dim, 44), nn.GELU())
        self.order = LAYOUTS[layout]
        if self.order is None:
            self.head = nn.Sequential(nn.Linear(44, 32), nn.GELU(), nn.Linear(32, 6))
            outputs = [self.head[-1]]
        else:
            self.head = nn.ModuleList([
                nn.Sequential(nn.Linear(44, 17), nn.GELU(), nn.Linear(17, 3)) for _ in range(2)
            ])
            self.register_buffer("physical_order", torch.tensor(np.argsort(self.order)), persistent=False)
            outputs = [head[-1] for head in self.head]
        for layer in outputs:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        value = self.common(x)
        if self.order is None:
            return self.head(value)
        return torch.cat([head(value) for head in self.head], dim=-1)[..., self.physical_order]


def sample(row):
    scan = load_scan(row)
    init = image_edges(scan["initial"])
    truth = image_edges(scan["truth"])
    index = scan["idx"]
    return scan, init, truth, observations(init, index, scan["zncc"])


def normalize(data, meta):
    return torch.from_numpy(np.clip((data - meta["mean"]) / meta["std"], -8., 8.).astype(np.float32))


@torch.no_grad()
def predict_delta(model, data, meta):
    return model(normalize(data, meta)).numpy().astype(np.float64) * meta["scale"]


def validate_math(init, scan):
    reconstructed = trajectory(init, scan["initial"][0])
    np.testing.assert_allclose(reconstructed, scan["initial"], atol=2e-7, rtol=2e-7)


def fit(output=OUTPUT, layouts=LAYOUTS, head=Head, get_sample=sample, provenance=None):
    x, y, validation = [], [], []
    for row in load_rows(("train",)):
        scan, init, truth, data = get_sample(row)
        index = scan["idx"]
        x.append(data)
        y.append(residual(init[index], truth[index]))
    x, y = np.concatenate(x), np.concatenate(y)
    scale = np.maximum(np.sqrt(np.mean(y*y, axis=0)), [.02]*3 + [.0002]*3)
    meta = dict(mean=x.mean(axis=0), std=x.std(axis=0).clip(min=1e-5), scale=scale,
                dim=x.shape[1], train_pairs=len(x),
                cache_provenance_sha256=sha256(CACHE / "provenance.json"))
    xt = normalize(x, meta)
    yt = torch.from_numpy((y / scale).astype(np.float32))
    for row in load_rows(("val",)):
        scan, init, truth, data = get_sample(row)
        assert np.array_equal(scan["idx"], np.arange(len(init)))
        baseline = [p.mean() for p in component_pixels(init, truth, native=False)]
        validation.append((init, truth, normalize(data, meta), baseline))
    baseline = np.mean([sample[-1] for sample in validation], axis=0)
    stats, weights = [], {}
    params = {l: sum(p.numel() for p in head(meta["dim"], l).parameters()) for l in layouts}
    assert len(set(params.values())) == 1
    for layout in layouts:
        for seed in SEEDS:
            torch.manual_seed(seed)
            random = np.random.default_rng(seed)
            model = head(meta["dim"], layout)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
            for epoch in range(1, max(EPOCHS)+1):
                model.train()
                for indices in np.array_split(random.permutation(len(xt)), 30):
                    pred = model(xt[indices])
                    loss = F.smooth_l1_loss(pred, yt[indices])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                if epoch not in EPOCHS:
                    continue
                model.eval()
                with torch.no_grad():
                    totals = []
                    for init, truth, norm, _ in validation:
                        pred = apply(init, model(norm).numpy() * scale)
                        totals.append([p.mean() for p in component_pixels(pred, truth, native=False)])
                p, z = np.mean(totals, axis=0)
                stats.append(dict(layout=layout, seed=seed, epoch=epoch, plane_pixel_mm=p,
                                  normal_pixel_mm=z, val_score=float(np.mean([p,z] / baseline))))
                weights[layout, seed, epoch] = deepcopy(model.state_dict())
            print(f"{layout} seed {seed} fitted", flush=True)

    selected = min(EPOCHS, key=lambda e: np.mean([r["val_score"] for r in stats if r["epoch"] == e]))
    for layout in layouts:
        for seed in SEEDS:
            torch.save(weights[layout, seed, selected], output / f"{layout}_{seed}.pt")
    write_csv(output / "validation_grid.csv", stats)
    write_json(output / "selection.json", dict(**meta, parameters=params, epoch=selected, seeds=SEEDS,
                                              val_baseline=baseline, provenance=provenance,
                                              selection="common epoch by mean normalized plane and normal val errors"))
    print(f"Common epoch {selected}; {next(iter(params.values()))} parameters per method", flush=True)


def restore(output=OUTPUT, layouts=LAYOUTS, head=Head):
    meta = json.loads((output / "selection.json").read_text())
    assert sha256(CACHE / "provenance.json") == meta["cache_provenance_sha256"]
    models = {}
    for layout in layouts:
        for seed in SEEDS:
            model = head(meta["dim"], layout).eval()
            model.load_state_dict(torch.load(output / f"{layout}_{seed}.pt", weights_only=True))
            models[layout, seed] = model
    return meta, models


def summarize(rows, key_names, contrasts=()):
    metric_names = [n for n in rows[0] if n not in {*key_names, "subject", "scan", "seed", "sign_count",
                                                   "count", "edges"}]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in key_names)].append(row)
    out = []
    subject_values = {}
    for group, result in groups.items():
        seeds = defaultdict(list)
        for row in result:
            seeds[row["seed"]].append(row)
        per_seed = [
            {k: float(np.mean([v[k] for v in scans])) for k in metric_names}
            for scans in seeds.values()
        ]
        by_subject = defaultdict(list)
        for row in result:
            by_subject[row["subject"]].append(row)
        subject_values[group] = {s: {k: np.mean([v[k] for v in scan]) for k in metric_names}
                                 for s, scan in by_subject.items()}
        out.append(dict(zip(key_names, group)) | dict(
            scans=len({r["scan"] for r in result}), subjects=len(by_subject), seeds=len(seeds),
            per_seed=[dict(seed=s, **v) for s,v in zip(seeds, per_seed)],
            mean={k: float(np.mean([r[k] for r in per_seed])) for k in metric_names},
            sd={k: float(np.std([r[k] for r in per_seed])) for k in metric_names}))
    effects = []
    prefixes = {g[:-1] for g in groups}
    for prefix in sorted(prefixes):
        for follow, ref in contrasts:
            a, b = subject_values[(*prefix, follow)], subject_values[(*prefix, ref)]
            assert set(a) == set(b)
            effects.append(dict(zip(key_names[:-1], prefix)) | dict(
                method=follow, reference=ref,
                paired={k: interval([a[s][k] - b[s][k] for s in a]) for k in metric_names}))
    return dict(summary=out, contrasts=effects)


def motion_groups(truth):
    # Use a full-image motion energy to define whether the true edge is dominated by one subspace.
    a, b = component_pixels(np.broadcast_to(np.eye(4), truth.shape), truth, native=False)
    plane = (a >= 2.*b) & (a > 0)
    normal = (b >= 2.*a) & (b > 0)
    return {"plane_dominant": plane, "normal_dominant": normal, "mixed_motion": ~(plane | normal)}


def subgroup_records(row, layout, seed, edge, truth, native=True, groups=None, pixels=None):
    out = []
    groups = motion_groups(truth) if groups is None else groups
    for name, use in groups.items():
        if use.sum() >= 5:
            part = None if pixels is None else tuple(p[use] for p in pixels)
            out.append(dict(role=row["role"], scan=row["id"], subject=row["subject"], subset=name,
                            layout=layout, seed=seed, edges=int(use.sum()),
                            **measures(edge[use], truth[use], native=native, pixels=part)))
    return out


def evaluate(output=OUTPUT, layouts=LAYOUTS, head=Head, get_sample=sample, comparisons=None, audit=True):
    meta, models = restore(output, layouts, head)
    if comparisons is None:
        comparisons = [("geometric", "joint"), ("geometric", "mixed"), ("mixed", "joint")]
    refs = reference_rows(ROLES)
    rows, subgroups = [], []
    for i, row in enumerate(load_rows(ROLES), start=1):
        scan, init, truth, data = get_sample(row)
        validate_math(init, scan)
        scorer = scorer_for(row, scan)
        candidates = [("longterm", None, init, scan["initial"])]
        if audit:
            path = TWO_FRAME / row["role"] / row["id"] / "prediction.npz"
            with np.load(path) as file:
                cnn = file["tool_global"]
            candidates.append(("two_frame_cnn", None, image_edges(cnn), cnn))
        for (layout, seed), model in models.items():
            edge = apply(init, predict_delta(model, data, meta))
            candidates.append((layout, seed, edge, trajectory(edge, scan["initial"][0])))
        for layout, seed, edge, pose in candidates:
            metric = scorer.metrics(pose)
            if layout == "longterm":
                verify_archived_score(row, metric, refs)
            rows.append(dict(role=row["role"], scan=row["id"], subject=row["subject"], layout=layout,
                             seed=seed, **measures(edge, truth), **metric))
            if audit:
                subgroups.extend(subgroup_records(row, layout, seed, edge, truth))
        if i % 24 == 0:
            print(f"Scored {i}/192 held-out scans", flush=True)
    write_csv(output / "test_per_scan.csv", rows)
    write_json(output / "test.json", summarize(rows, ("role", "layout"), comparisons))
    if audit:
        write_csv(output / "motion_subgroups.csv", subgroups)
        write_json(output / "motion_subgroups.json", summarize(subgroups, ("role", "subset", "layout"), comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    (fit if args.stage == "fit" else evaluate)()
