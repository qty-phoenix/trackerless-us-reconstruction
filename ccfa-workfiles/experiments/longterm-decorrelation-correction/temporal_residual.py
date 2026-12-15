"""Compare matched short-window normal residual heads with and without texture."""
import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bias_control import CONSTANT, balanced_edges, protocol, signed_bounds
from correction import MAX_UPDATE_MM, MIN_SIGN_MM, UPPER_MM, shifted_trajectory, texture_summary
from prepare import HERE, load_rows, sha256
from run import load_scan, scorer_for, score_row, reference_rows, verify_archived_score, write_csv, write_json
from scoring import RigidScorer
from summarize import interval

OUTPUT = HERE / "temporal_residual_results"
SEEDS = (0, 1, 2)
EPOCHS = (5, 10, 20, 40)
MODES = ("motion", "motion_texture")
HYBRID = "motion_anchor_texture"
MOTION_FEATURES = 32
IMAGE_FEATURES = 6
DRIFT_WEIGHT = 2.0
DISTANCE_UNIT = .1


def features(scan, calibration):
    t = scan["idx"]
    predicted = scan["normal"]
    signed_prior = predicted * calibration["scales"][CONSTANT]
    center = signed_prior[t]
    magnitude = np.abs(center)
    sign = np.sign(center)
    positions = np.clip(t[:, None] + np.arange(-4, 5), 0, len(predicted) - 1)
    normal = signed_prior[positions] * sign[:, None]
    planar = scan["planar"][positions]
    tilt = scan["tilt"][positions]
    global_motion = np.array([np.mean(np.abs(signed_prior)), np.mean(scan["planar"]), np.mean(scan["tilt"])])
    motion = np.column_stack([normal, planar, tilt, t % 9 / 8, t / max(len(predicted)-1, 1),
                              np.broadcast_to(global_motion, (len(t), 3))])
    assert motion.shape[1] == MOTION_FEATURES
    zncc, counts = texture_summary(scan["zncc"][:, 1])
    expectation = np.column_stack([
        np.interp(magnitude, curve["a_mm"], curve["zncc"]) for curve in calibration["depth"]
    ])
    texture = np.column_stack([zncc - expectation, counts / 10])
    use = (counts >= 4).all(axis=1) & (np.abs(predicted[t]) >= MIN_SIGN_MM) & (magnitude <= UPPER_MM)
    texture[~use] = 0.
    return dict(x=np.column_stack([motion, texture]).astype(np.float32),
                base=center.astype(np.float32), use=use,
                label=scan["true_normal"][t].astype(np.float32))


def standardization(train):
    eligible = np.concatenate([x["x"][x["use"]] for x in train])
    return dict(mean=eligible.mean(axis=0), std=eligible.std(axis=0).clip(min=1e-5))


def inputs(data, norm, mode):
    values = np.clip((data["x"] - norm["mean"]) / norm["std"], -8., 8.)
    if mode == "motion":
        values[..., MOTION_FEATURES:] = 0.
    return torch.from_numpy(values.astype(np.float32, copy=False))


class ResidualHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(MOTION_FEATURES + IMAGE_FEATURES, 48), nn.GELU(),
                                     nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features, base, use):
        update = MAX_UPDATE_MM * torch.tanh(self.network(features).squeeze(-1))
        corrected = torch.sign(base) * (torch.abs(base) + update).clamp(0., UPPER_MM)
        return torch.where(use, corrected, base)


def tensors(data, norm, mode):
    return (inputs(data, norm, mode), torch.from_numpy(data["base"]), torch.from_numpy(data["use"]))


@torch.no_grad()
def score_validation(model, val, norm, mode, scale):
    model.eval()
    results = []
    for _, scan, features, scorer in val:
        predicted = model(*tensors(features, norm, mode)).numpy().astype(np.float64)
        baseline = scan["normal"] * scale
        # Preserve the original float64 prior for rejected edges.
        predicted[~features["use"]] = baseline[~features["use"]]
        pose = shifted_trajectory(scan["initial"], predicted - scan["normal"])
        normal_mae = np.abs(predicted - scan["true_normal"]).mean()
        results.append(dict(normal_MAE=normal_mae, **scorer.metrics(pose, native=False)))
    return {metric: float(np.mean([r[metric] for r in results])) for metric in results[0]}


def train_head(train, val, norm, mode, seed, scale):
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    model = ResidualHead()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    x, base, mask = tensors(train, norm, mode)
    truth = torch.from_numpy(train["label"])
    snapshots, stats = {}, []
    for epoch in range(1, max(EPOCHS) + 1):
        model.train()
        for indices in np.array_split(random.permutation(len(x)), 15):
            predicted = model(x[indices], base[indices], mask[indices])
            error = (predicted - truth[indices]) / DISTANCE_UNIT
            local = F.smooth_l1_loss(error, torch.zeros_like(error))
            mean_error = error.mean(dim=1)
            drift = F.smooth_l1_loss(mean_error, torch.zeros_like(mean_error))
            optimizer.zero_grad()
            (local + DRIFT_WEIGHT * drift).backward()
            optimizer.step()
        if epoch in EPOCHS:
            stats.append(dict(mode=mode, seed=seed, epoch=epoch, **score_validation(model, val, norm, mode, scale)))
            snapshots[epoch] = deepcopy(model.state_dict())
    return snapshots, stats


def select():
    calibration, base_config = protocol()
    train = [features(load_scan(row), calibration) for row in load_rows(("train",))]
    norm = standardization(train)
    write_json(OUTPUT / "normalization.json", norm)
    batches = {key: np.stack([x[key] for x in train]) for key in train[0]}
    val = []
    for row in load_rows(("val",)):
        scan = load_scan(row)
        val.append((row, scan, features(scan, calibration), RigidScorer(scan["truth"])))
    all_stats, epochs, states = [], {}, {}
    for mode in MODES:
        for seed in SEEDS:
            snapshots, stats = train_head(batches, val, norm, mode, seed, calibration["scales"][CONSTANT])
            states[mode, seed] = snapshots
            all_stats.extend(stats)
            print(f"{mode} residual head seed {seed} completed", flush=True)
        sweep = defaultdict(list)
        for result in all_stats:
            if result["mode"] == mode:
                sweep[result["epoch"]].append(result["GPE"])
        epochs[mode] = min(sweep, key=lambda epoch: (np.mean(sweep[epoch]), epoch))

    for (mode, seed), snapshots in states.items():
        torch.save(snapshots[epochs[mode]], OUTPUT / f"{mode}_seed{seed}.pt")
    write_csv(OUTPUT / "validation_grid.csv", all_stats)
    plan = dict(epochs=epochs, selection="Mean validation GPE over the three residual-head seeds",
                validation_pixels="24 x 32 midpoint grid", calibration_sha256=base_config["calibration_sha256"],
                normalization_sha256=sha256(OUTPUT / "normalization.json"), drift_weight=DRIFT_WEIGHT,
                training_scans=len(train), training_pairs=int(batches["use"].size),
                eligible_pairs=int(batches["use"].sum()), longterm_seed=0, residual_seeds=SEEDS)
    write_json(OUTPUT / "selection.json", plan)
    print(json.dumps(plan, indent=2), flush=True)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["role"], row["method"], row["seed"]].append(row)
    metrics = ("normal_MAE", "magnitude_MAE", "LPE", "GPE", "LLE", "GLE", "end_GPE", "normal_bias")
    seed_summary = []
    for (role, mode, seed), group in groups.items():
        seed_summary.append(dict(role=role, method=mode, seed=seed, scans=len(group),
                                 **{k: float(np.mean([r[k] for r in group])) for k in metrics}))
    result = []
    methods = (CONSTANT, *MODES, HYBRID) if any(r["method"] == HYBRID for r in rows) else (CONSTANT, *MODES)
    for role in ("internal_test", "external_val"):
        for mode in methods:
            group = [r for r in seed_summary if r["role"] == role and r["method"] == mode]
            result.append(dict(role=role, method=mode, seeds=len(group), scans=group[0]["scans"],
                               mean={k: float(np.mean([r[k] for r in group])) for k in metrics},
                               sd={k: float(np.std([r[k] for r in group])) for k in metrics}))
    by_scan = defaultdict(list)
    for r in rows:
        by_scan[r["role"], r["method"], r["subject"], r["scan"]].append(r)
    effects = []
    pairs = [("motion", CONSTANT), ("motion_texture", CONSTANT), ("motion_texture", "motion")]
    if HYBRID in methods:
        pairs.extend([(HYBRID, CONSTANT), (HYBRID, "motion"), (HYBRID, "motion_texture")])
    for role in ("internal_test", "external_val"):
        for method, baseline in pairs:
            summary = {}
            for metric in metrics:
                subjects = defaultdict(list)
                for (split, name, subject, scan), group in by_scan.items():
                    if split == role and name == method:
                        comparison = by_scan[role, baseline, subject, scan]
                        delta = np.mean([v[metric] for v in group]) - np.mean([v[metric] for v in comparison])
                        subjects[subject].append(delta)
                summary[metric] = interval([np.mean(v) for v in subjects.values()])
            effects.append(dict(role=role, method=method, baseline=baseline, effects=summary))
    return dict(summary=result, seeds=seed_summary, contrasts=effects)


def restore():
    calibration, previous = protocol()
    plan = json.loads((OUTPUT / "selection.json").read_text())
    if (plan["calibration_sha256"] != previous["calibration_sha256"] or
        plan["normalization_sha256"] != sha256(OUTPUT / "normalization.json")):
        raise ValueError("Calibration differs from selection")
    norm = {k: np.array(v, dtype=np.float32)
            for k, v in json.loads((OUTPUT / "normalization.json").read_text()).items()}
    models = {}
    for mode in MODES:
        for seed in SEEDS:
            model = ResidualHead().eval()
            model.load_state_dict(torch.load(OUTPUT / f"{mode}_seed{seed}.pt", weights_only=True))
            models[mode, seed] = model
    return calibration, plan, norm, models


def corrected_normal(model, args, base, eligible):
    value = model(*args).numpy().astype(np.float64)
    value[~eligible] = base[~eligible]
    return value


@torch.no_grad()
def test():
    calibration, plan, norm, models = restore()
    roles = ("internal_test", "external_val")
    manifests, refs = load_rows(roles), reference_rows(roles)
    rows = []
    for i, row in enumerate(manifests, start=1):
        scan = load_scan(row)
        sample = features(scan, calibration)
        scorer = scorer_for(row, scan)
        base = scan["normal"] * calibration["scales"][CONSTANT]
        raw = score_row(row, scan, scorer, "original", scan["normal"])
        verify_archived_score(row, raw, refs)
        candidates = [(CONSTANT, None, base)]
        for mode in MODES:
            args = tensors(sample, norm, mode)
            for seed in SEEDS:
                corrected = corrected_normal(models[mode, seed], args, base, sample["use"])
                candidates.append((mode, seed, corrected))
        sign = np.sign(np.median(scan["true_normal"]))
        for mode, seed, normal in candidates:
            result = score_row(row, scan, scorer, mode, normal,
                               int(sample["use"].sum()) if seed is not None else 0)
            bias = sign * np.mean(normal - scan["true_normal"])
            rows.append(dict(**result, seed=seed, normal_bias=float(bias)))
        if i % 24 == 0:
            print(f"Residual test scored {i}/{len(manifests)} scans", flush=True)
    write_csv(OUTPUT / "test_per_scan.csv", rows)
    write_json(OUTPUT / "test.json", dict(selection=plan, **summarize(rows)))


@torch.no_grad()
def hybrid():
    # Keep the previously selected networks and protect the motion head's anchors.
    calibration, plan, norm, models = restore()
    rows = []
    for idx, row in enumerate(load_rows(("internal_test", "external_val")), start=1):
        scan = load_scan(row)
        sample = features(scan, calibration)
        eligible = sample["use"]
        scorer = scorer_for(row, scan)
        base = scan["normal"] * calibration["scales"][CONSTANT]
        lower, upper = signed_bounds(base, eligible)
        args = {mode: tensors(sample, norm, mode) for mode in MODES}
        sign = np.sign(np.median(scan["true_normal"]))
        for seed in SEEDS:
            without, with_texture = [corrected_normal(models[mode, seed], args[mode], base, eligible)
                                     for mode in MODES]
            from_base = without - base
            # Widen by floating-point roundoff so zero remains feasible.
            low = np.minimum(0., lower - from_base)
            high = np.maximum(0., upper - from_base)
            correction = balanced_edges(scan, with_texture - without, low, high, "anchor_balance")
            refined = without + correction
            np.testing.assert_allclose(refined[~eligible], base[~eligible], atol=0, rtol=0)
            assert np.all(refined - base >= lower - 2e-7) and np.all(refined - base <= upper + 2e-7)
            result = score_row(row, scan, scorer, HYBRID, refined, int(eligible.sum()))
            rows.append(dict(**result, seed=seed,
                             normal_bias=float(sign * np.mean(refined - scan["true_normal"]))))
        if idx % 48 == 0:
            print(f"Anchor-preserving texture residual scored {idx}/192 scans", flush=True)
    write_csv(OUTPUT / "hybrid_per_scan.csv", rows)
    with (OUTPUT / "test_per_scan.csv").open() as file:
        for row in csv.DictReader(file):
            for key in ("normal_MAE", "magnitude_MAE", "LPE", "GPE", "LLE", "GLE", "end_GPE", "normal_bias"):
                row[key] = float(row[key])
            row["seed"] = int(row["seed"]) if row["seed"] else None
            rows.append(row)
    write_json(OUTPUT / "hybrid.json", dict(selection=plan, exploratory=True, **summarize(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "test", "hybrid"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    {"select": select, "test": test, "hybrid": hybrid}[args.stage]()
