"""Test whether paired texture explains the local correction beyond scan-level texture."""
import json
from collections import defaultdict

import numpy as np

from correction import propose
from prepare import load_rows
from run import OUTPUT, load_scan, write_csv, write_json
from summarize import interval


def shuffle_features(scan, eligible, scale, rng):
    """Shuffle within a scan and coarse, prediction-only motion bins."""
    pred = np.abs(scan["normal"] * scale)
    normal_bin = np.digitize(pred, [.075, .15, .225, .30, .45])
    tilt_bin = np.digitize(scan["tilt"], [.05])
    planar_bin = np.digitize(scan["planar"], [.25])
    cells = 4 * normal_bin + 2 * tilt_bin + planar_bin
    order = np.arange(len(pred))
    for cell in np.unique(cells[eligible]):
        take = np.flatnonzero(eligible & (cells == cell))
        if len(take) > 1:
            # A one-position rotation of a random order changes every row in this cell.
            permuted = rng.permutation(take)
            order[permuted] = np.roll(permuted, 1)
    return dict(scan, zncc=scan["zncc"][order]), int(np.sum(order != np.arange(len(order))))


def errors(normal, target):
    residual = normal - target
    full = len(normal) // 9 * 9
    return dict(normal_mae=np.mean(np.abs(residual)),
                magnitude_mae=np.mean(np.abs(np.abs(normal) - np.abs(target))),
                mean_9edge_normal_mae=np.abs(residual[:full].reshape(-1, 9).mean(axis=1)).mean(),
                directed_normal_bias=np.sign(np.median(target)) * residual.mean())


def main():
    calibration = json.loads((OUTPUT / "calibration.json").read_text())
    plan = json.loads((OUTPUT / "selection.json").read_text())
    prior = plan["prior"]
    mode = "depth_conf", plan["alphas"]["depth_conf"]
    rng = np.random.default_rng(20241208)
    rows, counts = [], defaultdict(lambda: [0, 0])
    for row in load_rows(("internal_test", "external_val")):
        scan = load_scan(row)
        scale = calibration["scales"][prior]
        base = scan["normal"] * scale
        real, eligible = propose(scan, calibration, prior, [mode])
        shuffled, replaced = shuffle_features(scan, eligible, scale, rng)
        synthetic, shuffle_eligible = propose(shuffled, calibration, prior, [mode])
        np.testing.assert_array_equal(eligible, shuffle_eligible)
        counts[row["role"]][0] += replaced
        counts[row["role"]][1] += int(eligible.sum())
        subjects = dict(role=row["role"], subject=row["subject"], scan=row["id"],
                        shuffled_rows=replaced, eligible=int(eligible.sum()))
        for name, result in (("scale", base), ("depth_conf", real[mode]), ("shuffled", synthetic[mode])):
            rows.append(dict(**subjects, method=name, **errors(result, scan["true_normal"])))
    write_csv(OUTPUT / "diagnostic_per_scan.csv", rows)
    metrics = list(errors(np.zeros(9), np.zeros(9)))
    estimates = {}
    for role, role_counts in counts.items():
        split = [r for r in rows if r["role"] == role]
        rates = dict(zip(("shuffled_rows", "eligible_rows"), role_counts))
        methods = {name: {r["scan"]: r for r in split if r["method"] == name}
                   for name in ("scale", "depth_conf", "shuffled")}
        results = {name: {metric: float(np.mean([r[metric] for r in group.values()])) for metric in metrics}
                   for name, group in methods.items()}
        deltas = {}
        for reference in ("scale", "shuffled"):
            by_metric = {}
            for metric in metrics:
                paired = defaultdict(list)
                for scan, result in methods["depth_conf"].items():
                    paired[result["subject"]].append(result[metric] - methods[reference][scan][metric])
                by_metric[metric] = interval([np.mean(values) for values in paired.values()])
            deltas["depth_conf_minus_" + reference] = by_metric
        estimates[role] = dict(counts=rates, means=results, deltas=deltas)
    write_json(OUTPUT / "diagnostic.json", estimates)


if __name__ == "__main__":
    main()
