"""Test whether the texture residual can be used while protecting long-span motion."""
import argparse
import json
from collections import defaultdict

import numpy as np

from correction import MAX_UPDATE_MM, UPPER_MM, propose
from prepare import BASIS, HERE, load_rows, sha256
from run import (OUTPUT as ORIGINAL, groups, load_scan, reference_rows, score_row, scorer_for,
                 verify_archived_score, write_csv, write_json)
from summarize import interval

OUTPUT = HERE / "bias_control_results"
ALPHAS = (1., 2., 4.)
METHODS = ("calibration_debias", "scan_balance", "anchor_balance")
CONSTANT = "scale_9_edge"
PREVIOUS = "depth_conf"
EXTRA = ("end_GPE", "normal_bias", "nine_edge_normal_MAE", "texture_endpoint_shift")
MAGNITUDE_EDGES = np.arange(1, 6) * .1


def prior(scan, calibration):
    return scan["normal"][scan["idx"]] * calibration["scales"][CONSTANT]


def cell_ids(scan, amplitude, boundaries):
    index = scan["idx"]
    magnitude = np.digitize(amplitude, MAGNITUDE_EDGES)
    planar = (scan["planar"][index] >= boundaries[0]).astype(int)
    tilt = (scan["tilt"][index] >= boundaries[1]).astype(int)
    return (4 * magnitude) + (2 * planar) + tilt


def fit_offsets(training, calibration):
    features, residuals = [], defaultdict(list)
    options = [(PREVIOUS, a) for a in ALPHAS]
    for scan in training:
        initial = prior(scan, calibration)
        methods, eligible = propose(scan, calibration, CONSTANT, options)
        chosen = scan["idx"][eligible]
        features.append(np.column_stack([np.abs(initial[eligible]), scan["planar"][chosen],
                                         scan["tilt"][chosen]]))
        for alpha in ALPHAS:
            residuals[alpha].append(np.abs(methods[PREVIOUS, alpha][eligible]) -
                                    np.abs(initial[eligible]))
    features = np.concatenate(features)
    boundaries = np.median(features[:, 1:], axis=0)
    mag = np.digitize(features[:, 0], MAGNITUDE_EDGES)
    cells = 4 * mag + 2 * (features[:, 1] >= boundaries[0]) + (features[:, 2] >= boundaries[1])
    count = np.bincount(cells, minlength=24)
    parent_count = np.bincount(mag, minlength=6)
    offsets = {}
    for alpha, group in residuals.items():
        observed = np.concatenate(group)
        parent = np.bincount(mag, weights=observed, minlength=6) / np.maximum(parent_count, 1)
        totals = np.bincount(cells, weights=observed, minlength=24)
        # Shrink the coarse motion cell toward its amplitude bin, using 40 reference edges.
        offsets[str(alpha)] = (totals + 40 * np.repeat(parent, 4)) / (count + 40)
    return dict(boundaries=boundaries, offsets=offsets, cell_pairs=count,
                eligible=len(features), training_scans=len(training))


def signed_bounds(normal, eligible):
    sign = np.sign(normal)
    amplitude = np.abs(normal)
    amp_low = -np.minimum(MAX_UPDATE_MM, amplitude)
    amp_high = np.maximum(0., np.minimum(MAX_UPDATE_MM, UPPER_MM - amplitude))
    lower = np.minimum(sign * amp_low, sign * amp_high)
    upper = np.maximum(sign * amp_low, sign * amp_high)
    return np.where(eligible, lower, 0.), np.where(eligible, upper, 0.)


def balance_projection(values, low, high, weights):
    """Minimum squared change within bounds, with zero projected displacement."""
    nonzero = np.abs(weights) > 1e-10
    reach = np.divide(np.abs(values) + np.maximum(np.abs(low), np.abs(high)), np.abs(weights),
                      out=np.zeros_like(weights), where=nonzero)
    extent = reach.max(axis=1, keepdims=True) + 1e-8
    left, right = -extent, extent
    for _ in range(37):
        center = (left + right) / 2
        trial = np.clip(values - center * weights, low, high)
        too_high = np.sum(trial * weights, axis=1, keepdims=True) > 0.
        left = np.where(too_high, center, left)
        right = np.where(too_high, right, center)
    shifted = np.clip(values - (left + right) / 2 * weights, low, high)
    np.testing.assert_allclose(np.sum(shifted * weights, axis=1), 0., rtol=0, atol=5e-8)
    return shifted


def pad_windows(array, width):
    remaining = (-len(array)) % width
    return np.pad(array, (0, remaining)).reshape(-1, width)


def balanced_edges(scan, delta, low, high, mode):
    n = len(delta)
    normals = scan["initial"][:-1, :3, :3] @ BASIS[:3, 2]
    if mode == "scan_balance":
        width = n
        axis = normals.mean(axis=0)
        axis /= np.linalg.norm(axis)
        weights = normals @ axis
    else:
        width = 9
        starts = (np.arange(n) // width) * width
        weights = np.sum(normals * normals[starts], axis=1)
    return balance_projection(*(pad_windows(v, width) for v in (delta, low, high, weights))).ravel()[:n]


def build_candidates(scan, calibration, model, options):
    base = prior(scan, calibration)
    if not np.array_equal(scan["idx"], np.arange(len(scan["normal"]))):
        raise ValueError("Balanced correction requires all the adjacent edges of each scan")
    alpha_values = sorted({alpha for _, alpha in options})
    predicted, eligible = propose(scan, calibration, CONSTANT, [(PREVIOUS, a) for a in alpha_values])
    low, high = signed_bounds(base, eligible)
    bucket = cell_ids(scan, np.abs(base), model["boundaries"])
    normal = np.sign(base)
    results = {}
    for name, alpha in options:
        estimate = predicted[PREVIOUS, alpha]
        delta = estimate - base
        if name == PREVIOUS:
            results[name, alpha] = estimate
            continue
        if name == "calibration_debias":
            shift = normal * np.asarray(model["offsets"][str(alpha)])[bucket]
            residual = np.clip(delta - shift, low, high)
        else:
            residual = balanced_edges(scan, delta, low, high, name)
        assert np.all(residual[~eligible] == 0)
        assert np.all(residual >= low - 1e-12) and np.all(residual <= high + 1e-12)
        results[name, alpha] = base + residual
    return base, eligible, results


def score(row, scan, scorer, base, name, normal, count=0, alpha=None):
    result = score_row(row, scan, scorer, name, normal, count, alpha)
    target = scan["true_normal"]
    residual = normal - target
    aligned = np.sign(np.median(target))
    full = len(normal) // 9 * 9
    normals = scan["initial"][:-1, :3, :3] @ BASIS[:3, 2]
    result["normal_bias"] = float(np.mean(residual) * aligned)
    result["nine_edge_normal_MAE"] = float(np.abs(residual[:full].reshape(-1, 9).mean(axis=1)).mean())
    result["texture_endpoint_shift"] = float(np.linalg.norm((normal - base) @ normals))
    return result


def extra_metrics(rows):
    keyed = defaultdict(list)
    for row in rows:
        keyed[row["role"], row["method"], row["alpha"]].append(row)
    means = groups(rows)
    for row in means:
        group = keyed[row["role"], row["method"], row["alpha"]]
        row.update({name: float(np.mean([r[name] for r in group])) for name in EXTRA})
    return means


def intervals(rows):
    baseline = {(r["role"], r["scan"]): r for r in rows if r["method"] == CONSTANT}
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        comparison = baseline[row["role"], row["scan"]]
        if row["method"] == CONSTANT:
            continue
        for metric in ("GPE", "LPE", "normal_MAE", "magnitude_MAE", *EXTRA):
            scores[row["role"], row["method"], row["alpha"]][metric][row["subject"]].append(
                row[metric] - comparison[metric]
            )
    return [dict(role=role, method=method, alpha=alpha,
                 effects={metric: interval([np.mean(v) for v in subjects.values()])
                          for metric, subjects in by_metric.items()})
            for (role, method, alpha), by_metric in scores.items()]


def protocol():
    calibration_file, previous_file = ORIGINAL / "calibration.json", ORIGINAL / "selection.json"
    calibration = json.loads(calibration_file.read_text())
    previous = json.loads(previous_file.read_text())
    if previous["prior"] != CONSTANT or previous["calibration_sha256"] != sha256(calibration_file):
        raise ValueError("Previous calibration or baseline changed")
    return calibration, previous


def select():
    calibration, previous = protocol()
    model = fit_offsets([load_scan(row) for row in load_rows(("train",))], calibration)
    write_json(OUTPUT / "offsets.json", model)
    options = [(method, alpha) for method in METHODS for alpha in ALPHAS]
    options += [(PREVIOUS, alpha) for alpha in ALPHAS]
    rows, refs = [], reference_rows(("val",))
    for i, row in enumerate(load_rows(("val",)), start=1):
        scan = load_scan(row)
        scorer = scorer_for(row, scan)
        base, eligible, adjustments = build_candidates(scan, calibration, model, options)
        baseline = score(row, scan, scorer, base, "original", scan["normal"])
        verify_archived_score(row, baseline, refs)
        rows.extend([baseline, score(row, scan, scorer, base, CONSTANT, base)])
        for (name, alpha), result in adjustments.items():
            rows.append(score(row, scan, scorer, base, name, result, int(eligible.sum()), alpha))
        if i % 24 == 0:
            print(f"Scored {i}/120 selection scans", flush=True)

    grid = extra_metrics(rows)
    chosen = {method: min((r for r in grid if r["method"] == method),
                          key=lambda r: (r["GPE"], r["normal_MAE"]))["alpha"] for method in METHODS}
    chosen[PREVIOUS] = previous["alphas"][PREVIOUS]
    summarized = [r for r in rows if r["alpha"] is None or chosen[r["method"]] == r["alpha"]]
    best = min((r for r in grid if r["method"] in METHODS and chosen[r["method"]] == r["alpha"]),
               key=lambda r: (r["GPE"], r["normal_MAE"]))["method"]
    selection = dict(alphas=chosen, selected_variant=best,
                     criterion="Mean selection-set GPE, then signed normal MAE",
                     offset_sha256=sha256(OUTPUT / "offsets.json"),
                     original_selection_sha256=sha256(ORIGINAL / "selection.json"))
    write_csv(OUTPUT / "validation_grid.csv", grid)
    write_csv(OUTPUT / "validation_per_scan.csv", summarized)
    write_json(OUTPUT / "validation.json", {"summary": extra_metrics(summarized),
                                            "paired_vs_scale": intervals(summarized)})
    write_json(OUTPUT / "selection.json", selection)
    print(json.dumps(selection, indent=2), flush=True)


def test():
    calibration, _ = protocol()
    selection = json.loads((OUTPUT / "selection.json").read_text())
    if selection["offset_sha256"] != sha256(OUTPUT / "offsets.json") or (
        selection["original_selection_sha256"] != sha256(ORIGINAL / "selection.json")
    ):
        raise ValueError("Selection inputs changed")
    model = json.loads((OUTPUT / "offsets.json").read_text())
    options = list(selection["alphas"].items())
    splits = ("internal_test", "external_val")
    manifests = load_rows(splits)
    rows, refs = [], reference_rows(splits)
    for i, row in enumerate(manifests, start=1):
        scan = load_scan(row)
        scorer = scorer_for(row, scan)
        base, eligible, adjustments = build_candidates(scan, calibration, model, options)
        baseline = score(row, scan, scorer, base, "original", scan["normal"])
        verify_archived_score(row, baseline, refs)
        rows.extend([baseline, score(row, scan, scorer, base, CONSTANT, base)])
        for (name, alpha), result in adjustments.items():
            rows.append(score(row, scan, scorer, base, name, result, int(eligible.sum()), alpha))
        if i % 24 == 0:
            print(f"Scored {i}/{len(manifests)} locked test scans", flush=True)
    write_csv(OUTPUT / "test_per_scan.csv", rows)
    write_json(OUTPUT / "test.json", {"summary": extra_metrics(rows), "paired_vs_scale": intervals(rows),
                                      "selection": selection})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "test"])
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    (select if args.stage == "select" else test)()
