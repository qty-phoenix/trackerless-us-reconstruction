"""Select on FairBench validation, then score the frozen normal correctors."""
import argparse
import csv
import json
from collections import defaultdict

import h5py
import numpy as np

from prepare import ARCHIVES, CACHE, DATA, HERE, cache_path, load_rows, sha256
from correction import (ALPHAS, CURVE_MODES, fit_calibration, propose,
                        shifted_trajectory, texture_summary, validate_update)
from scoring import RigidScorer
from summarize import interval, rank_association

SCORES = ("normal_MAE", "magnitude_MAE", "GPE", "LPE", "GLE", "LLE", "end_GPE")
OUTPUT = HERE / "results"


def load_scan(row):
    with np.load(cache_path(row)) as f:
        if str(f["scan_id"]) != row["id"] or str(f["role"]) != row["role"]:
            raise ValueError(f"Measurements do not belong to {row['id']}")
        return {name: f[name] for name in f.files}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False,
                               default=lambda value: value.tolist()) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_row(row, scan, scorer, name, normal, eligible=0, alpha=None):
    delta = normal - scan["normal"]
    corrected = shifted_trajectory(scan["initial"], delta)
    truth = scan["true_normal"]
    return dict(role=row["role"], scan=row["id"], subject=row["subject"], method=name, alpha=alpha,
                edges=len(normal), eligible=eligible, nonzero_update=int(np.count_nonzero(delta)),
                mean_abs_update_mm=float(np.abs(delta).mean()),
                normal_MAE=float(np.abs(normal - truth).mean()),
                magnitude_MAE=float(np.abs(np.abs(normal) - np.abs(truth)).mean()),
                **scorer.metrics(corrected))


def scorer_for(row, scan):
    with h5py.File(DATA / row["landmarks_path"], "r") as source:
        landmarks = source[row["landmarks_key"]][:]
    return RigidScorer(scan["truth"], landmarks)


def verify_archived_score(row, baseline, references):
    expected = references[row["role"]][row["id"]]
    for metric in ("GPE", "LPE", "GLE", "LLE"):
        np.testing.assert_allclose(baseline[metric], expected[metric], rtol=2e-7, atol=2e-7,
                                   err_msg=f"Original {row['id']} {metric} does not match FairBench archive")


def reference_rows(roles):
    outputs = {}
    for role in roles:
        path = ARCHIVES[role] / "per_scan.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        outputs[role] = {row["scan_id"]: row for row in rows}
    return outputs


def groups(frame):
    fine = defaultdict(list)
    for row in frame:
        fine[row["role"], row["method"], row["alpha"]].append(row)
    return [dict(role=split, method=method, alpha=alpha, scans=len(rows),
                 subjects=len({r["subject"] for r in rows}),
                 edges=sum(r["edges"] for r in rows), eligible=sum(r["eligible"] for r in rows),
                 mean_abs_update_mm=float(np.mean([r["mean_abs_update_mm"] for r in rows])),
                 **{metric: float(np.mean([r[metric] for r in rows])) for metric in SCORES})
            for (split, method, alpha), rows in fine.items()]


def comparisons(rows, references):
    result = []
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["role"], row["method"]].append(row)
    for (split, method), scans in by_method.items():
        for ref in references:
            if method == ref:
                continue
            reference = {r["scan"]: r for r in by_method[split, ref]}
            estimates = {}
            for metric in SCORES:
                paired = defaultdict(list)
                for row in scans:
                    paired[row["subject"]].append(row[metric] - reference[row["scan"]][metric])
                estimate = interval([np.mean(d) for d in paired.values()])
                estimate["scan_mean_delta"] = float(np.mean([d for values in paired.values() for d in values]))
                estimate["scan_improved"] = sum(d < 0 for values in paired.values() for d in values)
                estimates[metric] = estimate
            result.append(dict(role=split, method=method, baseline=ref, scans=len(scans), effects=estimates))
    return result


def alignment_diagnostic(val):
    path = HERE.parent / "speckle-decorrelation/measurements.npz"
    if not path.is_file():
        return {"available": False}
    with np.load(path) as file:
        archive = {k: file[k] for k in ("scan_id", "scan_offsets", "index", "motion_mm", "zncc")}
    lookup = {key: i for i, key in enumerate(archive["scan_id"])}
    results = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    eligible_edges, sign_mismatch = 0, 0
    for row, scan, _ in val:
        i = lookup[row["id"]]
        a, b = archive["scan_offsets"][i:i+2]
        index = archive["index"][a:b]
        assert np.array_equal(scan["idx"], np.arange(len(scan["normal"])))
        old_before, old_aligned = archive["zncc"][a:b, :2].transpose(1, 0, 2)
        pred_before, pred_aligned = scan["zncc"][index].transpose(1, 0, 2)
        same = np.isfinite(old_aligned) & np.isfinite(pred_aligned)
        np.testing.assert_allclose(old_before[same], pred_before[same], atol=1e-6)
        common = np.stack([np.where(same, layer, np.nan) for layer in (pred_before, pred_aligned, old_aligned)])
        means = [texture_summary(values)[0].mean(axis=1) for values in common]
        counts["paired_frame_pairs"] += int(np.isfinite(means[1]).sum())
        # Same response variable as the original alignment experiment for this comparison.
        a = np.abs(archive["motion_mm"][a:b, 2])
        for name, values in zip(("no_alignment", "longterm_alignment", "truth_alignment"), means):
            results[name][row["subject"]].append(rank_association(a, values))
        partial = rank_association(a, means[1], control=np.column_stack([
            np.abs(scan["normal"][index]), scan["tilt"][index], scan["planar"][index]
        ]))
        results["longterm_control_normal_tilt_planar"][row["subject"]].append(partial)
        active = np.abs(scan["true_normal"]) >= .02
        eligible_edges += int(active.sum())
        sign_mismatch += int(np.sum(active & (np.sign(scan["normal"]) != np.sign(scan["true_normal"]))))

    summary = {key: interval([np.nanmean(value) for value in subset.values() if np.isfinite(value).any()])
               for key, subset in results.items()}
    return dict(available=True, **counts, signed_edges_checked=eligible_edges,
                signed_edges_disagreed=sign_mismatch, estimates=summary)


def select():
    calibration = fit_calibration(load_scan(row) for row in load_rows(("train",)))
    write_json(OUTPUT / "calibration.json", calibration)
    val = []
    refs = reference_rows(("val",))
    scale_rows = []
    for row in load_rows(("val",)):
        scan = load_scan(row)
        scorer = scorer_for(row, scan)
        val.append((row, scan, scorer))
        for name, factor in calibration["scales"].items():
            result = score_row(row, scan, scorer, name, scan["normal"] * factor)
            scale_rows.append(result)
            if name == "original":
                verify_archived_score(row, result, refs)

    scale_group = groups(scale_rows)
    prior = min(scale_group, key=lambda group: group["GPE"])["method"]
    challenger = min([r for r in scale_group if r["method"] != "original"],
                     key=lambda group: group["GPE"])["method"]
    print(f"Validation scale fit: {calibration['scales']}; common prior: {prior}", flush=True)

    grid = list(scale_rows)
    options = [(mode, alpha) for mode in CURVE_MODES for alpha in ALPHAS]
    for i, (row, scan, scorer) in enumerate(val, start=1):
        candidates, keep = propose(scan, calibration, prior, options)
        for (mode, alpha), normal in candidates.items():
            grid.append(score_row(row, scan, scorer, mode, normal, int(keep.sum()), alpha=alpha))
        if i % 20 == 0:
            print(f"Validation search scored {i}/{len(val)} scans", flush=True)
    results = groups(grid)
    # Compare active weights on GPE, with normal MAE as the tie-breaker.
    selected = {}
    best_local = {}
    for mode in CURVE_MODES:
        candidates = [r for r in results if r["method"] == mode]
        selected[mode] = min(candidates, key=lambda r: (r["GPE"], r["normal_MAE"]))["alpha"]
        best_local[mode] = min(candidates, key=lambda r: (r["normal_MAE"], r["GPE"]))["alpha"]
    plan = dict(prior=prior, constant_challenger=challenger, alphas=selected,
                best_local_alphas=best_local, selection="validation scan mean GPE among active weights",
                calibration_sha256=sha256(OUTPUT / "calibration.json"),
                checkpoint_sha256=json.loads((CACHE/"provenance.json").read_text())["checkpoint_sha256"])
    write_json(OUTPUT / "selection.json", plan)
    selected_rows = [r for r in grid if r["alpha"] is None or r["alpha"] == selected[r["method"]]]
    write_csv(OUTPUT / "validation_grid.csv", results)
    write_csv(OUTPUT / "validation_per_scan.csv", selected_rows)
    write_json(OUTPUT / "validation.json", {
        "selection": plan, "summary": groups(selected_rows),
        "contrasts": comparisons(selected_rows, tuple(dict.fromkeys(["original", prior]))),
        "alignment": alignment_diagnostic(val),
    })
    print(json.dumps(plan, indent=2), flush=True)


def test():
    calibration_path = OUTPUT / "calibration.json"
    calibration = json.loads(calibration_path.read_text())
    plan = json.loads((OUTPUT / "selection.json").read_text())
    if plan["calibration_sha256"] != sha256(calibration_path):
        raise ValueError("Calibration has changed since validation")
    if plan["checkpoint_sha256"] != json.loads((CACHE / "provenance.json").read_text())["checkpoint_sha256"]:
        raise ValueError("Test measurements use a different Long-Term checkpoint")
    roles = ("internal_test", "external_val")
    refs = reference_rows(roles)
    rows, options = load_rows(roles), list(plan["alphas"].items())
    results = []
    for i, row in enumerate(rows, start=1):
        scan = load_scan(row)
        scorer = scorer_for(row, scan)
        for method, factor in calibration["scales"].items():
            record = score_row(row, scan, scorer, method, scan["normal"] * factor)
            results.append(record)
            if method == "original":
                verify_archived_score(row, record, refs)
        corrected, eligible = propose(scan, calibration, plan["prior"], options)
        for (method, alpha), normal in corrected.items():
            results.append(score_row(row, scan, scorer, method, normal, int(eligible.sum()), alpha))
        if i % 24 == 0:
            print(f"Locked test scored {i}/{len(rows)} scans", flush=True)
    write_csv(OUTPUT / "test_per_scan.csv", results)
    write_json(OUTPUT / "test.json", {
        "selection": plan, "summary": groups(results),
        "contrasts": comparisons(results, tuple(dict.fromkeys([
            "original", plan["prior"], plan["constant_challenger"]
        ]))),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test"))
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    validate_update()
    (select if args.stage == "select" else test)()


if __name__ == "__main__":
    main()
