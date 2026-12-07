"""Compare matched scans and quantify scan protocol versus local motion contributions."""
import itertools
import json

import numpy as np
import pandas as pd

from analyze import correlation, estimate, group_scans, regression, with_pooled_orientation
from prepare import DEPTHS, HERE, PROTOCOLS, load_archive
from summarize import MIN_SPREAD, rotation_slopes

TABLES = HERE / "tables"
MOTION_BOUNDS = {"normal": .6, "tilt": .20, "planar": .62}
MATCH_EDGES = {"normal": [.1, .2, .3, .4, .5], "tilt": [.05, .1], "planar": [.12, .25, .40]}
MATCH_BLOCK = ("subject", "orientation", "arm", "travel")
MATCH_OUTCOMES = ("texture_before", "texture_after", *(f"texture_after_{d}" for d in DEPTHS),
                  *(f"raw_after_{d}" for d in DEPTHS), "normal", "tilt", "planar")


def load_pairs(valid=True):
    pairs = pd.read_csv(HERE / "pairs.csv.gz", dtype={"subject": str})
    if valid:
        pairs = pairs.dropna(subset=["texture_after"])
    return pairs


def within_bounds(frame):
    return np.logical_and.reduce([frame[key] < upper for key, upper in MOTION_BOUNDS.items()])


def add_cells(pairs):
    data = pairs.copy()
    for key, edges in MATCH_EDGES.items():
        data[f"{key}_bin"] = np.digitize(data[key], edges)
    return data


def common_cells(data, block=MATCH_BLOCK, minimum=1):
    take = data[within_bounds(data)]
    keys = [*block, *(f"{key}_bin" for key in MATCH_EDGES)]
    stats = take.groupby([*keys, "protocol"], sort=True).agg(
        count=("scan_id", "size"), **{name: (name, "mean") for name in MATCH_OUTCOMES})
    three = stats["count"].unstack(fill_value=0).reindex(columns=PROTOCOLS, fill_value=0)
    balanced = three.min(axis=1)
    match = balanced[balanced >= minimum].rename("weight")
    selected = stats.join(match, how="inner").reset_index()
    return keys, selected


def subject_cells(cells):
    # Sum cell means at balanced mass, so every protocol sees the same cells and weights.
    data = cells.copy()
    data[list(MATCH_OUTCOMES)] = data[list(MATCH_OUTCOMES)].mul(data["weight"], axis=0)
    keys = ["subject", "orientation", "protocol", "normal_bin"]
    grouped = data.groupby(keys, as_index=False)[["weight", *MATCH_OUTCOMES]].sum()
    grouped[list(MATCH_OUTCOMES)] = grouped[list(MATCH_OUTCOMES)].div(grouped["weight"], axis=0)
    return grouped


def unadjusted_rows(data, label):
    keys = ["subject", "orientation", "protocol", "normal_bin"]
    grouped = data.groupby(keys, as_index=False).agg(
        weight=("scan_id", "size"), **{name: (name, "mean") for name in MATCH_OUTCOMES})
    return grouped.assign(analysis=label)


def compare_groups(subjects, name, outcome, effect, index):
    rows = []
    for keys, data in subjects.groupby(index, sort=False):
        prefix = dict(zip(index, keys if isinstance(keys, tuple) else (keys,)))
        wide = data.pivot(index="subject", columns="protocol", values=outcome).reindex(columns=PROTOCOLS)
        for first, second in itertools.combinations(PROTOCOLS, 2):
            result = estimate(wide[second] - wide[first])
            rows.append(dict(**prefix, outcome=name, effect=effect, comparison=f"{second}–{first}", **result))
    return rows


def matching(pairs):
    data = add_cells(pairs)
    specs = {"matched": (MATCH_BLOCK, 1), "matched_min2": (MATCH_BLOCK, 2),
             "matched_subject_plane": (MATCH_BLOCK[:2], 2)}
    summary, subject_rows, all_cells = [], [unadjusted_rows(data, "unadjusted"),
                                           unadjusted_rows(data[within_bounds(data)], "bounds_only")], []
    for name, (block, minimum) in specs.items():
        keys, cells = common_cells(data, block, minimum)
        subject_rows.append(subject_cells(cells).assign(analysis=name))
        all_cells.append(cells.assign(analysis=name))
        for idx, frame in with_pooled_orientation(cells).groupby(["orientation", "protocol", "normal_bin"]):
            summary.append(dict(analysis=name, **dict(zip(["orientation", "protocol", "normal_bin"], idx)),
                                original_pairs=int(frame["count"].sum()), effective_pairs=int(frame.weight.sum()),
                                subjects=frame.subject.nunique(), cells=len(frame)))
    raw = pd.concat(subject_rows, ignore_index=True)
    identifiers = ["subject", "orientation", "protocol", "normal_bin"]
    observed = raw.loc[raw.analysis == "matched", identifiers].drop_duplicates()
    same_coverage = raw[raw.analysis == "unadjusted"].merge(observed, on=identifiers, how="inner")
    raw = pd.concat([raw, same_coverage.assign(analysis="unadjusted_same_coverage")], ignore_index=True)
    expanded = with_pooled_orientation(raw)
    group_cols = ["analysis", "subject", "orientation", "protocol", "normal_bin"]
    # Equal Par/Per contributions within subject in the pooled view.
    collapsed = expanded.groupby(group_cols, as_index=False)[list(MATCH_OUTCOMES)].mean()
    rows = []
    for key, group in collapsed.groupby(["analysis", "orientation", "protocol", "normal_bin"]):
        for outcome in MATCH_OUTCOMES:
            rows.append(dict(**dict(zip(["analysis", "orientation", "protocol", "normal_bin"], key)),
                             outcome=outcome, **estimate(group[outcome])))
    differences = []
    movement_drops = []
    for outcome in MATCH_OUTCOMES:
        differences.extend(compare_groups(collapsed, outcome, outcome, "bin_level",
                                           ["analysis", "orientation", "normal_bin"]))
        if outcome in ("normal", "tilt", "planar"):
            continue
        cohort = ["analysis", "subject", "orientation", "protocol"]
        pivot = raw.pivot(index=cohort, columns="normal_bin", values=outcome)
        for upper in (2, 3):
            delta = (pivot[upper] - pivot[0]).rename("drop").reset_index()
            observed_directions = delta.dropna(subset=["drop"])
            pooled = observed_directions.groupby(["analysis", "subject", "protocol"], as_index=False)[
                "drop"].mean().assign(orientation="All")
            delta = pd.concat([delta, pooled], ignore_index=True)
            for keys, group in delta.groupby(["analysis", "orientation", "protocol"]):
                movement_drops.append(dict(**dict(zip(["analysis", "orientation", "protocol"], keys)),
                                           upper_bin=upper, outcome=outcome, **estimate(group["drop"])))
            effect = f"change_bin{upper}_minus_bin0"
            differences.extend(compare_groups(delta, outcome, "drop", effect, ["analysis", "orientation"]))
    # A paired contrast of protocol-specific slopes with the original scan weights.
    cols = ["subject", "orientation", "protocol"]
    align = pd.read_csv(TABLES / "alignment_subjects.csv", dtype={"subject": str})
    for metric in ("slope_after", "spearman_after", "partial_spearman_after", "spearman_change"):
        diff = compare_groups(align[[*cols, metric]].assign(analysis="scan_level"), metric, metric,
                              "paired_subject", ["analysis", "orientation"])
        differences.extend(diff)
    outputs = {"control_cells": pd.concat(all_cells, ignore_index=True), "control_coverage": pd.DataFrame(summary),
               "control_subject_bins": raw, "control_bins": pd.DataFrame(rows),
               "control_contrasts": pd.DataFrame(differences), "control_drops": pd.DataFrame(movement_drops)}
    for name, frame in outputs.items():
        compression = ".gz" if name == "control_cells" else ""
        frame.to_csv(TABLES / f"{name}.csv{compression}", index=False)
    return data


def local_states(pairs):
    thresholds = {}
    for feature in ("step", "total_rotation", "turn"):
        quantiles = [.65, .75, .85] if feature == "turn" else [.4, .5, .6]
        thresholds[feature] = pairs[feature].quantile(quantiles).tolist()
    thresholds["normal_fraction"] = [.4, .5, .6]
    (HERE / "local_thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")
    rows = []
    for scan, sub in pairs.groupby("scan_num", sort=False):
        x = sub.normal.to_numpy()
        y = sub.texture_after.to_numpy()
        first = sub.iloc[0]
        for feature, bounds in thresholds.items():
            values = sub[feature].to_numpy()
            for sensitivity, threshold in zip(("lower", "primary", "upper"), bounds):
                lo = values < threshold
                hi = values >= threshold
                settings = dict(scan_num=scan, subject=first.subject, protocol=first.protocol,
                                orientation=first.orientation, feature=feature, sensitivity=sensitivity)
                low_slope = regression(x[lo], y[lo], minimum=12, span=.13)
                high_slope = regression(x[hi], y[hi], minimum=12, span=.13)
                low_rho = correlation(x[lo], y[lo], minimum=12, rank=True)
                high_rho = correlation(x[hi], y[hi], minimum=12, rank=True)
                rows.append(dict(**settings, low_pairs=int(lo.sum()), high_pairs=int(hi.sum()),
                                 low_slope=low_slope, high_slope=high_slope,
                                 slope_change=high_slope - low_slope, low_rho=low_rho, high_rho=high_rho,
                                 rho_change=high_rho - low_rho))
    scans = pd.DataFrame(rows)
    scans.to_csv(TABLES / "local_state_scans.csv", index=False)
    states = with_pooled_orientation(pd.concat([scans, scans.assign(protocol="All")], ignore_index=True))
    dims = ["protocol", "orientation", "feature", "sensitivity"]
    final = []
    for key, group in states.groupby(dims):
        for metric in ("low_slope", "high_slope", "slope_change", "low_rho", "high_rho", "rho_change"):
            final.append(dict(**dict(zip(dims, key)), metric=metric, scans=int(group[metric].count()),
                              low_pairs=int(group.low_pairs.sum()), high_pairs=int(group.high_pairs.sum()),
                              **estimate(group.groupby("subject")[metric].mean())))
    pd.DataFrame(final).to_csv(TABLES / "local_states.csv", index=False)


def match_rotation():
    archive = load_archive()
    pairs = add_cells(load_pairs(valid=False))
    separation = np.abs(archive["separation_mm"])
    candidate = (np.ptp(separation, axis=1) >= MIN_SPREAD) & (pairs.valid_patches >= 15)
    keys, cells = common_cells(pairs[candidate])
    restricted = pairs[keys].merge(cells[keys].drop_duplicates().assign(eligible=True),
                                  on=keys, how="left", validate="many_to_one")
    keep = restricted.eligible.notna().to_numpy() & candidate
    rows = []
    for k, (a, b) in enumerate(zip(archive["scan_offsets"][:-1], archive["scan_offsets"][1:])):
        for label, selected in (("full", candidate), ("matched_support", keep)):
            count, slope, adjusted = rotation_slopes(
                separation[a:b], archive["zncc"][a:b, 1], archive["planar_shift_mm"][a:b], selected[a:b])
            rows.append(dict(scan_num=k, scan_id=pairs.scan_id.iloc[a], subject=pairs.subject.iloc[a],
                             orientation=pairs.orientation.iloc[a], protocol=pairs.protocol.iloc[a],
                             support=label, pairs=count, used_pairs=count if np.isfinite(slope) else 0,
                             slope=slope, adjusted_slope=adjusted))
    scans = pd.DataFrame(rows)
    dims = ["protocol", "orientation", "support"]
    pooled = with_pooled_orientation(scans)
    summary = group_scans(pooled, dims, ["slope", "adjusted_slope"]).merge(
        pooled.groupby(dims, as_index=False)[["pairs", "used_pairs"]].sum(), on=dims)
    summary.to_csv(TABLES / "rotation_matched.csv", index=False)
    scans.to_csv(TABLES / "rotation_matched_scans.csv", index=False)
    subject = pooled.groupby(["subject", *dims], as_index=False)["slope"].mean()
    contrast = compare_groups(subject, "rotation_slope", "slope", "paired_subject",
                              ["orientation", "support"])
    pd.DataFrame(contrast).to_csv(TABLES / "rotation_matched_contrasts.csv", index=False)


def columns(*values):
    return np.column_stack(values)


def compare_local_prediction(pairs):
    # Identical held-out subjects, outcomes and frames in each statistical regression.
    take = within_bounds(pairs) & (pairs.normal <= .5) & pairs.turn.notna()
    sample = pairs[take].copy()
    z = sample.normal.to_numpy() * 5
    o = (sample.orientation == "Per").to_numpy(dtype=float)
    shape = columns(sample.protocol == "C", sample.protocol == "S").astype(float)
    local = columns(sample.planar / .3, sample.tilt / .1, sample.total_rotation / .15,
                    np.log1p(sample.turn) / 2)
    basic = columns(np.ones(len(sample)), z, z**2, o, o*z, o*z**2, sample.arm == "RH", sample.travel == "PtD")
    shape_interactions = columns(shape*z[:, None], shape*z[:, None]**2, shape*o[:, None],
                                 shape*(o*z)[:, None])
    local_interactions = local * z[:, None]
    base_slopes = columns(basic, shape, shape*o[:, None], local)
    designs = {
        "global_baseline": basic,
        "global_protocol": columns(basic, shape, shape_interactions),
        "global_local": columns(basic, local, local_interactions),
        "global_both": columns(basic, shape, shape_interactions, local, local_interactions),
        "slopes_baseline": base_slopes,
        "slopes_protocol": columns(base_slopes, shape*z[:, None], shape*z[:, None]**2, shape*(o*z)[:, None]),
        "slopes_local": columns(base_slopes, local_interactions),
        "slopes_both": columns(base_slopes, shape*z[:, None], shape*z[:, None]**2,
                               shape*(o*z)[:, None], local_interactions),
    }
    y = sample.texture_after.to_numpy()
    ids = np.random.default_rng(202412).permutation(sample.subject.unique())
    subject_fold = pd.Series(np.arange(len(ids)) % 5, index=ids)
    fold = sample.subject.map(subject_fold).to_numpy()
    errors = pd.DataFrame({"subject": sample.subject.to_numpy(), "scan_id": sample.scan_id.to_numpy()})
    for name, design in designs.items():
        squared = np.empty(len(sample))
        for k in range(5):
            train = fold != k
            beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            squared[~train] = (y[~train] - design[~train] @ beta)**2
        errors[name] = squared
    rmse = np.sqrt(errors.groupby(["subject", "scan_id"])[list(designs)].mean().groupby("subject").mean())
    rmse["fold"] = rmse.index.map(subject_fold)
    rmse.to_csv(TABLES / "local_cv_subjects.csv")
    rows = []
    for family in ("global", "slopes"):
        for name in ("baseline", "protocol", "local", "both"):
            values = rmse[f"{family}_{name}"]
            rows.append(dict(family=family, model=name, metric="rmse", **estimate(values)))
            if name != "baseline":
                rows.append(dict(family=family, model=name, metric="rmse_reduction",
                                 **estimate(rmse[f"{family}_baseline"] - values)))
        rows.append(dict(family=family, model="local_vs_protocol", metric="rmse_reduction",
                         **estimate(rmse[f"{family}_protocol"] - rmse[f"{family}_local"])))
    pd.DataFrame(rows).assign(pairs=len(sample)).to_csv(TABLES / "local_cv.csv", index=False)


def main():
    pairs = load_pairs()
    data = matching(pairs)
    local_states(data)
    compare_local_prediction(data)
    match_rotation()
    print("Matched protocol analysis and local-state diagnostics completed.")


if __name__ == "__main__":
    main()
