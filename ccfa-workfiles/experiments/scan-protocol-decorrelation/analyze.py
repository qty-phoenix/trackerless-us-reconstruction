"""Protocol-stratified summaries with scans nested in subject-bootstrap inference."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from prepare import CHANNELS, DEPTHS, HERE, ORIENTATIONS, PROTOCOLS, TILT_BINS, load_archive
from summarize import (BINS, MIN_PAIRS, MIN_SPREAD, TILT_MAX, decay_slopes, depth_mean,
                       direction_reversal, interval, local_depth_curves, masked_mean,
                       rank_association, rotation_slopes)

BAND_NAMES = ("0–0.10°", "0.10–0.20°", "≥0.20°")
OUTCOMES = ("texture", "raw")
SLOPE_RANGE = (.0, .5)


def estimate(values):
    result = interval(np.asarray(values, dtype=float))
    bounds = result.pop("ci95")
    return {**result, "lo": bounds[0] if bounds else np.nan, "hi": bounds[1] if bounds else np.nan}


def regression(x, y, minimum=MIN_PAIRS, span=.15, upper=.5):
    select = np.isfinite(x) & np.isfinite(y) & (x <= upper)
    if select.sum() < minimum or np.ptp(x[select]) < span:
        return np.nan
    centered = x[select] - x[select].mean()
    return centered @ y[select] / (centered @ centered)


def correlation(x, y, minimum=MIN_PAIRS, rank=False):
    select = np.isfinite(x) & np.isfinite(y)
    if select.sum() < minimum:
        return np.nan
    x, y = x[select], y[select]
    if rank:
        x, y = rankdata(x), rankdata(y)
    x, y = x - x.mean(), y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return x @ y / norm if norm > 1e-9 else np.nan


def group_scans(df, dimensions, metrics):
    """Equal scan means per subject; scan/subject coverage for each endpoint."""
    rows = []
    for key, frame in df.groupby(dimensions, dropna=False, sort=False):
        prefix = dict(zip(dimensions, key if isinstance(key, tuple) else (key,)))
        subjects = frame.groupby("subject")[metrics].mean()
        for metric in metrics:
            rows.append(dict(**prefix, metric=metric, scans=int(frame[metric].count()),
                             **estimate(subjects[metric])))
    return pd.DataFrame(rows)


def with_pooled_orientation(frame):
    return pd.concat([frame, frame.assign(orientation="All")], ignore_index=True)


def patch_correlations(distance, zncc):
    values = []
    for x, y in zip(distance.T, zncc.T):
        values.append([correlation(x, y), correlation(x, y, rank=True)])
    return depth_mean(np.array(values).T, minimum=5)


def alignment_stats(pair):
    x = pair["normal"].to_numpy()
    controls = pair[["planar", "tilt"]].to_numpy()
    low_tilt = pair["tilt"].to_numpy() <= TILT_MAX
    stats, curves = {}, []
    for before_after in ("before", "after"):
        y = pair[f"texture_{before_after}"].to_numpy()
        stats[f"mean_{before_after}"] = float(masked_mean(y, axis=0))
        stats[f"pearson_{before_after}"] = correlation(x, y)
        stats[f"spearman_{before_after}"] = rank_association(x, y)
        stats[f"partial_spearman_{before_after}"] = rank_association(x, y, control=controls)
        stats[f"spearman_low_tilt_{before_after}"] = rank_association(x, y, low_tilt)
        stats[f"slope_{before_after}"] = regression(x, y)
        stats[f"slope_low_tilt_{before_after}"] = regression(x[low_tilt], y[low_tilt])
        for subset, keep in (("all", np.ones(len(y), bool)), ("low_tilt", low_tilt)):
            for j, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
                take = keep & (x >= lo) & (x < hi) & np.isfinite(y)
                values = y[take]
                curves.append(dict(alignment=before_after, subset=subset, bin=j, lower=lo, upper=hi,
                                   pairs=len(values), mean=float(values.mean()) if len(values) >= 3 else np.nan,
                                   sum=float(values.sum()), sumsq=float(values @ values)))
    for name in ("mean", "pearson", "spearman", "partial_spearman", "slope", "slope_low_tilt"):
        stats[f"{name}_change"] = stats[f"{name}_after"] - stats[f"{name}_before"]
    stats["spearman_after_low_vs_all"] = stats["spearman_low_tilt_after"] - stats["spearman_after"]
    stats["slope_after_low_vs_all"] = stats["slope_low_tilt_after"] - stats["slope_after"]
    return stats, curves


def spatial_stats(distance, xy, zncc, tilt):
    after = zncc[:, 1]
    base = (np.ptp(distance, axis=1) >= MIN_SPREAD) & (np.isfinite(after).sum(1) >= 15)
    strata = [("all", base)]
    strata.extend((name, base & (tilt >= lo) & (tilt < hi)) for name, lo, hi in
                  zip(BAND_NAMES, TILT_BINS[:-1], TILT_BINS[1:]))
    rows = []
    for name, eligible in strata:
        count, slope, adjusted = rotation_slopes(distance, after, xy, eligible)
        _, raw, _ = rotation_slopes(distance, zncc[:, 4], xy, eligible)
        _, cubic, _ = rotation_slopes(distance, zncc[:, 2], xy, eligible)
        rows.append(dict(tilt_band=name, candidate_pairs=count, used_pairs=count if np.isfinite(slope) else 0,
                         slope=slope, adjusted_slope=adjusted, raw_slope=raw, cubic_slope=cubic))
    # Comparisons reuse the original direction-flip definition; their coverage differs from slopes.
    for name, p in (("lateral", [(5 * k, 5 * k + 4) for k in range(6)]),
                    ("axial", [(5 + k, 20 + k) for k in range(5)])):
        value, coverage = direction_reversal(distance, after, p)
        rows[0][f"reversal_{name}"] = value
        rows[0][f"reversal_{name}_comparisons"] = coverage
    return rows


def summarize_curves(frame, dims, count_name):
    rows = []
    for key, cell in frame.groupby(dims, sort=False, dropna=False):
        estimate_mean = estimate(cell.groupby("subject")["mean"].mean())
        prefix = dict(zip(dims, key))
        stats = dict(**prefix, **estimate_mean, scans=int(cell["mean"].count()),
                     **{count_name: int(cell[count_name].sum())})
        if count_name == "pairs":
            total = stats["pairs"]
            stats["variance"] = max(0., (cell.sumsq.sum() - cell["sum"].sum()**2 / total) /
                                    (total - 1)) if total > 1 else np.nan
            moments = cell.groupby("subject")[["pairs", "sum", "sumsq"]].sum()
            moments = moments[moments.pairs > 0].to_numpy()
            stats.update(variance_subjects=len(moments), variance_lo=np.nan, variance_hi=np.nan)
            if len(moments) > 1:
                rng = np.random.default_rng(202412)
                weights = rng.multinomial(len(moments), np.repeat(1 / len(moments), len(moments)), size=4000)
                n, s, squared = (weights @ moments).T
                variance_draws = np.maximum(0, (squared - s**2 / n) / np.maximum(n - 1, 1))
                stats["variance_lo"], stats["variance_hi"] = np.quantile(variance_draws, [.025, .975])
        rows.append(stats)
    return pd.DataFrame(rows)


def trend(frame):
    """Adjacent differences among the same subject and the same contributing scans."""
    keys = ["subject", "scan_id", "protocol", "orientation", "subset"]
    after = frame[frame["alignment"] == "after"]
    pivot = after.pivot(index=keys, columns="bin", values="mean")
    result = []
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 4)]:
        values = (pivot[j] - pivot[i]).rename("difference").reset_index()
        summaries = group_scans(with_pooled_orientation(values),
                                ["protocol", "orientation", "subset"], ["difference"])
        result.append(summaries.assign(bin_low=i, bin_high=j))
    return pd.concat(result, ignore_index=True)


def paired_depth_change(frame):
    dims = ["scan_id", "subject", "protocol", "orientation", "input"]
    pivot = frame.pivot(index=dims, columns="depth", values="slope")
    out = (pivot["deep"] - pivot["shallow"]).rename("deep_minus_shallow").reset_index()
    return group_scans(with_pooled_orientation(out),
                       ["protocol", "orientation", "input"], ["deep_minus_shallow"])


def run():
    archive = load_archive()
    scans = pd.read_csv(HERE / "scans.csv", dtype={"subject": str})
    pairs = pd.read_csv(HERE / "pairs.csv.gz", dtype={"subject": str})
    assert np.array_equal(scans.scan_id, archive["scan_id"])
    alignment, bins, depths, depth_bins, spatial = [], [], [], [], []
    for k, row in enumerate(scans.itertuples(index=False)):
        a, b = archive["scan_offsets"][k:k + 2]
        pair = pairs.iloc[a:b]
        meta = dict(scan_id=row.scan_id, subject=row.subject, protocol=row.protocol, orientation=row.orientation)
        assert pair.scan_id.iloc[0] == pair.scan_id.iloc[-1] == row.scan_id
        stats, curve = alignment_stats(pair)
        alignment.append(dict(**meta, **stats))
        bins.extend(dict(**meta, **x) for x in curve)
        distance = np.abs(archive["separation_mm"][a:b])
        zncc = archive["zncc"][a:b]
        for kind, col in (("texture", 1), ("raw", 4)):
            z = zncc[:, col]
            slopes = decay_slopes(distance, z)
            pearson, spearman = patch_correlations(distance, z)
            mean_patch = depth_mean(masked_mean(z, axis=0), minimum=4)
            curve = local_depth_curves(distance, z)
            for j, depth in enumerate(DEPTHS):
                p = slice(j * 10, (j + 1) * 10)
                dims = dict(**meta, input=kind, depth=depth)
                depths.append(dict(**dims, slope=slopes[j], pearson=pearson[j], spearman=spearman[j],
                                   mean_zncc=mean_patch[j], patch_pairs=int(np.isfinite(z[:, p]).sum())))
                for i, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
                    count = ((distance[:, p] >= lo) & (distance[:, p] < hi) & np.isfinite(z[:, p])).sum()
                    depth_bins.append(dict(**dims, bin=i, lower=lo, upper=hi, mean=curve[i, j],
                                           patch_pairs=int(count)))
        spatial.extend(dict(**meta, **item) for item in spatial_stats(
            distance, archive["planar_shift_mm"][a:b], zncc, pair.tilt.to_numpy()))
    align, bins, depths, depth_bins, rot = map(pd.DataFrame, (alignment, bins, depths, depth_bins, spatial))
    align_dims = ["protocol", "orientation"]
    align_metrics = [x for x in align if x not in ["scan_id", "subject", *align_dims]]
    align_full = with_pooled_orientation(align)
    subject_alignment = align_full.groupby(["subject", *align_dims], as_index=False)[align_metrics].mean()
    proportions = []
    for keys, group in subject_alignment.groupby(align_dims):
        for method in ("pearson", "spearman"):
            valid = group[[f"{method}_after", f"{method}_change"]].dropna()
            improve = (valid[f"{method}_after"] < 0) & (valid[f"{method}_change"] < 0)
            proportions.append(dict(**dict(zip(align_dims, keys)), correlation=method,
                                    enhanced=int(improve.sum()), **estimate(improve.astype(float))))
    outputs = {
        "alignment_scans": align, "alignment_subjects": subject_alignment,
        "alignment_proportions": pd.DataFrame(proportions),
        "alignment": group_scans(align_full, align_dims, align_metrics),
        "translation_scan_bins": bins,
        "translation_bins": summarize_curves(with_pooled_orientation(bins),
                              [*align_dims, "subset", "alignment", "bin", "lower", "upper"], "pairs"),
        "translation_trend": trend(bins),
        "depth_scans": depths,
        "depth": group_scans(with_pooled_orientation(depths), [*align_dims, "input", "depth"],
                            ["mean_zncc", "pearson", "spearman", "slope"]),
        "depth_difference": paired_depth_change(depths),
        "depth_bins": summarize_curves(with_pooled_orientation(depth_bins),
                         [*align_dims, "input", "depth", "bin", "lower", "upper"], "patch_pairs"),
        "rotation_scans": rot,
        "rotation": group_scans(with_pooled_orientation(rot), [*align_dims, "tilt_band"],
                                ["slope", "adjusted_slope", "raw_slope", "cubic_slope",
                                 "reversal_lateral", "reversal_axial"]).merge(
            with_pooled_orientation(rot).groupby([*align_dims, "tilt_band"], as_index=False)[
                ["candidate_pairs", "used_pairs", "reversal_lateral_comparisons",
                 "reversal_axial_comparisons"]].sum(), on=[*align_dims, "tilt_band"]),
        "coverage": scans.groupby(["protocol", "orientation"], as_index=False).agg(
            subjects=("subject", "nunique"), scans=("scan_id", "size"),
            available_pairs=("available_pairs", "sum"), sampled_pairs=("sampled_pairs", "sum"),
            valid_pairs=("valid_pairs", "sum"), valid_patch_pairs=("valid_patch_pairs", "sum")),
    }
    out = HERE / "tables"
    out.mkdir(exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    print(f"{len(outputs)} stratified tables with {len(scans)} scans")


if __name__ == "__main__":
    run()
