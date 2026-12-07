"""Aggregate patch measurements by scan and subject and render the results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

BINS = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.6, np.inf])
MIN_PAIRS = 20
TILT_MAX = 0.05
MIN_SPREAD = 0.15
CONTRAST_MM = 0.08
DEPTHS = ("shallow", "middle", "deep")


def masked_mean(array, axis):
    count = np.isfinite(array).sum(axis=axis)
    return np.divide(np.nansum(array, axis=axis), np.maximum(count, 1),
                     where=count > 0, out=np.full(np.shape(count), np.nan))


def rank_association(x, y, restrict=None, control=None):
    valid = np.isfinite(x) & np.isfinite(y)
    if restrict is not None:
        valid &= restrict
    if valid.sum() < MIN_PAIRS:
        return np.nan
    ranks = rankdata(np.column_stack([x[valid], y[valid]]), axis=0)
    ranks -= ranks.mean(0)
    if control is not None:
        covariates = rankdata(control[valid], axis=0)
        covariates -= covariates.mean(0)
        beta = np.linalg.lstsq(covariates, ranks, rcond=None)[0]
        ranks -= covariates @ beta
    norm = np.linalg.norm(ranks, axis=0).prod()
    return ranks[:, 0] @ ranks[:, 1] / norm if norm > 1e-9 else np.nan


def decay_slopes(distance, correlation):
    # Fit over the same observed range for each patch, with a per-patch intercept.
    result = np.full(distance.shape[1], np.nan)
    for patch, (x, y) in enumerate(zip(distance.T, correlation.T)):
        take = (x <= 0.5) & np.isfinite(y)
        if take.sum() < MIN_PAIRS or np.ptp(x[take]) < 0.15:
            continue
        x, y = x[take], y[take]
        x = x - x.mean()
        result[patch] = x @ y / (x @ x)
    return depth_mean(result, minimum=5)


def depth_mean(array, minimum):
    array = array.reshape(*array.shape[:-1], 3, 10)
    mean = masked_mean(array, axis=-1)
    return np.where(np.isfinite(array).sum(-1) >= minimum, mean, np.nan)


def bin_average(x, y, minimum):
    result = []
    for lower, upper in zip(BINS[:-1], BINS[1:]):
        keep = (x >= lower) & (x < upper) & np.isfinite(y)
        result.append(y[keep].mean() if keep.sum() >= minimum else np.nan)
    return result


def local_depth_curves(distance, aligned):
    # Bin each patch first so the patches contribute equally within each depth band.
    per_patch = np.array([bin_average(x, y, 3) for x, y in zip(distance.T, aligned.T)]).T
    return depth_mean(per_patch, minimum=4)


def rotation_slopes(distance, correlation, planar_shift, eligible=None, min_patches=None):
    # Pair and patch fixed effects, with incomplete patch coverage. Subtract the
    # pair means, then project out the corresponding demeaned patch indicators.
    if eligible is None:
        eligible = np.ptp(distance, axis=1) >= MIN_SPREAD
    if min_patches is None:
        min_patches = (distance.shape[1] + 1) // 2
    keep = eligible & (np.isfinite(correlation).sum(1) >= min_patches)
    n_pairs = int(keep.sum())
    if n_pairs < 5:
        return n_pairs, np.nan, np.nan
    x, y, xy = distance[keep], correlation[keep], planar_shift[keep]
    mask = np.isfinite(y)
    weights = mask.astype(np.float64)
    count = weights.sum(axis=1)
    values = np.stack((x, y, xy), axis=-1)
    zero = np.where(mask[:, :, None], values, 0)
    demeaned = (zero - zero.sum(axis=1, keepdims=True) / count[:, None, None]) * weights[:, :, None]
    gram = np.diag(weights.sum(axis=0)) - weights.T @ (weights / count[:, None])
    beta = np.linalg.pinv(gram, hermitian=True) @ demeaned.sum(axis=0)
    effects = beta[None, :, :] - (weights @ beta)[:, None, :] / count[:, None, None]
    residual_x, residual_y, residual_xy = (demeaned - effects * weights[:, :, None])[mask].T
    norm = residual_x @ residual_x
    if norm < 1e-9:
        return n_pairs, np.nan, np.nan
    predictors = np.column_stack([residual_x, residual_xy])
    controlled = np.linalg.lstsq(predictors, residual_y, rcond=None)[0][0]
    return n_pairs, residual_x @ residual_y / norm, controlled


def direction_reversal(distance, correlation, contrasts):
    differences, coverage = [], 0
    for left, right in contrasts:
        dz = distance[:, right] - distance[:, left]
        dncc = correlation[:, right] - correlation[:, left]
        good = np.isfinite(dncc)
        pos, neg = good & (dz >= CONTRAST_MM), good & (dz <= -CONTRAST_MM)
        if min(pos.sum(), neg.sum()) >= 4:
            differences.append((dncc[neg].mean() - dncc[pos].mean()) / 2)
            coverage += int(pos.sum() + neg.sum())
    return np.mean(differences) if differences else np.nan, coverage


def scan_metrics(z, motion, tilt, planar_shift, zncc):
    distance = np.abs(z)
    tz = np.abs(motion[:, 2])
    before, after, cubic, raw_before, raw_after = zncc.transpose(1, 0, 2)
    depth_score = depth_mean(zncc, minimum=4)
    scores = np.where(np.isfinite(depth_score).all(axis=2), depth_score.mean(axis=2), np.nan)
    valid = np.isfinite(scores[:, 1])
    low_tilt = tilt <= TILT_MAX
    planar = np.linalg.norm(motion[:, :2], axis=1)
    controls = np.column_stack([planar, tilt])
    stats = {}
    for column, name in enumerate(("before", "after", "cubic", "raw_before", "raw_after")):
        stats["rho_" + name] = rank_association(tz, scores[:, column])
    stats["rho_change"] = stats["rho_after"] - stats["rho_before"]
    stats["rho_cubic_change"] = stats["rho_cubic"] - stats["rho_before"]
    stats["rho_after_low_tilt"] = rank_association(tz, scores[:, 1], low_tilt)
    stats["rho_after_controlled"] = rank_association(tz, scores[:, 1], control=controls)
    static_pose = (np.max(planar_shift, axis=1) <= 1e-6) & (distance.max(axis=1) <= 1e-6)
    stats["rho_after_without_static"] = rank_association(tz, scores[:, 1], ~static_pose)
    stats["static_pose_pairs"] = int((valid & static_pose).sum())
    avg_separation = masked_mean(np.where(np.isfinite(after), distance, np.nan), axis=1)
    stats["rho_after_avg_local_separation"] = rank_association(avg_separation, scores[:, 1])
    stats["zncc_gain"] = masked_mean(scores[:, 1] - scores[:, 0], axis=0)
    near_zero = (np.max(planar_shift, axis=1) <= 0.05) & (tz <= 0.05) & valid
    stats["near_zero_gain"] = masked_mean((scores[:, 1] - scores[:, 0])[near_zero], axis=0)
    stats["near_zero_cubic_gain"] = masked_mean((scores[:, 2] - scores[:, 0])[near_zero], axis=0)
    stats["near_zero_pairs"] = int(near_zero.sum())

    for name, correlation in (("texture", after), ("raw", raw_after)):
        slopes = decay_slopes(distance, correlation)
        for depth, value in zip(DEPTHS, slopes):
            stats[f"slope_{name}_{depth}"] = value
        stats[f"slope_{name}_deep_minus_shallow"] = slopes[2] - slopes[0]
        stats[f"slope_{name}_middle_minus_shallow"] = slopes[1] - slopes[0]
        stats[f"slope_{name}_deep_minus_middle"] = slopes[2] - slopes[1]

    # Restrict to identical pairs across the three bands for these low-tilt checks.
    for band, name in enumerate(DEPTHS):
        y = np.where(valid, depth_score[:, 1, band], np.nan)
        stats[f"rho_low_tilt_{name}"] = rank_association(tz, y, low_tilt)
    stats["rho_low_tilt_deep_minus_shallow"] = (
        stats["rho_low_tilt_deep"] - stats["rho_low_tilt_shallow"]
    )
    for name, y in (("texture", after), ("cubic", cubic), ("raw", raw_after)):
        n, slope, controlled = rotation_slopes(distance, y, planar_shift)
        stats[f"rotation_{name}"] = slope
        stats[f"rotation_controlled_{name}"] = controlled
        if name == "texture":
            stats["rotation_pairs"] = n
    ordinary_motion = (distance.max(axis=1) <= 0.75) & (tilt <= 0.3)
    n, slope, _ = rotation_slopes(distance[ordinary_motion], after[ordinary_motion],
                                  planar_shift[ordinary_motion])
    stats["rotation_trimmed_pairs"] = n
    stats["rotation_trimmed"] = slope
    for name, mask in (("small_center", tz < 0.2), ("large_center", tz >= 0.2)):
        n, slope, _ = rotation_slopes(distance[mask], after[mask], planar_shift[mask])
        stats[f"rotation_{name}_pairs"] = n
        stats[f"rotation_{name}"] = slope
    spatial_eligibility = (np.ptp(distance, axis=1) >= MIN_SPREAD) & (np.isfinite(after).sum(1) >= 15)
    for name, patch_slice in (("shallow", slice(0, 10)), ("middle", slice(10, 20)),
                              ("deep", slice(20, 30)), ("complete_shallow_middle", slice(0, 20))):
        minimum = 20 if name == "complete_shallow_middle" else 5
        n, slope, _ = rotation_slopes(distance[:, patch_slice], after[:, patch_slice],
                                      planar_shift[:, patch_slice], spatial_eligibility, minimum)
        stats[f"rotation_{name}_pairs"] = n
        stats[f"rotation_{name}"] = slope
    stats["rotation_before"] = rotation_slopes(distance, before, planar_shift)[1]

    # Lateral comparisons match radial depth. Axial comparisons keep beam angle fixed.
    for name, contrasts in (
        ("lateral", [(5 * k, 5 * k + 4) for k in range(6)]),
        ("axial", [(5 + k, 20 + k) for k in range(5)]),
    ):
        stats[f"reversal_{name}"], stats[f"reversal_{name}_comparisons"] = direction_reversal(
            distance, after, contrasts
        )

    curves = np.array([bin_average(tz, scores[:, column], 3) for column in (0, 1)])
    depth_curves = local_depth_curves(distance, after)
    stats["pairs_with_score"] = int(valid.sum())
    stats["pairs_low_tilt_with_score"] = int((valid & low_tilt).sum())
    stats["patches_with_score"] = int(np.isfinite(after).sum())
    stats["far_minus_near_after"] = curves[1, 4] - curves[1, 0]
    stats["far_minus_near_before"] = curves[0, 4] - curves[0, 0]
    return stats, curves, depth_curves


def aggregate_by_subject(values, subjects):
    return np.array([masked_mean(values[subjects == key], axis=0) for key in np.unique(subjects)])


def interval(values):
    x = np.asarray(values)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(mean=None, ci95=None, n=0, negative=0, positive=0)
    rng = np.random.default_rng(202412)
    samples = rng.choice(x, size=(4000, len(x)), replace=True).mean(axis=1)
    return dict(mean=float(x.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
                n=len(x), negative=int(np.sum(x < 0)), positive=int(np.sum(x > 0)))


def group_estimates(values, subjects):
    return {key: interval(aggregate_by_subject(series, subjects)) for key, series in values.items()}


def curve_intervals(values, subjects):
    avg = aggregate_by_subject(values, subjects)
    return np.array([interval(avg[(slice(None), *index)]) for index in
                     np.ndindex(avg.shape[1:])], dtype=object).reshape(avg.shape[1:]).tolist()


def render(result, subject_metrics, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), constrained_layout=True)
    labels = ["0–0.1", "0.1–0.2", "0.2–0.3", "0.3–0.4", "0.4–0.6", "≥0.6"]
    colors = ["#C45632", "#176088", "#37835F"]

    def curve(axis, rows, label, color):
        y = np.array([row["mean"] if row["mean"] is not None else np.nan for row in rows])
        ci = np.array([row["ci95"] or [np.nan, np.nan] for row in rows])
        x = np.arange(len(rows))
        axis.plot(x, y, "o-", label=label, color=color, linewidth=1.7, markersize=4)
        axis.fill_between(x, ci[:, 0], ci[:, 1], color=color, alpha=0.16)
        axis.set_xticks(x, labels)
        axis.set_ylabel("Band-pass ZNCC")
        axis.legend(frameon=False)

    ax = axes[0, 0]
    for name, rows, color in zip(("Before", "After"), result["translation_curves"], colors):
        curve(ax, rows, name, color)
    ax.set(xlabel=r"Center normal displacement $|t_z|$ (mm)", title="A  Ground-truth in-plane alignment")

    ax = axes[0, 1]
    for j, (name, color) in enumerate(zip(DEPTHS, colors)):
        curve(ax, [rows[j] for rows in result["depth_curves"]], name.capitalize(), color)
    ax.set(xlabel="Local slice separation (mm)", title="B  Depth after alignment")

    ax = axes[1, 0]
    for take, label, color in (("rho_before", "Before", colors[0]), ("rho_after", "After", colors[1])):
        x = subject_metrics[take]
        order = np.argsort(subject_metrics["rho_after"])
        ax.plot(np.arange(len(x)), x[order], "o", markersize=3.6, label=label, color=color)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set(xlabel="Subjects ordered by aligned Spearman correlation", ylabel="Within-scan Spearman ρ",
           title="C  Between-subject variation")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    for i, key in enumerate(("reversal_lateral", "reversal_axial")):
        row = result["estimates"][key]
        if row["mean"] is not None:
            y, (lower, upper) = row["mean"], row["ci95"]
            ax.errorbar(i, y, yerr=[[y - lower], [upper - y]], fmt="o", capsize=4, color=colors[i])
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks([0, 1], ["Same radius", "Same beam angle"])
    ax.set(xlim=(-0.5, 1.5), ylabel="ZNCC preference for closer side",
           title="D  Spatial contrast by predicted closer side")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=Path(__file__).with_name("measurements.npz"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    with np.load(args.measurements) as data:
        data = {name: data[name] for name in data.files}
    subjects, roles = data["subject"], data["role"]
    offsets = data["scan_offsets"]
    n_pairs = int(offsets[-1])
    assert len(np.unique(data["scan_id"])) == len(subjects) == len(offsets) - 1
    assert np.all(np.diff(data["index"])[np.setdiff1d(np.arange(n_pairs - 1), offsets[1:-1] - 1)] > 0)
    data_fields = ("separation_mm", "motion_mm", "tilt_deg", "planar_shift_mm", "zncc")
    assert all(len(data[key]) == n_pairs for key in data_fields)
    assert np.max(np.abs(data["zncc"][np.isfinite(data["zncc"])])) <= 1.000002
    assert np.array_equal(np.isfinite(data["zncc"]), np.broadcast_to(
        np.isfinite(data["zncc"][:, :1, :]), data["zncc"].shape))
    rows = [scan_metrics(*(data[key][a:b] for key in data_fields))
            for a, b in zip(offsets[:-1], offsets[1:])]
    values = {key: np.array([row[0][key] for row in rows]) for key in rows[0][0]}
    curves = curve_intervals(np.array([row[1] for row in rows]), subjects)
    depth_curves = curve_intervals(np.array([row[2] for row in rows]), subjects)
    subject_metrics = {key: aggregate_by_subject(val, subjects) for key, val in values.items()}
    count_keys = [key for key in values if key.endswith(("_pairs", "_with_score", "_comparisons"))]

    def stratum(take):
        return dict(scans=int(take.sum()), subjects=len(np.unique(subjects[take])),
                    pairs=int(np.diff(offsets)[take].sum()),
                    counts={key: int(values[key][take].sum()) for key in count_keys},
                    estimates=group_estimates({key: values[key][take] for key in
                        ("rho_before", "rho_after", "rho_change", "rho_after_low_tilt",
                         "slope_texture_deep_minus_shallow", "rotation_texture",
                         "reversal_lateral", "reversal_axial")}, subjects[take]))

    result = dict(
        bins_mm=BINS[:-1].tolist(), depth_radii_mm=data["radii_mm"].reshape(3, 2).tolist(),
        estimates={key: interval(val) for key, val in subject_metrics.items() if key not in count_keys},
        translation_curves=curves, depth_curves=depth_curves,
        coverage=dict(available_pairs=int(data["available_pairs"].sum()), sampled_pairs=n_pairs,
                      scans=len(subjects), subjects=len(np.unique(subjects)),
                      valid_patches_by_depth=np.isfinite(data["zncc"][:, 1]).reshape(
                          n_pairs, 3, 10).sum(axis=(0, 2)).tolist(),
                      **{key: int(values[key].sum()) for key in count_keys},
                      contributing_scans={key: int(np.isfinite(val).sum()) for key, val in values.items()
                                          if key not in count_keys}),
        role={role: stratum(roles == role) for role in np.unique(roles)},
        orientation={key: stratum(np.array([x.split("_")[1] == key for x in data["scan_id"]]))
                     for key in ("Par", "Per")},
        sampled_quantiles={
            key: np.quantile(array, [0.1, 0.5, 0.9, 0.95, 0.99]).tolist()
            for key, array in (("abs_tz_mm", np.abs(data["motion_mm"][:, 2])),
                               ("tilt_deg", data["tilt_deg"]),
                               ("local_sep_span_mm", np.ptp(np.abs(data["separation_mm"]), axis=1)))
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.output / "subjects.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["subject", "fairbench_role", *subject_metrics])
        for i, subject in enumerate(np.unique(subjects)):
            writer.writerow([subject, roles[subjects == subject][0],
                             *(series[i] for series in subject_metrics.values())])
    render(result, subject_metrics, args.output / "results.png")
    print(json.dumps(result["coverage"], indent=2))
    for key, value in result["estimates"].items():
        print(key, value)


if __name__ == "__main__":
    main()
