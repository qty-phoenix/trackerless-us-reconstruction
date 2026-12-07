"""Render the protocol figures from saved analysis tables."""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from controls import TABLES, load_pairs
from prepare import DEPTHS, HERE, ORIENTATIONS, PROTOCOLS

FIGURES = HERE / "figures"
COLORS = {"L": "#2B5279", "C": "#A64A30", "S": "#25806F", "Par": "#9C562B", "Per": "#266B8D",
          "shallow": "#9C562B", "middle": "#266B8D", "deep": "#25806F"}
ZNCC_BINS = ["0–0.1", "0.1–0.2", "0.2–0.3", "0.3–0.4", "0.4–0.6", "≥0.6"]


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv", dtype={"subject": str})


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#A6A7AA", alpha=.25, linewidth=.6)
    ax.set_axisbelow(True)


def point(ax, x, frame, color, horizontal=False, **kwargs):
    center = frame["mean"].to_numpy()
    error = np.stack([np.maximum(0, center - frame.lo.to_numpy()),
                      np.maximum(0, frame.hi.to_numpy() - center)])
    if horizontal:
        return ax.errorbar(center, x, xerr=error, fmt="o", linestyle="none", color=color, capsize=3, **kwargs)
    return ax.errorbar(x, center, yerr=error, fmt="o", linestyle="none", color=color, capsize=3, **kwargs)


def curve(ax, frame, color, label, fmt="-"):
    x = frame.bin.to_numpy()
    avg, lo, hi = (frame[k].to_numpy(dtype=float) for k in ("mean", "lo", "hi"))
    ax.plot(x, avg, fmt, color=color, marker="o", markersize=3, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=.15)
    ax.set_xticks(np.arange(6), ZNCC_BINS, rotation=28)
    tidy(ax)


def trajectories(scans):
    fig = plt.figure(figsize=(12.4, 8.0))
    fig.subplots_adjust(left=.035, right=.91, bottom=.14, top=.89, wspace=.20, hspace=.25)
    geometry = ["smooth_length_mm", "straightness", "curvature_rad_mm"]
    choices = []
    with np.load(HERE / "trajectories.npz") as file:
        xyz, offsets = file["xyz"], file["offsets"]
    for ridx, orient in enumerate(ORIENTATIONS):
        candidates = scans[scans.orientation == orient].copy()
        group = candidates.groupby("protocol")[geometry]
        med = group.transform("median")
        iqr = group.transform(lambda a: a.quantile(.75) - a.quantile(.25)).clip(lower=1e-8)
        candidates["distance"] = (((candidates[geometry] - med) / iqr)**2).sum(axis=1)
        block = candidates.groupby(["subject", "arm", "travel"])["distance"].sum().idxmin()
        picks = candidates[(candidates.subject == block[0]) & (candidates.arm == block[1]) &
                           (candidates.travel == block[2])].set_index("protocol")
        selected = [xyz[offsets[picks.loc[shape, "scan_num"]]:offsets[picks.loc[shape, "scan_num"] + 1]]
                    for shape in PROTOCOLS]
        rowscale = np.concatenate(selected)
        for i, (shape, path) in enumerate(zip(PROTOCOLS, selected)):
            ax = fig.add_subplot(2, 3, ridx * 3 + i + 1, projection="3d", proj_type="ortho")
            ax.plot(*path.T, color=COLORS[shape], linewidth=1.35)
            ax.scatter(*path[0], color="#23292E", marker="o", s=20)
            ax.scatter(*path[-1], color="#23292E", marker="s", s=20)
            ranges = np.ptp(rowscale, axis=0).clip(min=1)
            for axis, name in enumerate(("x", "y", "z")):
                v = rowscale[:, axis]
                getattr(ax, f"set_{name}lim")(v.min() - .05 * ranges[axis], v.max() + .05 * ranges[axis])
                getattr(ax, f"set_{name}label")(f"{name} (mm)", labelpad=1)
                getattr(ax, f"{name}axis").set_major_locator(MaxNLocator(nbins=2 if name == "y" else 3))
            ax.set_box_aspect(ranges)
            ax.view_init(elev=21, azim=-62)
            ax.tick_params(labelsize=7, pad=1)
            ax.set_title(f"{shape} · {orient}")
            choices.append(dict(orientation=orient, protocol=shape, scan_id=picks.loc[shape, "scan_id"]))
    fig.legend(handles=[Line2D([], [], marker=m, linestyle="none", color="#23292E", label=t)
                        for m, t in (("o", "Start"), ("s", "End"))],
               loc="upper center", ncols=2, frameon=False)
    pd.DataFrame(choices).to_csv(TABLES / "representative_scans.csv", index=False)
    fig.savefig(FIGURES / "01_trajectories.png", dpi=170)
    plt.close(fig)


def dof_distributions(pairs):
    outcomes = ["tx", "ty", "tz", "rx", "ry", "rz"]
    rows = []
    for key, group in pairs.groupby(["protocol", "orientation"]):
        for name in outcomes:
            q = group[name].quantile([0, .05, .25, .5, .75, .95, 1]).to_numpy()
            rows.append([*key, name, len(group), *q])
    df = pd.DataFrame(rows, columns=["protocol", "orientation", "component", "pairs",
                                   "min", "p05", "p25", "p50", "p75", "p95", "max"])
    df.to_csv(TABLES / "motion_distribution.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(10.9, 5.9), layout="constrained")
    for ax, name in zip(axes.flat, outcomes):
        for j, orient in enumerate(ORIENTATIONS):
            data = df[(df.component == name) & (df.orientation == orient)].set_index("protocol").loc[list(PROTOCOLS)]
            x = np.arange(3) + (j - .5) * .22
            ax.vlines(x, data.p05, data.p95, color=COLORS[orient], linewidth=1.4)
            ax.vlines(x, data.p25, data.p75, color=COLORS[orient], linewidth=5, alpha=.75)
            ax.scatter(x, data.p50, s=16, color="white", edgecolor=COLORS[orient], zorder=3)
        ax.set_xticks(range(3), PROTOCOLS)
        ax.set_title(name)
        ax.set_ylabel("mm / frame" if name.startswith("t") else "° / frame")
        tidy(ax)
    fig.legend(handles=[Line2D([], [], color=COLORS[o], linewidth=3, label=o) for o in ORIENTATIONS],
               loc="outside upper center", frameon=False, ncols=2)
    save(fig, "02_six_dof")


def alignment():
    data = table("alignment")
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 5.6), sharey=True, layout="constrained")
    for (i, metric), (j, orient) in itertools.product(enumerate(("pearson", "spearman")), enumerate(ORIENTATIONS)):
        ax = axes[i, j]
        part = data[data.orientation == orient]
        before, after = [part[part.metric == f"{metric}_{name}"].set_index("protocol").loc[list(PROTOCOLS)]
                         for name in ("before", "after")]
        for off, frame, k in ((-.11, before, "before"), (.11, after, "after")):
            point(ax, np.arange(3) + off, frame, "#8E7058" if k == "before" else "#236586", label=k.capitalize())
        for k in range(3):
            ax.plot([k - .11, k + .11], [before["mean"].iloc[k], after["mean"].iloc[k]], color="#A9A9A9")
        ax.set_xticks(range(3), PROTOCOLS)
        ax.set_title(f"{orient} · {metric.capitalize()}")
        ax.axhline(0, color="#666666", linewidth=.65)
        tidy(ax)
    axes[0, 0].legend(frameon=False)
    save(fig, "03_alignment")


def translation():
    curves = table("translation_bins")
    fig, axes = plt.subplots(2, 3, figsize=(11.3, 6.4), sharey=True, layout="constrained")
    for (j, orient), (i, shape) in itertools.product(enumerate(ORIENTATIONS), enumerate(PROTOCOLS)):
        ax = axes[j, i]
        group = curves[(curves.protocol == shape) & (curves.orientation == orient)]
        for subset, stage, style, name, color in (
            ("all", "before", "-", "Before", "#9C562B"),
            ("all", "after", "-", "After", "#266B8D"),
            ("low_tilt", "after", "--", "After, tilt ≤ 0.05°", "#25806F"),
        ):
            part = group[(group.subset == subset) & (group.alignment == stage)].sort_values("bin")
            curve(ax, part, color, name, style)
        ax.set_title(f"{shape} · {orient}")
        if j == 1:
            ax.set_xlabel("Center normal displacement (mm)")
        if i == 0:
            ax.set_ylabel("Patch ZNCC")
    axes[0, 0].legend(frameon=False, fontsize=8)
    save(fig, "04_translation_curves")


def depth():
    curves = table("depth_bins")
    fig, axes = plt.subplots(2, 3, figsize=(11.1, 6.3), sharey="row", layout="constrained")
    for (j, kind), (i, protocol) in itertools.product(enumerate(("texture", "raw")), enumerate(PROTOCOLS)):
        ax = axes[j, i]
        take = curves[(curves.protocol == protocol) & (curves.orientation == "All") & (curves.input == kind)]
        for name in DEPTHS:
            curve(ax, take[take.depth == name].sort_values("bin"), COLORS[name], name.capitalize())
        label = "Band-pass" if kind == "texture" else "Raw grayscale"
        ax.set_title(f"{protocol} · {label}")
        if i == 0:
            ax.set_ylabel("Patch ZNCC")
        if j == 1:
            ax.set_xlabel("Local separation (mm)")
    axes[0, 0].legend(frameon=False)
    save(fig, "05_depth_curves")


def controls():
    d = table("control_contrasts")
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.3), sharey=True, layout="constrained")
    for (i, upper), (j, orient) in itertools.product(enumerate((2, 3)), enumerate(ORIENTATIONS)):
        ax = axes[i, j]
        population = d[(d.effect == f"change_bin{upper}_minus_bin0") & (d.orientation == orient) &
                       (d.outcome == "texture_after")]
        order = ["C–L", "S–L", "S–C"]
        for off, (analysis, name, color) in zip((-.22, 0, .22), (
            ("unadjusted_same_coverage", "Before matching", "#9C562B"),
            ("matched", "Matched", "#266B8D"),
            ("matched_min2", "Matched, ≥2 per cell", "#25806F"))):
            f = population[population.analysis == analysis].set_index("comparison").reindex(order)
            point(ax, np.arange(3)+off, f, color, label=name)
        ax.axhline(0, linewidth=.75, color="#666666")
        ax.set_xticks(range(3), order)
        bound = "0.2–0.3" if upper == 2 else "0.3–0.4"
        n = int(population[population.analysis == "matched"].n.max())
        ax.set_title(f"{orient} · {bound} vs 0–0.1 mm (n={n})")
        tidy(ax)
    axes[0, 0].set_ylabel("Difference in ZNCC change")
    axes[1, 0].set_ylabel("Difference in ZNCC change")
    axes[0, 1].legend(frameon=False, fontsize=8)
    save(fig, "06_motion_matched")


def subjects():
    d = table("alignment_subjects")
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.5), sharey=True, layout="constrained")
    for ax, orient in zip(axes, ORIENTATIONS):
        subset = d[d.orientation == orient]
        for _, group in subset.groupby("subject"):
            values = group.set_index("protocol").loc[list(PROTOCOLS)]
            ax.plot(range(3), values.spearman_after, color="#9BA6AA", alpha=.30, linewidth=.6)
        for i, shape in enumerate(PROTOCOLS):
            v = subset[subset.protocol == shape]
            jitter = np.random.default_rng(2024).uniform(-.10, .10, len(v))
            ax.scatter(i+jitter, v.spearman_after, s=12, color=COLORS[shape], alpha=.63)
        ax.axhline(0, linewidth=.75, color="#666666")
        ax.set_title(f"{orient} · 53 subjects")
        ax.set_xticks(range(3), PROTOCOLS)
        tidy(ax)
    axes[0].set_ylabel("Spearman ρ after alignment")
    save(fig, "07_subjects")


def coverage():
    d = table("coverage")
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 4.0), layout="constrained")
    for ax, column, name in zip(axes, ("scans", "valid_pairs"), ("Scans", "Valid adjacent pairs")):
        pivot = d.pivot(index="protocol", columns="orientation", values=column).loc[list(PROTOCOLS), list(ORIENTATIONS)]
        ax.imshow(pivot, vmin=0, vmax=pivot.to_numpy().max()*1.2, cmap="Blues", aspect="auto")
        for j, orient in enumerate(ORIENTATIONS):
            for i, shape in enumerate(PROTOCOLS):
                count = d[(d.protocol == shape) & (d.orientation == orient)].subjects.iloc[0]
                ax.text(j, i, f"{pivot.iloc[i, j]:,}\n{count} subjects", ha="center", va="center",
                        color="white", fontsize=10, weight="medium")
        ax.set(xticks=range(2), xticklabels=ORIENTATIONS, yticks=range(3), yticklabels=PROTOCOLS, title=name)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, "08_protocol_orientation")


def local():
    state = table("local_states")
    cv = table("local_cv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), width_ratios=[1.45, 1, 1], layout="constrained")
    ax = axes[0]
    features = ["step", "total_rotation", "normal_fraction", "turn"]
    labels = ["Large step", "Large rotation", "Normal-dominant", "Heading change"]
    for i, (threshold, name) in enumerate((("lower", "Lower threshold"), ("primary", "Primary"), ("upper", "Higher threshold"))):
        d = state[(state.protocol == "All") & (state.orientation == "All") &
                  (state.sensitivity == threshold) & (state.metric == "slope_change")]
        point(ax, np.arange(4) + (i-1)*.17, d.set_index("feature").loc[features],
              ["#A3856B", "#236586", "#25806F"][i], horizontal=True, label=name)
    ax.axvline(0, linewidth=.75, color="#666666")
    ax.set_yticks(range(4), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Slope change (high − low), ZNCC/mm")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    order = ["protocol", "local", "both"]
    for ax, (name, label) in zip(axes[1:], (("global", "Level and slope"), ("slopes", "Slope terms only"))):
        d = cv[(cv.family == name) & (cv.metric == "rmse_reduction")].set_index("model").loc[order]
        point(ax, np.arange(3), d, "#236586")
        ax.axhline(0, linewidth=.75, color="#666666")
        ax.set_xticks(range(3), ["Protocol", "Local motion", "Both"], rotation=18)
        ax.set_ylabel("Held-subject RMSE reduction")
        ax.set_title(label)
    for axis in axes:
        tidy(axis)
    save(fig, "09_local_motion")


def rotation():
    d = table("rotation")
    names = ["all", "0–0.10°", "0.10–0.20°", "≥0.20°"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True, layout="constrained")
    for ax, orient in zip(axes, ORIENTATIONS):
        for i, shape in enumerate(PROTOCOLS):
            sub = d[(d.protocol == shape) & (d.orientation == orient) & (d.metric == "slope")]
            sub = sub.set_index("tilt_band").loc[names]
            point(ax, np.arange(4)+(i-1)*.19, sub, COLORS[shape], horizontal=True, label=shape)
        ax.axvline(0, linewidth=.75, color="#666666")
        ax.set_xscale("symlog", linthresh=.3)
        ax.set_yticks(range(4), ["All eligible", *names[1:]])
        ax.set_xlabel("Within-pair spatial slope (ZNCC/mm)")
        ax.set_title(orient)
        ax.legend(frameon=False)
        tidy(ax)
    axes[0].invert_yaxis()
    save(fig, "10_rotation")


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "axes.linewidth": .75, "savefig.facecolor": "white"})
    scans = pd.read_csv(HERE / "scans.csv", dtype={"subject": str})
    trajectories(scans)
    dof_distributions(load_pairs(valid=False))
    for make in (alignment, translation, depth, controls, subjects, coverage, local, rotation):
        make()
    print(f"Rendered {len(list(FIGURES.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
