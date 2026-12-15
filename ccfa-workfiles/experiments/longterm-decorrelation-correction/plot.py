"""Plot calibration, paired alignment, and held-out correction results."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import OUTPUT

METHODS = ("original", "scale_edge", "scale_9_edge", "single", "depth_equal", "depth_conf")
LABELS = ("Long-Term", "Edge scale", "9-edge scale", "Single curve", "Depth curves", "Depth + confidence")
COLORS = ("#5a6975", "#a2a7ab", "#a85d40", "#35668d", "#339486", "#916132")


def load(name):
    return json.loads((OUTPUT / f"{name}.json").read_text())


def finish(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)


def main():
    calibration = load("calibration")
    validation = load("validation")
    heldout = load("test")
    figure, axes = plt.subplots(2, 2, figsize=(10.7, 7.2), layout="constrained")

    ax = axes[0, 0]
    for row, name, color in zip(calibration["depth"], ("Shallow", "Middle", "Deep"),
                                ("#a85d40", "#35668d", "#339486")):
        ax.plot(row["a_mm"], row["zncc"], ".-", color=color, label=name)
    ax.set(title="A  Curves fitted after predicted alignment",
           xlabel="Tracker normal displacement magnitude (mm)", ylabel="Band-pass ZNCC")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    if validation["alignment"]["available"]:
        labels = ("No alignment", "Long-Term", "Ground truth")
        estimates = validation["alignment"]["estimates"]
        rows = [estimates[k] for k in ("no_alignment", "longterm_alignment", "truth_alignment")]
        y = np.array([r["mean"] for r in rows])
        ci = np.array([r["ci95"] for r in rows])
        ax.errorbar(range(3), y, yerr=np.abs(ci.T - y), fmt="o", color="#35668d", capsize=5)
        ax.set_xticks(range(3), labels)
    ax.axhline(0, color="#75818a", linewidth=.7)
    ax.set(title="B  Validation pairs with identical patch support", ylabel="Spearman ρ")

    for ax, metric, title in zip(axes[1], ("normal_MAE", "GPE"),
                                  ("C  Signed normal error", "D  Global pixel error")):
        indexed = {(r["role"], r["method"]): r[metric] for r in heldout["summary"]}
        for offset, role, label, marker in ((-.10, "internal_test", "Internal test", "o"),
                                             (.10, "external_val", "Public validation", "s")):
            x = np.arange(len(METHODS)) + offset
            y = [indexed[role, method] for method in METHODS]
            ax.plot(x, y, marker=marker, markersize=4, linewidth=1, label=label)
        prior = heldout["selection"]["prior"]
        ref = METHODS.index(prior)
        ax.axvline(ref, color="#a85d40", linewidth=.7, alpha=.7)
        ax.set_xticks(range(len(LABELS)), LABELS, rotation=24, ha="right")
        ax.set(title=title, ylabel=f"{metric.replace('_', ' ')} (mm)")
        ax.legend(frameon=False)

    for ax in axes.flat:
        finish(ax)
    figure.savefig(OUTPUT / "results.png", dpi=170)


if __name__ == "__main__":
    main()
