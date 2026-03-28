#!/usr/bin/env python3
"""
Quick-look figure for coreset selection results on CIFAR-10.
Plots test accuracy vs coreset size for each TDA method (mean ± SE over seeds).
Class-balanced variants are shown with dashed lines of the same colour.
A horizontal grey band shows the full-dataset baseline accuracy.
"""

import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
project_root = Path(__file__).parent.parent.parent
RESULTS_FILE = project_root / "results_coreset_main" / "coreset_cifar10.jsonl"

# ---------------------------------------------------------------------------
# Which methods to plot and in what order
# (base_method, class_balanced, display_label)
# ---------------------------------------------------------------------------
SHOW_CLASS_BALANCED = True  # Set to True to also plot class-balanced variants (dashed lines)

PLOT_ROWS = [
    ("random",         False, "Random"),
    ("trak",           False, "TRAK"),
    ("trak",           True,  "TRAK (class-balanced)"),
    ("kroninfluence",  False, "Kron-Influence"),
    ("kroninfluence",  True,  "Kron-Influence (class-balanced)"),
    ("tracin",         False, "GradDot"),
    ("tracin",         True,  "GradDot (class-balanced)"),
    ("repsim",         False, "RepSim"),
    ("repsim",         True,  "RepSim (class-balanced)"),
    ("infogain",       False, "InfoGain"),
    ("infogain_approx",False, "InfoGain (approx)"),
    ("infoloss",       False, "InfoLoss"),
]

# ---------------------------------------------------------------------------
# Visual styles  (colour shared between base and class-balanced variant)
# ---------------------------------------------------------------------------
_c = mpl.colormaps["Set1"]
METHOD_COLOR = {
    "random":          "darkgray",
    "trak":            _c(3),          # purple
    "kroninfluence":   "darkgreen",
    "tracin":          "#D2B48C",      # tan
    "repsim":          "#B8860B",      # dark goldenrod
    "infogain":        _c(1),          # blue
    "infogain_approx": _c(4),          # orange
    "infoloss":        _c(0),          # red
}

# ---------------------------------------------------------------------------
# Data loading & aggregation
# ---------------------------------------------------------------------------

def load_records(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def aggregate(records):
    """
    Returns
    -------
    acc   : dict[(method, cb)] -> {subset_size: [acc per seed]}
    base  : list of baseline_test_accuracy values (one per record)
    sizes : sorted list of subset sizes
    """
    acc = defaultdict(lambda: defaultdict(list))
    baseline_accs = []
    all_sizes = set()

    for rec in records:
        method = rec["tda_method"]
        cb     = rec.get("class_balanced", False)
        key    = (method, cb)
        baseline_accs.append(rec["baseline_test_accuracy"])
        for r in rec["results"]:
            s = r["subset_size"]
            acc[key][s].append(r["test_accuracy"])
            all_sizes.add(s)

    return acc, baseline_accs, sorted(all_sizes)


def mean_se(values):
    n = len(values)
    m = np.mean(values)
    s = np.std(values, ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return m, s


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_figure(acc, baseline_accs, sizes):
    fig, ax = plt.subplots(figsize=(10, 6))

    # -- baseline grey band --------------------------------------------------
    base_mean, base_se = mean_se(baseline_accs)
    ax.axhline(base_mean, color="silver", linewidth=1.5, zorder=0)
    ax.axhspan(base_mean - base_se, base_mean + base_se,
               color="silver", alpha=0.4, zorder=0,
               label=f"Full-dataset baseline ({base_mean:.3f} ± {base_se:.3f})")

    # -- one line per (method, class_balanced) row ---------------------------
    for method, cb, label in PLOT_ROWS:
        if cb and not SHOW_CLASS_BALANCED:
            continue
        key = (method, cb)
        if key not in acc:
            print(f"  [skip] no data for {key}")
            continue

        ys, errs = [], []
        for s in sizes:
            vals = acc[key].get(s, [])
            if vals:
                m, e = mean_se(vals)
            else:
                m, e = float("nan"), 0.0
            ys.append(m)
            errs.append(e)

        color     = METHOD_COLOR[method]
        linestyle = "--" if cb else "-"
        alpha     = 0.75 if cb else 1.0

        ax.errorbar(
            sizes, ys,
            yerr=errs,
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            marker="o",
            markerfacecolor=color,
            linewidth=2,
            markersize=6,
            capsize=3,
            capthick=1,
            label=label,
        )

    ax.set_xlabel("Coreset size", fontsize=12)
    ax.set_ylabel("Test accuracy", fontsize=12)
    ax.set_title("Coreset selection — CIFAR-10  (mean ± SE over seeds)", fontsize=13)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Results file not found: {RESULTS_FILE}")

    print(f"Loading {RESULTS_FILE} …")
    records = load_records(RESULTS_FILE)
    print(f"  {len(records)} records")

    acc, baseline_accs, sizes = aggregate(records)
    print(f"  subset sizes : {sizes}")
    print(f"  baseline acc : {np.mean(baseline_accs):.4f} ± {np.std(baseline_accs, ddof=1)/np.sqrt(len(baseline_accs)):.4f}  (n={len(baseline_accs)})")

    fig = make_figure(acc, baseline_accs, sizes)

    out = Path(__file__).parent / "coreset_cifar10.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")
    plt.show()


if __name__ == "__main__":
    main()
