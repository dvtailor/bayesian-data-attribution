#!/usr/bin/env python3
"""
Paper-ready single-column plot for the CIFAR-10 coreset selection experiment.
Reads the pre-extracted summary and produces a PDF.

Width  = 3.25 in  (AISTATS single-column)
Height = 2.5  in
"""

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------- Paths ----------
project_root = Path(__file__).parent.parent.parent
summary_path = Path(__file__).parent / "summaries" / "coreset_cifar10.json"

with open(summary_path) as f:
    data = json.load(f)

# When True, use class-balanced variant for methods that have one
PREFER_CLASS_BALANCED = False

meta = data["metadata"]
subset_sizes = meta["subset_sizes"]

# ---------- Style (matches tda_all.py) ----------
mpl.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linestyle": "-", "grid.alpha": 0.25,
    "text.usetex": True,
    "font.family": "cmu serif",
})

OI_ORANGE = "#E69F00"
OI_BLUE = "#0072B2"
GREYS = {
    "trak": "#707070",
    "kroninfluence": "#5A5A5A",
    "repsim": "#8A8A8A",
    "tracin": "#A0A0A0",
    "random": "#B8B8B8",
}

COL = {"infoloss": OI_ORANGE, "infogain": OI_BLUE, "infogain_approx": OI_BLUE, **GREYS}
LS = {
    "infoloss": "-", "infogain": "-", "infogain_approx": (0, (5, 2)),
    "trak": "-", "kroninfluence": (0, (3, 2)), "repsim": (0, (1, 2)),
    "tracin": (0, (1, 1)), "random": "-",
}
MK = {
    "infoloss": "o", "infogain": "s", "infogain_approx": "s",
    "trak": "v", "kroninfluence": "^", "repsim": "D", "tracin": "P", "random": ".",
}
ZO = {
    "infoloss": 8, "infogain": 7, "infogain_approx": 6,
    "kroninfluence": 5, "trak": 4, "repsim": 3, "tracin": 2, "random": 1,
}

disp = {
    "infoloss": "InfoLoss", "infogain": "InfoGain",
    "infogain_approx": "InfoGain (approx)",
    "trak": "TRAK", "kroninfluence": "Kron-Influence",
    "repsim": "RepSim", "tracin": "GradDot", "random": "Random",
}

proposed = {"infoloss", "infogain", "infogain_approx"}

plot_order = [
    "infoloss", "infogain", "infogain_approx",
    "trak", "kroninfluence", "repsim", "tracin", "random",
]


def style_kwargs(k):
    is_prop = k in proposed
    kw = dict(
        color=COL[k], linestyle=LS[k], marker=MK[k],
        linewidth=2.0 if is_prop else 1.2,
        markersize=5.5 if is_prop else 3.5,
        alpha=1.0 if is_prop else 0.95,
        zorder=ZO[k],
    )
    if k == "infogain_approx":
        kw["markerfacecolor"] = "none"
    return kw


# ---------- Figure ----------
fig, ax = plt.subplots(1, 1, figsize=(3.25, 2.5), constrained_layout=True)

for m in plot_order:
    key = m
    if PREFER_CLASS_BALANCED and f"{m}_class_balanced" in data["results"]:
        key = f"{m}_class_balanced"
    if key not in data["results"]:
        continue
    res = data["results"][key]
    ys = [res["accuracies"][str(s)] * 100 for s in subset_sizes]
    yerr = [res["standard_errors"][str(s)] * 100 for s in subset_sizes]
    is_prop = m in proposed

    eb = ax.errorbar(
        subset_sizes, ys, yerr=yerr, **style_kwargs(m),
        ecolor=COL[m], elinewidth=0.8 if is_prop else 0.6,
        capsize=2, clip_on=False,
    )
    for bar in eb[2]:
        bar.set_alpha(0.5 if is_prop else 0.35)

# Axes
ax.set_xscale("log")
ax.set_xlabel("Coreset Size", color="gray")
ax.set_ylabel("Test Accuracy (\\%)", color="gray", labelpad=4)

ax.set_xticks(subset_sizes)
ax.set_xticklabels([str(s) for s in subset_sizes])
ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlim(100, 5000)

ax.set_ylim(5, 80)
ax.set_yticks([10, 20, 30, 40, 50, 60, 70, 80])

ax.grid(axis="both", alpha=0.2, linewidth=0.5)
ax.spines["bottom"].set_color("gray")
ax.spines["left"].set_color("gray")
ax.tick_params(axis="both", which="both", colors="gray")

# ---------- Legend ----------
prop_names = ["infoloss", "infogain", "infogain_approx"]
base_names = ["kroninfluence", "trak", "repsim", "tracin", "random"]

_leg_kw = dict(
    ncol=1, frameon=False, fontsize=7.5,
    borderpad=0.2, labelspacing=0.35,
    handlelength=1.4, handletextpad=0.3,
)

prop_handles = [Line2D([], [], label=disp[n], **style_kwargs(n)) for n in prop_names]
leg_prop = ax.legend(
    handles=prop_handles, labels=[disp[n] for n in prop_names],
    loc="upper left", bbox_to_anchor=(0.0, 1.05), **_leg_kw,
)
for t in leg_prop.get_texts():
    t.set_color("black")
ax.add_artist(leg_prop)

base_handles = [Line2D([], [], label=disp[n], **style_kwargs(n)) for n in base_names]
leg_base = ax.legend(
    handles=base_handles, labels=[disp[n] for n in base_names],
    loc="upper left", bbox_to_anchor=(0.46, 1.05), **_leg_kw,
)
for t in leg_base.get_texts():
    t.set_color("black")


# ---------- Save ----------
outdir = Path(__file__).parent / "plots"
outdir.mkdir(parents=True, exist_ok=True)
outfile = outdir / "coreset_cifar10.pdf"
fig.savefig(outfile, bbox_inches="tight", pad_inches=0.01)
print(f"Saved → {outfile}")
plt.show()
