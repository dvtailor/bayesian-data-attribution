# Combined FMNIST, CIFAR-10, and BERT-RTE brittleness plot with robust legends + tight margins

import json, math, os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------- Load Data ----------
project_root = Path(__file__).parent.parent.parent

# Load FMNIST data
fmnist_json_path = os.path.join(project_root, "scripts_plotting", "paper_ready", "summaries", "tda_fmnist.json")
with open(fmnist_json_path, "r") as f:
    fmnist_data = json.load(f)
fmnist_subset_sizes = [int(x) for x in fmnist_data["metadata"]["subset_sizes"]]

# Load CIFAR-10 data
cifar10_json_path = os.path.join(project_root, "scripts_plotting", "paper_ready", "summaries", "tda_cifar10.json")
with open(cifar10_json_path, "r") as f:
    cifar10_data = json.load(f)
cifar10_subset_sizes = [int(x) for x in cifar10_data["metadata"]["subset_sizes"]]

# Load BERT-RTE data
bert_rte_json_path = os.path.join(project_root, "scripts_plotting", "paper_ready", "summaries", "tda_bert_rte.json")
with open(bert_rte_json_path, "r") as f:
    bert_rte_data = json.load(f)
bert_rte_subset_sizes = [int(x) for x in bert_rte_data["metadata"]["subset_sizes"]]

# Display names
disp = {
    "infoloss": "InfoLoss",
    "infogain": "InfoGain", 
    "infogain_approx": "InfoGain\n(approx)",
    "trak": "TRAK",
    "kroninfluence": "Kron-Influence",
    "repsim": "RepSim",
    "tracin": "GradDot",
    "random": "Random"
}

plot_order = [
    "infoloss", "infogain", "infogain_approx",
    "trak", "kroninfluence", "repsim", "tracin", "random"
]
proposed = {"infoloss", "infogain", "infogain_approx"}

# ---------- Style ----------
mpl.rcParams.update({
    "font.size": 9, "axes.labelsize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linestyle": "-", "grid.alpha": 0.25,
    "text.usetex": True,
    "font.family": "cmu serif",
})

OI_ORANGE = "#E69F00"; OI_BLUE = "#0072B2"
GREYS = {"trak": "#707070", "kroninfluence": "#5A5A5A", "repsim": "#8A8A8A", "tracin": "#A0A0A0", "random": "#B8B8B8"}

COL = {"infoloss": OI_ORANGE, "infogain": OI_BLUE, "infogain_approx": OI_BLUE, **GREYS}
LS  = {"infoloss": "-", "infogain": "-", "infogain_approx": (0, (5, 2)),
       "trak": "-", "kroninfluence": (0, (3, 2)), "repsim": (0, (1, 2)),
       "tracin": (0, (1, 1)), "random": "-"}
MK  = {"infoloss": "o", "infogain": "s", "infogain_approx": "s",
       "trak": "v", "kroninfluence": "^", "repsim": "D", "tracin": "P", "random": "."}
ZO  = {"infoloss": 8, "infogain": 7, "infogain_approx": 6, "kroninfluence": 5,
       "trak": 4, "repsim": 3, "tracin": 2, "random": 1}

def style_kwargs(k: str):
    is_prop = k in proposed
    kw = dict(color=COL[k], linestyle=LS[k], marker=MK[k],
              linewidth=2.0 if is_prop else 1.2,
              markersize=5.5 if is_prop else 3.5,
              alpha=1.0 if is_prop else 0.95, zorder=ZO[k])
    if k == "infogain_approx":
        kw.update(markerfacecolor="none")  # hollow marker
    return kw

def plot_data(ax, data, subset_sizes, title, dataset_name):
    """Plot data for a single dataset"""
    for m in plot_order:
        res = data["results"][m]
        ys   = [res["fractions"][str(x)]       for x in subset_sizes]
        yerr = [res["standard_errors"][str(x)] for x in subset_sizes]
        is_prop = m in proposed

        # Prepend origin for aesthetics
        x_vals = [0] + subset_sizes
        y_vals = [0] + ys
        y_err  = [0] + yerr

        eb = ax.errorbar(
            x_vals, y_vals, yerr=y_err, **style_kwargs(m),
            ecolor=COL[m], elinewidth=0.8 if is_prop else 0.6, capsize=2, clip_on=False
        )
        for bar in eb[2]:
            bar.set_alpha(0.5 if is_prop else 0.35)

    # Axes labels & limits
    ax.set_xlabel("No. of Training Examples Removed", color="gray")
    if ax.get_subplotspec().colspan.start == 0:  # Left subplot
        ax.set_ylabel("Frac. Misclassified Test Examples", color="gray")
    
    # Set title
    ax.set_title(title, fontsize=10, pad=10)
    
    # Calculate appropriate limits
    ymax = max(max(v["fractions"][str(x)] for x in subset_sizes) for v in data["results"].values())
    x_max = max(subset_sizes)
    
    # Override y_max for BERT-RTE to go up to 0.9
    if dataset_name == "bert_rte":
        y_max = 0.9
    else:
        y_max = min(0.405, math.ceil((ymax + 0.02) * 20) / 20)
    
    x_pad = x_max * 0.03
    
    ax.set_xlim(0, x_max + x_pad)
    ax.set_ylim(0, y_max)
    
    # Set ticks based on dataset
    if dataset_name == "fmnist":
        ax.set_xticks([0, 100, 200, 300])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6])
        ax.set_yticklabels(["0.0", "0.2", "0.4", "0.6"])
    elif dataset_name == "cifar10":
        ax.set_xticks([0, 400, 800, 1200])
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_yticklabels(["0.0", "0.1", "0.2", "0.3", "0.4"])
    elif dataset_name == "bert_rte":
        ax.set_xticks([0, 40, 80, 120])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8"])

    ax.grid(axis="both", alpha=0.2, linewidth=0.5)
    ax.spines["bottom"].set_color("gray"); ax.spines["left"].set_color("gray")
    ax.tick_params(axis="both", colors="gray")

# ---------- Plot ----------
# Create figure with three subplots side by side, 6.75 inch width
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.75, 2.3), constrained_layout=True)

# Plot FMNIST on left
plot_data(ax1, fmnist_data, fmnist_subset_sizes, "FashionMNIST (MLP)", "fmnist")

# Plot CIFAR-10 in middle
plot_data(ax2, cifar10_data, cifar10_subset_sizes, "CIFAR-10 (ResNet-9)", "cifar10")

# Plot BERT-RTE on right
plot_data(ax3, bert_rte_data, bert_rte_subset_sizes, "RTE (BERT)", "bert_rte")

# ---------- Legends ----------
prop_names = ["infoloss", "infogain", "infogain_approx"]
base_names_left = ["kroninfluence", "trak", "repsim"]
base_names_right = ["tracin", "random"]

prop_handles = [Line2D([], [], label=disp[n], **style_kwargs(n)) for n in prop_names]
base_handles_left = [Line2D([], [], label=disp[n], **style_kwargs(n)) for n in base_names_left]
base_handles_right = [Line2D([], [], label=disp[n], **style_kwargs(n)) for n in base_names_right]

# Proposed methods legend on left subplot (single column, no frame)
leg_prop = ax1.legend(
    handles=prop_handles, labels=[disp[n] for n in prop_names],
    ncol=1, loc="upper left",
    bbox_to_anchor=(0.00, 1.05),
    frameon=False, borderpad=0.3, labelspacing=0.5, handlelength=1.5,
    handletextpad=0.4, columnspacing=0.7
)

# Baselines legend (part 1) on middle subplot (single column, no frame)
leg_base_left = ax2.legend(
    handles=base_handles_left, labels=[disp[n] for n in base_names_left],
    ncol=1, loc="upper left",
    bbox_to_anchor=(0.00, 0.98),
    frameon=False, borderpad=0.3, labelspacing=0.5, handlelength=1.5,
    handletextpad=0.4, columnspacing=0.7
)
# Add custom title positioned to align with markers
ax2.text(0.02, 1.025, "Baselines", transform=ax2.transAxes, 
         fontsize=9, color="gray", fontweight="bold", 
         verticalalignment="top", horizontalalignment="left")

# Baselines legend (part 2) on right subplot (single column, no frame)
leg_base_right = ax3.legend(
    handles=base_handles_right, labels=[disp[n] for n in base_names_right],
    ncol=1, loc="upper left",
    bbox_to_anchor=(0.00, 0.98),
    frameon=False, borderpad=0.3, labelspacing=0.5, handlelength=1.5,
    handletextpad=0.4, columnspacing=0.7
)

# ---------- Save ----------
outdir = os.path.join(project_root, "scripts_plotting", "paper_ready", "plots")
os.makedirs(outdir, exist_ok=True)
outfile = os.path.join(outdir, "tda_all.pdf")
fig.savefig(outfile, bbox_inches="tight", pad_inches=0.02)

plt.show()
