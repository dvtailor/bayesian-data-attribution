#!/usr/bin/env python3
"""
TracIn@final (gradient dot product at the final checkpoint) demo on CIFAR-10 w/ ResNet9.

This script computes training-data attribution scores for a *small set of test targets*
by taking dot products between **full gradients** evaluated at the final model checkpoint.

Key implementation choices (per your spec):
- **TEST gradients** use the **margin measurement** (as in kroninfluence/TRAK demos).
- **TRAIN gradients** use **standard cross-entropy**.
- Pure PyTorch, uses `torch.func` (`functional_call`, `grad`, `vmap`).
- Test per-sample gradients are precomputed and kept on GPU; train set is streamed in batches.
- Grad "trees" are flattened to vectors/matrices for clean, batched dot-products.
- Core computation logic is handled by `compute_tracin_final_scores_with_margin` from my_lib.tracin.

Outputs
-------
- Saves NumPy array `influence_tracin_scores.npy` with shape [num_targets, num_train].
- (Optional) Saves PNGs of top-k positively influential train images per target in
  `plots_tracin_final/` (under the same directory as this script).

Assumptions
-----------
- You have a trained checkpoint at: ./resnet9_cifar10.pth (relative to this script).
- `my_lib` is importable and provides: CIFAR10_MEAN, CIFAR10_STD, set_seed, construct_rn9, compute_tracin_final_scores_with_margin.
"""

import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # for deterministic cublas

from pathlib import Path
import sys

import numpy as np

import torch
from torch import nn

import torchvision
from torchvision import transforms
from torch.utils.data import Subset

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ---- Minimal imports from your helper lib ----
from my_lib.train_utils import CIFAR10_MEAN, CIFAR10_STD, set_seed
from my_lib.models import construct_rn9
from my_lib.tracin import compute_tracin_final_scores_with_margin


# -------------------
# Configuration knobs
# -------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 0
script_dir = os.path.join(project_root, "demo_cifar10")
data_root = os.path.join(project_root, "data")
ckpt_file = os.path.join(project_root, "demo_cifar10", "resnet9_cifar10.pth")

# Choose some target test indices for demonstration
target_indices: list[int] = [7, 21, 22]

# Data loading
batch_size_train_for_grads = 512   # tune for your GPU

# Repro
set_seed(seed, deterministic=True)

# Create transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

# Create datasets
train_ds = torchvision.datasets.CIFAR10(
    root=data_root, train=True, download=True, transform=transform
)
test_ds = torchvision.datasets.CIFAR10(
    root=data_root, train=False, download=True, transform=transform
)

# Create subset of test dataset for target indices only
target_indices_sorted = sorted(set(target_indices))
test_subset = Subset(test_ds, target_indices_sorted)

# Create train loader
num_workers = min(4, os.cpu_count() or 1)
train_loader = torch.utils.data.DataLoader(
    train_ds, 
    batch_size=batch_size_train_for_grads, 
    shuffle=False,
    num_workers=num_workers, 
    pin_memory=True,
    persistent_workers=(num_workers > 0),
    drop_last=False
)

# Create test loader for subset
test_loader = torch.utils.data.DataLoader(
    test_subset,
    batch_size=len(target_indices_sorted),  # Load all test targets at once
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=(num_workers > 0),
    drop_last=False
)

# Model
if not os.path.exists(ckpt_file):
    raise FileNotFoundError(f"Checkpoint not found at: {ckpt_file}")
model = construct_rn9().to(device=device, memory_format=torch.channels_last)
ckpt = torch.load(str(ckpt_file), map_location="cpu")
model.load_state_dict(ckpt)
model.eval().float()


# Check that target indices are provided
if len(target_indices) == 0:
    print("No target indices provided.")
    sys.exit(0)

print(f"Processing targets: {target_indices}")

# -----------------------------
# Compute TracIn scores using helper function
# -----------------------------
print("Computing TracIn scores...")
scores = compute_tracin_final_scores_with_margin(model, train_loader, test_loader, device)
scores = scores.detach().cpu().numpy()

# Load raw CIFAR-10 datasets for visualization (to access unnormalized images)
ds_train_vis = torchvision.datasets.CIFAR10(root=data_root, download=True, train=True)
ds_test_vis  = torchvision.datasets.CIFAR10(root=data_root, download=True, train=False)

import matplotlib.pyplot as plt

cifar10_classes = ("airplane", "automobile", "bird", "cat", "deer",
                    "dog", "frog", "horse", "ship", "truck")

def plot_top_scoring_images(scores_matrix: np.ndarray):
    """
    Plot top scoring training images for each target test image.

    Args:
        scores_matrix: [T, N_train] influence matrix
    """
    T, N = scores_matrix.shape

    fig, axs = plt.subplots(nrows=T, ncols=7, figsize=(15, 3*T))
    if T == 1:
        axs = np.expand_dims(axs, 0)  # ensure 2D indexing

    for row, test_idx in enumerate(range(T)):
        # show target (unnormalized) - use actual target index from sorted list
        actual_test_idx = target_indices_sorted[test_idx]
        axs[row, 0].imshow(ds_test_vis[actual_test_idx][0])
        axs[row, 0].axis('off')
        axs[row, 0].set_title(f"Target: {cifar10_classes[ds_test_vis[actual_test_idx][1]]}", fontsize=9)

        # spacer
        axs[row, 1].axis('off')

        # sort train by score (descending order for top scores)
        row_scores = scores_matrix[row]
        order = np.argsort(row_scores)[::-1]
        topk = order[:5]

        # show 5 train images
        for j, tr_idx in enumerate(topk, start=2):
            tr_img, tr_label = ds_train_vis[tr_idx]
            axs[row, j].imshow(tr_img)
            axs[row, j].axis('off')
            axs[row, j].set_title(f"{cifar10_classes[tr_label]}", fontsize=8)

    fig.suptitle("Top Positive TracIn", fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    return fig

# Make and save plot
print("Generating TracIn visualization...")
fig = plot_top_scoring_images(scores)

plots_dir = os.path.join(script_dir, "plots_tracin")
os.makedirs(plots_dir, exist_ok=True)
fig.savefig(os.path.join(plots_dir, "tracin_top_positive.png"))
print(f"Saved plot to: {plots_dir}")
plt.close(fig)

print("Done.")
