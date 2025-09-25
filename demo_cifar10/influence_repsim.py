#!/usr/bin/env python3
"""
RepSim demonstration on CIFAR-10 (baseline from App. B.4 in
"Training Data Attribution via Approximate Unrolled Differentiation").

This script demonstrates memory-efficient computation of Representation 
Similarity (RepSim) baseline:

    score(x_train, x_test) = cosine( phi(x_train), phi(x_test) )

where phi(.) are the last hidden activations (penultimate representations)
of the trained model (here: ResNet9). The implementation processes training 
data batch-by-batch to minimize memory usage while keeping the small test
subset in memory.

Outputs:
- Saves a NumPy array `repsim_scores.npy` of shape [num_targets, num_train]
- Saves PNG plots of the top/bottom training images per target by RepSim

Usage: simply run the script after training a ResNet9 checkpoint like the kroninfluence demo.
"""

import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import sys
import shutil
from typing import List, Tuple

import numpy as np
from tqdm.auto import tqdm

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

import torchvision
from matplotlib import pyplot as plt

# --- Project-relative imports (keep helper files untouched) ---
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from my_lib.models import construct_rn9
from my_lib.train_utils import CIFAR10_MEAN, CIFAR10_STD, set_seed
from my_lib.repsim import compute_repsim_scores

# -------------------
# Configuration knobs
# -------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 0
data_root = os.path.join(project_root, "data")
ckpt_file = os.path.join(project_root, "demo_cifar10", "resnet9_cifar10.pth")

# Choose some target test indices for visualization/demo
target_indices: List[int] = [7, 21, 22]

# Reproducibility
set_seed(seed, deterministic=True)

# Create transforms (no data augmentation for stable features)
transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

# Create datasets
train_dataset = torchvision.datasets.CIFAR10(
    root=data_root, train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.CIFAR10(
    root=data_root, train=False, download=True, transform=transform
)

# Create subset of test dataset for target indices only
target_indices_sorted = sorted(set(target_indices))
test_subset = Subset(test_dataset, target_indices_sorted)

# Create loaders (no train shuffling to preserve train set order)
num_workers = min(4, os.cpu_count() or 1)
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=512,
    shuffle=False,  # preserve train set order
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=(num_workers > 0),
    drop_last=False,
)
test_loader = torch.utils.data.DataLoader(
    test_subset,  # Use subset instead of full test dataset
    batch_size=512,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=(num_workers > 0),
    drop_last=False,
)
# Separate loader for full test set accuracy evaluation
test_loader_full = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=512,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=(num_workers > 0),
    drop_last=False,
)

# Construct model and load checkpoint
model = construct_rn9().to(memory_format=torch.channels_last).to(device)
ckpt = torch.load(ckpt_file, map_location="cpu")
model.load_state_dict(ckpt)
model.eval().float()

# (Optional) quick accuracy sanity check (use full test set)
with torch.no_grad():
    correct, total = 0, 0
    for ims, labs in tqdm(test_loader_full, desc="Eval (acc)", ascii=True, dynamic_ncols=True, leave=False):
        ims = ims.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)
        logits = model(ims)
        correct += (logits.argmax(1) == labs).sum().item()
        total += labs.numel()
    acc = 100.0 * correct / total
print(f"Test accuracy (no augs): {acc:.2f}%")

# -----------------------------
# Compute RepSim scores using helper function
# -----------------------------
print("Computing RepSim scores...")
scores = compute_repsim_scores(model, train_loader, test_loader, device)
scores = scores.detach().cpu().numpy()

# Class names for CIFAR-10
cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# ---------------------------------------------
# Diagnostic: Class match analysis for top 1200 train examples
# ---------------------------------------------
print("\nDiagnostic: Analyzing class distribution of top 1200 train examples...")

# Get labels from datasets
train_labels = np.array(train_dataset.targets)
test_labels = np.array(test_dataset.targets)

# For each test target, analyze the top 1200 train examples
top_k = 1200
for i, target_idx in enumerate(target_indices_sorted):
    # Get the class of the current test point
    test_class = test_labels[target_idx]
    
    # Get scores for this test point (row i in scores matrix)
    test_scores = scores[i]
    
    # Get indices of top 1200 train examples by score (descending order)
    top_train_indices = np.argsort(test_scores)[::-1][:top_k]
    
    # Get classes of these top train examples
    top_train_classes = train_labels[top_train_indices]
    
    # Count how many match the test class
    same_class_count = np.sum(top_train_classes == test_class)
    proportion = same_class_count / top_k
    
    print(f"Test point {target_idx} (class: {cifar10_classes[test_class]}):")
    print(f"  - Top {top_k} train examples: {same_class_count} ({proportion:.1%}) belong to same class")
    print(f"  - Class distribution in top {top_k}:")
    
    # Show distribution across all classes
    unique_classes, counts = np.unique(top_train_classes, return_counts=True)
    for cls, count in zip(unique_classes, counts):
        print(f"    {cifar10_classes[cls]}: {count} ({count/top_k:.1%})")
    print()

print("Diagnostic complete.\n")

# ---------------------------------------------
# Visualization: top/bottom training exemplars
# ---------------------------------------------
# Load raw CIFAR-10 datasets for visualization (to access unnormalized images)
ds_train_vis = torchvision.datasets.CIFAR10(root=data_root, download=True, train=True)
ds_test_vis  = torchvision.datasets.CIFAR10(root=data_root, download=True, train=False)

def plot_top_scoring_images(scores_matrix: np.ndarray):
    """
    Plot top scoring training images for each target test image.

    Args:
        scores_matrix: [T, N_train] similarity matrix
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
            axs[row, j].imshow(ds_train_vis[tr_idx][0])
            axs[row, j].axis('off')
            axs[row, j].set_title(f"{row_scores[tr_idx]:.3f}", fontsize=8)

    fig.suptitle("Top Positive RepSim", fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    return fig

# Make and save plot
print("Generating RepSim visualization...")
fig = plot_top_scoring_images(scores)

plots_dir = os.path.join(project_root, "demo_cifar10", "plots_repsim")
os.makedirs(plots_dir, exist_ok=True)
fig.savefig(os.path.join(plots_dir, "repsim_top_positive.png"))
print(f"Saved plot to: {plots_dir}")
plt.close(fig)

print("Done.")
