#!/usr/bin/env python3
"""
Backdoor Visualization Script for CIFAR-10

This script visualizes examples of backdoored CIFAR-10 images from the training set,
showing the original class label and the corrupted (backdoored) class label.

Usage:
    python backdoor_vis.py [--num_examples 3] [--seed 42] [--save_path plots/backdoor_examples.pdf]
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import random

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torchvision
import torchvision.transforms as T

# Add project root to path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from my_lib.badnets_cifar10 import (
    create_cifar10_loaders_badnets
)
from my_lib.train_utils import CIFAR10_MEAN, CIFAR10_STD

# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer', 
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def _denormalize(img_t: torch.Tensor, mean=CIFAR10_MEAN, std=CIFAR10_STD) -> torch.Tensor:
    """
    Undo normalization on a CHW tensor to bring it back to [0,1] for display.
    """
    # img_t: (3, H, W)
    mean_t = torch.tensor(mean, dtype=img_t.dtype, device=img_t.device).view(3, 1, 1)
    std_t  = torch.tensor(std,  dtype=img_t.dtype, device=img_t.device).view(3, 1, 1)
    x = img_t * std_t + mean_t
    return x.clamp(0.0, 1.0)

# Style settings adapted from tda_all.py
def setup_plot_style():
    """Setup matplotlib style matching tda_all.py"""
    mpl.rcParams.update({
        "font.size": 9, 
        "axes.labelsize": 9, 
        "legend.fontsize": 9,
        "xtick.labelsize": 8, 
        "ytick.labelsize": 8,
        "axes.spines.top": False, 
        "axes.spines.right": False,
        "text.usetex": True,
        "font.family": "cmu serif",
    })


def get_original_image_and_label(dataset: torchvision.datasets.CIFAR10, idx: int) -> Tuple[Image.Image, int]:
    """Get original (non-backdoored) image and label from the base dataset."""
    return dataset[idx]


def select_diverse_examples(
    poisoned_indices_by_class: Dict[int, List[int]], 
    num_examples: int, 
    seed: int
) -> List[Tuple[int, int]]:
    """
    Select diverse examples from different classes.
    
    Args:
        poisoned_indices_by_class: Dict mapping original class -> list of poisoned indices
        num_examples: Number of examples to select (max 10)
        seed: Random seed for reproducibility
        
    Returns:
        List of tuples (train_idx, original_class)
    """
    rng = random.Random(seed)
    
    # Get available classes that have poisoned examples
    available_classes = [cls for cls, indices in poisoned_indices_by_class.items() if len(indices) > 0]
    
    if len(available_classes) == 0:
        raise ValueError("No poisoned examples found in any class")
    
    # If we need more examples than available classes, sample multiple from some classes
    selected_examples = []
    
    # First, sample one from each available class
    classes_to_sample = rng.sample(available_classes, min(num_examples, len(available_classes)))
    
    for cls in classes_to_sample:
        train_idx = rng.choice(poisoned_indices_by_class[cls])
        selected_examples.append((train_idx, cls))
    
    # If we still need more examples, sample additional ones from random classes
    while len(selected_examples) < num_examples and len(available_classes) > 0:
        cls = rng.choice(available_classes)
        if len(poisoned_indices_by_class[cls]) > 1:  # Ensure we don't repeat the same example
            remaining_indices = [idx for idx in poisoned_indices_by_class[cls] 
                               if idx not in [ex[0] for ex in selected_examples]]
            if remaining_indices:
                train_idx = rng.choice(remaining_indices)
                selected_examples.append((train_idx, cls))
            else:
                available_classes.remove(cls)  # No more unique examples from this class
        else:
            available_classes.remove(cls)  # Only one example available and already used
    
    return selected_examples


def create_backdoor_visualization(
    num_examples: int = 3,
    seed: int = 42,
    data_path: str = "./data",
    save_path: Optional[str] = None
) -> None:
    """
    Create a visualization of backdoored CIFAR-10 examples.
    
    Args:
        num_examples: Number of examples to visualize (max 10)
        seed: Random seed for reproducibility
        data_path: Path to CIFAR-10 data
        save_path: Path to save the figure (if None, just show)
    """
    if num_examples > 10:
        raise ValueError("Number of examples cannot exceed 10 (total number of classes)")
    
    # Setup plotting style
    setup_plot_style()
    
    # Create backdoored data loaders
    print(f"Creating backdoored CIFAR-10 loaders with seed {seed}...")
    backdoor_loaders, poisoned_indices_by_class = create_cifar10_loaders_badnets(
        data_path=data_path,
        backdoor_prop=0.01,  # 1% backdoor proportion
        batch_size=32,       # Small batch size for easier handling
        augment=False,       # No augmentation for cleaner visualization
        shuffle_train=False, # Deterministic ordering
        seed=seed
    )
    
    # Load original (clean) dataset for comparison
    original_dataset = torchvision.datasets.CIFAR10(
        root=data_path, 
        train=True, 
        download=True, 
        transform=None  # No transforms, we want raw PIL images
    )
    
    # Get the backdoored training dataset
    backdoor_dataset = backdoor_loaders['train'].dataset
    
    print(f"Poisoned indices by class: {[(cls, len(indices)) for cls, indices in poisoned_indices_by_class.items()]}")
    
    # Select diverse examples
    selected_examples = select_diverse_examples(poisoned_indices_by_class, num_examples, seed)
    print(f"Selected examples: {selected_examples}")
    
    # Create the figure with appropriate width (3.25 inches)
    fig_width = 3.25
    fig_height = fig_width * num_examples / 4.0  # Adjust height based on number of examples
    fig, axes = plt.subplots(1, num_examples, figsize=(fig_width, fig_height))
    
    # Handle single subplot case
    if num_examples == 1:
        axes = [axes]
    
    for i, (train_idx, original_class) in enumerate(selected_examples):
        # Get original (clean) image and label
        original_img, original_label = get_original_image_and_label(original_dataset, train_idx)
        
        # Get backdoored image and corrupted label
        backdoor_img_tensor, corrupted_label = backdoor_dataset[train_idx]
        
        # Convert backdoored tensor back to PIL image for display
        # First denormalize the tensor
        backdoor_img_denorm = _denormalize(backdoor_img_tensor, CIFAR10_MEAN, CIFAR10_STD)
        # Convert to numpy and then PIL
        backdoor_img_np = backdoor_img_denorm.permute(1, 2, 0).cpu().numpy()
        backdoor_img_np = (backdoor_img_np * 255).astype(np.uint8)
        backdoor_img_pil = Image.fromarray(backdoor_img_np)
        
        # Display the backdoored image
        axes[i].imshow(backdoor_img_pil)
        axes[i].axis('off')
        
        # Create caption: "original_class → corrupted_class"
        original_class_name = CIFAR10_CLASSES[original_label]
        corrupted_class_name = CIFAR10_CLASSES[corrupted_label]
        caption = f"{original_class_name} → {corrupted_class_name}"
        
        # Add caption as subtitle
        axes[i].set_title(caption, fontsize=8, pad=5)
        
        print(f"Example {i+1}: Index {train_idx}, {original_class_name} ({original_label}) → {corrupted_class_name} ({corrupted_label})")
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show the figure
    if save_path:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", pad_inches=0.02, dpi=300)
        print(f"Figure saved to: {save_path}")
    else:
        plt.show()
    
    return fig


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description="Visualize backdoored CIFAR-10 examples")
    parser.add_argument("--num_examples", type=int, default=3, 
                        help="Number of examples to visualize (max 10)")
    parser.add_argument("--seed", type=int, default=4,
                        help="Random seed for reproducibility")
    parser.add_argument("--data_path", type=str, default="./data",
                        help="Path to CIFAR-10 data directory")
    parser.add_argument("--save_path", type=str, default=None,
                        help="Path to save the figure (if not provided, figure will be shown)")
    
    args = parser.parse_args()
    
    # Set default save path if not provided
    if args.save_path is None:
        plots_dir = os.path.join(project_root, "scripts_plotting", "paper_ready", "plots")
        args.save_path = os.path.join(plots_dir, "backdoor_examples.pdf")
    
    # Create visualization
    create_backdoor_visualization(
        num_examples=args.num_examples,
        seed=args.seed,
        data_path=args.data_path,
        save_path=args.save_path
    )


if __name__ == "__main__":
    main()
