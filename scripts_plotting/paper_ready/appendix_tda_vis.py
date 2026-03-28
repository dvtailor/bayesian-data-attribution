#!/usr/bin/env python3
"""
Appendix: TDA Attribution Visualization

This script visualizes the training examples attributed to test examples
using multiple TDA methods: InfoLoss, InfoGain, InfoGain (approx), TRAK, etc.
These visualizations are placed in the appendix of the paper.
"""

import os
import sys
import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torchvision

# Add project root to path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# CIFAR-10 class names
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer', 
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# Style settings adapted from tda_all.py
def setup_plot_style():
    """Setup matplotlib style matching tda_all.py"""
    mpl.rcParams.update({
        "font.size": 8, 
        "axes.labelsize": 8, 
        "legend.fontsize": 8,
        "xtick.labelsize": 7, 
        "ytick.labelsize": 7,
        "axes.spines.top": False, 
        "axes.spines.right": False,
        "text.usetex": True,
        "font.family": "cmu serif",
    })

def load_attribution_data(json_path):
    """Load the attribution data from JSON file"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def plot_attribution_visualization_single_method(data, method_key, method_name, num_train_per_method=5):
    """
    Create visualization of attributed training examples for a single method.
    
    Args:
        data: Attribution data dictionary from JSON
        method_key: Key for the method in the attributions dict
        method_name: Display name for the method
        num_train_per_method: Number of training examples to show
    """
    setup_plot_style()
    
    # Load CIFAR-10 datasets
    cifar_train = torchvision.datasets.CIFAR10(
        root=os.path.join(project_root, 'data'), 
        download=True, 
        train=True
    )
    cifar_test = torchvision.datasets.CIFAR10(
        root=os.path.join(project_root, 'data'), 
        download=True, 
        train=False
    )
    
    # Extract configuration
    target_indices = data['config']['target_indices']
    attributions = data['attributions']
    
    # Calculate grid dimensions
    num_rows = len(target_indices)
    # Columns: test image (1) + small gap (1) + train images
    num_cols = 1 + 1 + num_train_per_method
    
    # Create figure with appropriate size
    fig_width = num_cols * 0.6
    fig_height = num_rows * 0.9  # Slightly taller for labels below
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height))
    
    # Ensure axes is 2D
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Plot images
    for row_idx, test_idx in enumerate(target_indices):
        col_idx = 0
        
        # Plot test image
        test_img, test_label = cifar_test[test_idx]
        axes[row_idx, col_idx].imshow(test_img)
        axes[row_idx, col_idx].axis('off')
        
        # Add light black border
        rect = Rectangle((0, 0), 1, 1, transform=axes[row_idx, col_idx].transAxes,
                        fill=False, edgecolor='black', linewidth=0.5, alpha=0.3)
        axes[row_idx, col_idx].add_patch(rect)
        
        # Add ground truth label below test image
        axes[row_idx, col_idx].text(
            0.5, -0.08, CIFAR10_CLASSES[test_label],
            ha='center', va='top', fontsize=7,
            transform=axes[row_idx, col_idx].transAxes
        )
        
        col_idx += 1
        
        # Add small gap column
        axes[row_idx, col_idx].axis('off')
        col_idx += 1
        
        # Plot attributed examples for this method
        train_indices = attributions[method_key][str(test_idx)]['train_indices'][:num_train_per_method]
        
        for train_offset, train_idx in enumerate(train_indices):
            train_img, train_label = cifar_train[train_idx]
            axes[row_idx, col_idx].imshow(train_img)
            axes[row_idx, col_idx].axis('off')
            
            # Add light black border
            rect = Rectangle((0, 0), 1, 1, transform=axes[row_idx, col_idx].transAxes,
                            fill=False, edgecolor='black', linewidth=0.5, alpha=0.3)
            axes[row_idx, col_idx].add_patch(rect)
            
            # Add "Attributed examples" label above the first train image in the first row
            if row_idx == 0 and train_offset == 0:
                # Calculate center position across all train images
                # We'll add this after drawing
                pass
            
            # Add class label below train image
            axes[row_idx, col_idx].text(
                0.5, -0.08, CIFAR10_CLASSES[train_label],
                ha='center', va='top', fontsize=7,
                transform=axes[row_idx, col_idx].transAxes
            )
            
            col_idx += 1
    
    # Adjust spacing - increased wspace for more spacing between images
    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    
    # Draw the figure to finalize positions before adding labels
    fig.canvas.draw()
    
    # Calculate the y position for labels (same for both)
    y_pos = axes[0, 0].get_position().y1 + 0.02
    
    # Add "Query image" label centered above the first test image
    test_img_col = 0
    x_test_center = (axes[0, test_img_col].get_position().x0 + axes[0, test_img_col].get_position().x1) / 2
    fig.text(x_test_center, y_pos, 'Query image', ha='center', va='bottom', 
            fontsize=8, transform=fig.transFigure)
    
    # Add "Attributed examples" label left-aligned above train images (first row)
    train_start_col = 2  # After test image and gap
    x_left = axes[0, train_start_col].get_position().x0
    fig.text(x_left, y_pos, 'Attributed examples', ha='left', va='bottom', 
            fontsize=8, transform=fig.transFigure)
    
    return fig

def main():
    # Load attribution data
    json_path = os.path.join(
        project_root, 
        'scripts_plotting', 
        'paper_ready', 
        'summaries', 
        'tda_examples_attributions.json'
    )
    
    if not os.path.exists(json_path):
        print(f"Error: Attribution data not found at {json_path}")
        print("Please run extract_tda_examples_info.py first to generate the attribution data.")
        sys.exit(1)
    
    print(f"Loading attribution data from {json_path}")
    data = load_attribution_data(json_path)
    
    # Method order and display names
    method_configs = [
        ('info_loss', 'InfoLoss'),
        ('info_gain', 'InfoGain'),
        ('info_gain_variance_approx', 'InfoGain (approx)'),
        ('trak', 'TRAK'),
        ('trak_noq', 'TRAKnoQ'),
        ('kroninfluence', 'KronInfluence'),
        ('repsim', 'RepSim'),
        ('tracin', 'TracIn')
    ]
    
    # Output directory
    output_dir = os.path.join(project_root, 'scripts_plotting', 'paper_ready', 'plots')
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate a separate figure for each method
    for idx, (method_key, method_name) in enumerate(method_configs, start=1):
        print(f"Creating visualization for {method_name}...")
        fig = plot_attribution_visualization_single_method(
            data, 
            method_key, 
            method_name, 
            num_train_per_method=6
        )
        
        # Create safe filename
        safe_method_name = method_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        output_path = os.path.join(output_dir, f'appendix_{safe_method_name}.pdf')
        
        print(f"Saving figure to {output_path}")
        fig.savefig(output_path, bbox_inches='tight', pad_inches=0.05, dpi=300)
        plt.close(fig)
    
    print("All visualizations complete!")

if __name__ == '__main__':
    main()

