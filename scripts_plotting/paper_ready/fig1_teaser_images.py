#!/usr/bin/env python3
"""
Figure 1 Teaser: Export query images and attributed examples grids.

Exports:
- fig1_query_{1,2,3}.png: Query images (test indices 7, 21, 22)
- fig1_query_{1,2,3}_{method}.png: Row of top-4 attributed examples for each query-method pair

All images are pure (no annotations) and suitable for paper figures.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torchvision

# Add project root to path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def load_attribution_data(json_path):
    """Load the attribution data from JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def cifar_to_pil(img):
    """Convert CIFAR image (PIL or numpy) to PIL Image."""
    if isinstance(img, Image.Image):
        return img
    elif isinstance(img, np.ndarray):
        return Image.fromarray(img)
    else:
        # Handle tensor case
        return Image.fromarray(np.array(img))


def upscale_image(img, scale_factor=8, resample=Image.NEAREST):
    """
    Upscale image by integer factor using nearest neighbor interpolation.
    
    For CIFAR-10 (32x32), scale_factor=8 gives 256x256 which is good for papers.
    Using NEAREST preserves pixel art quality without blurring.
    """
    new_size = (img.width * scale_factor, img.height * scale_factor)
    return img.resize(new_size, resample=resample)


def add_border(img, border_width=1, border_color=(0, 0, 0), alpha=0.3):
    """
    Add a light border around an image.
    
    Args:
        img: PIL Image
        border_width: Width of the border in pixels
        border_color: RGB tuple for border color (default black)
        alpha: Opacity of the border (0-1), default 0.3 for light border
        
    Returns:
        PIL Image with border drawn on it
    """
    # Make a copy to avoid modifying the original
    img = img.copy()
    
    # Blend border color with alpha
    blended_color = tuple(int(c * alpha + 255 * (1 - alpha)) for c in border_color)
    
    draw = ImageDraw.Draw(img)
    width, height = img.size
    
    # Draw rectangle border (multiple passes for thicker borders)
    for i in range(border_width):
        draw.rectangle(
            [i, i, width - 1 - i, height - 1 - i],
            outline=blended_color
        )
    
    return img


def create_grid(images, rows, cols, spacing=8):
    """
    Create a grid of images with spacing between them.
    
    Args:
        images: List of PIL Images in row-major order
        rows: Number of rows
        cols: Number of columns  
        spacing: Pixels between images (at the cross), no spacing at edges
        
    Returns:
        PIL Image of the grid
    """
    if len(images) != rows * cols:
        raise ValueError(f"Expected {rows * cols} images, got {len(images)}")
    
    # Assume all images have the same size
    img_width, img_height = images[0].size
    
    # Calculate total grid size: 
    # Width = cols * img_width + (cols - 1) * spacing
    # Height = rows * img_height + (rows - 1) * spacing
    grid_width = cols * img_width + (cols - 1) * spacing
    grid_height = rows * img_height + (rows - 1) * spacing
    
    # Create white background
    grid = Image.new('RGB', (grid_width, grid_height), color=(255, 255, 255))
    
    # Paste images
    for i, img in enumerate(images):
        row = i // cols
        col = i % cols
        x = col * (img_width + spacing)
        y = row * (img_height + spacing)
        grid.paste(img, (x, y))
    
    return grid


def main():
    # Configuration
    scale_factor = 8  # 32x32 -> 256x256
    grid_spacing = 16  # Pixels between images in the row (after upscaling)
    top_k = 4  # Number of attributed examples per row
    border_width = 2  # Border width in pixels (after upscaling)
    border_alpha = 0.3  # Light border (matching appendix_tda_vis.py)
    
    # Methods to use
    # kroninfluence = Influence Function baseline
    # infoloss = Bayesian Information Transfer (our method in high-noise regime)
    methods = [
        ('kroninfluence', 'kroninfluence'),
        ('info_loss', 'infoloss'),
    ]
    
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
        print("Please run extract_tda_examples_info.py first.")
        sys.exit(1)
    
    print(f"Loading attribution data from {json_path}")
    data = load_attribution_data(json_path)
    
    # Get all available query indices
    target_indices = data['config']['target_indices']
    print(f"Using query indices: {target_indices}")
    
    # Load CIFAR-10 datasets
    print("Loading CIFAR-10 dataset...")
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
    
    # Output directory
    output_dir = os.path.join(project_root, 'scripts_plotting', 'paper_ready', 'plots')
    os.makedirs(output_dir, exist_ok=True)
    
    # Export query images
    for i, test_idx in enumerate(target_indices, start=1):
        test_img, test_label = cifar_test[test_idx]
        test_img_pil = cifar_to_pil(test_img)
        test_img_upscaled = upscale_image(test_img_pil, scale_factor)
        test_img_bordered = add_border(test_img_upscaled, border_width, alpha=border_alpha)
        
        output_path = os.path.join(output_dir, f'fig1_query_{i}.png')
        test_img_bordered.save(output_path, 'PNG')
        print(f"Saved query {i} (test index {test_idx}) to {output_path}")
    
    # Create single-row (1x4) strips for each query-method combination
    for query_num, test_idx in enumerate(target_indices, start=1):
        for method_key, method_name in methods:
            # Get top-k attributed training examples
            train_indices = data['attributions'][method_key][str(test_idx)]['train_indices'][:top_k]
            
            row_images = []
            print(f"\nQuery {query_num} (test {test_idx}), {method_name}:")
            for rank, train_idx in enumerate(train_indices, start=1):
                train_img, train_label = cifar_train[train_idx]
                train_img_pil = cifar_to_pil(train_img)
                train_img_upscaled = upscale_image(train_img_pil, scale_factor)
                train_img_bordered = add_border(train_img_upscaled, border_width, alpha=border_alpha)
                row_images.append(train_img_bordered)
                print(f"  Rank {rank}: train index {train_idx}")
            
            # Create the single row (1x4)
            row = create_grid(row_images, rows=1, cols=top_k, spacing=grid_spacing)
            
            row_output_path = os.path.join(output_dir, f'fig1_query_{query_num}_{method_name}.png')
            row.save(row_output_path, 'PNG')
            print(f"Saved row to {row_output_path}")
    
    print("\n" + "="*60)
    print("Figure 1 images generated successfully!")
    print(f"  - Query images: {scale_factor * 32}x{scale_factor * 32} pixels")
    print(f"  - Attributed rows: 1x{top_k} with {grid_spacing}px spacing between images")
    print("="*60)


if __name__ == '__main__':
    main()
