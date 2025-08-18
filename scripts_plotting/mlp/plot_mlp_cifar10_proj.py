import os
import sys
import numpy as np
from matplotlib import pyplot as plt
import matplotlib as mpl
from datetime import datetime
import glob
from pathlib import Path
import argparse

# Add project root to path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

def load_projection_results(base_dir, obs_noise, subset_size_range, embedding_dim_range, proj_dist_range):
    """
    Load projection results for all combinations of subset sizes, embedding dimensions, and projection distributions.
    
    Returns:
        dict: Dictionary with subset_size as keys and nested dict with embedding_dim as keys,
              and proj_dist as keys, containing arrays of relative_info_scores as values
    """
    results = {}
    
    for subset_size in subset_size_range:
        results[subset_size] = {}
        
        for embedding_dim in embedding_dim_range:
            results[subset_size][embedding_dim] = {}
            
            for proj_dist in proj_dist_range:
                # Construct filepath
                embed_dir = f"embed_dim_{embedding_dim}"
                filename = f"subset_size_{subset_size}_obs_noise_{obs_noise}.npz"
                filepath = os.path.join(base_dir, embed_dir, proj_dist, filename)
                
                if os.path.exists(filepath):
                    # Load data
                    data = np.load(filepath)
                    results[subset_size][embedding_dim][proj_dist] = data
                else:
                    print(f"Warning: File not found: {filepath}")
    
    return results

def calculate_relative_info(data, criteria):
    """
    Calculate relative information based on criteria selection.
    
    Args:
        data: Loaded numpy data
        criteria: 1 or 2
    
    Returns:
        numpy array of relative information scores
    """
    if criteria == 1:
        # Criteria 1: crit1_approx_proj / crit1
        relative_info = data['crit1_approx_proj_infogain_by_crit1_scores'] / data['crit1_infogain_by_crit1_scores']
    elif criteria == 2:
        # Criteria 2: crit1_approx_proj / crit2 (both evaluated by crit2)
        relative_info = data['crit1_approx_proj_infogain_by_crit2_scores'] / data['crit2_infogain_by_crit2_scores']
    else:
        raise ValueError(f"Invalid criteria: {criteria}. Must be 1 or 2.")
    
    return relative_info

def create_projection_plot(results, subset_size_range, embedding_dim_range, proj_dist_range, 
                          criteria, save_dir, parameterization, model_train_or_init, obs_noise):
    """
    Create a subplot plot with one subplot for each subset size.
    """
    # Calculate number of rows and columns for subplots
    n_subsets = len(subset_size_range)
    if n_subsets <= 4:
        nrows, ncols = 1, n_subsets
        figsize = (4 * n_subsets, 5)
    else:
        nrows = 2
        ncols = (n_subsets + 1) // 2  # Ceiling division
        figsize = (4 * ncols, 8)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)
    if n_subsets == 1:
        axes = [axes]
    elif nrows == 1:
        axes = axes
    else:
        axes = axes.flatten()
    
    # Define colors and markers for different projection distributions
    colors = {'gauss': 'steelblue', 'rademacher': 'darkred'}
    markers = {'gauss': 'o', 'rademacher': 's'}
    linestyles = {'gauss': '-', 'rademacher': '--'}
    
    # Find global y-range for consistent scaling
    all_means = []
    all_sems = []
    
    for i, subset_size in enumerate(subset_size_range):
        if subset_size in results:
            subset_data = results[subset_size]
            
            for embedding_dim in embedding_dim_range:
                if embedding_dim in subset_data:
                    for proj_dist in proj_dist_range:
                        if proj_dist in subset_data[embedding_dim]:
                            data = subset_data[embedding_dim][proj_dist]
                            relative_info = calculate_relative_info(data, criteria)
                            scores = relative_info * 100  # Convert to percentage
                            mean_score = scores.mean()
                            sem_score = scores.std(ddof=1) / np.sqrt(len(scores))
                            all_means.append(mean_score)
                            all_sems.append(sem_score)
    
    if all_means:
        y_min = min(all_means) - max(all_sems) * 1.1
        y_max = max(all_means) + max(all_sems) * 1.1
        y_min = max(0, y_min)  # Don't go below 0%
    else:
        y_min, y_max = 0, 100
    
    for i, subset_size in enumerate(subset_size_range):
        if i >= len(axes):
            break
            
        ax = axes[i]
        
        if subset_size not in results:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, 
                   ha='center', va='center', fontsize=12)
        else:
            subset_data = results[subset_size]
            
            # Plot for each projection distribution
            for proj_dist in proj_dist_range:
                # Filter embedding_dim_range to only include those with data
                available_embedding_dims = []
                means = []
                sems = []
                
                for embedding_dim in embedding_dim_range:
                    if embedding_dim in subset_data and proj_dist in subset_data[embedding_dim]:
                        data = subset_data[embedding_dim][proj_dist]
                        relative_info = calculate_relative_info(data, criteria)
                        scores = relative_info * 100  # Convert to percentage
                        mean_score = scores.mean()
                        sem_score = scores.std(ddof=1) / np.sqrt(len(scores))
                        
                        available_embedding_dims.append(embedding_dim)
                        means.append(mean_score)
                        sems.append(sem_score)
                
                if available_embedding_dims:
                    # Plot
                    ax.errorbar(available_embedding_dims, means, yerr=sems, 
                               marker=markers[proj_dist], color=colors[proj_dist], 
                               linestyle=linestyles[proj_dist],
                               capsize=4, linewidth=2, markersize=6, alpha=0.8,
                               label=proj_dist.capitalize())
        
        ax.set_title(f'Subset size {subset_size}', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(y_min, y_max)
        
        # Only add x-label to bottom row
        if (nrows == 1) or (i >= ncols):
            ax.set_xlabel('Embedding Dimension', fontsize=11)
        
        # Only add y-label to left column
        if i % ncols == 0:
            ax.set_ylabel('Relative Information (%)', fontsize=11)
        
        # Add legend to first subplot
        if i == 0:
            ax.legend(title='Projection Distribution', fontsize=10, loc='best')
    
    # Hide extra subplots if any
    for i in range(len(subset_size_range), len(axes)):
        axes[i].set_visible(False)
    
    # Add overall title
    param_title = parameterization.upper() if parameterization == 'ntk' else parameterization.capitalize()
    model_title = model_train_or_init.capitalize()
    obs_noise_value = 10**obs_noise
    criteria_desc = "Crit1" if criteria == 1 else "Crit2"
    title = f'Projection Performance vs Embedding Dimension ({criteria_desc}) - MLP CIFAR-10 ({param_title}, {model_title}, $\\sigma^2 = 10^{{{obs_noise}}}$)'
    fig.suptitle(title, fontsize=14, y=0.98)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    
    # Save the plot
    plot_filename = f"projection_performance_crit{criteria}_{parameterization}_{model_train_or_init}_obs_noise_{obs_noise}.png"
    plot_path = os.path.join(save_dir, plot_filename)
    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved projection plot: {plot_path}")

def save_projection_summary_statistics(results, subset_size_range, embedding_dim_range, proj_dist_range,
                                     criteria, output_dir, parameterization, model_train_or_init, obs_noise):
    """
    Save summary statistics for projection results.
    """
    summary_filename = f'projection_summary_crit{criteria}_{parameterization}_{model_train_or_init}_obs_noise_{obs_noise}.txt'
    summary_file = os.path.join(output_dir, summary_filename)
    
    with open(summary_file, 'w') as f:
        param_title = parameterization.upper() if parameterization == 'ntk' else parameterization.capitalize()
        model_title = model_train_or_init.capitalize()
        criteria_desc = "Criteria 1" if criteria == 1 else "Criteria 2"
        obs_noise_value = 10**obs_noise
        f.write(f"MLP CIFAR-10 Projection Performance Analysis Summary ({criteria_desc}, {param_title}, {model_title}, σ² = 10^{obs_noise})\n")
        f.write("=" * 120 + "\n\n")
        f.write("Grouped by Subset Size and Projection Distribution\n")
        f.write("-" * 50 + "\n\n")
        
        for subset_size in subset_size_range:
            if subset_size not in results:
                continue
                
            f.write(f"Subset Size: {subset_size}\n")
            f.write("-" * 20 + "\n")
            
            subset_data = results[subset_size]
            
            for proj_dist in proj_dist_range:
                f.write(f"  Projection Distribution: {proj_dist.capitalize()}\n")
                f.write("  " + "-" * 35 + "\n")
                
                for embedding_dim in sorted(embedding_dim_range):
                    if embedding_dim in subset_data and proj_dist in subset_data[embedding_dim]:
                        data = subset_data[embedding_dim][proj_dist]
                        relative_info = calculate_relative_info(data, criteria)
                        scores = relative_info * 100  # Convert to percentage
                        mean_score = scores.mean()
                        std_score = scores.std()
                        n_repeats = len(scores)
                        
                        f.write(f"    Embed dim {embedding_dim:5d}: ")
                        f.write(f"Mean={mean_score:.2f}%, Std={std_score:.2f}% ")
                        f.write(f"(n={n_repeats})\n")
                
                f.write("\n")
            
            f.write("\n")
    
    print(f"Saved projection summary statistics: {summary_file}")

def main(parameterization='ntk', model_train_or_init='train', obs_noise=3, criteria=2):
    # Determine base directory based on parameterization and model_train_or_init
    results_subdir = f'mlp_cifar10_{parameterization}_{model_train_or_init}'
    output_subdir = f'mlp_cifar10_{parameterization}_{model_train_or_init}_analysis'
    
    base_dir = os.path.join(project_root, 'results', results_subdir)
    
    # Parameters from load_mlp_cifar10_proj.sh
    subset_size_range = [1, 2, 5, 10, 22, 46, 100]
    embedding_dim_range = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
    proj_dist_range = ['gauss', 'rademacher']
    # proj_dist_range = ['rademacher']
    
    # Create output directory
    output_dir = os.path.join(project_root, 'results', output_subdir)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Parameterization: {parameterization}")
    print(f"Model train or init: {model_train_or_init}")
    print(f"Observation noise: 10^{obs_noise}")
    print(f"Criteria: {criteria}")
    print(f"Loading results from: {base_dir}")
    print(f"Saving analysis to: {output_dir}")
    
    # Load data
    results = load_projection_results(base_dir, obs_noise, subset_size_range, embedding_dim_range, proj_dist_range)
    if not results:
        print(f"No data found for parameterization: {parameterization}, model_train_or_init: {model_train_or_init}, obs_noise: {obs_noise}")
        return
    
    # Create plots
    create_projection_plot(results, subset_size_range, embedding_dim_range, proj_dist_range, 
                          criteria, output_dir, parameterization, model_train_or_init, obs_noise)
    
    # Save summary statistics
    save_projection_summary_statistics(results, subset_size_range, embedding_dim_range, proj_dist_range,
                                     criteria, output_dir, parameterization, model_train_or_init, obs_noise)
    
    print(f"\nProjection analysis complete! Results saved in: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot MLP CIFAR-10 projection performance results')
    parser.add_argument('--parameterization', type=str, default='ntk', 
                        choices=['standard', 'ntk'],
                        help='Parameterization of the model: standard or ntk (default: ntk)')
    parser.add_argument('--model_train_or_init', type=str, default='train',
                        choices=['train', 'init'],
                        help='Whether to use kernel from trained or initialized model (default: train)')
    parser.add_argument('--obs_noise', type=int, default=3,
                        help='Observation noise variance (log space, e.g., 3 for 10^3) (default: 3)')
    parser.add_argument('--criteria', type=int, default=2,
                        choices=[1, 2],
                        help='Criteria for relative information metric: 1 or 2 (default: 2)')
    
    args = parser.parse_args()
    main(args.parameterization, args.model_train_or_init, args.obs_noise, args.criteria) 