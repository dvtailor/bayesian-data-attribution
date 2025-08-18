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

def load_results(base_dir, obs_noise_range, subset_size_range):
    """
    Load results for all subset sizes across all observation noise levels.
    
    Returns:
        dict: Dictionary with subset_size as keys and nested dict with obs_noise as keys 
              and arrays of relative_info_scores as values
    """
    results = {}
    
    for subset_size in subset_size_range:
        results[subset_size] = {}
        
        for obs_noise in obs_noise_range:
            # Construct filename
            filename = f"subset_size_{subset_size}_obs_noise_{obs_noise}.npz"
            filepath = os.path.join(base_dir, filename)
            
            if os.path.exists(filepath):
                # Load data
                data = np.load(filepath)
                relative_info_scores = data['crit1_infogain_by_crit2_scores'] / data['crit2_infogain_by_crit2_scores']
                results[subset_size][obs_noise] = relative_info_scores
            else:
                print(f"Warning: File not found: {filepath}")
    
    return results

def filter_obs_noise_range(obs_noise_range, parameterization, model_train_or_init):
    """
    Filter observation noise range based on parameterization and model_train_or_init.
    
    Args:
        obs_noise_range: Full range of observation noise values
        parameterization: 'standard' or 'ntk'
        model_train_or_init: 'train' or 'init'
    
    Returns:
        Filtered observation noise range
    """
    # Define the minimum noise level for each combination
    if parameterization == 'standard' and model_train_or_init == 'train':
        min_noise = 0
    elif parameterization == 'standard' and model_train_or_init == 'init':
        min_noise = 1
    elif parameterization == 'ntk' and model_train_or_init == 'train':
        min_noise = -3
    elif parameterization == 'ntk' and model_train_or_init == 'init':
        min_noise = -1
    else:
        # Default to full range if combination not recognized
        return obs_noise_range
    
    # Filter the range to include only values from min_noise onwards (inclusive)
    # Since obs_noise_range is in descending order, we filter for >= min_noise
    filtered_range = [noise for noise in obs_noise_range if noise >= min_noise]
    return filtered_range

def main(parameterization='standard', model_train_or_init='train', test_point_type='random'):
    # Determine base directory based on parameterization and model_train_or_init
    results_subdir = f'mlp_cifar10_{parameterization}_{model_train_or_init}'
    output_subdir = f'mlp_cifar10_{parameterization}_{model_train_or_init}_analysis'
    
    base_dir = os.path.join(project_root, 'results', results_subdir, f'test_point_{test_point_type}')
    
    # Parameters from load_mlp_cifar10.sh
    full_obs_noise_range = [6, 5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6]
    
    # Filter observation noise range based on parameterization and model_train_or_init
    obs_noise_range = filter_obs_noise_range(full_obs_noise_range, parameterization, model_train_or_init)
    
    subset_size_range = [1, 2, 5, 10, 22, 46, 100]
    
    # Create output directory
    output_dir = os.path.join(project_root, 'results', output_subdir)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Parameterization: {parameterization}")
    print(f"Model train or init: {model_train_or_init}")
    print(f"Test point type: {test_point_type}")
    print(f"Using filtered obs_noise_range: {obs_noise_range}")
    print(f"Loading results from: {base_dir}")
    print(f"Saving analysis to: {output_dir}")
    
    # Load data
    results = load_results(base_dir, obs_noise_range, subset_size_range)
    if not results:
        print(f"No data found for parameterization: {parameterization}, model_train_or_init: {model_train_or_init}, test_point_type: {test_point_type}")
        return
    
    # Create plots
    create_combined_subplot_plot(results, subset_size_range, obs_noise_range, output_dir, parameterization, model_train_or_init, test_point_type)
    
    # Save summary statistics
    save_summary_statistics(results, subset_size_range, obs_noise_range, test_point_type, output_dir, parameterization, model_train_or_init)
    
    print(f"\nAnalysis complete! Results saved in: {output_dir}")

def create_combined_subplot_plot(results, subset_size_range, obs_noise_range, save_dir, parameterization, model_train_or_init, test_point_type):
    """
    Create a 2x4 subplot plot with one subplot for each subset size (7 subplots total).
    """
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    
    # Find global y-range for consistent scaling
    all_means = []
    all_sems = []
    
    for subset_size in subset_size_range:
        if subset_size in results:
            subset_data = results[subset_size]
            for obs_noise in obs_noise_range:
                if obs_noise in subset_data:
                    scores = subset_data[obs_noise] * 100  # Convert to percentage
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
        ax = axes[i]
        
        if subset_size not in results:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, 
                   ha='center', va='center', fontsize=12)
        else:
            subset_data = results[subset_size]
            
            # Filter obs_noise_range to only include those with data
            available_noise_levels = [noise for noise in obs_noise_range if noise in subset_data]
            obs_noise_values = [10**noise for noise in available_noise_levels]
            
            # Compute means and SEM (as percentages)
            means = []
            sems = []
            
            for noise in available_noise_levels:
                scores = subset_data[noise] * 100  # Convert to percentage
                mean_score = scores.mean()
                sem_score = scores.std(ddof=1) / np.sqrt(len(scores))
                means.append(mean_score)
                sems.append(sem_score)
            
            # Plot
            ax.set_xscale('log')
            ax.errorbar(obs_noise_values, means, yerr=sems, 
                       marker='o', color='steelblue', linestyle='-',
                       capsize=4, linewidth=2, markersize=6, alpha=0.8)
        
        ax.set_title(f'Subset size {subset_size}', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(y_min, y_max)
        
        # Only add x-label to bottom row
        if i >= 4:
            ax.set_xlabel(r'Observation noise $\sigma^2$', fontsize=11)
        
        # Show x-axis tick labels on top row as well
        if i < 4:
            ax.tick_params(axis='x', labelbottom=True)
        
        # Only add y-label to left column
        if i % 4 == 0:
            ax.set_ylabel('Relative Information (%)', fontsize=11)
    
    # Hide the last subplot (8th) since we only have 7 subset sizes
    axes[7].set_visible(False)
    
    # Add overall title
    param_title = parameterization.upper() if parameterization == 'ntk' else parameterization.capitalize()
    model_title = model_train_or_init.capitalize()
    title = f'Relative Information vs Observation Noise - MLP CIFAR-10 ({param_title}, {model_title})'
    fig.suptitle(title, fontsize=14, y=0.98)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    
    # Save the plot
    plot_filename = f"relative_info_vs_noise_{parameterization}_{model_train_or_init}"
    if test_point_type != 'random':
        plot_filename += f"_{test_point_type}"
    plot_filename += ".png"
    plot_path = os.path.join(save_dir, plot_filename)
    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved combined subplot plot: {plot_path}")

def save_summary_statistics(results, subset_size_range, obs_noise_range, test_point_type, output_dir, parameterization, model_train_or_init):
    """
    Save summary statistics grouped by subset size.
    """
    summary_filename = f'summary_statistics_{parameterization}_{model_train_or_init}'
    if test_point_type != 'random':
        summary_filename += f'_{test_point_type}'
    summary_filename += '.txt'
    summary_file = os.path.join(output_dir, summary_filename)
    
    with open(summary_file, 'w') as f:
        param_title = parameterization.upper() if parameterization == 'ntk' else parameterization.capitalize()
        model_title = model_train_or_init.capitalize()
        f.write(f"MLP CIFAR-10 Relative Information Analysis Summary ({param_title}, {model_title})\n")
        f.write("=" * 80 + "\n\n")
        f.write("Grouped by Subset Size\n")
        f.write("-" * 25 + "\n\n")
        
        for subset_size in subset_size_range:
            if subset_size not in results:
                continue
                
            f.write(f"Subset Size: {subset_size}\n")
            f.write("-" * 15 + "\n")
            
            subset_data = results[subset_size]
            
            for obs_noise in sorted(subset_data.keys()):
                scores = subset_data[obs_noise]
                mean_score = scores.mean() * 100  # Convert to percentage
                std_score = scores.std() * 100    # Convert to percentage
                n_repeats = len(scores)
                
                f.write(f"  Obs noise {obs_noise:2d} (10^{obs_noise}): ")
                f.write(f"Mean={mean_score:.2f}%, Std={std_score:.2f}% ")
                f.write(f"(n={n_repeats})\n")
            
            f.write("\n")
    
    print(f"Saved summary statistics: {summary_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot MLP CIFAR-10 relative information results')
    parser.add_argument('--parameterization', type=str, default='standard', 
                        choices=['standard', 'ntk'],
                        help='Parameterization of the model: standard or ntk (default: standard)')
    parser.add_argument('--model_train_or_init', type=str, default='train',
                        choices=['train', 'init'],
                        help='Whether to use kernel from trained or initialized model (default: train)')
    parser.add_argument('--test_point_type', type=str, default='random',
                        choices=['random', 'outlier'],
                        help='Test point type: random or outlier (default: random)')
    
    args = parser.parse_args()
    main(args.parameterization, args.model_train_or_init, args.test_point_type) 