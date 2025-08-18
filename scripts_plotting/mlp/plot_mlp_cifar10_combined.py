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

def create_combined_single_plot(results, subset_size_range, obs_noise_range, save_dir, parameterization, model_train_or_init, test_point_type):
    """
    Create a single plot with all subset sizes on the same axes.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Define colors for different subset sizes using sequential blue palette
    colors = plt.cm.Blues(np.linspace(0.15, 1.0, len(subset_size_range)))
    
    # Define line widths: thicker for smaller subset sizes, thinner for larger ones
    line_widths = np.linspace(4.0, 1.5, len(subset_size_range))

    for i, subset_size in enumerate(subset_size_range):
        if subset_size not in results:
            continue
            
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
        
        # Plot with unique color and line width
        color = colors[i % len(colors)]
        line_width = line_widths[i % len(line_widths)]
        ax.plot(obs_noise_values, means, 
               color=color, linestyle='-',
               label=f'{subset_size}', linewidth=line_width, alpha=0.8)
    
    ax.set_xscale('log')
    ax.set_xlabel(r'Observation noise $\sigma^2$', fontsize=12)
    ax.set_ylabel('Relative Information (%)', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Add legend
    ax.legend(title='Subset size', fontsize=10, loc='best')
    
    # Add title
    param_title = parameterization.upper() if parameterization == 'ntk' else parameterization.capitalize()
    model_title = model_train_or_init.capitalize()
    title = f'Relative Information vs Observation Noise - MLP CIFAR-10 ({param_title}, {model_title})'
    ax.set_title(title, fontsize=14)
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"relative_info_vs_noise_{parameterization}_{model_train_or_init}"
    if test_point_type != 'random':
        plot_filename += f"_{test_point_type}"
    plot_filename += "_combined.png"
    plot_path = os.path.join(save_dir, plot_filename)
    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved combined single plot: {plot_path}")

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
    
    # Create combined plot
    create_combined_single_plot(results, subset_size_range, obs_noise_range, output_dir, parameterization, model_train_or_init, test_point_type)
    
    print(f"\nCombined plot complete! Results saved in: {output_dir}")

if __name__ == "__main__":
    # Comment out argparse and replace with loop over settings
    # parser = argparse.ArgumentParser(description='Plot MLP CIFAR-10 relative information results (combined plot)')
    # parser.add_argument('--parameterization', type=str, default='standard', 
    #                     choices=['standard', 'ntk'],
    #                     help='Parameterization of the model: standard or ntk (default: standard)')
    # parser.add_argument('--model_train_or_init', type=str, default='train',
    #                     choices=['train', 'init'],
    #                     help='Whether to use kernel from trained or initialized model (default: train)')
    # parser.add_argument('--test_point_type', type=str, default='random',
    #                     choices=['random', 'outlier'],
    #                     help='Test point type: random or outlier (default: random)')
    # 
    # args = parser.parse_args()
    # main(args.parameterization, args.model_train_or_init, args.test_point_type)
    
    # args = parser.parse_args()
    # main(args.parameterization, args.model_train_or_init, args.test_point_type) 

    # Loop over all combinations of parameterization and model_train_or_init
    parameterizations = ['standard', 'ntk']
    model_states = ['train', 'init']
    test_point_type = 'random'  # Keep fixed
    
    for parameterization in parameterizations:
        for model_train_or_init in model_states:
            print(f"\n{'='*60}")
            print(f"Processing: {parameterization} - {model_train_or_init}")
            print(f"{'='*60}")
            main(parameterization, model_train_or_init, test_point_type)
