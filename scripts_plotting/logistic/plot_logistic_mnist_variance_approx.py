import os
import sys
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
import argparse

# Add project root to path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

def load_results_for_fixed_noise(base_dir, obs_noise, subset_size_range):
    """
    Load results for all subset sizes for a fixed observation noise level.
    
    Returns:
        dict: Dictionary with subset_size as keys and dict with approximation metrics as values
    """
    results = {}
    
    for subset_size in subset_size_range:
        # Construct filename
        filename = f"subset_size_{subset_size}_obs_noise_{obs_noise}.npz"
        filepath = os.path.join(base_dir, filename)
        
        if os.path.exists(filepath):
            # Load data
            data = np.load(filepath)
            
            # Calculate both relative approximation metrics
            crit1_relative_approx = data['crit1_approx_infogain_by_crit1_scores'] / data['crit1_infogain_by_crit1_scores']
            crit2_relative_approx = data['crit1_approx_infogain_by_crit2_scores'] / data['crit2_infogain_by_crit2_scores']
            crit2_exact = data['crit1_infogain_by_crit2_scores'] / data['crit2_infogain_by_crit2_scores']
            
            results[subset_size] = {
                'crit1_relative_approx': crit1_relative_approx,
                'crit2_relative_approx': crit2_relative_approx,
                'crit2_exact': crit2_exact
            }
        else:
            print(f"Warning: File not found: {filepath}")
    
    return results

def create_variance_approximation_plot(results, subset_size_range, obs_noise, output_dir, feature_type, test_point_type):
    """
    Create a plot with 2 subplots showing variance approximation performance.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Filter subset sizes to only include those with data
    available_subset_sizes = [size for size in subset_size_range if size in results]
    
    if not available_subset_sizes:
        print(f"No data available for observation noise {obs_noise}")
        return
    
    # Prepare data for both subplots
    subset_sizes = available_subset_sizes
    
    # Left subplot: Measured using Criteria 1
    means_crit1 = []
    sems_crit1 = []
    
    for subset_size in subset_sizes:
        scores = results[subset_size]['crit1_relative_approx'] * 100  # Convert to percentage
        mean_score = scores.mean()
        sem_score = scores.std(ddof=1) / np.sqrt(len(scores))
        means_crit1.append(mean_score)
        sems_crit1.append(sem_score)
    
    ax1.set_xscale('log')
    ax1.errorbar(subset_sizes, means_crit1, yerr=sems_crit1, 
                marker='o', color='steelblue', linestyle='-',
                capsize=4, linewidth=2, markersize=6, alpha=0.8)
    ax1.set_xlabel('Subset Size', fontsize=11)
    ax1.set_ylabel('Relative Information (%)', fontsize=11)
    ax1.set_title(r'$\mathrm{CRIT}_1(S_{(1)}^{\mathrm{approx}}) / \mathrm{CRIT}_1(S_{(1)})$', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Right subplot: Measured using Criteria 2
    means_crit2_approx = []
    sems_crit2_approx = []
    means_crit2_exact = []
    sems_crit2_exact = []
    
    for subset_size in subset_sizes:
        # Approximation line (original)
        scores_approx = results[subset_size]['crit2_relative_approx'] * 100  # Convert to percentage
        mean_approx = scores_approx.mean()
        sem_approx = scores_approx.std(ddof=1) / np.sqrt(len(scores_approx))
        means_crit2_approx.append(mean_approx)
        sems_crit2_approx.append(sem_approx)
        
        # Exact line (new)
        scores_exact = results[subset_size]['crit2_exact'] * 100  # Convert to percentage
        mean_exact = scores_exact.mean()
        sem_exact = scores_exact.std(ddof=1) / np.sqrt(len(scores_exact))
        means_crit2_exact.append(mean_exact)
        sems_crit2_exact.append(sem_exact)
    
    ax2.set_xscale('log')
    # Plot exact line (solid) - first for legend order
    ax2.errorbar(subset_sizes, means_crit2_exact, yerr=sems_crit2_exact, 
                marker='s', color='darkred', linestyle='-',
                capsize=4, linewidth=2, markersize=6, alpha=0.8,
                label='Greedy Criteria 1')
    # Plot approximation line (dashed, lighter)
    ax2.errorbar(subset_sizes, means_crit2_approx, yerr=sems_crit2_approx, 
                marker='o', color='darkred', linestyle='--',
                capsize=4, linewidth=2, markersize=6, alpha=0.5,
                label='Greedy Criteria 1 w/ variance approx')
    
    ax2.set_xlabel('Subset Size', fontsize=11)
    ax2.set_ylabel('Relative Information (%)', fontsize=11)
    ax2.set_title(r'$\mathrm{CRIT}_2(S_{(1)}) / \mathrm{CRIT}_2(S_{(2)})$ vs. $\mathrm{CRIT}_2(S_{(1)}^{\mathrm{approx}}) / \mathrm{CRIT}_2(S_{(2)})$', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    # Set individual y-limits for each subplot based on their own data
    if means_crit1:
        y_min_1 = min(means_crit1) - max(sems_crit1) * 1.1
        y_max_1 = max(means_crit1) + max(sems_crit1) * 1.1
        y_min_1 = max(0, y_min_1)  # Don't go below 0%
        y_max_1 = min(100, y_max_1)  # Don't go above 100%
        
        # Ensure minimum range of 5%
        if y_max_1 - y_min_1 < 5:
            center = (y_min_1 + y_max_1) / 2
            y_min_1 = max(0, center - 2.5)
            y_max_1 = min(100, center + 2.5)
        
        ax1.set_ylim(y_min_1, y_max_1)
    
    if means_crit2_approx and means_crit2_exact:
        all_means_2 = means_crit2_approx + means_crit2_exact
        all_sems_2 = sems_crit2_approx + sems_crit2_exact
        y_min_2 = min(all_means_2) - max(all_sems_2) * 1.1
        y_max_2 = max(all_means_2) + max(all_sems_2) * 1.1
        y_min_2 = max(0, y_min_2)  # Don't go below 0%
        
        # Ensure minimum range of 5%
        if y_max_2 - y_min_2 < 5:
            center = (y_min_2 + y_max_2) / 2
            y_min_2 = max(0, center - 2.5)
            y_max_2 = center + 2.5
        
        ax2.set_ylim(y_min_2, y_max_2)
    
    # Add overall title
    obs_noise_value = 10**obs_noise
    title = f'Accuracy of variance approximation with $\\sigma^2 = 10^{{{obs_noise}}}$'
    if feature_type == 'rff':
        title += ' (RFF features)'
    fig.suptitle(title, fontsize=14, y=0.98)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.87)
    
    # Save the plot
    plot_filename = f"variance_approx_obs_noise_{obs_noise}"
    if feature_type == 'rff':
        plot_filename += "_rff"
    plot_filename += f"_{test_point_type}.png"
    plot_path = os.path.join(output_dir, plot_filename)
    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved variance approximation plot: {plot_path}")


def main(obs_noise, feature_type='rff', test_point_type='random'):
    # Determine base directory based on feature type
    if feature_type == 'rff':
        results_subdir = 'logistic_mnist_rff'
        output_subdir = 'logistic_mnist_rff_analysis'
    else:
        results_subdir = 'logistic_mnist'
        output_subdir = 'logistic_mnist_analysis'
    
    base_dir = os.path.join(project_root, 'results', results_subdir, f'test_point_{test_point_type}')
    
    # Parameters from logistic_mnist.sh
    subset_size_range = [1, 2, 5, 10, 22, 46, 100, 215, 464, 1000]
    
    # Create output directory
    output_dir = os.path.join(project_root, 'results', output_subdir)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Feature type: {feature_type}")
    print(f"Test point type: {test_point_type}")
    print(f"Observation noise: 10^{obs_noise}")
    print(f"Loading results from: {base_dir}")
    print(f"Saving analysis to: {output_dir}")
    
    # Load data
    results = load_results_for_fixed_noise(base_dir, obs_noise, subset_size_range)
    if not results:
        print(f"No data found for observation noise {obs_noise}")
        return
    
    # Create plot
    create_variance_approximation_plot(results, subset_size_range, obs_noise, output_dir, feature_type, test_point_type)
    
    print(f"\nAnalysis complete! Results saved in: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Plot logistic MNIST variance approximation results for fixed observation noise')
    parser.add_argument('--obs_noise', type=int, default=2,
                        help='Observation noise variance (log space, e.g., -1 for 10^-1)')
    parser.add_argument('--feature_type', type=str, default='rff', 
                        choices=['polynomial', 'rff'],
                        help='Feature preprocessing type: polynomial or rff (default: rff)')
    parser.add_argument('--test_point_type', type=str, default='random',
                        choices=['random', 'outlier'],
                        help='Test point type: random or outlier (default: random)')
    
    args = parser.parse_args()
    main(args.obs_noise, args.feature_type, args.test_point_type) 