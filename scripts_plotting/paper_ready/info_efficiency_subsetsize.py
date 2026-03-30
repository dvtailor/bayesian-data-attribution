import os
import sys
import numpy as np
from matplotlib import pyplot as plt
import matplotlib as mpl
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ---------- Style ----------
mpl.rcParams.update({
    "font.size": 9, "axes.labelsize": 8, "legend.fontsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linestyle": "-", "grid.alpha": 0.25,
    "text.usetex": True,
    "font.family": "cmu serif",
})

# Color from tda_all.py
OI_BLUE = "#0072B2"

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

def create_paper_ready_plot(results, subset_size_range, obs_noise, save_dir, parameterization, model_train_or_init, test_point_type):
    """
    Create a paper-ready single plot showing exact vs approximation performance.
    """
    # Single column width for AISTATS paper
    fig, ax = plt.subplots(1, 1, figsize=(3.25, 1.7), constrained_layout=True)
    
    # Filter subset sizes to only include those with data
    available_subset_sizes = [size for size in subset_size_range if size in results]
    
    if not available_subset_sizes:
        print(f"No data available for observation noise {obs_noise}")
        return
    
    # Prepare data for plotting
    subset_sizes = available_subset_sizes
    
    # Measured using Criteria 2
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
    
    ax.set_xscale('log')
    
    # Plot exact line (solid) - InfoGain style from tda_all.py
    eb_exact = ax.errorbar(subset_sizes, means_crit2_exact, yerr=sems_crit2_exact, 
                marker='s', color=OI_BLUE, linestyle='-',
                linewidth=2.0, markersize=5.5, alpha=1.0,
                label='InfoGain',
                ecolor=OI_BLUE, elinewidth=0.8, capsize=2, clip_on=False,
                zorder=7)
    for bar in eb_exact[2]:
        bar.set_alpha(0.5)
    
    # Plot approximation line (dashed, hollow marker) - InfoGain (approx) style from tda_all.py
    eb_approx = ax.errorbar(subset_sizes, means_crit2_approx, yerr=sems_crit2_approx, 
                marker='s', color=OI_BLUE, linestyle=(0, (5, 2)),
                linewidth=2.0, markersize=5.5, alpha=1.0,
                markerfacecolor='none',
                label='InfoGain (approx)',
                ecolor=OI_BLUE, elinewidth=0.8, capsize=2, clip_on=False,
                zorder=6)
    for bar in eb_approx[2]:
        bar.set_alpha(0.5)
    
    ax.set_xlabel('Subset Size', color='gray')
    ax.set_ylabel('Relative Information (\%)', color='gray')
    
    # Style grid and spines
    ax.grid(axis="both", alpha=0.2, linewidth=0.5)
    ax.spines["bottom"].set_color("gray")
    ax.spines["left"].set_color("gray")
    ax.tick_params(axis="both", which="both", colors="gray")
    
    # Add legend
    leg = ax.legend(fontsize=8, loc='best',
                    frameon=False, borderpad=0.3, 
                    labelspacing=0.5, handlelength=1.5, handletextpad=0.4)
    for text in leg.get_texts():
        text.set_color('gray')
    
    # Save the plot
    plot_filename = "info_efficiency_subsetsize.pdf"
    plot_path = os.path.join(save_dir, plot_filename)
    fig.savefig(plot_path, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    
    print(f"Saved paper-ready plot: {plot_path}")

def main():
    # Fixed settings: ntk parameterization, train model, obs_noise=3
    parameterization = 'ntk'
    model_train_or_init = 'train'
    test_point_type = 'random'
    obs_noise = 3
    
    # Determine base directory
    results_subdir = f'mlp_cifar10_{parameterization}_{model_train_or_init}'
    base_dir = os.path.join(project_root, 'results_old', results_subdir, f'test_point_{test_point_type}')
    
    subset_size_range = [1, 2, 5, 10, 22, 46, 100]
    
    # Create output directory
    output_dir = os.path.join(project_root, 'scripts_plotting', 'paper_ready', 'plots')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Parameterization: {parameterization}")
    print(f"Model train or init: {model_train_or_init}")
    print(f"Test point type: {test_point_type}")
    print(f"Observation noise: 10^{obs_noise}")
    print(f"Loading results from: {base_dir}")
    print(f"Saving plot to: {output_dir}")
    
    # Load data
    results = load_results_for_fixed_noise(base_dir, obs_noise, subset_size_range)
    if not results:
        print(f"No data found for observation noise {obs_noise}")
        return
    
    # Create paper-ready plot
    create_paper_ready_plot(results, subset_size_range, obs_noise, output_dir, parameterization, model_train_or_init, test_point_type)
    
    print(f"\nPlot complete! Results saved in: {output_dir}")

if __name__ == "__main__":
    main()

