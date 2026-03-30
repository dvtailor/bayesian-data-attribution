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

def create_paper_ready_plot(results, subset_size_range, obs_noise_range, save_dir, parameterization, model_train_or_init, test_point_type):
    """
    Create a single plot with all subset sizes on the same axes in paper-ready format.
    """
    # Single column width for AISTATS paper
    fig, ax = plt.subplots(1, 1, figsize=(3.25, 1.7), constrained_layout=True)
    
    # Define colors for different subset sizes using sequential red palette
    colors = plt.cm.Reds(np.linspace(0.3, 1.0, len(subset_size_range)))
    
    # Define line widths: thicker for smaller subset sizes, thinner for larger ones
    line_widths = np.linspace(2.5, 1.2, len(subset_size_range))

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
               label=f'{subset_size}', linewidth=line_width, alpha=0.9)
    
    ax.set_xscale('log')
    ax.set_xlabel(r'Observation noise $\sigma^2$', color='gray')
    ax.set_ylabel('Relative Information (\%)', color='gray')
    
    # Style grid and spines
    ax.grid(axis="both", alpha=0.2, linewidth=0.5)
    ax.spines["bottom"].set_color("gray")
    ax.spines["left"].set_color("gray")
    ax.tick_params(axis="both", colors="gray")
    
    # Add legend
    leg = ax.legend(title='Subset size', fontsize=7.5, loc='lower right',
                    frameon=False, title_fontsize=7.5, borderpad=0.3,
                    labelspacing=0.2, handlelength=1.5, handletextpad=0.4,
                    borderaxespad=0.2)
    leg.get_title().set_color('gray')
    for text in leg.get_texts():
        text.set_color('gray')
    
    # Save the plot
    plot_filename = "info_efficiency_obsnoise.pdf"
    plot_path = os.path.join(save_dir, plot_filename)
    fig.savefig(plot_path, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    
    print(f"Saved paper-ready plot: {plot_path}")

def main():
    # Fixed settings: ntk parameterization and train model
    parameterization = 'ntk'
    model_train_or_init = 'train'
    test_point_type = 'random'
    
    # Determine base directory based on parameterization and model_train_or_init
    results_subdir = f'mlp_cifar10_{parameterization}_{model_train_or_init}'
    
    base_dir = os.path.join(project_root, 'results_old', results_subdir, f'test_point_{test_point_type}')
    
    # Parameters from load_mlp_cifar10.sh
    full_obs_noise_range = [6, 5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6]
    
    # Filter observation noise range based on parameterization and model_train_or_init
    obs_noise_range = filter_obs_noise_range(full_obs_noise_range, parameterization, model_train_or_init)
    
    subset_size_range = [1, 2, 5, 10, 22, 46, 100]
    
    # Create output directory
    output_dir = os.path.join(project_root, 'scripts_plotting', 'paper_ready', 'plots')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Parameterization: {parameterization}")
    print(f"Model train or init: {model_train_or_init}")
    print(f"Test point type: {test_point_type}")
    print(f"Using filtered obs_noise_range: {obs_noise_range}")
    print(f"Loading results from: {base_dir}")
    print(f"Saving plot to: {output_dir}")
    
    # Load data
    results = load_results(base_dir, obs_noise_range, subset_size_range)
    if not results:
        print(f"No data found for parameterization: {parameterization}, model_train_or_init: {model_train_or_init}, test_point_type: {test_point_type}")
        return
    
    # Create paper-ready plot
    create_paper_ready_plot(results, subset_size_range, obs_noise_range, output_dir, parameterization, model_train_or_init, test_point_type)
    
    print(f"\nPlot complete! Results saved in: {output_dir}")

if __name__ == "__main__":
    main()

