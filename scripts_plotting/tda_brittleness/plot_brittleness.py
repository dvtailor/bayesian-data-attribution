#!/usr/bin/env python3
"""
Script to visualize brittleness results from TDA experiments on CIFAR-10 or FMNIST.
Plots the fraction of misclassified test examples as training data is removed.
"""

import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path

# Get project root (3 levels up from this script)
project_root = Path(__file__).parent.parent.parent

# Configuration
DATASET = 'bert_rte'  # Options: 'cifar10', 'fmnist', 'bert_rte'

# Determine results file based on dataset
if DATASET == 'cifar10':
    RESULTS_FILE = project_root / "results_tda_main" / "run_cifar10_tda_cls.jsonl"
elif DATASET == 'fmnist':
    RESULTS_FILE = project_root / "results_tda_main" / "run_fmnist_tda_cls.jsonl"
elif DATASET == 'bert_rte':
    RESULTS_FILE = project_root / "results_tda_main" / "run_bert_rte_tda_cls.jsonl"
else:
    raise ValueError(f"Unsupported dataset: {DATASET}. Supported datasets: 'cifar10', 'fmnist', 'bert_rte'")

SHOW_ERROR_BARS = True  # Set to False to disable error bars (1 standard error)

# TDA methods to plot (adjust this list if needed)
TDA_METHODS = [
    "infoloss",
    "infogain",
    "infogain_approx",
    "trak",
    "kroninfluence",
    "repsim",
    "tracin",
    "random"
]
# "trak_noq", 

# Dataset and method-specific observation noise settings
# Methods not listed here don't require obs_noise filtering
METHOD_OBS_NOISE = {
    "cifar10": {
        "infoloss": 1e5,
        "infogain": 1e5,
        "infogain_approx": 1e5
    },
    "fmnist": {
        "infoloss": 1e2,
        "infogain": 1e2,
        "infogain_approx": 1e2
    },
    "bert_rte": {
        "infoloss": 1e2, #1.0,
        "infogain": 1e3, #1e-4,
        "infogain_approx": 1e3, #1e-4
    }
}

# Dataset and method-specific projection dimension settings
# Methods not listed here don't require proj_dim filtering
METHOD_PROJ_DIM = {
    "bert_rte": {
        "trak": 20480, #2048,
        "infoloss": 20480, 
        "infogain": 20480,
        "infogain_approx": 20480
    }
}

def get_methods_with_obs_noise(dataset):
    """Get the set of methods requiring obs_noise filtering for a dataset."""
    return set(METHOD_OBS_NOISE.get(dataset, {}).keys())

def get_method_obs_noise(dataset, method):
    """Get the required obs_noise for a specific method and dataset."""
    return METHOD_OBS_NOISE.get(dataset, {}).get(method, None)

def get_methods_with_proj_dim(dataset):
    """Get the set of methods requiring proj_dim filtering for a dataset."""
    return set(METHOD_PROJ_DIM.get(dataset, {}).keys())

def get_method_proj_dim(dataset, method):
    """Get the required proj_dim for a specific method and dataset."""
    return METHOD_PROJ_DIM.get(dataset, {}).get(method, None)

def load_data(file_path):
    """Load JSONL data from file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def determine_misclassification_points(record):
    """
    Determine at which subset sizes the example becomes misclassified.
    
    Returns:
        dict: mapping from subset_size -> is_misclassified (bool)
    """
    subset_sizes = record["subset_sizes_planned"]
    
    if not record["early_termination"]:
        # Example was correctly classified over all subset sizes
        return {size: False for size in subset_sizes}
    
    # Early termination occurred - need to check results
    results = record["results"]
    misclassification_status = {}
    
    # Create mapping from k to is_correct
    k_to_correct = {r["k"]: r["is_correct"] for r in results}
    
    # Find the first misclassification
    first_misclassified_k = None
    for size in subset_sizes:
        if size in k_to_correct and not k_to_correct[size]:
            first_misclassified_k = size
            break
    
    # Determine status for each subset size
    for size in subset_sizes:
        if first_misclassified_k is None:
            # No misclassification found in results (shouldn't happen with early_termination=True)
            misclassification_status[size] = False
        elif size < first_misclassified_k:
            # Before first misclassification
            misclassification_status[size] = False
        else:
            # At or after first misclassification
            misclassification_status[size] = True
    
    return misclassification_status

def process_data(data):
    """
    Process the data to compute fraction misclassified for each method and subset size.
    
    Returns:
        tuple: (method_fractions, method_stderr, sorted_sizes, num_repeats)
            - method_fractions: method -> {subset_size: fraction_misclassified}  
            - method_stderr: method -> {subset_size: standard_error}
            - sorted_sizes: list of subset sizes
            - num_repeats: number of repeats/seeds
    """
    # Get methods requiring obs_noise filtering for this dataset
    methods_with_obs_noise = get_methods_with_obs_noise(DATASET)
    
    # Check that methods requiring obs_noise filtering have the required setting
    methods_with_obs_noise_data = defaultdict(set)
    for record in data:
        method = record["tda_method"]
        if method in methods_with_obs_noise:
            obs_noise = record.get("obs_noise", None)
            if obs_noise is not None:
                methods_with_obs_noise_data[method].add(obs_noise)
    
    # Verify that required obs_noise settings exist for methods that need them
    for method in methods_with_obs_noise:
        if method in TDA_METHODS:
            required_obs_noise = get_method_obs_noise(DATASET, method)
            available_obs_noise = methods_with_obs_noise_data.get(method, set())
            if required_obs_noise not in available_obs_noise:
                raise ValueError(
                    f"Required obs_noise={required_obs_noise} setting not found for method '{method}' on dataset '{DATASET}'. "
                    f"Available obs_noise values: {sorted(available_obs_noise)}"
                )
    
    # Get methods requiring proj_dim filtering for this dataset
    methods_with_proj_dim = get_methods_with_proj_dim(DATASET)
    
    # Check that methods requiring proj_dim filtering have the required setting
    methods_with_proj_dim_data = defaultdict(set)
    for record in data:
        method = record["tda_method"]
        if method in methods_with_proj_dim:
            proj_dim = record.get("proj_dim", None)
            if proj_dim is not None:
                methods_with_proj_dim_data[method].add(proj_dim)
    
    # Verify that required proj_dim settings exist for methods that need them
    for method in methods_with_proj_dim:
        if method in TDA_METHODS:
            required_proj_dim = get_method_proj_dim(DATASET, method)
            available_proj_dim = methods_with_proj_dim_data.get(method, set())
            if required_proj_dim not in available_proj_dim:
                raise ValueError(
                    f"Required proj_dim={required_proj_dim} setting not found for method '{method}' on dataset '{DATASET}'. "
                    f"Available proj_dim values: {sorted(available_proj_dim)}"
                )
    
    # Group data by method, seed, and subset size
    method_data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    # Collect all subset sizes
    all_subset_sizes = set()
    
    for record in data:
        method = record["tda_method"]
        seed = record["seed"]
        subset_sizes = record["subset_sizes_planned"]
        
        # Filter by obs_noise if required for this method
        if method in methods_with_obs_noise:
            required_obs_noise = get_method_obs_noise(DATASET, method)
            record_obs_noise = record.get("obs_noise", None)
            if record_obs_noise != required_obs_noise:
                continue  # Skip this record as it doesn't match the required obs_noise
        
        # Filter by proj_dim if required for this method
        if method in methods_with_proj_dim:
            required_proj_dim = get_method_proj_dim(DATASET, method)
            record_proj_dim = record.get("proj_dim", None)
            if record_proj_dim != required_proj_dim:
                continue  # Skip this record as it doesn't match the required proj_dim
        
        all_subset_sizes.update(subset_sizes)
        
        # Determine misclassification points for this record
        misclass_status = determine_misclassification_points(record)
        
        # Store results for each subset size
        for size in subset_sizes:
            is_misclassified = misclass_status[size]
            method_data[method][seed][size].append(is_misclassified)
    
    # Sort subset sizes
    sorted_sizes = sorted(all_subset_sizes)
    
    # Compute fractions and standard errors for each method
    method_fractions = {}
    method_stderr = {}
    
    for method in method_data:
        if method not in TDA_METHODS:
            continue
            
        method_fractions[method] = {}
        method_stderr[method] = {}
        
        # For each subset size, compute fraction across seeds
        for size in sorted_sizes:
            seed_fractions = []
            
            for seed in method_data[method]:
                if size in method_data[method][seed]:
                    # Compute fraction misclassified for this seed at this subset size
                    misclass_flags = method_data[method][seed][size]
                    seed_fraction = sum(misclass_flags) / len(misclass_flags)
                    seed_fractions.append(seed_fraction)
            
            if seed_fractions:
                # Average and standard error across seeds
                method_fractions[method][size] = np.mean(seed_fractions)
                if len(seed_fractions) > 1:
                    std_dev = np.std(seed_fractions) # ddof=1
                    method_stderr[method][size] = std_dev / np.sqrt(len(seed_fractions))
                else:
                    method_stderr[method][size] = 0.0
            else:
                method_fractions[method][size] = 0.0
                method_stderr[method][size] = 0.0
    
    # Count the number of seeds/repeats
    all_seeds = set()
    for method in method_data:
        all_seeds.update(method_data[method].keys())
    num_repeats = len(all_seeds)
    
    return method_fractions, method_stderr, sorted_sizes, num_repeats

def plot_brittleness(method_fractions, method_stderr, subset_sizes, num_repeats):
    """Create the brittleness plot with optional error bars."""
    plt.figure(figsize=(10, 6))
    
    # Prepend 0 to subset sizes for x-axis
    x_values = [0] + subset_sizes
    
    # Define custom styles for each method
    method_styles = {
        'trak': {'color': mpl.colormaps['Set1'](3), 'linestyle': '-', 'alpha': 1.0},
        'tracin': {'color': '#D2B48C', 'linestyle': '-', 'alpha': 1.0},
        'trak_noq': {'color': mpl.colormaps['Set1'](3), 'linestyle': '--', 'alpha': 0.6},
        'infoloss': {'color': mpl.colormaps['Set1'](0), 'linestyle': '-', 'alpha': 1.0},
        'infogain': {'color': mpl.colormaps['Set1'](1), 'linestyle': '-', 'alpha': 1.0},
        'infogain_approx': {'color': mpl.colormaps['Set1'](1), 'linestyle': '--', 'alpha': 0.6},
        'kroninfluence': {'color': 'darkgreen', 'linestyle': '-', 'alpha': 1.0},
        'repsim': {'color': '#B8860B', 'linestyle': '-', 'alpha': 1.0},
        'random': {'color': 'darkgray', 'linestyle': '-', 'alpha': 1.0}
    }
    
    # Define human-readable display names for methods
    method_display_names = {
        'trak': 'TRAK',
        'tracin': 'GradDot',
        'trak_noq': 'TRAK (without residual)',
        'infoloss': 'InfoLoss',
        'infogain': 'InfoGain',
        'infogain_approx': 'InfoGain (approx)',
        'kroninfluence': 'Kron-Influence',
        'repsim': 'RepSim',
        'random': 'Random'
    }
    
    for method in TDA_METHODS:
        if method not in method_fractions:
            print(f"Warning: Method '{method}' has no data after filtering, skipping...")
            continue
        
        # Get style for this method
        style = method_styles[method]
        
        # Prepend 0 for the y-values (fraction misclassified at 0 removal is 0)
        y_values = [0.0] + [method_fractions[method].get(size, 0.0) for size in subset_sizes]
        
        # Prepend 0 for the error bar values (no error at 0 removal)
        yerr_values = [0.0] + [method_stderr[method].get(size, 0.0) for size in subset_sizes]
        
        if SHOW_ERROR_BARS:
            plt.errorbar(x_values, y_values,
                        yerr=yerr_values,
                        color=style['color'], 
                        linestyle=style['linestyle'],
                        alpha=style['alpha'],
                        marker='o',
                        markerfacecolor=style['color'],
                        linewidth=2, 
                        markersize=7,
                        capsize=3,
                        capthick=1,
                        label=method_display_names[method])
        else:
            plt.plot(x_values, y_values, 
                    color=style['color'], 
                    linestyle=style['linestyle'],
                    alpha=style['alpha'],
                    marker='o',
                    markerfacecolor=style['color'],
                    linewidth=2, 
                    markersize=7,
                    label=method_display_names[method])
    
    plt.xlabel('Number of training examples removed')
    plt.ylabel('Frac. misclassified test examples')
    plt.title(f'Model Brittleness: Effect of Training Data Removal on {DATASET.upper()} ({num_repeats} repeats)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()

def print_results_table(method_fractions, method_stderr, subset_sizes, num_repeats):
    """Print a formatted table of misclassification fractions."""
    # Define human-readable display names for methods
    method_display_names = {
        'trak': 'TRAK',
        'tracin': 'GradDot',
        'trak_noq': 'TRAK (no res)',
        'infoloss': 'InfoLoss',
        'infogain': 'InfoGain',
        'infogain_approx': 'InfoGain (approx)',
        'kroninfluence': 'Kron-Influence',
        'repsim': 'RepSim',
        'random': 'Random'
    }
    
    # Desired method order (baselines first, then our methods)
    method_order = [
        'random', 'tracin', 'repsim', 'trak', 'trak_noq', 'kroninfluence',  # baselines
        'infogain_approx', 'infogain', 'infoloss'  # our methods
    ]
    our_methods = {'infogain_approx', 'infogain', 'infoloss'}
    
    # Filter to only methods that have data
    methods_to_display = [m for m in method_order if m in method_fractions]
    
    # Column widths
    method_col_width = 18
    data_col_width = 14
    
    # Use subset_sizes directly (no k=0 column)
    x_values = subset_sizes
    
    # Calculate total table width
    table_width = method_col_width + len(x_values) * data_col_width
    
    # Print header
    print("\n" + "=" * table_width)
    print(f"Fraction Misclassified by TDA Method and Subset Size ({DATASET.upper()})")
    print("=" * table_width)
    print(f"Number of repeats/seeds: {num_repeats}")
    print()
    
    # Header row with "Number of training examples removed (k)" label
    k_header_label = "Number of training examples removed (k)"
    print(f"{'':<{method_col_width}}{k_header_label:^{len(x_values) * data_col_width}}")
    
    header = f"{'Method':<{method_col_width}}"
    for k in x_values:
        header += f"{'k=' + str(k):>{data_col_width}}"
    print(header)
    print("-" * table_width)
    
    # Data rows
    separator_printed = False
    for method in methods_to_display:
        # Print separator before our methods (visually distinct from header/footer)
        if method in our_methods and not separator_printed:
            print(f"{'':<{1.5*method_col_width}}" + "  ·  ·  ·  ·" * (len(x_values) // 2 + 1))
            separator_printed = True
        
        display_name = method_display_names.get(method, method)
        row = f"{display_name:<{method_col_width}}"
        
        for k in x_values:
            frac = method_fractions[method].get(k, 0.0)
            stderr = method_stderr[method].get(k, 0.0)
            
            if num_repeats > 1 and stderr > 0:
                # Format: "XX.X±Y.Y%" should fit in data_col_width
                cell_content = f"{frac*100:.1f} ± {stderr*100:.1f}%"
                row += f"{cell_content:>{data_col_width}}"
            else:
                row += f"{frac*100:>{data_col_width-1}.1f}%"
        
        print(row)
    
    print("-" * table_width)
    print()

def main():
    """Main function to generate the brittleness plot."""
    global TDA_METHODS  # Allow modification of the global list
    
    # Check if results file exists
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Results file not found: {RESULTS_FILE}")
    
    print(f"Loading data from {RESULTS_FILE}...")
    data = load_data(RESULTS_FILE)
    print(f"Loaded {len(data)} records")
    
    # Check what methods are available
    available_methods = set(record["tda_method"] for record in data)
    print(f"Available TDA methods: {sorted(available_methods)}")
    
    # Filter TDA_METHODS to only include available methods (preserving order)
    missing_methods = set(TDA_METHODS) - available_methods
    if missing_methods:
        print(f"Note: Some requested methods not found in data: {missing_methods}")
        TDA_METHODS = [m for m in TDA_METHODS if m in available_methods]
        print(f"Plotting methods: {TDA_METHODS}")
    
    if not TDA_METHODS:
        raise ValueError("No TDA methods available to plot!")
    
    # Show obs_noise filtering settings
    methods_with_obs_noise = get_methods_with_obs_noise(DATASET)
    print(f"\nObservation noise filtering settings for {DATASET}:")
    for method in TDA_METHODS:
        if method in methods_with_obs_noise:
            required_obs_noise = get_method_obs_noise(DATASET, method)
            print(f"  {method}: filtering to obs_noise = {required_obs_noise}")
        else:
            print(f"  {method}: no obs_noise filtering")
    
    # Show proj_dim filtering settings
    methods_with_proj_dim = get_methods_with_proj_dim(DATASET)
    print(f"\nProjection dimension filtering settings for {DATASET}:")
    for method in TDA_METHODS:
        if method in methods_with_proj_dim:
            required_proj_dim = get_method_proj_dim(DATASET, method)
            print(f"  {method}: filtering to proj_dim = {required_proj_dim}")
        else:
            print(f"  {method}: no proj_dim filtering")
    
    print("\nProcessing data...")
    method_fractions, method_stderr, subset_sizes, num_repeats = process_data(data)
    
    print(f"Subset sizes found: {subset_sizes}")
    print(f"Number of repeats: {num_repeats}")
    
    # Print results table
    print_results_table(method_fractions, method_stderr, subset_sizes, num_repeats)
    
    print(f"Error bars {'enabled' if SHOW_ERROR_BARS else 'disabled'}")
    print("Creating plot...")
    
    fig = plot_brittleness(method_fractions, method_stderr, subset_sizes, num_repeats)
    
    # Save the plot in the same directory as this script
    script_dir = Path(__file__).parent
    output_file = script_dir / f"brittleness_plot_{DATASET}.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Plot saved as {output_file}")
    
    # Show the plot
    plt.show()

if __name__ == "__main__":
    main()
