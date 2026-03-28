#!/usr/bin/env python3
"""
Script to extract the minimum quantities needed to recreate the brittleness plot
without access to the original raw data.

This script processes the raw JSONL data and saves a summary containing:
- Fraction misclassified for each method at each subset size
- Standard errors for each method at each subset size
- Subset sizes used in the experiment
- Number of repeats/seeds
- Method configurations and metadata

The output can be used to recreate the brittleness plot without needing the original data.
"""

import json
import numpy as np
from collections import defaultdict
from pathlib import Path

# Get project root (3 levels up from this script)
project_root = Path(__file__).parent.parent.parent

# Configuration
DATASET = 'bert_rte'  # Options: 'cifar10', 'fmnist', 'bert_rte'

# Determine input file based on dataset
if DATASET == 'cifar10':
    INPUT_FILE = project_root / "results_tda_main" / "run_cifar10_tda_cls.jsonl"
elif DATASET == 'fmnist':
    INPUT_FILE = project_root / "results_tda_main" / "run_fmnist_tda_cls.jsonl"
elif DATASET == 'bert_rte':
    INPUT_FILE = project_root / "results_tda_main" / "run_bert_rte_tda_cls.jsonl"
else:
    raise ValueError(f"Unsupported dataset: {DATASET}. Supported datasets: 'cifar10', 'fmnist', 'bert_rte'")

# Output directory and file
OUTPUT_DIR = Path(__file__).parent.parent / "paper_ready" / "summaries"
OUTPUT_FILE = OUTPUT_DIR / f"tda_{DATASET}.json"

# Configuration - same as the plotting script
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

# Methods that require specific obs_noise filtering
# Different datasets may require different obs_noise settings
METHODS_WITH_OBS_NOISE = {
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

# Methods that require specific proj_dim filtering
# Different datasets may require different proj_dim settings
METHODS_WITH_PROJ_DIM = {
    "bert_rte": {
        "trak": 20480, #2048,
        "infoloss": 20480,
        "infogain": 20480,
        "infogain_approx": 20480
    }
}

# Method display names for plotting
METHOD_DISPLAY_NAMES = {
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

def detect_dataset(data):
    """
    Detect the dataset from the data records.
    
    Returns:
        str: dataset name ('cifar10', 'fmnist', or 'bert_rte')
    """
    # Check the first few records to determine dataset
    for record in data[:10]:
        if 'dataset' in record:
            dataset = record['dataset'].lower()
            if dataset in ['cifar10', 'fmnist', 'bert_rte']:
                return dataset
        
        # Fallback: check file path patterns in the record
        if 'file_path' in record:
            file_path = record['file_path'].lower()
            if 'fmnist' in file_path:
                return 'fmnist'
            elif 'cifar10' in file_path:
                return 'cifar10'
            elif 'bert' in file_path or 'rte' in file_path:
                return 'bert_rte'
    
    # Additional fallback: check obs_noise values for info theoretic methods
    # FMNIST uses obs_noise=100.0 (1e2), CIFAR-10 uses obs_noise=100000.0 (1e5), BERT-RTE uses 1.0 or 1e-4
    obs_noise_values = set()
    for record in data[:50]:  # Check more records for better detection
        if 'obs_noise' in record:
            obs_noise_values.add(record['obs_noise'])
    
    if 100.0 in obs_noise_values and 100000.0 not in obs_noise_values and 1.0 not in obs_noise_values:
        return 'fmnist'
    elif 100000.0 in obs_noise_values and 100.0 not in obs_noise_values:
        return 'cifar10'
    elif 1.0 in obs_noise_values or 1e-4 in obs_noise_values or 0.0001 in obs_noise_values:
        return 'bert_rte'
    
    # Check for proj_dim values which are specific to bert_rte
    proj_dim_values = set()
    for record in data[:50]:
        if 'proj_dim' in record:
            proj_dim_values.add(record['proj_dim'])
    
    if 2048 in proj_dim_values or 20480 in proj_dim_values:
        return 'bert_rte'
    
    # Default fallback based on common patterns
    return 'cifar10'

def process_data(data, dataset=None):
    """
    Process the data to compute fraction misclassified for each method and subset size.
    
    Args:
        data: List of data records
        dataset: Dataset name (if None, will be auto-detected)
    
    Returns:
        tuple: (method_fractions, method_stderr, sorted_sizes, num_repeats, metadata)
    """
    # Detect dataset if not provided
    if dataset is None:
        dataset = detect_dataset(data)
    
    # Get the appropriate obs_noise settings for this dataset
    dataset_obs_noise = METHODS_WITH_OBS_NOISE.get(dataset, {})
    
    # Check that methods requiring obs_noise filtering have the required setting
    methods_with_obs_noise_data = defaultdict(set)
    for record in data:
        method = record["tda_method"]
        if method in dataset_obs_noise:
            obs_noise = record.get("obs_noise", None)
            if obs_noise is not None:
                methods_with_obs_noise_data[method].add(obs_noise)
    
    # Verify that required obs_noise settings exist
    for method, required_obs_noise in dataset_obs_noise.items():
        if method in TDA_METHODS:
            available_obs_noise = methods_with_obs_noise_data.get(method, set())
            if required_obs_noise not in available_obs_noise:
                raise ValueError(
                    f"Required obs_noise={required_obs_noise} setting not found for method '{method}' on dataset '{dataset}'. "
                    f"Available obs_noise values: {sorted(available_obs_noise)}"
                )
    
    # Get the appropriate proj_dim settings for this dataset
    dataset_proj_dim = METHODS_WITH_PROJ_DIM.get(dataset, {})
    
    # Check that methods requiring proj_dim filtering have the required setting
    methods_with_proj_dim_data = defaultdict(set)
    for record in data:
        method = record["tda_method"]
        if method in dataset_proj_dim:
            proj_dim = record.get("proj_dim", None)
            if proj_dim is not None:
                methods_with_proj_dim_data[method].add(proj_dim)
    
    # Verify that required proj_dim settings exist
    for method, required_proj_dim in dataset_proj_dim.items():
        if method in TDA_METHODS:
            available_proj_dim = methods_with_proj_dim_data.get(method, set())
            if required_proj_dim not in available_proj_dim:
                raise ValueError(
                    f"Required proj_dim={required_proj_dim} setting not found for method '{method}' on dataset '{dataset}'. "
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
        if method in dataset_obs_noise:
            required_obs_noise = dataset_obs_noise[method]
            record_obs_noise = record.get("obs_noise", None)
            if record_obs_noise != required_obs_noise:
                continue  # Skip this record as it doesn't match the required obs_noise
        
        # Filter by proj_dim if required for this method
        if method in dataset_proj_dim:
            required_proj_dim = dataset_proj_dim[method]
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
    
    # Collect metadata
    dataset_display_names = {
        "cifar10": "CIFAR-10",
        "fmnist": "FMNIST",
        "bert_rte": "BERT-RTE"
    }
    dataset_display_name = dataset_display_names.get(dataset, dataset.upper())
    
    metadata = {
        "dataset": dataset_display_name,
        "dataset_key": dataset,
        "experiment_type": "brittleness_analysis",
        "num_repeats": num_repeats,
        "subset_sizes": sorted_sizes,
        "methods": list(method_fractions.keys()),
        "method_display_names": METHOD_DISPLAY_NAMES,
        "methods_with_obs_noise": dataset_obs_noise,
        "methods_with_proj_dim": dataset_proj_dim,
        "total_records_processed": len(data),
        "seeds_used": sorted(list(all_seeds))
    }
    
    return method_fractions, method_stderr, sorted_sizes, num_repeats, metadata

def create_summary_data(method_fractions, method_stderr, subset_sizes, metadata):
    """
    Create a clean summary data structure for saving.
    """
    summary = {
        "metadata": metadata,
        "results": {}
    }
    
    # Add results for each method
    for method in method_fractions:
        summary["results"][method] = {
            "fractions": method_fractions[method],
            "standard_errors": method_stderr[method]
        }
    
    return summary

def main():
    """Main function to extract and save brittleness summary data."""
    # Check if input file exists
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    
    print(f"Loading data from {INPUT_FILE}...")
    data = load_data(INPUT_FILE)
    
    print(f"Loaded {len(data)} records")
    print(f"Dataset: {DATASET}")
    
    # Check what methods are available
    available_methods = set(record["tda_method"] for record in data)
    print(f"Available TDA methods: {sorted(available_methods)}")
    
    # Check if all requested methods are available
    missing_methods = set(TDA_METHODS) - available_methods
    if missing_methods:
        print(f"Warning: Requested methods not found in data: {missing_methods}")
    
    # Show obs_noise filtering settings
    dataset_obs_noise = METHODS_WITH_OBS_NOISE.get(DATASET, {})
    print(f"\nObservation noise filtering settings for {DATASET}:")
    for method in TDA_METHODS:
        if method in dataset_obs_noise:
            print(f"  {method}: filtering to obs_noise = {dataset_obs_noise[method]}")
        else:
            print(f"  {method}: no obs_noise filtering")
    
    # Show proj_dim filtering settings
    dataset_proj_dim = METHODS_WITH_PROJ_DIM.get(DATASET, {})
    print(f"\nProjection dimension filtering settings for {DATASET}:")
    for method in TDA_METHODS:
        if method in dataset_proj_dim:
            print(f"  {method}: filtering to proj_dim = {dataset_proj_dim[method]}")
        else:
            print(f"  {method}: no proj_dim filtering")
    
    print("\nProcessing data...")
    method_fractions, method_stderr, subset_sizes, num_repeats, metadata = process_data(data, dataset=DATASET)
    
    print(f"Subset sizes found: {subset_sizes}")
    print(f"Number of repeats: {num_repeats}")
    print(f"Methods processed: {list(method_fractions.keys())}")
    
    # Create summary data
    summary = create_summary_data(method_fractions, method_stderr, subset_sizes, metadata)
    
    # Create output directory if it doesn't exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save summary data
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSummary data saved to {OUTPUT_FILE}")
    print(f"\nSummary contains:")
    print(f"  - {len(summary['results'])} methods")
    print(f"  - {len(subset_sizes)} subset sizes")
    print(f"  - {num_repeats} repeats/seeds")
    print(f"  - Fraction misclassified and standard errors for each method/size combination")

if __name__ == "__main__":
    main()
