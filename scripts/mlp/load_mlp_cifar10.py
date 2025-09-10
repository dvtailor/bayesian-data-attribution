import argparse
import os
import sys
import math
from pathlib import Path
import time

project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import numpy as np

from my_lib.train_utils import set_seed
from my_lib.gp import greedy_optimize_obj1, greedy_optimize_obj2, tda_mi_obj1, tda_mi_obj2

device = 'cuda' if torch.cuda.is_available() else 'cpu'
# device = 'cpu' # Does fit on GPU memory but may want to use if run on CPU cluster


def load_from_checkpoint(checkpoint_path, parameterization, model_train_or_init, dtype):
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
    
    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract kernel matrices based on parameterization and model_train_or_init
    try:
        kernel_data = checkpoint['kernel'][parameterization][model_train_or_init]
        K_tr_tr = kernel_data['K_tr_tr'].to(dtype=dtype)
        K_tr_te = kernel_data['K_tr_te'].to(dtype=dtype)
        K_te_diag = kernel_data['K_te_diag'].to(dtype=dtype)
    except KeyError as e:    
        raise KeyError(f"Could not find kernel data for parameterization='{parameterization}', model_train_or_init='{model_train_or_init}'. Error: {e}")

    print(f"Loaded kernel matrices for parameterization='{parameterization}', model_train_or_init='{model_train_or_init}'")
    print(f"K_tr_tr shape: {K_tr_tr.shape}")
    print(f"K_tr_te shape: {K_tr_te.shape}")
    print(f"K_te_diag shape: {K_te_diag.shape}")

    if model_train_or_init == 'train':
        final_metrics = checkpoint['final_metrics']
        misclassified_test_indices = checkpoint['misclassified_test_indices']
        
        # Print training statistics
        print(f"\nTraining Results:")
        print(f"  Final train loss: {final_metrics['train_loss']:.4f}")
        print(f"  Final train accuracy: {final_metrics['train_acc']:.2f}%")
        print(f"  Final test loss: {final_metrics['test_loss']:.4f}")
        print(f"  Final test accuracy: {final_metrics['test_acc']:.2f}%")
        print(f"  Number of misclassified test samples: {len(misclassified_test_indices)}")
        
        
        return K_tr_tr, K_tr_te, K_te_diag, misclassified_test_indices
    else:
        return K_tr_tr, K_tr_te, K_te_diag


def select_test_index(n_test, misclassified_test_indices, outlier=False):
    if not outlier:
        test_idx = np.random.randint(0, n_test)
        return test_idx, misclassified_test_indices
    else:
        selected_idx_in_misclassified = np.random.randint(0, len(misclassified_test_indices))
        test_idx = misclassified_test_indices[selected_idx_in_misclassified]
        new_misclassified_test_indices = misclassified_test_indices.copy()
        new_misclassified_test_indices.pop(selected_idx_in_misclassified)
        return test_idx, new_misclassified_test_indices


def main(obs_noise_logspace, test_point_outlier, subset_size, n_repeats, parameterization, model_train_or_init, seed, precision):
    set_seed(seed)
    
    # Map precision to PyTorch dtype
    if precision == 'double':
        dtype = torch.float64
    elif precision == 'single':
        dtype = torch.float32
    else:
        raise ValueError(f"Invalid precision: {precision}. Must be 'single' or 'double'.")
    
    print(f"Using {precision} precision ({dtype})")
    
    obs_noise = torch.tensor(10**obs_noise_logspace, dtype=dtype, device=device)

    checkpoint_path = os.path.join(project_root, 'checkpoints/mlp_cifar10', f'mlp_cifar10_seed_{seed}.pth')
    
    if model_train_or_init == 'train':
        K_tr_tr, K_tr_te, K_te_diag, misclassified_test_indices = load_from_checkpoint(checkpoint_path, parameterization, model_train_or_init, dtype)
        if len(misclassified_test_indices) < n_repeats:
            raise ValueError("Too few misclassified test points found. Cannot select outlier test points when majority of test points are correctly classified.")
    else:
        K_tr_tr, K_tr_te, K_te_diag = load_from_checkpoint(checkpoint_path, parameterization, model_train_or_init, dtype)
        misclassified_test_indices = None

    n_test = len(K_te_diag)

    # Initialize dict to collect information gains across repeats
    infogain_scores = {
        'crit1_infogain_by_crit1_scores': [],
        'crit1_approx_infogain_by_crit1_scores': [],
        'crit2_infogain_by_crit1_scores': [],
        'crit1_infogain_by_crit2_scores': [],
        'crit1_approx_infogain_by_crit2_scores': [],
        'crit2_infogain_by_crit2_scores': []
    }    

    start_time = time.time()

    for repeat_idx in range(n_repeats):
        print(f'Repeat {repeat_idx+1} of {n_repeats}')

        test_idx, misclassified_test_indices = select_test_index(n_test, misclassified_test_indices, test_point_outlier)

        subset_indices_crit1 = greedy_optimize_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, obs_noise, subset_size)
        print(f'Greedy subset indices (crit1): {subset_indices_crit1}')
        subset_indices_crit1_approx = greedy_optimize_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, obs_noise, subset_size, var_approx=True)
        print(f'Greedy subset indices (crit1 approx): {subset_indices_crit1_approx}')
        subset_indices_crit2 = greedy_optimize_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, obs_noise, subset_size)
        print(f'Greedy subset indices (crit2): {subset_indices_crit2}')

        # Calculate information gains
        infogains = {
            'crit1_infogain_by_crit1': tda_mi_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1, obs_noise).item(),
            'crit1_approx_infogain_by_crit1': tda_mi_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1_approx, obs_noise).item(),
            'crit2_infogain_by_crit1': tda_mi_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit2, obs_noise).item(),
            'crit1_infogain_by_crit2': tda_mi_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1, obs_noise).item(),
            'crit1_approx_infogain_by_crit2': tda_mi_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1_approx, obs_noise).item(),
            'crit2_infogain_by_crit2': tda_mi_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit2, obs_noise).item()
        }

        # Positivity check for all information gains
        for name, value in infogains.items():
            if value < 0:
                raise ValueError(f"{name} is negative: {value}")

        relative_info = infogains['crit1_infogain_by_crit2'] / infogains['crit2_infogain_by_crit2']
        print(f'Relative info (CRIT1/CRIT2): {relative_info*100:.2f}%')
        relative_info = infogains['crit1_approx_infogain_by_crit1'] / infogains['crit1_infogain_by_crit1']
        print(f'Relative info (CRIT1-approx/CRIT1): {relative_info*100:.2f}%')
        print()

        # Collect information gains for this repeat
        for key, value in infogains.items():
            infogain_scores[f'{key}_scores'].append(value)

    end_time = time.time()
    execution_time = end_time - start_time
    print(f"\nExecution time: {execution_time:.2f} seconds")

    # Convert lists to numpy arrays
    for key in infogain_scores:
        infogain_scores[key] = np.array(infogain_scores[key])

    # Create directory structure
    results_dir = os.path.join(project_root, 'results')
    results_dir = os.path.join(results_dir, f'mlp_cifar10_{parameterization}_{model_train_or_init}')
    
    # Create test point directory based on test_point_outlier setting
    if test_point_outlier:
        results_dir = os.path.join(results_dir, 'test_point_outlier')
    else:
        results_dir = os.path.join(results_dir, 'test_point_random')
    
    # Create all directories if they don't exist
    os.makedirs(results_dir, exist_ok=True)
    
    filename = f"subset_size_{subset_size}_obs_noise_{obs_noise_logspace}.npz"
    filepath = os.path.join(results_dir, filename)
    
    np.savez(filepath, 
             **infogain_scores,
             obs_noise_logspace=obs_noise_logspace,
             test_point_outlier=test_point_outlier,
             subset_size=subset_size,
             n_repeats=n_repeats,
             parameterization=parameterization,
             model_train_or_init=model_train_or_init,
             seed=seed,
             precision=precision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--obs_noise_logspace', type=int, default=-1,
                        help='Observation noise variance (logspace)')
    parser.add_argument('--test_point_outlier', action='store_true', default=False,
                        help='Select test points from misclassified examples')
    parser.add_argument('--subset_size', type=int, default=1,
                        help='Subset size')
    parser.add_argument('--n_repeats', type=int, default=25,
                        help='Number of times of sample a test point')
    parser.add_argument('--parameterization', type=str, default='standard',
                        choices=['standard', 'ntk'],
                        help='Parameterization of the model')
    parser.add_argument('--model_train_or_init', type=str, default='train',
                        choices=['train', 'init'],
                        help='Whether to use kernel from trained or initialized model')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')
    parser.add_argument('--precision', type=str, default='double',
                        choices=['single', 'double'],
                        help='Float precision: single (float32) or double (float64)')
    
    args = parser.parse_args()
    main(**vars(args))
