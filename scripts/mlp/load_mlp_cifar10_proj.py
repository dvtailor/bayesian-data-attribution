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

from my_lib.models import MLP
from my_lib.nn import convert_to_ntk
from my_lib.train_utils import create_binary_cifar10_dataloaders
from my_lib.train_utils import set_seed
from my_lib.linear import greedy_optimize_obj1_ws
from my_lib.gp import greedy_optimize_obj1, greedy_optimize_obj2, tda_mi_obj1, tda_mi_obj2
from my_lib.rand_proj import projected_jacobian_features

device = 'cuda' if torch.cuda.is_available() else 'cpu'
# device = 'cpu' # Does fit on GPU memory but may want to use if run on CPU cluster


def load_model_from_checkpoint(checkpoint_path, parameterization, model_train_or_init, dtype):
    # Check if checkpoint exists
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
    
    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Create model with same architecture as training script
    model = MLP(dim_in=3072, dim_out=1, depth=3, width=512)
    
    # Load appropriate model state based on model_train_or_init
    try:
        if model_train_or_init == 'train':
            model_state_key = 'model_state_dict_train'
            model.load_state_dict(checkpoint[model_state_key])
            print(f"Loaded trained model state")
            
            # Also return training statistics for train models
            final_metrics = checkpoint['final_metrics']
            misclassified_test_indices = checkpoint['misclassified_test_indices']
            
            print(f"\nTraining Results:")
            print(f"  Final train loss: {final_metrics['train_loss']:.4f}")
            print(f"  Final train accuracy: {final_metrics['train_acc']:.2f}%")
            print(f"  Final test loss: {final_metrics['test_loss']:.4f}")
            print(f"  Final test accuracy: {final_metrics['test_acc']:.2f}%")
            print(f"  Number of misclassified test samples: {len(misclassified_test_indices)}")
        else:
            model_state_key = 'model_state_dict_init'
            model.load_state_dict(checkpoint[model_state_key])
            print(f"Loaded initialized model state")
            misclassified_test_indices = None
            
    except KeyError as e:    
        raise KeyError(f"Could not find model state for model_train_or_init='{model_train_or_init}'. Error: {e}")

    # Apply parameterization transformation if needed
    if parameterization == 'ntk':
        model = convert_to_ntk(model, std_w=math.sqrt(2), std_b=0.1)
        print(f"Applied NTK parameterization")
    
    print(f"Model loaded with parameterization='{parameterization}', model_train_or_init='{model_train_or_init}'")
    
    # Extract kernel matrices based on parameterization and model_train_or_init
    try:
        kernel_data = checkpoint['kernel'][parameterization][model_train_or_init]
        K_tr_tr = kernel_data['K_tr_tr'].to(dtype=dtype)
        K_tr_te = kernel_data['K_tr_te'].to(dtype=dtype)
        K_te_diag = kernel_data['K_te_diag'].to(dtype=dtype)
        
        print(f"Loaded kernel matrices for parameterization='{parameterization}', model_train_or_init='{model_train_or_init}'")
        print(f"K_tr_tr shape: {K_tr_tr.shape}")
        print(f"K_tr_te shape: {K_tr_te.shape}")
        print(f"K_te_diag shape: {K_te_diag.shape}")
    except KeyError as e:    
        raise KeyError(f"Could not find kernel data for parameterization='{parameterization}', model_train_or_init='{model_train_or_init}'. Error: {e}")
    
    if model_train_or_init == 'train':
        return model, misclassified_test_indices, K_tr_tr, K_tr_te, K_te_diag
    else:
        return model, None, K_tr_tr, K_tr_te, K_te_diag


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


def main(obs_noise_logspace, subset_size, n_repeats, parameterization, model_train_or_init, 
         embedding_dim, proj_dist, seed, precision):
    # NB for different model/dataset, likely have to tweak this + minibatch_size
    chunk_size = 500 # chunking of projection matrix columns R
    
    set_seed(seed)
    
    # Map precision to PyTorch dtype
    # Note this dtype only relevant for solving the Bayesian linear regression problem, not for computing features or eNTK.
    if precision == 'double':
        dtype = torch.float64
    elif precision == 'single':
        dtype = torch.float32
    else:
        raise ValueError(f"Invalid precision: {precision}. Must be 'single' or 'double'.")
    
    print(f"Using {precision} precision ({dtype})")
    
    obs_noise = torch.tensor(10**obs_noise_logspace, dtype=dtype, device=device)

    checkpoint_path = os.path.join(project_root, 'checkpoints/mlp_cifar10', f'mlp_cifar10_seed_{seed}.pth')
    
    # Load model from checkpoint
    model, misclassified_test_indices, K_tr_tr, K_tr_te, K_te_diag = load_model_from_checkpoint(checkpoint_path, parameterization, model_train_or_init, dtype)
    model = model.to(device)
    model.eval()
    
    # Create data loaders (no shuffling, batch size 512)
    data_dir = os.path.join(project_root, 'data')
    train_loader, test_loader = create_binary_cifar10_dataloaders(batch_size=512, data_dir=data_dir)
    
    # Create non-shuffled versions
    train_loader = torch.utils.data.DataLoader(train_loader.dataset, batch_size=512, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_loader.dataset, batch_size=512, shuffle=False)
    
    print(f"Computing random projected features with embedding_dim={embedding_dim}, proj_dist={proj_dist}")
    
    # Compute random projected features
    print("Computing features for training set...")
    start_time_train = time.time()
    features_train = projected_jacobian_features(
        model, train_loader, embedding_dim, chunk_size=chunk_size, proj_dist=proj_dist, seed=seed, device=device
    ).squeeze(1).to(dtype=dtype, device=device)
    end_time_train = time.time()
    print(f"Training features computation completed in {end_time_train - start_time_train:.2f} seconds")
    
    print("Computing features for test set...")
    start_time_test = time.time()
    features_test = projected_jacobian_features(
        model, test_loader, embedding_dim, chunk_size=chunk_size, proj_dist=proj_dist, seed=seed, device=device
    ).squeeze(1).to(dtype=dtype, device=device)
    end_time_test = time.time()
    print(f"Test features computation completed in {end_time_test - start_time_test:.2f} seconds")
    
    print(f"Features computed:")
    print(f"  Training features shape: {features_train.shape}")
    print(f"  Test features shape: {features_test.shape}")
    
    n_test = features_test.shape[0]

    # Initialize dict to collect information gains across repeats
    infogain_scores = {
        # Kernel-based information gains
        'crit1_infogain_by_crit1_scores': [],
        'crit1_approx_infogain_by_crit1_scores': [],
        'crit2_infogain_by_crit1_scores': [],
        'crit1_infogain_by_crit2_scores': [],
        'crit1_approx_infogain_by_crit2_scores': [],
        'crit2_infogain_by_crit2_scores': [],
        # Projected features information gains (crucially evaluated using kernel representation)
        'crit1_approx_proj_infogain_by_crit1_scores': [],
        'crit1_approx_proj_infogain_by_crit2_scores': []
    }

    start_time = time.time()

    for repeat_idx in range(n_repeats):
        print(f'Repeat {repeat_idx+1} of {n_repeats}')

        test_idx, misclassified_test_indices = select_test_index(n_test, misclassified_test_indices, outlier=False)
        
        # Extract the test point feature vector
        test_point = features_test[test_idx]

        # Kernel-based subset selection (using my_lib.gp functions)
        subset_indices_crit1 = greedy_optimize_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, obs_noise, subset_size)
        print(f'Greedy subset indices (crit1): {subset_indices_crit1}')
        subset_indices_crit1_approx = greedy_optimize_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, obs_noise, subset_size, var_approx=True)
        print(f'Greedy subset indices (crit1 approx): {subset_indices_crit1_approx}')
        subset_indices_crit2 = greedy_optimize_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, obs_noise, subset_size)
        print(f'Greedy subset indices (crit2): {subset_indices_crit2}')
        
        # Projected features subset selection (using my_lib.linear functions)
        subset_indices_crit1_approx_proj = greedy_optimize_obj1_ws(features_train, test_point, subset_size, obs_noise, var_approx=True)
        print(f'Greedy subset indices (crit1 approx proj): {subset_indices_crit1_approx_proj}')

        # Calculate information gains
        infogains = {
            # Kernel-based information gains
            'crit1_infogain_by_crit1': tda_mi_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1, obs_noise).item(),
            'crit1_approx_infogain_by_crit1': tda_mi_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1_approx, obs_noise).item(),
            'crit2_infogain_by_crit1': tda_mi_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit2, obs_noise).item(),
            'crit1_infogain_by_crit2': tda_mi_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1, obs_noise).item(),
            'crit1_approx_infogain_by_crit2': tda_mi_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1_approx, obs_noise).item(),
            'crit2_infogain_by_crit2': tda_mi_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit2, obs_noise).item(),
            # Evaluate projected features greedy subset using kernel representation
            'crit1_approx_proj_infogain_by_crit1': tda_mi_obj1(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1_approx_proj, obs_noise).item(),
            'crit1_approx_proj_infogain_by_crit2': tda_mi_obj2(K_tr_tr, K_tr_te, K_te_diag, test_idx, subset_indices_crit1_approx_proj, obs_noise).item(),
        }

        # Positivity check for all information gains
        for name, value in infogains.items():
            if value < 0:
                raise ValueError(f"{name} is negative: {value}")

        relative_info = infogains['crit1_approx_proj_infogain_by_crit2'] / infogains['crit2_infogain_by_crit2']
        print(f'Relative info (CRIT1-approx-proj/CRIT2): {relative_info*100:.2f}%')
        relative_info = infogains['crit1_approx_proj_infogain_by_crit1'] / infogains['crit1_infogain_by_crit1']
        print(f'Relative info (CRIT1-approx-proj/CRIT1): {relative_info*100:.2f}%')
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
    results_dir = os.path.join(results_dir, f'embed_dim_{embedding_dim}')
    results_dir = os.path.join(results_dir, proj_dist)
    
    # Create all directories if they don't exist
    os.makedirs(results_dir, exist_ok=True)
    
    filename = f"subset_size_{subset_size}_obs_noise_{obs_noise_logspace}.npz"
    filepath = os.path.join(results_dir, filename)
    
    np.savez(filepath, 
             **infogain_scores,
             obs_noise_logspace=obs_noise_logspace,
             subset_size=subset_size,
             n_repeats=n_repeats,
             parameterization=parameterization,
             model_train_or_init=model_train_or_init,
             embedding_dim=embedding_dim,
             proj_dist=proj_dist,
             seed=seed,
             precision=precision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--obs_noise_logspace', type=int, default=-1,
                        help='Observation noise variance (logspace)')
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
    parser.add_argument('--embedding_dim', type=int, default=1000,
                        help='Embedding dimension for random projections')
    parser.add_argument('--proj_dist', type=str, default='gauss',
                        choices=['gauss', 'rademacher'],
                        help='Distribution for random projections')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')
    parser.add_argument('--precision', type=str, default='double',
                        choices=['single', 'double'],
                        help='Float precision: single (float32) or double (float64)')
    
    args = parser.parse_args()
    main(**vars(args)) 