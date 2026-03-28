import os
import sys
from pathlib import Path

project_root = str(Path(__file__).parent.parent.parent)
data_dir = os.path.join(project_root, 'data')
if project_root not in sys.path:
    sys.path.insert(0, project_root)

os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Disable GPU``
import torch
torch.set_default_device('cpu')  # Set default device to CPU

import numpy as np
from matplotlib import pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.kernel_approximation import RBFSampler
import torchvision
import torchvision.transforms as transforms
import time
import argparse

# local imports
from my_lib.logistic import fit_logistic_regression_and_get_misclassified_indices
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws, tda_mi_obj1_ws, tda_mi_obj2_ws
from my_lib.train_utils import set_seed


def get_binary_mnist():
    transform_mnist = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    trainset = torchvision.datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform_mnist)
    testset = torchvision.datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform_mnist)

    # Filter for classes 4 and 9 only
    train_indices = [i for i, target in enumerate(trainset.targets) if target in [4, 9]]
    test_indices = [i for i, target in enumerate(testset.targets) if target in [4, 9]]

    # NB cannot just do trainset.data as since doesn't have transform applied
    inputs = torch.stack([trainset[i][0] for i in train_indices])
    inputs_test = torch.stack([testset[i][0] for i in test_indices])

    # Filter targets and convert to binary (0 for class 4, 1 for class 9)
    targets = torch.tensor([1 if trainset.targets[i] == 9 else 0 for i in train_indices])
    targets_test = torch.tensor([1 if testset.targets[i] == 9 else 0 for i in test_indices])

    # Convert to numpy arrays and ensure CPU
    inputs = inputs.cpu().numpy().reshape(len(inputs), -1)
    inputs_test = inputs_test.cpu().numpy().reshape(len(inputs_test), -1)
    targets = targets.cpu().numpy()
    targets_test = targets_test.cpu().numpy()

    return inputs, targets, inputs_test, targets_test


def select_test_point(features_test, targets_test, misclassified_test_indices, rng, outlier=False):
    if not outlier:
        # Randomly select an index from the test set
        test_idx = rng.integers(0, len(features_test))
        # Get the test point and its label
        test_point = features_test[test_idx]
        test_label = targets_test[test_idx]
        # Return the original misclassified_test_indices unchanged
        return test_point, test_label, misclassified_test_indices
    else:
        # Randomly select an index from the misclassified test indices
        selected_idx_in_misclassified = rng.integers(0, len(misclassified_test_indices))
        test_idx = misclassified_test_indices[selected_idx_in_misclassified]
        
        # Get the test point and its label
        test_point = features_test[test_idx]
        test_label = targets_test[test_idx]
        
        # Create new misclassified_test_indices excluding the selected index
        new_misclassified_test_indices = misclassified_test_indices.copy()
        new_misclassified_test_indices.pop(selected_idx_in_misclassified)
        
        return test_point, test_label, new_misclassified_test_indices


def main(obs_noise_logspace, test_point_outlier, subset_size, n_repeats, feature_type, seed):
    inputs, targets, inputs_test, targets_test = get_binary_mnist()
    n_train = len(inputs)

    obs_noise = 10**obs_noise_logspace

    set_seed(seed)
    rng = np.random.default_rng(seed)

    if feature_type == 'polynomial':
        poly_deg = 1
        featurizer = PolynomialFeatures(poly_deg, include_bias=True)
        features = featurizer.fit_transform(inputs)
        features_test = featurizer.transform(inputs_test)
        delta_n = 0.00145 # tuned separately
    elif feature_type == 'rff':
        rbf_sampler = RBFSampler(gamma='scale', n_components=1024, random_state=rng.integers(0, 2**32))
        features = rbf_sampler.fit_transform(inputs)
        features_test = rbf_sampler.transform(inputs_test)
        delta_n = 1e-5
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}. Must be 'polynomial' or 'rff'.")

    if test_point_outlier:
        misclassified_test_indices = fit_logistic_regression_and_get_misclassified_indices(features, targets, features_test, targets_test, delta_n, rng=rng)
        if len(misclassified_test_indices) < n_repeats:
            raise ValueError("Too few misclassified test points found. Cannot select outlier test points when majority of test points are correctly classified.")
    else:
        misclassified_test_indices = None
    
    # Convert to torch tensors
    features = torch.tensor(features, dtype=torch.float64)
    features_test = torch.tensor(features_test, dtype=torch.float64)
    targets_test = torch.tensor(targets_test)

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

        test_point, test_label, misclassified_test_indices = select_test_point(features_test, targets_test, misclassified_test_indices, rng, test_point_outlier)

        subset_indices_crit1 = greedy_optimize_obj1_ws(features, test_point, subset_size, obs_noise)
        print(f'Greedy subset indices (crit1): {subset_indices_crit1}')
        subset_indices_crit1_approx = greedy_optimize_obj1_ws(features, test_point, subset_size, obs_noise, var_approx=True)
        print(f'Greedy subset indices (crit1 approx): {subset_indices_crit1_approx}')
        subset_indices_crit2 = greedy_optimize_obj2_ws(features, test_point, subset_size, obs_noise)
        print(f'Greedy subset indices (crit2): {subset_indices_crit2}')

        # Calculate information gains
        infogains = {
            'crit1_infogain_by_crit1': tda_mi_obj1_ws(features, test_point, subset_indices_crit1, obs_noise).item(),
            'crit1_approx_infogain_by_crit1': tda_mi_obj1_ws(features, test_point, subset_indices_crit1_approx, obs_noise).item(),
            'crit2_infogain_by_crit1': tda_mi_obj1_ws(features, test_point, subset_indices_crit2, obs_noise).item(),
            'crit1_infogain_by_crit2': tda_mi_obj2_ws(features, test_point, subset_indices_crit1, obs_noise).item(),
            'crit1_approx_infogain_by_crit2': tda_mi_obj2_ws(features, test_point, subset_indices_crit1_approx, obs_noise).item(),
            'crit2_infogain_by_crit2': tda_mi_obj2_ws(features, test_point, subset_indices_crit2, obs_noise).item()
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
    if feature_type == 'rff':
        results_dir = os.path.join(results_dir, 'logistic_mnist_rff')
    else:
        results_dir = os.path.join(results_dir, 'logistic_mnist')
    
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
             feature_type=feature_type,
             seed=seed)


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
    parser.add_argument('--feature_type', type=str, default='polynomial', choices=['polynomial', 'rff'],
                        help='Feature preprocessing type: polynomial or rff')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')

    args = parser.parse_args()
    main(**vars(args))
