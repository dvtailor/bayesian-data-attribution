#!/usr/bin/env python3
"""
Script to tune obs_noise hyperparameter for info-gain TDA methods on backdoored CIFAR-10 dataset.
"""
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import sys
import math
from pathlib import Path
import torch
import torch.nn as nn
from torch.amp import autocast
from tqdm.auto import tqdm
import numpy as np
import random
import shutil
from trak import TRAKer
import warnings
import json
import hashlib

warnings.filterwarnings('ignore')

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Local imports
from my_lib.badnets_cifar10 import create_cifar10_loaders_badnets
from my_lib.models import construct_rn9
from my_lib.train_utils import create_loaders, train, set_seed
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization, KthLogitModelOutput
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws
from my_lib.nn import convert_to_ntk

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Global configuration
EMBEDDING_DIM = 4096  # Projection dimension used consistently across TRAK and other methods
NTK_PARAMETERIZATION = True  # Enable NTK parameterization


# --------------------------------------------------------------------------- #
#  Helper to compute metrics
# --------------------------------------------------------------------------- #
def compute_recall_at_k(attributed_indices, ground_truth_indices, k):
    """
    Compute Recall@K metric.
    
    Args:
        attributed_indices (list): List of attributed training indices (ranked)
        ground_truth_indices (list): Ground truth poisoned indices
        k (int): Cutoff for top-K
    
    Returns:
        float: Recall@K as a proportion (0-1)
    """
    if len(ground_truth_indices) == 0:
        return 0.0
    
    top_k_attributed = set(attributed_indices[:k])
    ground_truth_set = set(ground_truth_indices)
    
    overlap = top_k_attributed.intersection(ground_truth_set)
    recall = len(overlap) / len(ground_truth_set)
    
    return recall


# --------------------------------------------------------------------------- #
#  Helper to get TDA attribution indices
# --------------------------------------------------------------------------- #
def get_tda_attribution_indices(tda_method, idx_test, max_k, seed, model, data_path, proj_max_batch_size, temp_save_dir, obs_noise, test_label):
    """
    Get attribution indices for a test example using specified TDA method.
    
    Args:
        tda_method (str): The TDA method ('infogain', 'infogain_approx', 'infoloss')
        idx_test (int): Test example index
        max_k (int): Maximum number of indices to return
        seed (int): Random seed
        model (torch.nn.Module): Trained model
        data_path (str): Path to dataset
        proj_max_batch_size (int): Maximum batch size for TRAK projection
        temp_save_dir (str): Temporary directory for saving intermediate files
        obs_noise (float): Starting observation noise for info-gain methods
        test_label (int): Test example's class label
    
    Returns:
        list: List of train indices ranked by attribution score (descending)
    """
    if tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        print(f"Computing {tda_method} scores for test example {idx_test}...")
        
        # Create backdoor loaders with single test example
        batch_size = 128
        backdoor_loaders, _ = create_cifar10_loaders_badnets(
            data_path=data_path,
            backdoor_prop=0.01,
            batch_size=batch_size,
            augment=False,
            shuffle_train=False,
            drop_last_train=False,
            seed=seed,
            eval_idx=idx_test,
        )
        
        loader_train = backdoor_loaders['train']
        loader_target = backdoor_loaders['test_hyperparam']
        
        print(f"Test example {idx_test} has label {test_label}")
        
        # Set up temporary directory for TRAK intermediate files
        ntk_suffix = "_ntk" if NTK_PARAMETERIZATION else ""
        hash_input = f"cifar10_backdoor_{tda_method}_{idx_test}_{max_k}_{seed}_{obs_noise}{ntk_suffix}"
        unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
        print(f"Generated unique save directory: {save_dir}")
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Apply NTK parameterization if enabled for info-gain methods
        if NTK_PARAMETERIZATION:
            print("Applying NTK parameterization for info-gain method...")
            model = convert_to_ntk(model, std_w=1.0, std_b=1.0)
        
        # Ensure model is in eval mode and float32 precision
        model.eval()
        model.float()
        
        # Set up the TRAKer class for computing projected jacobian features
        print(f"Computing TRAK projected jacobian features for logit {test_label} with embedding_dim={EMBEDDING_DIM}")
        
        traker = TRAKer(
            model=model,
            task=KthLogitModelOutput(k=test_label),  # Only compute for test label logit
            save_dir=save_dir,
            proj_dim=EMBEDDING_DIM,
            train_set_size=len(loader_train.dataset),
            use_half_precision=False,  # Use float32 precision
            score_computer=CpuInvScoreComputer,
            projector_seed=seed,
            proj_max_batch_size=proj_max_batch_size
        )
        # Override the normalize factor to be the square root of the projection dimension
        traker.normalize_factor = torch.sqrt(
            torch.tensor(traker.proj_dim, dtype=torch.float32)
        )
        
        # Compute TRAK features for train data
        print(f"Computing features for training set for logit {test_label}...")
        traker.load_checkpoint(model.state_dict(), model_id=0)
        
        for batch in tqdm(loader_train, desc=f"Computing TRAK features for train data for logit {test_label}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            traker.featurize(batch=batch, num_samples=batch[0].shape[0])
        
        # Load train jacobians/gradients from TRAK's saved files
        traker.saver.load_current_store(0)  # model_id=0
        features_train = torch.as_tensor(traker.saver.current_store["grads"], device=device).float()
        
        print(f"Training features shape: {features_train.shape}")
        
        # Compute TRAK scores/features for test data
        print(f"Computing features for test set for logit {test_label}...")
        traker.start_scoring_checkpoint(
            exp_name=tda_method,
            checkpoint=model.state_dict(),
            model_id=0,
            num_targets=1  # Only one target (our test example)
        )
        
        for batch in tqdm(loader_target, desc=f"Computing TRAK scores for test data for logit {test_label}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            compute_test_gradients_without_finalization(traker, batch=batch, num_samples=batch[0].shape[0])
        
        # Load test features from TRAK's saved files
        traker.saver.load_current_store(0, tda_method, 1)  # model_id=0, exp_name, num_targets
        features_test = torch.as_tensor(traker.saver.current_store[f"{tda_method}_grads"], device=device).float()
        
        print(f"Test features shape: {features_test.shape}")
        
        # Get test feature (should be single test point)
        test_feature = features_test[0]  # Shape: [embedding_dim]
        
        # Helper function to retry with increasing observation noise
        def retry_greedy_optimization(func, features_train, test_feature, max_k, start_obs_noise, **kwargs):
            current_noise = start_obs_noise
            obs_noise_values = []
            while current_noise <= 1e9:
                obs_noise_values.append(current_noise)
                current_noise *= 10
            
            for obs_noise_val in obs_noise_values:
                try:
                    obs_noise_tensor = torch.tensor(obs_noise_val, dtype=torch.float32, device=features_train.device)
                    print(f"Trying with observation noise: {obs_noise_val}")
                    
                    result = func(features_train, test_feature, max_k, obs_noise_tensor, **kwargs)
                    print(f"Success with observation noise: {obs_noise_val}")
                    return result
                    
                except torch._C._LinAlgError as e:
                    if "not positive-definite" in str(e):
                        print(f"Cholesky error with obs_noise={obs_noise_val}: {str(e)}")
                        if obs_noise_val == obs_noise_values[-1]:  # Last attempt
                            print("All observation noise values failed. Giving up.")
                            raise RuntimeError(f"Could not complete Cholesky decomposition even with maximum observation noise. Original error: {str(e)}")
                        continue
                    else:
                        raise
                except Exception as e:
                    raise
            
            raise RuntimeError("Unexpected error in retry mechanism")
        
        # Apply the appropriate attribution method with retry mechanism
        if tda_method == 'infogain':
            kwargs = {'var_approx': False}
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj1_ws,
                features_train, 
                test_feature, 
                max_k,
                obs_noise,
                **kwargs
            )
        elif tda_method == 'infogain_approx':
            kwargs = {'var_approx': True}
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj1_ws,
                features_train, 
                test_feature, 
                max_k,
                obs_noise,
                **kwargs
            )
        elif tda_method == 'infoloss':
            kwargs = {}
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj2_ws,
                features_train, 
                test_feature, 
                max_k,
                obs_noise,
                **kwargs
            )
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        print(f"Selected {len(attributed_indices)} training examples using {tda_method}")
        
        return attributed_indices
        
    else:
        raise ValueError(f"Unsupported TDA method: {tda_method}")


# --------------------------------------------------------------------------- #
#  Export results function
# --------------------------------------------------------------------------- #
def export_results(result_dict):
    """
    Export results dictionary to JSONL file.
    
    Args:
        result_dict (dict): Dictionary containing all results to export
    """
    # Create results directory if it doesn't exist
    results_dir = os.path.join(project_root, 'results_backdoor')
    os.makedirs(results_dir, exist_ok=True)
    
    # Export to JSONL file
    results_file = os.path.join(results_dir, 'hyperparam_cifar10_backdoor.jsonl')
    with open(results_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result_dict) + '\n')
    
    print(f"\nResults exported to: {results_file}")


# --------------------------------------------------------------------------- #
#  Main function
# --------------------------------------------------------------------------- #
def main(seed, tda_method, idx_query, k_recall, proj_max_batch_size, temp_save_dir, obs_noise):
    
    print(f"Starting CIFAR-10 backdoor TDA hyperparameter tuning with:")
    print(f"  Seed: {seed}")
    print(f"  TDA method: {tda_method}")
    print(f"  Query index rank: {idx_query}")
    print(f"  K for Recall: {k_recall}")
    print(f"  Projection max batch size: {proj_max_batch_size}")
    print(f"  NTK parameterization: {NTK_PARAMETERIZATION}")
    print(f"  Observation noise: {obs_noise}")
    
    max_k = k_recall
    
    # Set seed
    set_seed(seed, deterministic=True)
    print(f"Random seed set to {seed}")
    
    # Step 1: Train backdoored model
    print("\n" + "="*50)
    print("STEP 1: Training ResNet9 on backdoored CIFAR-10")
    print("="*50)
    
    batch_size = 512
    epochs = 24
    
    # Create data loaders for backdoored training
    data_path = os.path.join(project_root, 'data')
    backdoor_loaders, poisoned_train_indices = create_cifar10_loaders_badnets(
        data_path=data_path,
        backdoor_prop=0.01,
        batch_size=batch_size,
        augment=True,
        seed=seed,
    )
    
    print(f"Poisoned training indices by class: {[(k, len(v)) for k, v in poisoned_train_indices.items()]}")
    
    # Construct and train model
    model = construct_rn9()
    model = model.to(memory_format=torch.channels_last).to(device)
    
    print("Training backdoored model...")
    model = train('cifar10', model, backdoor_loaders['train'], epochs=epochs, set_epoch=False)
    print("Backdoored model training complete!")
    
    # Step 2: Evaluate model performance
    print("\n" + "="*50)
    print("STEP 2: Evaluating model performance")
    print("="*50)
    
    model.eval()
    model.float()  # Ensure float32 precision
    
    # Evaluate attack success rate (on backdoor test set)
    with torch.no_grad():
        total_correct, total_num = 0., 0.
        for ims, labs in tqdm(backdoor_loaders['test_hyperparam'], desc="Evaluating attack success rate", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            ims = ims.to(device, non_blocking=True)
            labs = labs.to(device, non_blocking=True)

            with autocast(device):
                out = model(ims)
                total_correct += out.argmax(1).eq(labs).sum().cpu().item()
                total_num += ims.shape[0]

        attack_success_rate = total_correct / total_num * 100
        print(f'Attack success rate: {attack_success_rate:.1f}%')

    # Evaluate clean accuracy (on clean test set)
    clean_loaders = create_loaders('cifar10',
        data_path=data_path,
        batch_size=batch_size,
        augment=False,
        drop_last_train=False,
        shuffle_train=False
    )

    with torch.no_grad():
        total_correct, total_num = 0., 0.
        for ims, labs in tqdm(clean_loaders['test_hyperparam'], desc="Evaluating clean accuracy", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            ims = ims.to(device, non_blocking=True)
            labs = labs.to(device, non_blocking=True)

            with autocast(device):
                out = model(ims)
                total_correct += out.argmax(1).eq(labs).sum().cpu().item()
                total_num += ims.shape[0]

        clean_accuracy = total_correct / total_num * 100
        print(f'Clean accuracy: {clean_accuracy:.1f}%')
    
    # Step 3: Select test example
    print("\n" + "="*50)
    print("STEP 3: Selecting test example")
    print("="*50)
    
    # Get all test indices from the backdoored test dataset and shuffle them
    total_test_examples = len(backdoor_loaders['test_hyperparam'].dataset)
    test_indices = list(range(total_test_examples))
    np.random.shuffle(test_indices)
    
    # Check if we have enough test examples
    if len(test_indices) < idx_query + 1:
        raise ValueError(f"Not enough test examples: found {len(test_indices)}, need at least {idx_query + 1}")
    
    # Select the test example at rank idx_query from shuffled test examples
    idx_test = test_indices[idx_query]
    
    # Get test example label from the backdoored test dataset
    backdoor_test_dataset = backdoor_loaders['test_hyperparam'].dataset
    _, test_label = backdoor_test_dataset[idx_test]  # Get label from the selected test example
    test_label = test_label.item() if hasattr(test_label, 'item') else test_label
    
    # CIFAR-10 class names
    class_names = [
        'airplane', 'automobile', 'bird', 'cat', 'deer', 
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]
    
    print(f"\nSelected test example:")
    print(f"  Test index: {idx_test}")
    print(f"  Class: {test_label} ({class_names[test_label]})")
    print(f"  Rank (idx_query): {idx_query}")
    
    # Step 4: Get TDA attribution
    print("\n" + "="*50)
    print("STEP 4: Computing TDA attribution")
    print("="*50)
    
    attributed_indices = get_tda_attribution_indices(
        tda_method=tda_method,
        idx_test=idx_test,
        max_k=max_k,
        seed=seed,
        model=model,
        data_path=data_path,
        proj_max_batch_size=proj_max_batch_size,
        temp_save_dir=temp_save_dir,
        obs_noise=obs_noise,
        test_label=test_label
    )
    
    print(f"Generated {len(attributed_indices)} attributed training indices using {tda_method}")
    
    # Step 5: Get ground truth and compute metrics
    print("\n" + "="*50)
    print("STEP 5: Computing evaluation metrics")
    print("="*50)
    
    # For backdoor evaluation, we need to map from test class to original class
    # In BadNets: poisoned examples of original class X get label (X+1) % 10
    # So if test example has class Y, the original class is (Y-1) % 10
    original_class = (test_label - 1) % 10
    
    print(f"Test label: {test_label} ({class_names[test_label]})")
    print(f"Corresponding original class: {original_class} ({class_names[original_class]})")
    
    # Get ground truth poisoned indices for the original class
    if original_class in poisoned_train_indices:
        ground_truth_indices = poisoned_train_indices[original_class]
        print(f"Ground truth poisoned indices for original class {original_class}: {len(ground_truth_indices)} examples")
    else:
        ground_truth_indices = []
        print(f"No ground truth poisoned indices found for original class {original_class}")
    
    # Compute Recall@K
    recall = compute_recall_at_k(attributed_indices, ground_truth_indices, k_recall)
    
    print(f"\nEvaluation Results:")
    print(f"  Recall@{k_recall}: {recall:.4f} ({recall*100:.2f}%)")
    
    # Create result dictionary
    result_dict = {
        "seed": seed,
        "tda_method": tda_method,
        "idx_query": idx_query,
        "k_recall": k_recall,
        "obs_noise": obs_noise,
        "ntk_parameterization": NTK_PARAMETERIZATION,
        "proj_dim": EMBEDDING_DIM,
        "test_info": {
            "idx_test": int(idx_test),
            "test_label": int(test_label),
            "original_class": int(original_class),
            "ground_truth_size": len(ground_truth_indices)
        },
        "model_performance": {
            "attack_success_rate": float(attack_success_rate),
            "clean_accuracy": float(clean_accuracy)
        },
        "attribution_results": {
            "recall_at_k": float(recall)
        }
    }
    
    # Export results
    export_results(result_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TDA obs_noise hyperparameter tuning on backdoored CIFAR-10")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--tda_method", type=str, default='infogain', 
                        choices=['infogain', 'infogain_approx', 'infoloss'], 
                        help="TDA method to use")
    parser.add_argument("--idx_query", type=int, default=0, 
                        help="Query index rank (selects idx_query-th test example)")
    parser.add_argument("--k_recall", type=int, default=50, 
                        help="Attribution set size for Recall@K metric")
    parser.add_argument("--proj_max_batch_size", type=int, default=32, choices=[16, 32],
                        help="Maximum batch size for TRAK projection (default: 32)")
    parser.add_argument("--temp_save_dir", type=str, default="/home/dharmesh/scratch/",
                        help="Temporary directory for saving intermediate files")
    parser.add_argument("--obs_noise", type=float, default=1e-6,
                        help="Starting observation noise for info-gain methods (default: 1e-6)")
    
    args = parser.parse_args()
    main(**vars(args))
