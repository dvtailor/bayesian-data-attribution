#!/usr/bin/env python3
"""
Script to perform subset removal counterfactual evaluation for infogain-based TDA methods.
This version is for hyperparameter tuning and evaluates delta margin instead of retraining.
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
from my_lib.models import construct_rn9, construct_mlp_fmnist
from my_lib.train_utils import create_loaders, train, set_seed
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization, KthLogitModelOutput
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws
from my_lib.nn import convert_to_ntk

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Global configuration
EMBEDDING_DIM = 4096  # Projection dimension used consistently across methods
NTK_PARAMETERIZATION = True  # Enable NTK parameterization


# --------------------------------------------------------------------------- #
#  Helpers to use same init in retraining w/ dataset ablations
# --------------------------------------------------------------------------- #
@torch.no_grad()
def capture_init_state(model: torch.nn.Module) -> dict:
    """
    Returns a CPU, detached, cloned copy of the model's state_dict.
    Safe to reuse across many .load_state_dict() calls.
    """
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

@torch.no_grad()
def reset_model_to_init(model: torch.nn.Module, init_state: dict):
    """
    Loads the given init state into `model`.
    Uses strict=True so you catch shape/arch drift immediately.
    """
    model.load_state_dict(init_state, strict=True)
    model.zero_grad(set_to_none=True)


# --------------------------------------------------------------------------- #
#  Helper to compute logit margins
# --------------------------------------------------------------------------- #
def compute_logit_margins(logits, labels):
    """
    Compute logit margins for a batch.
    
    Args:
        logits: torch.Tensor of shape (batch_size, num_classes)
        labels: torch.Tensor of shape (batch_size,)
    
    Returns:
        margins: torch.Tensor of shape (batch_size,)
    """
    batch_size, num_classes = logits.shape
    
    # Get logits for true classes
    true_class_logits = logits[torch.arange(batch_size), labels]
    
    # Create mask to exclude true class logits
    mask = torch.ones_like(logits, dtype=torch.bool)
    mask[torch.arange(batch_size), labels] = False
    
    # Get max logit from non-true classes
    masked_logits = logits.clone()
    masked_logits[~mask] = float('-inf')  # Set true class logits to -inf
    max_other_logits = masked_logits.max(dim=1)[0]
    
    # Compute margins
    margins = true_class_logits - max_other_logits
    
    return margins


# --------------------------------------------------------------------------- #
#  Helper to get subset removal indices
# --------------------------------------------------------------------------- #
def get_subset_removal_indices(dataset, tda_method, idx_test, subset_size, seed, model, data_path, proj_max_batch_size, temp_save_dir, obs_noise, test_label, same_class_selection):
    """
    Get indices for subset removal based on TDA method.
    
    Args:
        dataset (str): Dataset name ('cifar10' or 'fmnist')
        tda_method (str): The TDA method ('infogain', 'infogain_approx', 'infoloss')
        idx_test (int): Test example index
        subset_size (int): Number of indices to return
        seed (int): Random seed
        model (torch.nn.Module): Trained model
        data_path (str): Path to dataset
        proj_max_batch_size (int): Maximum batch size for TRAK projection
        temp_save_dir (str): Temporary directory for saving intermediate files
        obs_noise (float): Starting observation noise for info-gain methods
        test_label (int): Test example's class label (required for same class selection)
        same_class_selection (bool): Flag for same class selection logic
    
    Returns:
        tuple: (list of train indices to remove, final observation noise used)
    """
    if tda_method not in ['infogain', 'infogain_approx', 'infoloss']:
        raise ValueError(f"Unsupported TDA method: {tda_method}")
        
    # Extract same-class indices if needed
    same_class_indices = None
    if same_class_selection:
        print(f"Finding training examples with same class as test example {idx_test} (class {test_label})...")
        
        # Create dataloaders to get training data
        loaders = create_loaders(dataset,
            data_path=data_path,
            augment=False,  # No augmentation
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        loader_train = loaders['train']
        
        # Find all training examples with the same class
        
        # For fmnist, we need to iterate over the loader since it's a Subset
        if dataset == "fmnist":
            targets = []
            for _, labels in loader_train:
                targets.extend(labels.tolist())
            targets = torch.tensor(targets)
        else:
            train_dataset = loader_train.dataset
            # Direct access to CIFAR10 dataset targets
            targets = torch.tensor(train_dataset.targets)
        
        same_class_indices = torch.where(targets == test_label)[0].tolist()
        
        print(f"Found {len(same_class_indices)} training examples with class {test_label}")
        
        # Check if we have enough examples of the same class
        if len(same_class_indices) < subset_size:
            raise ValueError(f"Not enough examples of class {test_label}: found {len(same_class_indices)}, need {subset_size}")
        
    print(f"Computing {tda_method} scores for test example {idx_test}...")
    
    # Fixed parameters for Info-Gain methods
    embedding_dim = EMBEDDING_DIM  # TRAK projection dimension
    
    # Get test label to determine which logit to compute features for
    batch_size = 128
    loaders = create_loaders(dataset,
        data_path=data_path,
        batch_size=batch_size,
        augment=False,  # No augmentation
        eval_idx=idx_test,  # Only evaluate this specific test example
        drop_last_train=False,
        shuffle_train=False,
        seed=seed
    )
    
    loader_train = loaders['train']
    loader_target = loaders['test_hyperparam']  # Use test_hyperparam instead of test
    
    # Get the test label
    test_label = None
    for _, labels in loader_target:
        test_label = labels[0].item()  # Get the first (and only) label
        break
    if test_label is None:
        raise ValueError("Could not determine test label")
    
    print(f"Test example {idx_test} has label {test_label}")
    
    # Set up temporary directory for TRAK intermediate files
    ntk_suffix = "_ntk" if NTK_PARAMETERIZATION else ""
    # Generate unique hash based on all relevant parameters to avoid path clashes
    hash_input = f"{tda_method}_{idx_test}_{subset_size}_{seed}_{obs_noise}{ntk_suffix}"
    unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]  # Use first 16 chars for brevity
    save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
    print(f"Generated unique save directory: {save_dir} (hash from: {hash_input})")
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    
    # Apply NTK parameterization if enabled for info-gain methods
    if NTK_PARAMETERIZATION:
        print("Applying NTK parameterization for info-gain method...")
        if dataset == "fmnist":
            model = convert_to_ntk(model, std_w=math.sqrt(2), std_b=1.0)
        else:
            model = convert_to_ntk(model, std_w=1.0, std_b=1.0)
    
    # Ensure model is in eval mode and float32 precision
    model.eval()
    model.float()
    
    # Set up the TRAKer class for computing projected jacobian features
    # for the specific logit corresponding to the test label
    print(f"Computing TRAK projected jacobian features for logit {test_label} with embedding_dim={EMBEDDING_DIM}")
    
    traker = TRAKer(
        model=model,
        task=KthLogitModelOutput(k=test_label),  # Only compute for test label logit
        save_dir=save_dir,
        proj_dim=embedding_dim,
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
    print(f"Training features dtype: {features_train.dtype}")
    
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
    print(f"Test features dtype: {features_test.dtype}")
    
    # Get test feature (should be single test point)
    test_feature = features_test[0]  # Shape: [embedding_dim]
    
    print(f"Test feature shape: {test_feature.shape}")
    
    # Helper function to retry with increasing observation noise
    def retry_greedy_optimization(func, features_train, test_feature, subset_size, start_obs_noise, **kwargs):
        """
        Retry greedy optimization with increasing observation noise to handle Cholesky decomposition errors.
        Starts with start_obs_noise and increases by factor of 10 until 1e6, then gives up.
        
        Args:
            func: The greedy optimization function to call
            features_train: Training features tensor
            test_feature: Test feature tensor  
            subset_size: Subset size
            start_obs_noise: Starting observation noise value
            **kwargs: Additional arguments (e.g., var_approx for greedy_optimize_obj1_ws)
        """
        # Generate obs_noise values starting from start_obs_noise
        current_noise = start_obs_noise
        obs_noise_values = []
        while current_noise <= 1e9:
            obs_noise_values.append(current_noise)
            current_noise *= 10
        
        for obs_noise_val in obs_noise_values:
            try:
                # Convert observation noise to tensor
                obs_noise_tensor = torch.tensor(obs_noise_val, dtype=torch.float32, device=features_train.device)
                print(f"Trying with observation noise: {obs_noise_val}")
                
                result = func(features_train, test_feature, subset_size, obs_noise_tensor, **kwargs)
                print(f"Success with observation noise: {obs_noise_val}")
                return result, obs_noise_val  # Return both result and successful obs_noise
                
            except torch._C._LinAlgError as e:
                if "not positive-definite" in str(e):
                    print(f"Cholesky error with obs_noise={obs_noise_val}: {str(e)}")
                    if obs_noise_val == obs_noise_values[-1]:  # Last attempt
                        print("All observation noise values failed. Giving up.")
                        raise RuntimeError(f"Could not complete Cholesky decomposition even with maximum observation noise (1e6). Original error: {str(e)}")
                    continue
                else:
                    # Re-raise if it's a different kind of LinAlgError
                    raise
            except Exception as e:
                # Re-raise any other exceptions
                raise
        
        # Should never reach here, but just in case
        raise RuntimeError("Unexpected error in retry mechanism")
    
    # Apply the appropriate attribution method with retry mechanism
    if tda_method == 'infogain':
        kwargs = {'var_approx': False}
        if same_class_selection:
            kwargs['indices_subset'] = same_class_indices
            print(f"Restricting infogain selection to {len(same_class_indices)} same-class examples (class {test_label})")
        attributed_indices, final_obs_noise = retry_greedy_optimization(
            greedy_optimize_obj1_ws,
            features_train, 
            test_feature, 
            subset_size,
            obs_noise,
            **kwargs
        )
    elif tda_method == 'infogain_approx':
        kwargs = {'var_approx': True}
        if same_class_selection:
            kwargs['indices_subset'] = same_class_indices
            print(f"Restricting infogain_approx selection to {len(same_class_indices)} same-class examples (class {test_label})")
        attributed_indices, final_obs_noise = retry_greedy_optimization(
            greedy_optimize_obj1_ws,
            features_train, 
            test_feature, 
            subset_size,
            obs_noise,
            **kwargs
        )
    elif tda_method == 'infoloss':
        kwargs = {}
        if same_class_selection:
            kwargs['indices_subset'] = same_class_indices
            print(f"Restricting infoloss selection to {len(same_class_indices)} same-class examples (class {test_label})")
        attributed_indices, final_obs_noise = retry_greedy_optimization(
            greedy_optimize_obj2_ws,
            features_train, 
            test_feature, 
            subset_size,
            obs_noise,
            **kwargs
        )
    
    # Clean up temporary directory
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    
    print(f"Selected {len(attributed_indices)} training examples using {tda_method}")
    
    return attributed_indices, final_obs_noise


# --------------------------------------------------------------------------- #
#  Export results function
# --------------------------------------------------------------------------- #
def export_results(dataset, result_dict, same_class_selection=False):
    """
    Export results dictionary to JSONL file.
    
    Args:
        dataset (str): Dataset name to include in filename
        result_dict (dict): Dictionary containing all results to export
        same_class_selection (bool): Flag to determine output filename
    """
    # Create results directory if it doesn't exist
    results_dir = os.path.join(project_root, 'results_tda')
    os.makedirs(results_dir, exist_ok=True)
    
    # Determine filename based on same_class_selection flag and dataset
    if same_class_selection:
        filename = f'hyperparam_{dataset}_tda_cls.jsonl'
    else:
        filename = f'hyperparam_{dataset}_tda.jsonl'
    
    # Export to JSONL file
    results_file = os.path.join(results_dir, filename)
    with open(results_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result_dict) + '\n')
    
    print(f"\nResults exported to: {results_file}")
    print(f"Run ID: {result_dict.get('run_id', 'unknown')}")


# --------------------------------------------------------------------------- #
#  Main function
# --------------------------------------------------------------------------- #
def main(dataset, seed, tda_method, idx_query, subset_size, proj_max_batch_size, temp_save_dir, obs_noise, same_class_selection):
    
    print(f"Starting {dataset.upper()} TDA hyperparameter tuning with:")
    print(f"  Dataset: {dataset}")
    print(f"  Seed: {seed}")
    print(f"  TDA method: {tda_method}")
    print(f"  Query index rank: {idx_query}")
    print(f"  Subset size: {subset_size}")
    print(f"  Projection max batch size: {proj_max_batch_size}")
    print(f"  NTK parameterization: {NTK_PARAMETERIZATION}")
    print(f"  Observation noise: {obs_noise}")
    print(f"  Same class selection: {same_class_selection}")
    
    # Set seed
    set_seed(seed, deterministic=True)
    print(f"Random seed set to {seed}")
    
    # Step 1: Train model on dataset
    print("\n" + "="*50)
    if dataset == "cifar10":
        print("STEP 1: Training ResNet9 on CIFAR-10")
        batch_size = 512
        epochs = 24
    else:
        print("STEP 1: Training MLP on Fashion-MNIST")
        batch_size = 64
        epochs = 20
    
    # Create data loaders for initial training
    data_path = os.path.join(project_root, 'data')
    loaders = create_loaders(dataset,
        data_path=data_path,
        batch_size=batch_size,
        seed=seed,
        num_epochs=epochs
    )
    
    # Construct and train model
    if dataset == "cifar10":
        model = construct_rn9()
        model = model.to(memory_format=torch.channels_last).to(device)
    else:
        model = construct_mlp_fmnist()
        model = model.to(device)
    
    init_state = capture_init_state(model)
    
    print("Training model...")
    model = train(dataset, model, loaders['train'], epochs=epochs)
    print("Initial training completed!")
    
    # Step 2: Compute logit margins and select test example
    print("\n" + "="*50)
    print("STEP 2: Computing logit margins and selecting test example")
    print("="*50)
    
    model.eval()
    model.float()  # Ensure float32 precision
    
    test_loader = loaders['test_hyperparam']  # Use test_hyperparam instead of test
    
    # Compute logit margins for all test examples
    all_margins = []
    all_labels = []
    all_predictions = []
    
    print("Computing logit margins...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Processing test batches", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            predictions = logits.argmax(dim=1)
            margins = compute_logit_margins(logits, labels)
            
            all_margins.append(margins.cpu())
            all_labels.append(labels.cpu())
            all_predictions.append(predictions.cpu())
    
    # Concatenate all results
    all_margins = torch.cat(all_margins, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    all_predictions = torch.cat(all_predictions, dim=0).numpy()
    
    # Compute and print test accuracy
    test_accuracy = (all_predictions == all_labels).mean()
    print(f"Test hyperparam accuracy: {test_accuracy*100:.2f}%")
    
    # Filter test examples with logit margin exceeding threshold
    margin_threshold = 0.
    high_margin_mask = all_margins > margin_threshold
    high_margin_indices = np.where(high_margin_mask)[0]
    
    print(f"Found {len(high_margin_indices)} test examples with margin > {margin_threshold}")
    
    # Check if we have enough high-margin examples
    if len(high_margin_indices) < idx_query + 1:
        raise ValueError(f"Not enough high-margin examples: found {len(high_margin_indices)}, need at least {idx_query + 1}")
    
    # Shuffle the high-margin indices
    np.random.shuffle(high_margin_indices)
    
    # Select the test example at rank idx_query from shuffled high-margin examples
    idx_test = high_margin_indices[idx_query]
    selected_margin_before = all_margins[idx_test]
    selected_class = all_labels[idx_test]
    
    # Class names for different datasets
    if dataset == "cifar10":
        class_names = [
            'airplane', 'automobile', 'bird', 'cat', 'deer', 
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
    elif dataset == "fmnist":
        class_names = [
            'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
        ]
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    
    print(f"\nSelected test example:")
    print(f"  Test index: {idx_test}")
    print(f"  Class: {selected_class} ({class_names[selected_class]})")
    print(f"  Original logit margin: {selected_margin_before:.4f}")
    print(f"  Rank (idx_query): {idx_query}")
    
    # Step 3: Get subset removal indices
    print("\n" + "="*50)
    print("STEP 3: Getting subset removal indices")
    print("="*50)
    
    subset_removal_indices, final_obs_noise = get_subset_removal_indices(
        dataset, tda_method, idx_test, subset_size, seed, model, data_path, 
        proj_max_batch_size, temp_save_dir, obs_noise, selected_class, same_class_selection
    )
    
    print(f"Generated {len(subset_removal_indices)} indices for subset removal using {tda_method} method")
    
    # Step 4: Retrain with subset removed and compute delta margin
    print(f"\nRetraining with subset size {subset_size} removed...")
    
    # Create new data loaders excluding these indices and targeting our test example
    loaders_subset = create_loaders(dataset,
        data_path=data_path,
        batch_size=batch_size,
        train_examples_remove=subset_removal_indices,
        eval_idx=idx_test,
        seed=seed,
        num_epochs=epochs
    )
    
    # Create and train new model
    if dataset == "cifar10":
        model_subset = construct_rn9()
        model_subset = model_subset.to(memory_format=torch.channels_last).to(device)
    else:
        model_subset = construct_mlp_fmnist()
        model_subset = model_subset.to(device)
    
    reset_model_to_init(model_subset, init_state)
    model_subset = train(dataset, model_subset, loaders_subset['train'], epochs=epochs)
    
    # Test on the selected test example using the single-example test loader
    model_subset.eval()
    
    margin_after = None
    with torch.no_grad():
        # The test loader now contains only our target test example
        for test_image, test_label in loaders_subset['test_hyperparam']:  # Use test_hyperparam
            test_image = test_image.to(device, non_blocking=True)
            test_label = test_label.to(device, non_blocking=True)
            # Predict with the retrained model
            with autocast(device):
                logits = model_subset(test_image)
                prediction = logits.argmax(1).item()
                
            # Compute logit margin
            margin_after = compute_logit_margins(logits, test_label).item()
                
            true_label = test_label.item()
            is_correct = (prediction == true_label)
            
            print(f"  Prediction after removal: {prediction} ({class_names[prediction]})")
            print(f"  True label: {true_label} ({class_names[true_label]})")
            print(f"  Correct classification: {is_correct}")
            print(f"  Logit margin after removal: {margin_after:.4f}")
            break
    
    # Compute delta margin
    delta_margin = float(selected_margin_before - margin_after)
    print(f"  Delta margin (before - after): {delta_margin:.4f}")
    
    # Export results
    run_id = f"tda={tda_method}|obs_noise={obs_noise}|idx={idx_query}"
    result_dict = {
        "run_id": run_id,
        "seed": seed,
        "tda_method": tda_method,
        "idx_query": idx_query,
        "subset_size": subset_size,
        "delta_margin": delta_margin,
        "obs_noise": obs_noise,
        "ntk_parameterization": NTK_PARAMETERIZATION,
        "proj_dim": EMBEDDING_DIM
    }
    
    export_results(dataset, result_dict, same_class_selection)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TDA hyperparameter tuning with delta margin evaluation for CIFAR-10 and Fashion-MNIST")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "fmnist"],
                        help="Dataset to use (default: cifar10)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--tda_method", type=str, default='infoloss', choices=['infogain', 'infogain_approx', 'infoloss'], 
                        help="TDA method to use")
    parser.add_argument("--idx_query", type=int, default=0, 
                        help="Query index rank (selects idx_query-th correctly classified test example)")
    parser.add_argument("--subset_size", type=int, default=500,
                        help="Size of subset to remove")
    parser.add_argument("--proj_max_batch_size", type=int, default=32, choices=[16, 32],
                        help="Maximum batch size for TRAK projection (default: 32)")
    parser.add_argument("--temp_save_dir", type=str, default="/home/dharmesh/scratch/",
                        help="Temporary directory for saving intermediate files (default: /home/dharmesh/scratch/)")
    parser.add_argument("--obs_noise", type=float, default=1e-6,
                        help="Starting observation noise for info-gain methods (default: 1e-6)")
    parser.add_argument("--same_class_selection", action="store_true", default=False,
                        help="Boolean flag for same class selection (default: False)")
    
    args = parser.parse_args()
    main(**vars(args))
