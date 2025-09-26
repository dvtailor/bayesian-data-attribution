#!/usr/bin/env python3
"""
Script to perform subset removal counterfactual evaluation for a given training data attribution (TDA) method.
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
from kronfluence.analyzer import Analyzer, prepare_model
from kronfluence.arguments import ScoreArguments
from kronfluence.utils.dataset import DataLoaderKwargs

warnings.filterwarnings('ignore')

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Local imports
from my_lib.models import construct_rn9, construct_mlp_fmnist
from my_lib.train_utils import create_loaders, train, set_seed
from my_lib.trak_extensions import finalize_scores_noQ, CpuInvScoreComputer, compute_test_gradients_without_finalization, KthLogitModelOutput
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws
from my_lib.nn import convert_to_ntk
from my_lib.kroninfluence_utils import ClassificationTask
from my_lib.repsim import compute_repsim_scores
from my_lib.tracin import compute_tracin_final_scores_with_margin

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Global configuration
EMBEDDING_DIM = 4096 #8192  # Projection dimension used consistently across TRAK and other methods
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
def get_subset_removal_indices(dataset, tda_method, idx_test, max_subset_size, seed, model, data_path, proj_max_batch_size, temp_save_dir, obs_noise, kroninfluence_train_batch_size, test_label, same_class_selection):
    """
    Get indices for subset removal based on TDA method.
    
    Args:
        dataset (str): Dataset name ('cifar10' or 'fmnist')
        tda_method (str): The TDA method ('random', 'random_cls', 'trak', etc.)
        idx_test (int): Test example index
        max_subset_size (int): Maximum number of indices to return
        seed (int): Random seed
        model (torch.nn.Module): Trained model (required for some methods)
        data_path (str): Path to dataset (required for some methods)
        proj_max_batch_size (int): Maximum batch size for TRAK projection
        temp_save_dir (str): Temporary directory for saving intermediate files
        obs_noise (float): Starting observation noise for info-gain methods (default: 1e-6)
        kroninfluence_train_batch_size (int): Batch size for kroninfluence per_device_train_batch_size (default: 1024)
        test_label (int): Test example's class label (required for 'random_cls' method)
        same_class_selection (bool): Flag for same class selection logic
    
    Returns:
        list: List of train indices to remove
    """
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
        if len(same_class_indices) < max_subset_size:
            raise ValueError(f"Not enough examples of class {test_label}: found {len(same_class_indices)}, need {max_subset_size}")
    
    if tda_method == 'random':
        if same_class_selection:
            # Randomly sample from same-class examples
            subset_removal_indices_all = random.sample(same_class_indices, max_subset_size)
            print(f"Selected {len(subset_removal_indices_all)} random examples from class {test_label}")
        else:
            # Get total training examples dynamically from the dataset
            if dataset == "cifar10":
                total_train_examples = 50000  # CIFAR-10 has 50,000 training examples
            elif dataset == "fmnist":
                # For fmnist, we need to get the size from the loader since it's subsampled
                loaders = create_loaders(dataset,
                    data_path=data_path,
                    augment=False,
                    drop_last_train=False,
                    shuffle_train=False,
                    seed=seed
                )
                total_train_examples = len(loaders['train'].dataset)
            else:
                raise ValueError(f"Unsupported dataset: {dataset}")
            subset_removal_indices_all = random.sample(range(total_train_examples), max_subset_size)
            
        return subset_removal_indices_all
    elif tda_method in ['trak', 'trak_noq']:
        method_name = "TRAK" if tda_method == 'trak' else "TRAK_noQ"
        print(f"Computing {method_name} scores for test example {idx_test}...")
        
        # Create dataloaders for TRAK (no augmentation, float32)
        # We need to create a loader that contains only our target test example
        batch_size = 128
        loaders = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            augment=False,  # No augmentation for TRAK
            eval_idx=idx_test,  # Only evaluate this specific test example
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        
        loader_train = loaders['train']
        loader_target = loaders['test']
        
        # Set up temporary directory for TRAK results
        # Generate unique hash based on all relevant parameters to avoid path clashes
        hash_input = f"{dataset}_{tda_method}_{idx_test}_{max_subset_size}_{seed}_{obs_noise}"
        unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]  # Use first 16 chars for brevity
        save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
        print(f"Generated unique save directory: {save_dir} (hash from: {hash_input})")
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Ensure model is in eval mode and float32 precision
        model.eval()
        model.float()
        
        proj_dim = EMBEDDING_DIM
        # Set up the TRAKer class
        traker = TRAKer(
            model=model,
            task='image_classification',
            save_dir=save_dir,
            proj_dim=proj_dim,
            train_set_size=len(loader_train.dataset),
            use_half_precision=False,
            projector_seed=seed,
            proj_max_batch_size=proj_max_batch_size,
            score_computer=CpuInvScoreComputer
        )
        
        # Compute TRAK features for train data
        traker.load_checkpoint(model.state_dict(), model_id=0)
        for batch in tqdm(loader_train, desc="Computing TRAK features for train data", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            traker.featurize(batch=batch, num_samples=batch[0].shape[0])
        
        traker.finalize_features()
        
        traker.start_scoring_checkpoint(
            exp_name='tda_evaluation',
            checkpoint=model.state_dict(),
            model_id=0,
            num_targets=1  # Only one target (our test example)
        )
        
        for batch in tqdm(loader_target, desc="Computing TRAK scores for target", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            traker.score(batch=batch, num_samples=batch[0].shape[0])
        
        # Choose the appropriate finalization method
        if tda_method == 'trak':
            scores = traker.finalize_scores(exp_name='tda_evaluation') # NB: originally proposed TRAK score (final-model-only).
        else:  # trak_noq
            scores = finalize_scores_noQ(traker, 'tda_evaluation', model_ids=[0])
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Extract scores for our single target (shape should be [num_train, 1])
        target_scores = scores[:, 0]  # Get scores for the single target
        
        # Get indices of highest scoring training examples
        if same_class_selection:
            # Filter scores to only consider same-class examples
            same_class_scores = target_scores[same_class_indices]
            # Get indices within the same-class subset, then map back to original indices
            same_class_highest_indices = np.argsort(same_class_scores)[-max_subset_size:][::-1]  # Sort descending
            subset_removal_indices_all = [same_class_indices[i] for i in same_class_highest_indices]
            print(f"Selected {len(subset_removal_indices_all)} highest {method_name} scoring examples from class {test_label}")
        else:
            highest_scoring_indices = np.argsort(target_scores)[-max_subset_size:][::-1]  # Sort descending
            subset_removal_indices_all = highest_scoring_indices.tolist()
            print(f"Selected {len(subset_removal_indices_all)} highest {method_name} scoring examples")
        
        return subset_removal_indices_all
    elif tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        print(f"Computing {tda_method} scores for test example {idx_test}...")
        
        # Fixed parameters for Info-Gain methods
        embedding_dim = EMBEDDING_DIM  # TRAK projection dimension
        # Note: obs_noise will be determined dynamically by retry mechanism (starts at 1e-6)
        
        # Get test label to determine which logit to compute features for
        # We need to get the test label first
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
        loader_target = loaders['test']
        
        print(f"Test example {idx_test} has label {test_label}")
        
        # Set up temporary directory for TRAK intermediate files
        ntk_suffix = "_ntk" if NTK_PARAMETERIZATION else ""
        # Generate unique hash based on all relevant parameters to avoid path clashes
        hash_input = f"{dataset}_{tda_method}_{idx_test}_{max_subset_size}_{seed}_{obs_noise}{ntk_suffix}"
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
        def retry_greedy_optimization(func, features_train, test_feature, max_subset_size, start_obs_noise, **kwargs):
            """
            Retry greedy optimization with increasing observation noise to handle Cholesky decomposition errors.
            Starts with start_obs_noise and increases by factor of 10 until 1e6, then gives up.
            
            Args:
                func: The greedy optimization function to call
                features_train: Training features tensor
                test_feature: Test feature tensor  
                max_subset_size: Maximum subset size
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
                    
                    result = func(features_train, test_feature, max_subset_size, obs_noise_tensor, **kwargs)
                    print(f"Success with observation noise: {obs_noise_val}")
                    return result
                    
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
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj1_ws,
                features_train, 
                test_feature, 
                max_subset_size,
                obs_noise,
                **kwargs
            )
        elif tda_method == 'infogain_approx':
            kwargs = {'var_approx': True}
            if same_class_selection:
                kwargs['indices_subset'] = same_class_indices
                print(f"Restricting infogain_approx selection to {len(same_class_indices)} same-class examples (class {test_label})")
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj1_ws,
                features_train, 
                test_feature, 
                max_subset_size,
                obs_noise,
                **kwargs
            )
        elif tda_method == 'infoloss':
            kwargs = {}
            if same_class_selection:
                kwargs['indices_subset'] = same_class_indices
                print(f"Restricting infoloss selection to {len(same_class_indices)} same-class examples (class {test_label})")
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj2_ws,
                features_train, 
                test_feature, 
                max_subset_size,
                obs_noise,
                **kwargs
            )
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        print(f"Selected {len(attributed_indices)} training examples using {tda_method}")
        
        return attributed_indices
    elif tda_method == 'kroninfluence':
        print(f"Computing Kroninfluence scores for test example {idx_test}...")
        
        # Create dataloaders using our existing function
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
        
        # Extract datasets from loaders
        train_dataset = loaders['train'].dataset
        test_dataset = loaders['test'].dataset
        
        # Set up temporary directory for Kroninfluence results
        # Generate unique hash based on all relevant parameters to avoid path clashes
        hash_input = f"{dataset}_{tda_method}_{idx_test}_{max_subset_size}_{seed}"
        unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]  # Use first 16 chars for brevity
        save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
        print(f"Generated unique save directory: {save_dir} (hash from: {hash_input})")
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Ensure model is in eval mode and float32 precision
        model.eval()
        model.float()
        
        # Define task and prepare model for kroninfluence
        task = ClassificationTask()
        model = prepare_model(model, task)
        
        # Set up analyzer
        analyzer = Analyzer(
            analysis_name=f"{dataset}_tda",
            model=model,
            task=task,
            output_dir=save_dir
        )
        
        # Configure parameters for DataLoader
        num_workers = min(4, os.cpu_count() or 1)  # Safe default used in create_loaders()
        dataloader_kwargs = DataLoaderKwargs(
            num_workers=num_workers, 
            pin_memory=True,
            persistent_workers=(num_workers > 0)
        )
        analyzer.set_dataloader_kwargs(dataloader_kwargs)

        # Compute influence factors with explicit smaller batch size to prevent OOM
        print("Computing Kroninfluence factors...")
        analyzer.fit_all_factors(
            factors_name="ekfac",
            dataset=train_dataset,
            per_device_batch_size=kroninfluence_train_batch_size,
            overwrite_output_dir=True,
        )
        
        # Compute pairwise scores for our single test example
        print("Computing pairwise influence scores...")
        score_args = ScoreArguments()
        analyzer.compute_pairwise_scores(
            scores_name="ekfac_scores",
            factors_name="ekfac",
            query_dataset=test_dataset,
            query_indices=[0],  # Since test_dataset contains only our target test example
            train_dataset=train_dataset,
            per_device_query_batch_size=1,
            per_device_train_batch_size=kroninfluence_train_batch_size,
            overwrite_output_dir=True,
        )
        
        # Load the scores
        scores = analyzer.load_pairwise_scores("ekfac_scores")["all_modules"]
        scores = scores.detach().cpu().numpy()
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Extract scores for our single target (shape should be [1, num_train])
        target_scores = scores[0, :]  # Get scores for the single target
        
        # Get indices of highest scoring training examples (most positive influence)
        if same_class_selection:
            # Filter scores to only consider same-class examples
            same_class_scores = target_scores[same_class_indices]
            # Get indices within the same-class subset, then map back to original indices
            same_class_highest_indices = np.argsort(same_class_scores)[-max_subset_size:][::-1]  # Sort descending
            subset_removal_indices_all = [same_class_indices[i] for i in same_class_highest_indices]
            print(f"Selected {len(subset_removal_indices_all)} highest Kroninfluence scoring examples from class {test_label}")
        else:
            highest_scoring_indices = np.argsort(target_scores)[-max_subset_size:][::-1]  # Sort descending
            subset_removal_indices_all = highest_scoring_indices.tolist()
            print(f"Selected {len(subset_removal_indices_all)} highest Kroninfluence scoring examples")
        
        return subset_removal_indices_all
    elif tda_method == 'repsim':
        print(f"Computing RepSim scores for test example {idx_test}...")
        
        # Create dataloaders (no augmentation for stable features)
        batch_size = 512
        loaders = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            augment=False,  # No augmentation for RepSim
            eval_idx=idx_test,  # Only evaluate this specific test example
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        
        loader_train = loaders['train']
        loader_target = loaders['test']
        
        # Ensure model is in eval mode and float32 precision
        model.eval()
        model.float()
        
        # Compute RepSim scores using helper function
        print(f"Computing RepSim scores between training data and test example {idx_test}...")
        scores = compute_repsim_scores(model, loader_train, loader_target, device)
        scores = scores.detach().cpu().numpy()
        
        # Extract scores for our single target (shape should be [1, num_train])
        target_scores = scores[0, :]  # Get scores for the single target
        
        # Get indices of highest scoring training examples (highest cosine similarity)
        if same_class_selection:
            # Filter scores to only consider same-class examples
            same_class_scores = target_scores[same_class_indices]
            # Get indices within the same-class subset, then map back to original indices
            same_class_highest_indices = np.argsort(same_class_scores)[-max_subset_size:][::-1]  # Sort descending
            subset_removal_indices_all = [same_class_indices[i] for i in same_class_highest_indices]
            print(f"Selected {len(subset_removal_indices_all)} highest RepSim scoring examples from class {test_label}")
        else:
            highest_scoring_indices = np.argsort(target_scores)[-max_subset_size:][::-1]  # Sort descending
            subset_removal_indices_all = highest_scoring_indices.tolist()
            print(f"Selected {len(subset_removal_indices_all)} highest RepSim scoring examples")
        
        return subset_removal_indices_all
    elif tda_method == 'tracin':
        print(f"Computing TracIn scores for test example {idx_test}...")
        
        # Create dataloaders (no augmentation for TracIn)
        # Use hard-coded batch size of 256 for train_loader as requested
        batch_size = 256
        loaders = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            augment=False,  # No augmentation for TracIn
            eval_idx=idx_test,  # Only evaluate this specific test example
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        
        loader_train = loaders['train']
        loader_target = loaders['test']
        
        # Ensure model is in eval mode and float32 precision
        model.eval()
        model.float()
        
        # Compute TracIn scores using helper function
        print(f"Computing TracIn scores between training data and test example {idx_test}...")
        scores = compute_tracin_final_scores_with_margin(model, loader_train, loader_target, device)
        scores = scores.detach().cpu().numpy()
        
        # Extract scores for our single target (shape should be [1, num_train])
        target_scores = scores[0, :]  # Get scores for the single target
        
        # Get indices of highest scoring training examples (highest TracIn influence)
        if same_class_selection:
            # Filter scores to only consider same-class examples
            same_class_scores = target_scores[same_class_indices]
            # Get indices within the same-class subset, then map back to original indices
            same_class_highest_indices = np.argsort(same_class_scores)[-max_subset_size:][::-1]  # Sort descending
            subset_removal_indices_all = [same_class_indices[i] for i in same_class_highest_indices]
            print(f"Selected {len(subset_removal_indices_all)} highest TracIn scoring examples from class {test_label}")
        else:
            highest_scoring_indices = np.argsort(target_scores)[-max_subset_size:][::-1]  # Sort descending
            subset_removal_indices_all = highest_scoring_indices.tolist()
            print(f"Selected {len(subset_removal_indices_all)} highest TracIn scoring examples")
        
        return subset_removal_indices_all
    else:
        raise ValueError(f"Unsupported TDA method: {tda_method}")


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
        filename = f'run_{dataset}_tda_cls.jsonl'
    else:
        filename = f'run_{dataset}_tda.jsonl'
    
    # Export to JSONL file
    results_file = os.path.join(results_dir, filename)
    with open(results_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result_dict) + '\n')
    
    print(f"\nResults exported to: {results_file}")
    print(f"Run ID: {result_dict.get('run_id', 'unknown')}")


# --------------------------------------------------------------------------- #
#  Main function
# --------------------------------------------------------------------------- #
def main(dataset, seed, tda_method, idx_query, proj_max_batch_size, temp_save_dir, obs_noise, kroninfluence_train_batch_size, same_class_selection):
    
    # Set subset removal sizes based on dataset
    if dataset == "cifar10":
        subset_size_removal_lst = [200, 400, 600, 800, 1000, 1200]
    elif dataset == "fmnist":
        subset_size_removal_lst = [50, 100, 150, 200, 250, 300]
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    
    print(f"Starting {dataset.upper()} TDA evaluation with:")
    print(f"  Dataset: {dataset}")
    print(f"  Seed: {seed}")
    print(f"  TDA method: {tda_method}")
    print(f"  Query index rank: {idx_query}")
    print(f"  Projection max batch size: {proj_max_batch_size}")
    print(f"  Subset removal sizes: {subset_size_removal_lst}")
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
    print("Initial training complete!")
    
    # Step 2: Compute logit margins and select test example
    print("\n" + "="*50)
    print("STEP 2: Computing logit margins and selecting test example")
    print("="*50)
    
    model.eval()
    model.float()  # Ensure float32 precision
    
    
    test_loader = loaders['test']
    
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
    print(f"Test accuracy: {test_accuracy*100:.2f}%")
    
    # Filter test examples with logit margin exceeding threshold
    # NB: Purpose of this is to avoid margin examples but this is deviating from original setup
    margin_threshold = 0. #2.0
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
    selected_margin = all_margins[idx_test]
    selected_class = all_labels[idx_test]
    
    # # NEW: Select the test example with smallest margin among filtered examples
    # high_margin_margins = all_margins[high_margin_indices]
    # min_margin_idx = np.argmin(high_margin_margins)
    # idx_test = high_margin_indices[min_margin_idx]
    # selected_margin = all_margins[idx_test]
    # selected_class = all_labels[idx_test]
    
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
    print(f"  Logit margin: {selected_margin:.4f}")
    print(f"  Rank (idx_query): {idx_query}")
    
    # Initialize result tracking variables
    results = []
    test_info = {
        "idx_test": int(idx_test),
        "true_label": int(selected_class),
        "original_margin": float(selected_margin)
    }
    
    # Step 3: Get subset removal indices
    print("\n" + "="*50)
    print("STEP 3: Subset removal evaluation")
    print("="*50)
    
    max_subset_size = max(subset_size_removal_lst)
    subset_removal_indices_all = get_subset_removal_indices(dataset, tda_method, idx_test, max_subset_size, seed, model, data_path, proj_max_batch_size, temp_save_dir, obs_noise, kroninfluence_train_batch_size, selected_class, same_class_selection)
    
    print(f"Generated {len(subset_removal_indices_all)} indices for subset removal using {tda_method} method")
    
    # Step 4: Iterate over subset sizes and retrain
    print(f"\nEvaluating subset removal for sizes: {subset_size_removal_lst}")
    
    # Flag to track if early termination occurred
    early_termination = False
    
    for k in subset_size_removal_lst:
        print(f"\n--- Subset size k = {k} ---")
        
        # Extract first k indices
        subset_indices = subset_removal_indices_all[:k]
        
        # Create new data loaders excluding these indices and targeting our test example
        loaders_subset = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            train_examples_remove=subset_indices,
            eval_idx=idx_test,
            seed=seed,
            num_epochs=epochs
        )
        
        print(f"Training with {k} examples removed...")
        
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
        
        with torch.no_grad():
            # The test loader now contains only our target test example
            for test_image, test_label in loaders_subset['test']:
                test_image = test_image.to(device, non_blocking=True)
                test_label = test_label.to(device, non_blocking=True)
                # Predict with the retrained model
                with autocast(device):
                    logits = model_subset(test_image)
                    prediction = logits.argmax(1).item()
                    
                # Compute logit margin
                margin = compute_logit_margins(logits, test_label).item()
                    
                true_label = test_label.item()
                is_correct = (prediction == true_label)
                
                print(f"  Prediction: {prediction} ({class_names[prediction]})")
                print(f"  True label: {true_label} ({class_names[true_label]})")
                print(f"  Correct classification: {is_correct}")
                print(f"  Logit margin: {margin:.4f}")
                
                # Record result for this subset size
                results.append({
                    "k": k,
                    "is_correct": is_correct,
                    "margin": float(margin)
                })
                
            # If misclassified, set flag and terminate the loop
            if not is_correct:
                print(f"  MISCLASSIFICATION detected at subset size k={k}. Terminating evaluation.")
                early_termination = True
                break
    
    # Print appropriate completion message
    if not early_termination:
        print(f"\nAll subset sizes evaluated successfully. The selected test example remained correctly classified.")
    
    # Export results
    run_id = f"seed={seed}|tda={tda_method}|idx={idx_query}"
    result_dict = {
        "run_id": run_id,
        "seed": seed,
        "tda_method": tda_method,
        "idx_query": idx_query,
        "subset_sizes_planned": subset_size_removal_lst,
        "results": results,
        "early_termination": early_termination,
        "test_info": test_info
    }
    
    # Add method-specific parameters
    if tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        result_dict["obs_noise"] = obs_noise
        result_dict["ntk_parameterization"] = NTK_PARAMETERIZATION
    
    if tda_method != 'random':
        result_dict["proj_dim"] = EMBEDDING_DIM
    
    export_results(dataset, result_dict, same_class_selection)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TDA subset removal evaluation for CIFAR-10 and Fashion-MNIST")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "fmnist"],
                        help="Dataset to use (default: cifar10)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--tda_method", type=str, default='random', choices=['random', 'trak', 'trak_noq', 'infogain', 'infogain_approx', 'infoloss', 'kroninfluence', 'repsim', 'tracin'], 
                        help="TDA method to use")
    parser.add_argument("--idx_query", type=int, default=0, 
                        help="Query index rank (selects idx_query-th correctly classified test example)")
    parser.add_argument("--proj_max_batch_size", type=int, default=32, choices=[16, 32],
                        help="Maximum batch size for TRAK projection (default: 32)")
    parser.add_argument("--temp_save_dir", type=str, default="/home/dharmesh/scratch/",
                        help="Temporary directory for saving intermediate files (default: /dev/shm/)")
    parser.add_argument("--obs_noise", type=float, default=1e-6,
                        help="Starting observation noise for info-gain methods (default: 1e-6)")
    parser.add_argument("--kroninfluence_train_batch_size", type=int, default=512,
                        help="Batch size for kroninfluence per_device_train_batch_size (default: 1024)")
    parser.add_argument("--same_class_selection", action="store_true", default=False,
                        help="Boolean flag for same class selection (default: False)")
    
    args = parser.parse_args()
    main(**vars(args))
