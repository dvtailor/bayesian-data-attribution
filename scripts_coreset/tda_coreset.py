#!/usr/bin/env python3
"""
Script to perform coreset-based evaluation for training data attribution (TDA) methods.
Subsamples a query set from the test partition for attribution, then trains on the
attributed subsets and evaluates on the remaining (disjoint) test examples.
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
from collections import Counter
from kronfluence.analyzer import Analyzer, prepare_model
from kronfluence.arguments import ScoreArguments
from kronfluence.utils.dataset import DataLoaderKwargs

warnings.filterwarnings('ignore')

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Local imports
from my_lib.models import construct_rn9
from my_lib.train_utils import create_loaders, train, set_seed
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization
from my_lib.kroninfluence_utils import ClassificationTask
from my_lib.linear import greedy_optimize_obj1_ws_multiquery, greedy_optimize_obj2_ws_multiquery
from my_lib.nn import convert_to_ntk
from my_lib.repsim import compute_repsim_scores
from my_lib.tracin import compute_tracin_final_scores_with_margin

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Global configuration
EMBEDDING_DIM = 4096  # Projection dimension used consistently across TRAK and other methods
NTK_PARAMETERIZATION = False  # Enable NTK parameterization for info-gain methods
QUERY_SUBSAMPLE_SIZE = 500  # Subsample query set to this size for computational efficiency

# CIFAR-10 class names
CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer', 
    'dog', 'frog', 'horse', 'ship', 'truck'
]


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
#  Helper to subsample a dataset
# --------------------------------------------------------------------------- #
def subsample_dataset(dataset, subsample_size, seed):
    """
    Subsample a dataset to a specified size using seeded random selection.
    
    Args:
        dataset: PyTorch dataset to subsample
        subsample_size: Number of samples to select
        seed: Random seed for reproducibility
        
    Returns:
        Subset of the dataset
    """
    from torch.utils.data import Subset
    
    full_size = len(dataset)
    if subsample_size >= full_size:
        return dataset, list(range(full_size))
    
    # Seed the random selection
    rng = np.random.RandomState(seed)
    subsample_indices = rng.choice(full_size, size=subsample_size, replace=False)
    subsample_indices = sorted(subsample_indices.tolist())
    
    return Subset(dataset, subsample_indices), subsample_indices


# --------------------------------------------------------------------------- #
#  Helper to get class breakdown of a subset
# --------------------------------------------------------------------------- #
def get_class_breakdown(train_dataset, subset_indices):
    """
    Get the class breakdown for a subset of training indices.
    
    Args:
        train_dataset: The full training dataset
        subset_indices: List of indices to analyze
        
    Returns:
        dict: Mapping from class index to count
    """
    labels = []
    for idx in subset_indices:
        _, label = train_dataset[idx]
        labels.append(label)
    
    return dict(Counter(labels))


# --------------------------------------------------------------------------- #
#  Helper to compute attribution scores/indices for a query set
# --------------------------------------------------------------------------- #
def compute_attribution_scores(dataset, tda_method, seed, model, data_path, 
                               proj_max_batch_size, temp_save_dir, 
                               kroninfluence_train_batch_size, obs_noise,
                               max_subset_size, query_dataset):
    """
    Compute attribution scores for the provided query set.
    Returns averaged scores over all query examples, or indices directly for greedy methods.
    
    Args:
        dataset (str): Dataset name ('cifar10')
        tda_method (str): The TDA method ('random', 'trak', 'kroninfluence', 'infogain', etc.)
        seed (int): Random seed
        model (torch.nn.Module): Trained model
        data_path (str): Path to dataset
        proj_max_batch_size (int): Maximum batch size for TRAK projection
        temp_save_dir (str): Temporary directory for saving intermediate files
        kroninfluence_train_batch_size (int): Batch size for kroninfluence
        obs_noise (float): Observation noise for info-gain methods
        max_subset_size (int): Maximum subset size (needed for greedy methods)
        query_dataset: Dataset to use as the query set for attribution (pre-subsampled)
    
    Returns:
        For score-based methods: np.ndarray of averaged attribution scores
        For greedy methods: list of selected indices directly
    """
    
    if tda_method == 'random':
        # For random, we don't need to compute scores
        # Return None and handle in the selection function
        return None
    
    elif tda_method == 'trak':
        print("Computing TRAK scores for query set...")
        
        # Create dataloaders for TRAK (no augmentation, float32)
        batch_size = 128
        loaders = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            augment=False,  # No augmentation for TRAK
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        
        loader_train = loaders['train']
        
        loader_query = torch.utils.data.DataLoader(
            query_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(4, os.cpu_count() or 1),
            pin_memory=True
        )
        
        num_query = len(query_dataset)
        print(f"Query set size: {num_query}")
        
        # Set up temporary directory for TRAK results
        hash_input = f"{dataset}_{tda_method}_{seed}_coreset"
        unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
        print(f"Generated unique save directory: {save_dir}")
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
        
        # Score for all query examples
        traker.start_scoring_checkpoint(
            exp_name='tda_coreset',
            checkpoint=model.state_dict(),
            model_id=0,
            num_targets=num_query  # Multiple targets (entire query set)
        )
        
        for batch in tqdm(loader_query, desc="Computing TRAK scores for query set", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            traker.score(batch=batch, num_samples=batch[0].shape[0])
        
        # Finalize scores - shape is [num_train, num_query]
        scores = traker.finalize_scores(exp_name='tda_coreset')
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Average over query examples (axis 1) to get per-training-example scores
        # scores shape: [num_train, num_query]
        avg_scores = np.mean(scores, axis=1)
        
        print(f"TRAK scores shape: {scores.shape}")
        print(f"Averaged scores shape: {avg_scores.shape}")
        
        return avg_scores
    
    elif tda_method == 'kroninfluence':
        print("Computing Kroninfluence scores for query set...")
        
        # Create dataloaders
        batch_size = 128
        loaders = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            augment=False,  # No augmentation
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        
        # Extract datasets from loaders
        train_dataset = loaders['train'].dataset
        
        num_query = len(query_dataset)
        print(f"Query set size: {num_query}")
        
        # Set up temporary directory for Kroninfluence results
        hash_input = f"{dataset}_{tda_method}_{seed}_coreset"
        unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
        print(f"Generated unique save directory: {save_dir}")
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
            analysis_name=f"{dataset}_coreset",
            model=model,
            task=task,
            output_dir=save_dir
        )
        
        # Configure parameters for DataLoader
        num_workers = min(4, os.cpu_count() or 1)
        dataloader_kwargs = DataLoaderKwargs(
            num_workers=num_workers, 
            pin_memory=True,
            persistent_workers=(num_workers > 0)
        )
        analyzer.set_dataloader_kwargs(dataloader_kwargs)

        # Compute influence factors
        print("Computing Kroninfluence factors...")
        analyzer.fit_all_factors(
            factors_name="ekfac",
            dataset=train_dataset,
            per_device_batch_size=kroninfluence_train_batch_size,
            overwrite_output_dir=True,
        )
        
        # Compute pairwise scores for all query examples
        print("Computing pairwise influence scores for query set...")
        query_indices = list(range(num_query))
        
        score_args = ScoreArguments()
        analyzer.compute_pairwise_scores(
            scores_name="ekfac_scores",
            factors_name="ekfac",
            query_dataset=query_dataset,
            query_indices=query_indices,  # All query examples
            train_dataset=train_dataset,
            per_device_query_batch_size=1024,  # Process multiple queries at once
            per_device_train_batch_size=kroninfluence_train_batch_size,
            overwrite_output_dir=True,
        )
        
        # Load the scores - shape is [num_query, num_train]
        scores = analyzer.load_pairwise_scores("ekfac_scores")["all_modules"]
        scores = scores.detach().cpu().numpy()
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Average over query examples (axis 0) to get per-training-example scores
        # scores shape: [num_query, num_train]
        avg_scores = np.mean(scores, axis=0)
        
        print(f"Kroninfluence scores shape: {scores.shape}")
        print(f"Averaged scores shape: {avg_scores.shape}")
        
        return avg_scores
    
    elif tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        print(f"Computing {tda_method} scores for query set...")
        
        # Create dataloaders (no augmentation, float32)
        batch_size = 128
        loaders = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            augment=False,  # No augmentation
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        
        loader_train = loaders['train']
        
        loader_query = torch.utils.data.DataLoader(
            query_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(4, os.cpu_count() or 1),
            pin_memory=True
        )
        
        num_query = len(query_dataset)
        print(f"Query set size: {num_query}")
        
        # Set up temporary directory for TRAK intermediate files
        ntk_suffix = "_ntk" if NTK_PARAMETERIZATION else ""
        hash_input = f"{dataset}_{tda_method}_{seed}_{obs_noise}{ntk_suffix}_coreset"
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
        
        # Set up the TRAKer class using standard image_classification task
        # (not a specific logit since we have multiple query points with different labels)
        print(f"Computing TRAK projected jacobian features with embedding_dim={EMBEDDING_DIM}")
        
        traker = TRAKer(
            model=model,
            task='image_classification',  # Standard task for multiple query points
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
        print("Computing features for training set...")
        traker.load_checkpoint(model.state_dict(), model_id=0)
        
        for batch in tqdm(loader_train, desc="Computing TRAK features for train data", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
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
        
        # Compute TRAK features for query data
        print("Computing features for query set...")
        traker.start_scoring_checkpoint(
            exp_name=tda_method,
            checkpoint=model.state_dict(),
            model_id=0,
            num_targets=num_query  # Multiple targets (entire query set)
        )
        
        for batch in tqdm(loader_query, desc="Computing TRAK features for query set", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            compute_test_gradients_without_finalization(traker, batch=batch, num_samples=batch[0].shape[0])
        
        # Load query features from TRAK's saved files
        traker.saver.load_current_store(0, tda_method, num_query)  # model_id=0, exp_name, num_targets
        features_query = torch.as_tensor(traker.saver.current_store[f"{tda_method}_grads"], device=device).float()
        
        print(f"Query features shape: {features_query.shape}")  # Should be (n_query, embedding_dim)
        print(f"Query features dtype: {features_query.dtype}")
        
        # Helper function to retry with increasing observation noise
        def retry_greedy_optimization(func, features_train, test_features, subset_size, start_obs_noise, **kwargs):
            """
            Retry greedy optimization with increasing observation noise to handle Cholesky decomposition errors.
            """
            current_noise = start_obs_noise
            obs_noise_values = []
            while current_noise <= 1e9:
                obs_noise_values.append(current_noise)
                current_noise *= 10
            
            for obs_noise_val in obs_noise_values:
                try:
                    obs_noise_tensor = torch.tensor(obs_noise_val, dtype=torch.float32, device=features_train.device)
                    print(f"Trying with observation noise: {obs_noise_val}")
                    
                    result = func(features_train, test_features, subset_size, obs_noise_tensor, **kwargs)
                    print(f"Success with observation noise: {obs_noise_val}")
                    return result
                    
                except torch._C._LinAlgError as e:
                    if "not positive-definite" in str(e):
                        print(f"Cholesky error with obs_noise={obs_noise_val}: {str(e)}")
                        if obs_noise_val == obs_noise_values[-1]:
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
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj1_ws_multiquery,
                features_train, 
                features_query, 
                max_subset_size,
                obs_noise,
                var_approx=False
            )
        elif tda_method == 'infogain_approx':
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj1_ws_multiquery,
                features_train, 
                features_query, 
                max_subset_size,
                obs_noise,
                var_approx=True
            )
        elif tda_method == 'infoloss':
            attributed_indices = retry_greedy_optimization(
                greedy_optimize_obj2_ws_multiquery,
                features_train, 
                features_query, 
                max_subset_size,
                obs_noise
            )
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        print(f"Selected {len(attributed_indices)} training examples using {tda_method}")
        
        # Return indices directly for greedy methods
        return attributed_indices
    
    elif tda_method == 'repsim':
        print("Computing RepSim scores for query set...")
        
        batch_size = 512
        loaders = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            augment=False,
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        
        loader_train = loaders['train']
        
        loader_query = torch.utils.data.DataLoader(
            query_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(4, os.cpu_count() or 1),
            pin_memory=True
        )
        
        num_query = len(query_dataset)
        print(f"Query set size: {num_query}")
        
        model.eval()
        model.float()
        
        scores = compute_repsim_scores(model, loader_train, loader_query, device)
        scores = scores.detach().cpu().numpy()
        
        # Average over query examples (axis 0) to get per-training-example scores
        # scores shape: [num_query, num_train]
        avg_scores = np.mean(scores, axis=0)
        
        print(f"RepSim scores shape: {scores.shape}")
        print(f"Averaged scores shape: {avg_scores.shape}")
        
        return avg_scores
    
    elif tda_method == 'tracin':
        print("Computing TracIn scores for query set...")
        
        batch_size = 256
        loaders = create_loaders(dataset,
            data_path=data_path,
            batch_size=batch_size,
            augment=False,
            drop_last_train=False,
            shuffle_train=False,
            seed=seed
        )
        
        loader_train = loaders['train']
        
        loader_query = torch.utils.data.DataLoader(
            query_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(4, os.cpu_count() or 1),
            pin_memory=True
        )
        
        num_query = len(query_dataset)
        print(f"Query set size: {num_query}")
        
        model.eval()
        model.float()
        
        scores = compute_tracin_final_scores_with_margin(model, loader_train, loader_query, device)
        scores = scores.detach().cpu().numpy()
        
        # Average over query examples (axis 0) to get per-training-example scores
        # scores shape: [num_query, num_train]
        avg_scores = np.mean(scores, axis=0)
        
        print(f"TracIn scores shape: {scores.shape}")
        print(f"Averaged scores shape: {avg_scores.shape}")
        
        return avg_scores
    
    else:
        raise ValueError(f"Unsupported TDA method: {tda_method}")


# --------------------------------------------------------------------------- #
#  Helper to select coreset indices based on attribution scores or indices
# --------------------------------------------------------------------------- #
def select_coreset_indices(tda_method, scores_or_indices, subset_size, seed, num_train,
                           class_balanced=False, train_labels=None):
    """
    Select coreset indices based on TDA method and attribution scores/indices.
    
    Args:
        tda_method (str): The TDA method
        scores_or_indices: Attribution scores (np.ndarray), indices (list), or None for random
        subset_size (int): Size of the coreset to select
        seed (int): Random seed
        num_train (int): Total number of training examples
        class_balanced (bool): If True, select top examples per class rather than globally.
            Only supported for 'trak' and 'kroninfluence'.
        train_labels (np.ndarray or None): Integer class label for each training example.
            Required when class_balanced=True.
    
    Returns:
        list: Selected training indices
    """
    if class_balanced and tda_method not in ('trak', 'kroninfluence', 'repsim', 'tracin'):
        raise ValueError(
            f"class_balanced=True is only supported for 'trak', 'kroninfluence', 'repsim', and 'tracin', "
            f"not '{tda_method}'."
        )
    if class_balanced and train_labels is None:
        raise ValueError("train_labels must be provided when class_balanced=True.")

    if tda_method == 'random':
        # Random selection
        random.seed(seed)
        selected_indices = random.sample(range(num_train), subset_size)
        print(f"Randomly selected {len(selected_indices)} training examples")
        return selected_indices
    elif tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        # For greedy methods, scores_or_indices is already a list of indices
        selected_indices = scores_or_indices[:subset_size]
        print(f"Using {len(selected_indices)} indices from greedy {tda_method} selection")
        return selected_indices
    elif class_balanced:
        # Class-balanced top-k for score-based methods (trak, kroninfluence).
        # For each class pick the top (subset_size // n_classes) highest-scoring examples;
        # distribute the remainder one-by-one to the classes with the highest next-best score.
        scores = np.asarray(scores_or_indices)
        labels = np.asarray(train_labels)
        classes = np.unique(labels)
        n_classes = len(classes)
        base_per_class = subset_size // n_classes
        remainder = subset_size % n_classes

        # For each class, collect the best-scoring index that would fill the remainder slot
        remainder_candidates = []  # (score_of_next_best, cls, idx)
        selected_indices = []

        for cls in classes:
            cls_mask = labels == cls
            cls_indices = np.where(cls_mask)[0]
            cls_scores = scores[cls_indices]
            # Sort descending by score
            order = np.argsort(cls_scores)[::-1]
            cls_indices_sorted = cls_indices[order]
            cls_scores_sorted = cls_scores[order]

            # Always take at least base_per_class
            selected_indices.extend(cls_indices_sorted[:base_per_class].tolist())

            # Track the next-best candidate for potential remainder allocation
            if base_per_class < len(cls_indices_sorted):
                remainder_candidates.append(
                    (cls_scores_sorted[base_per_class], cls_indices_sorted[base_per_class])
                )

        # Fill remainder slots with globally highest next-best candidates
        if remainder > 0 and remainder_candidates:
            remainder_candidates.sort(key=lambda x: x[0], reverse=True)
            for _, idx in remainder_candidates[:remainder]:
                selected_indices.append(int(idx))

        print(f"Class-balanced selection: {len(selected_indices)} training examples "
              f"({base_per_class}+[0|1] per class across {n_classes} classes)")
        return selected_indices
    else:
        # For score-based methods (trak, kroninfluence), select highest scoring globally
        highest_scoring_indices = np.argsort(scores_or_indices)[-subset_size:][::-1]  # Sort descending
        selected_indices = highest_scoring_indices.tolist()
        print(f"Selected {len(selected_indices)} highest scoring training examples")
        return selected_indices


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
    results_dir = os.path.join(project_root, 'results_coreset')
    os.makedirs(results_dir, exist_ok=True)
    
    filename = 'coreset_cifar10.jsonl'
    
    # Export to JSONL file
    results_file = os.path.join(results_dir, filename)
    with open(results_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result_dict) + '\n')
    
    print(f"\nResults exported to: {results_file}")
    print(f"Run ID: {result_dict.get('run_id', 'unknown')}")


# --------------------------------------------------------------------------- #
#  Main function
# --------------------------------------------------------------------------- #
def main(dataset, seed, tda_method, proj_max_batch_size, temp_save_dir, 
         obs_noise, kroninfluence_train_batch_size, class_balanced=False):
    
    # class_balanced is only meaningful for score-based methods
    if class_balanced and tda_method not in ('trak', 'kroninfluence', 'repsim', 'tracin'):
        raise ValueError(
            f"--class_balanced is only supported for 'trak', 'kroninfluence', 'repsim', and 'tracin', "
            f"not '{tda_method}'."
        )

    # Define subset sizes (coreset sizes to train on)
    subset_size_lst = [100, 200, 500, 1000, 2000, 5000]
    
    print(f"Starting {dataset.upper()} Coreset Evaluation with:")
    print(f"  Dataset: {dataset}")
    print(f"  Seed: {seed}")
    print(f"  TDA method: {tda_method}")
    print(f"  Class-balanced selection: {class_balanced}")
    print(f"  Projection max batch size: {proj_max_batch_size}")
    print(f"  Coreset sizes: {subset_size_lst}")
    print(f"  Query subsample size: {QUERY_SUBSAMPLE_SIZE}")
    if tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        print(f"  Observation noise: {obs_noise}")
        print(f"  NTK parameterization: {NTK_PARAMETERIZATION}")
    
    # Set seed
    set_seed(seed, deterministic=True)
    print(f"Random seed set to {seed}")
    
    # Step 1: Train model on full dataset
    print("\n" + "="*50)
    print("STEP 1: Training ResNet9 on CIFAR-10")
    print("="*50)
    
    batch_size = 512
    epochs = 24
    
    # Create data loaders for initial training
    data_path = os.path.join(project_root, 'data')
    loaders = create_loaders(dataset,
        data_path=data_path,
        batch_size=batch_size,
        seed=seed,
        num_epochs=epochs
    )

    # Split test partition into a query set (for attribution) and an eval set (for evaluation).
    # The two sets are disjoint: query examples are never used for evaluation.
    test_dataset = loaders['test'].dataset
    query_dataset, query_subsample_indices = subsample_dataset(test_dataset, QUERY_SUBSAMPLE_SIZE, seed)
    query_index_set = set(query_subsample_indices)
    eval_indices = [i for i in range(len(test_dataset)) if i not in query_index_set]
    eval_dataset = torch.utils.data.Subset(test_dataset, eval_indices)
    eval_loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=True
    )
    print(f"Test partition split: {len(query_dataset)} query examples, {len(eval_dataset)} eval examples")

    # Construct and train model
    model = construct_rn9()
    model = model.to(memory_format=torch.channels_last).to(device)
    
    init_state = capture_init_state(model)
    
    print("Training model on full dataset...")
    model = train(dataset, model, loaders['train'], epochs=epochs)
    print("Initial training complete!")
    
    # Compute baseline test accuracy on the eval partition (disjoint from query set)
    print("\nComputing baseline test accuracy...")
    model.eval()
    model.float()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(eval_loader, desc="Evaluating on eval set", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    baseline_test_acc = correct / total
    print(f"Baseline test accuracy (full training): {baseline_test_acc*100:.2f}%")
    
    # Step 2: Compute data attribution given query set
    print("\n" + "="*50)
    print("STEP 2: Performing data attribution with query set")
    print("="*50)
    
    print(f"Query set: {len(query_dataset)} examples subsampled from test partition (eval set: {len(eval_dataset)} examples)")
    
    max_subset_size = max(subset_size_lst)
    
    # Compute attribution scores or indices (returns averaged scores for score-based methods,
    # or indices directly for greedy methods like infogain)
    attribution_result = compute_attribution_scores(
        dataset=dataset,
        tda_method=tda_method,
        seed=seed,
        model=model,
        data_path=data_path,
        proj_max_batch_size=proj_max_batch_size,
        temp_save_dir=temp_save_dir,
        kroninfluence_train_batch_size=kroninfluence_train_batch_size,
        obs_noise=obs_noise,
        max_subset_size=max_subset_size,
        query_dataset=query_dataset
    )
    
    # Get number of training examples
    num_train = len(loaders['train'].dataset)

    # For non-class-balanced methods pre-select all indices once at max size and slice later.
    # For class-balanced, we must recompute per subset_size (the per-class allocation changes),
    # so we defer selection into the per-subset loop below.
    if not class_balanced:
        coreset_indices_all = select_coreset_indices(
            tda_method=tda_method,
            scores_or_indices=attribution_result,
            subset_size=max_subset_size,
            seed=seed,
            num_train=num_train
        )
        print(f"Generated {len(coreset_indices_all)} indices for coreset using {tda_method} method")
    
    # Step 3: Train on coreset and evaluate
    print("\n" + "="*50)
    print("STEP 3: Training on coreset and evaluating")
    print("="*50)
    
    results = []
    
    # Get the full train dataset for class breakdown (and label extraction)
    train_loader_full = create_loaders(dataset,
        data_path=data_path,
        batch_size=batch_size,
        augment=False,
        drop_last_train=False,
        shuffle_train=False,
        seed=seed
    )['train']
    train_dataset = train_loader_full.dataset

    # Pre-extract train labels (needed for class-balanced selection and class breakdown)
    if hasattr(train_dataset, 'targets'):
        train_labels = np.array(train_dataset.targets)
    else:
        train_labels = np.array([train_dataset[i][1] for i in range(num_train)])
    
    for subset_size in subset_size_lst:
        print(f"\n--- Coreset size = {subset_size} ---")
        
        # Select coreset indices for this subset size
        if class_balanced:
            coreset_indices = select_coreset_indices(
                tda_method=tda_method,
                scores_or_indices=attribution_result,
                subset_size=subset_size,
                seed=seed,
                num_train=num_train,
                class_balanced=True,
                train_labels=train_labels
            )
        else:
            coreset_indices = coreset_indices_all[:subset_size]
        
        # Get class breakdown of the selected coreset
        class_breakdown = dict(Counter(train_labels[coreset_indices].tolist()))
        print(f"Class breakdown of selected coreset:")
        for cls_idx in sorted(class_breakdown.keys()):
            count = class_breakdown[cls_idx]
            print(f"  Class {cls_idx} ({CLASS_NAMES[cls_idx]}): {count} ({100*count/subset_size:.1f}%)")
        
        # Compute indices to REMOVE (complement of coreset indices)
        coreset_set = set(coreset_indices)
        indices_to_remove = [i for i in range(num_train) if i not in coreset_set]
        
        # Create loaders using create_loaders with train_examples_remove
        loaders_coreset = create_loaders(dataset,
            data_path=data_path,
            batch_size=min(batch_size, subset_size),
            augment=True,  # Use augmentation for training
            train_examples_remove=indices_to_remove,  # Remove everything except coreset
            drop_last_train=False,
            seed=seed,
            num_epochs=epochs
        )
        
        print(f"Training on coreset of size {len(loaders_coreset['train'].sampler)}...")
        
        # Create and train new model on coreset
        model_coreset = construct_rn9()
        model_coreset = model_coreset.to(memory_format=torch.channels_last).to(device)
        
        reset_model_to_init(model_coreset, init_state)
        
        # Train on coreset (same number of epochs) - can use set_epoch=True now
        model_coreset = train(dataset, model_coreset, loaders_coreset['train'], epochs=epochs)
        
        # Evaluate on the eval partition (disjoint from query set)
        model_coreset.eval()
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(eval_loader, desc="Evaluating on eval set", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with autocast(device):
                    logits = model_coreset(images)
                predictions = logits.argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        
        test_acc = correct / total
        print(f"Test accuracy (coreset size {subset_size}): {test_acc*100:.2f}%")
        
        # Record result
        results.append({
            "subset_size": subset_size,
            "test_accuracy": float(test_acc),
            "class_breakdown": {str(k): v for k, v in class_breakdown.items()}  # Convert keys to strings for JSON
        })
    
    # Export results
    cb_suffix = "|class_balanced=True" if class_balanced else ""
    run_id = f"seed={seed}|tda={tda_method}{cb_suffix}"
    result_dict = {
        "run_id": run_id,
        "seed": seed,
        "tda_method": tda_method,
        "class_balanced": class_balanced,
        "dataset": dataset,
        "baseline_test_accuracy": float(baseline_test_acc),
        "subset_sizes": subset_size_lst,
        "query_subsample_size": QUERY_SUBSAMPLE_SIZE,
        "results": results
    }
    
    if tda_method != 'random':
        result_dict["proj_dim"] = EMBEDDING_DIM
    
    if tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        result_dict["obs_noise"] = obs_noise
        result_dict["ntk_parameterization"] = NTK_PARAMETERIZATION
    
    export_results(result_dict)
    
    # Print summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Baseline test accuracy (full training): {baseline_test_acc*100:.2f}%")
    for res in results:
        print(f"Coreset size {res['subset_size']}: {res['test_accuracy']*100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Coreset-based TDA evaluation for CIFAR-10")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10"],
                        help="Dataset to use (default: cifar10)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--tda_method", type=str, default='random', 
                        choices=['random', 'trak', 'kroninfluence', 'infogain', 'infogain_approx', 'infoloss', 'repsim', 'tracin'], 
                        help="TDA method to use")
    parser.add_argument("--proj_max_batch_size", type=int, default=32, choices=[16, 32],
                        help="Maximum batch size for TRAK projection (default: 32)")
    parser.add_argument("--temp_save_dir", type=str, default="/home/dharmesh/scratch/",
                        help="Temporary directory for saving intermediate files")
    parser.add_argument("--obs_noise", type=float, default=1e-6,
                        help="Starting observation noise for info-gain methods (default: 1e-6)")
    parser.add_argument("--kroninfluence_train_batch_size", type=int, default=512,
                        help="Batch size for kroninfluence per_device_train_batch_size (default: 512)")
    parser.add_argument("--class_balanced", action="store_true", default=False,
                        help="Select coreset examples in a class-balanced manner (top-k per class). "
                             "Only supported for 'trak', 'kroninfluence', 'repsim', and 'tracin'.")
    
    args = parser.parse_args()
    main(**vars(args))

