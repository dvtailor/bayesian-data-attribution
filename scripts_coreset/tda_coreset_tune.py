#!/usr/bin/env python3
"""
Script to tune observation noise for coreset-based TDA methods (infogain, infogain_approx, infoloss).
Uses the test_hyperparam partition exclusively: QUERY_SUBSAMPLE_SIZE examples are subsampled
as the query set for attribution; the remainder serves as the eval set.
The test partition is never used. Fixed coreset size of 500.
"""
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import sys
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
from my_lib.models import construct_rn9
from my_lib.train_utils import create_loaders, train, set_seed
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization
from my_lib.linear import greedy_optimize_obj1_ws_multiquery, greedy_optimize_obj2_ws_multiquery
from my_lib.nn import convert_to_ntk

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Global configuration
EMBEDDING_DIM = 4096       # Projection dimension, consistent with tda_coreset.py
NTK_PARAMETERIZATION = False
QUERY_SUBSAMPLE_SIZE = 500  # Examples subsampled from test_hyperparam for attribution
CORESET_SIZE = 500          # Fixed coreset size for tuning


# --------------------------------------------------------------------------- #
#  Helpers to use same init in retraining w/ dataset ablations
# --------------------------------------------------------------------------- #
@torch.no_grad()
def capture_init_state(model: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

@torch.no_grad()
def reset_model_to_init(model: torch.nn.Module, init_state: dict):
    model.load_state_dict(init_state, strict=True)
    model.zero_grad(set_to_none=True)


# --------------------------------------------------------------------------- #
#  Helper to subsample a dataset
# --------------------------------------------------------------------------- #
def subsample_dataset(dataset, subsample_size, seed):
    from torch.utils.data import Subset
    full_size = len(dataset)
    if subsample_size >= full_size:
        return dataset, list(range(full_size))
    rng = np.random.RandomState(seed)
    subsample_indices = rng.choice(full_size, size=subsample_size, replace=False)
    subsample_indices = sorted(subsample_indices.tolist())
    return Subset(dataset, subsample_indices), subsample_indices


# --------------------------------------------------------------------------- #
#  Compute coreset indices via infogain/infoloss attribution
# --------------------------------------------------------------------------- #
def compute_coreset_indices(dataset, tda_method, seed, model, data_path,
                            proj_max_batch_size, temp_save_dir,
                            obs_noise, query_dataset):
    """
    Compute coreset indices for the provided query set using the given obs_noise.
    No retry: if the Cholesky decomposition fails at this obs_noise, the error propagates.

    Args:
        dataset (str): Dataset name ('cifar10')
        tda_method (str): One of 'infogain', 'infogain_approx', 'infoloss'
        seed (int): Random seed
        model (torch.nn.Module): Trained model
        data_path (str): Path to dataset
        proj_max_batch_size (int): Maximum batch size for TRAK projection
        temp_save_dir (str): Temporary directory for intermediate TRAK files
        obs_noise (float): Observation noise to use (exact, no retry)
        query_dataset: Pre-subsampled query dataset

    Returns:
        list: Selected coreset training indices (length == CORESET_SIZE)
    """
    print(f"Computing {tda_method} coreset indices (obs_noise={obs_noise})...")

    batch_size = 128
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

    # Unique save dir to avoid clashes with concurrent jobs
    ntk_suffix = "_ntk" if NTK_PARAMETERIZATION else ""
    hash_input = f"{dataset}_{tda_method}_{seed}_{obs_noise}{ntk_suffix}_coreset_tune"
    unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
    save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
    print(f"Generated unique save directory: {save_dir}")
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)

    if NTK_PARAMETERIZATION:
        print("Applying NTK parameterization...")
        model = convert_to_ntk(model, std_w=1.0, std_b=1.0)

    model.eval()
    model.float()

    print(f"Computing TRAK projected jacobian features with embedding_dim={EMBEDDING_DIM}")
    traker = TRAKer(
        model=model,
        task='image_classification',
        save_dir=save_dir,
        proj_dim=EMBEDDING_DIM,
        train_set_size=len(loader_train.dataset),
        use_half_precision=False,
        score_computer=CpuInvScoreComputer,
        projector_seed=seed,
        proj_max_batch_size=proj_max_batch_size
    )
    traker.normalize_factor = torch.sqrt(
        torch.tensor(traker.proj_dim, dtype=torch.float32)
    )

    # Featurize training set
    print("Computing features for training set...")
    traker.load_checkpoint(model.state_dict(), model_id=0)
    for batch in tqdm(loader_train, desc="Computing TRAK features for train data", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        images, labels = batch
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        traker.featurize(batch=[images, labels], num_samples=images.shape[0])

    traker.saver.load_current_store(0)
    features_train = torch.as_tensor(traker.saver.current_store["grads"], device=device).float()
    print(f"Training features shape: {features_train.shape}")

    # Featurize query set
    print("Computing features for query set...")
    traker.start_scoring_checkpoint(
        exp_name=tda_method,
        checkpoint=model.state_dict(),
        model_id=0,
        num_targets=num_query
    )
    for batch in tqdm(loader_query, desc="Computing TRAK features for query set", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        images, labels = batch
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        compute_test_gradients_without_finalization(traker, batch=[images, labels], num_samples=images.shape[0])

    traker.saver.load_current_store(0, tda_method, num_query)
    features_query = torch.as_tensor(traker.saver.current_store[f"{tda_method}_grads"], device=device).float()
    print(f"Query features shape: {features_query.shape}")

    # Clean up TRAK temp files
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)

    obs_noise_tensor = torch.tensor(obs_noise, dtype=torch.float32, device=features_train.device)

    if tda_method == 'infogain':
        coreset_indices = greedy_optimize_obj1_ws_multiquery(
            features_train, features_query, CORESET_SIZE, obs_noise_tensor, var_approx=False
        )
    elif tda_method == 'infogain_approx':
        coreset_indices = greedy_optimize_obj1_ws_multiquery(
            features_train, features_query, CORESET_SIZE, obs_noise_tensor, var_approx=True
        )
    elif tda_method == 'infoloss':
        coreset_indices = greedy_optimize_obj2_ws_multiquery(
            features_train, features_query, CORESET_SIZE, obs_noise_tensor
        )
    else:
        raise ValueError(f"Unsupported TDA method: {tda_method}")

    print(f"Selected {len(coreset_indices)} coreset indices using {tda_method}")
    return coreset_indices


# --------------------------------------------------------------------------- #
#  Export results
# --------------------------------------------------------------------------- #
def export_results(result_dict):
    results_dir = os.path.join(project_root, 'results_coreset')
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, 'hyperparam_coreset_cifar10.jsonl')
    with open(results_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result_dict) + '\n')
    print(f"\nResults exported to: {results_file}")
    print(f"Run ID: {result_dict.get('run_id', 'unknown')}")


# --------------------------------------------------------------------------- #
#  Main function
# --------------------------------------------------------------------------- #
def main(dataset, seed, tda_method, obs_noise, proj_max_batch_size, temp_save_dir):

    if tda_method not in ['infogain', 'infogain_approx', 'infoloss']:
        raise ValueError(f"tda_coreset_tune.py only supports infogain/infogain_approx/infoloss, got '{tda_method}'")

    print(f"Starting {dataset.upper()} Coreset Obs-Noise Tuning with:")
    print(f"  Dataset:               {dataset}")
    print(f"  Seed:                  {seed}")
    print(f"  TDA method:            {tda_method}")
    print(f"  Observation noise:     {obs_noise}")
    print(f"  Coreset size:          {CORESET_SIZE}")
    print(f"  Query subsample size:  {QUERY_SUBSAMPLE_SIZE}")
    print(f"  Proj max batch size:   {proj_max_batch_size}")
    print(f"  NTK parameterization:  {NTK_PARAMETERIZATION}")

    set_seed(seed, deterministic=True)
    print(f"Random seed set to {seed}")

    # ------------------------------------------------------------------ #
    #  Step 1: Train model on full dataset
    # ------------------------------------------------------------------ #
    print("\n" + "="*50)
    print("STEP 1: Training ResNet9 on CIFAR-10")
    print("="*50)

    batch_size = 512
    epochs = 24
    data_path = os.path.join(project_root, 'data')

    loaders = create_loaders(dataset,
        data_path=data_path,
        batch_size=batch_size,
        seed=seed,
        num_epochs=epochs
    )

    model = construct_rn9()
    model = model.to(memory_format=torch.channels_last).to(device)
    init_state = capture_init_state(model)

    print("Training model on full dataset...")
    model = train(dataset, model, loaders['train'], epochs=epochs)
    print("Initial training complete!")

    # ------------------------------------------------------------------ #
    #  Step 2: Split test_hyperparam into query and eval sets
    # ------------------------------------------------------------------ #
    print("\n" + "="*50)
    print("STEP 2: Splitting test_hyperparam into query and eval sets")
    print("="*50)

    test_hyperparam_dataset = loaders['test_hyperparam'].dataset
    query_dataset, query_subsample_indices = subsample_dataset(
        test_hyperparam_dataset, QUERY_SUBSAMPLE_SIZE, seed
    )
    query_index_set = set(query_subsample_indices)
    eval_indices = [i for i in range(len(test_hyperparam_dataset)) if i not in query_index_set]
    eval_dataset = torch.utils.data.Subset(test_hyperparam_dataset, eval_indices)
    eval_loader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=True
    )

    print(f"test_hyperparam split: {len(query_dataset)} query, {len(eval_dataset)} eval")

    # Baseline accuracy on the eval portion of test_hyperparam
    model.eval()
    model.float()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(eval_loader, desc="Baseline eval", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    baseline_acc = correct / total
    print(f"Baseline accuracy on eval portion of test_hyperparam: {baseline_acc*100:.2f}%")

    # ------------------------------------------------------------------ #
    #  Step 3: Compute coreset indices via attribution
    # ------------------------------------------------------------------ #
    print("\n" + "="*50)
    print("STEP 3: Computing coreset via attribution")
    print("="*50)

    coreset_indices = None
    attribution_failed = False
    failure_reason = None

    try:
        coreset_indices = compute_coreset_indices(
            dataset=dataset,
            tda_method=tda_method,
            seed=seed,
            model=model,
            data_path=data_path,
            proj_max_batch_size=proj_max_batch_size,
            temp_save_dir=temp_save_dir,
            obs_noise=obs_noise,
            query_dataset=query_dataset
        )
    except torch._C._LinAlgError as e:
        attribution_failed = True
        failure_reason = f"LinAlgError: {str(e)}"
        print(f"Attribution failed with LinAlgError: {e}")
    except RuntimeError as e:
        attribution_failed = True
        failure_reason = f"RuntimeError: {str(e)}"
        print(f"Attribution failed with RuntimeError: {e}")

    if attribution_failed:
        result_dict = {
            "run_id": f"seed={seed}|tda={tda_method}|obs_noise={obs_noise}",
            "seed": seed,
            "tda_method": tda_method,
            "obs_noise": obs_noise,
            "dataset": dataset,
            "coreset_size": CORESET_SIZE,
            "query_subsample_size": QUERY_SUBSAMPLE_SIZE,
            "proj_dim": EMBEDDING_DIM,
            "ntk_parameterization": NTK_PARAMETERIZATION,
            "baseline_test_accuracy": float(baseline_acc),
            "coreset_test_accuracy": None,
            "failed": True,
            "failure_reason": failure_reason
        }
        export_results(result_dict)
        return

    # ------------------------------------------------------------------ #
    #  Step 4: Retrain on coreset and evaluate
    # ------------------------------------------------------------------ #
    print("\n" + "="*50)
    print("STEP 4: Retraining on coreset and evaluating")
    print("="*50)

    num_train = len(loaders['train'].dataset)
    coreset_set = set(coreset_indices)
    indices_to_remove = [i for i in range(num_train) if i not in coreset_set]

    loaders_coreset = create_loaders(dataset,
        data_path=data_path,
        batch_size=min(batch_size, CORESET_SIZE),
        augment=True,
        train_examples_remove=indices_to_remove,
        drop_last_train=False,
        seed=seed,
        num_epochs=epochs
    )

    print(f"Training on coreset of size {len(loaders_coreset['train'].sampler)}...")

    model_coreset = construct_rn9()
    model_coreset = model_coreset.to(memory_format=torch.channels_last).to(device)
    reset_model_to_init(model_coreset, init_state)
    model_coreset = train(dataset, model_coreset, loaders_coreset['train'], epochs=epochs)

    model_coreset.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(eval_loader, desc="Evaluating coreset model", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast(device):
                logits = model_coreset(images)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    coreset_acc = correct / total
    print(f"Coreset model accuracy on eval portion of test_hyperparam: {coreset_acc*100:.2f}%")

    # ------------------------------------------------------------------ #
    #  Export results
    # ------------------------------------------------------------------ #
    result_dict = {
        "run_id": f"seed={seed}|tda={tda_method}|obs_noise={obs_noise}",
        "seed": seed,
        "tda_method": tda_method,
        "obs_noise": obs_noise,
        "dataset": dataset,
        "coreset_size": CORESET_SIZE,
        "query_subsample_size": QUERY_SUBSAMPLE_SIZE,
        "proj_dim": EMBEDDING_DIM,
        "ntk_parameterization": NTK_PARAMETERIZATION,
        "baseline_test_accuracy": float(baseline_acc),
        "coreset_test_accuracy": float(coreset_acc),
        "failed": False
    }
    export_results(result_dict)

    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Baseline accuracy (test_hyperparam eval): {baseline_acc*100:.2f}%")
    print(f"Coreset accuracy  (test_hyperparam eval): {coreset_acc*100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Observation noise tuning for coreset TDA methods on CIFAR-10")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10"],
                        help="Dataset to use (default: cifar10)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--tda_method", type=str, required=True,
                        choices=['infogain', 'infogain_approx', 'infoloss'],
                        help="TDA method to tune")
    parser.add_argument("--obs_noise", type=float, required=True,
                        help="Observation noise value to evaluate")
    parser.add_argument("--proj_max_batch_size", type=int, default=32, choices=[16, 32],
                        help="Maximum batch size for TRAK projection (default: 32)")
    parser.add_argument("--temp_save_dir", type=str, default="/home/dharmesh/scratch/",
                        help="Temporary directory for saving intermediate files")

    args = parser.parse_args()
    main(**vars(args))
