'''
Extract TDA attribution information for test examples (Appendix visualization).
This script computes attribution sets for three test examples using multiple TDA methods:
- Information Gain (info_gain)
- Information Gain with Variance Approximation (info_gain_variance_approx)
- Information Loss (info_loss)
- TRAK (trak)
- TRAK without Q normalization (trak_noq)
- Kroninfluence (kroninfluence)
- RepSim (repsim)
- TracIn (tracin)

The results are saved to a summary file for later visualization in the appendix.
'''
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import shutil
from pathlib import Path
import sys
import time
from tqdm.auto import tqdm
import numpy as np
import torch
from torch.amp import autocast
import torchvision
import warnings
import hashlib

from trak import TRAKer
from trak.modelout_functions import ImageClassificationModelOutput
from kronfluence.analyzer import Analyzer, prepare_model
from kronfluence.arguments import ScoreArguments
from kronfluence.utils.dataset import DataLoaderKwargs
warnings.filterwarnings('ignore')

project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# local imports
from my_lib.models import construct_rn9
from my_lib.train_utils import set_seed, CIFAR10_MEAN, CIFAR10_STD
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization, KthLogitModelOutput, finalize_scores_noQ
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws
from my_lib.nn import convert_to_ntk
from my_lib.kroninfluence_utils import ClassificationTask
from my_lib.repsim import compute_repsim_scores
from my_lib.tracin import compute_tracin_final_scores_with_margin

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Configuration parameters
embedding_dim = 4096
subset_size = 10  # Number of attributed train examples
seed = 0
override_results = True
ntk_parameterization = True
temp_save_dir = '/dev/shm/'  # Temporary directory for intermediate files

# Set global seed
set_seed(seed, deterministic=True)

# Target test indices we care about
target_indices = [7, 21, 22]

# Create standard CIFAR10 dataloaders
batch_size = 128

# Define transforms for CIFAR10 (no augmentation)
transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
])

# Create datasets
train_dataset = torchvision.datasets.CIFAR10(
    root=os.path.join(project_root, 'data'),
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root=os.path.join(project_root, 'data'),
    train=False,
    download=True,
    transform=transform
)

# Create dataloaders
loader_train = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

loader_test = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

# Load the model checkpoint
ckpt_file = os.path.join(project_root, 'demo_cifar10', 'resnet9_cifar10.pth')
ckpt = torch.load(ckpt_file, map_location='cpu')
model = construct_rn9().to(memory_format=torch.channels_last).to(device)
model.load_state_dict(ckpt)
model = model.eval()

# Ensure float32 precision
model.float()

# Load raw CIFAR-10 datasets to get labels of target test examples
ds_train = torchvision.datasets.CIFAR10(root=os.path.join(project_root, 'data'), download=True, train=True)
ds_val = torchvision.datasets.CIFAR10(root=os.path.join(project_root, 'data'), download=True, train=False)

# Determine which logits we need based on target test examples
target_logits = set()
for target_idx in target_indices:
    test_label = ds_val[target_idx][1]
    target_logits.add(test_label)
print(f"Target test indices: {target_indices}")
print(f"Target logits needed: {sorted(target_logits)}")

features_train_all = {}
features_test_all = {}

# Only compute features for logits we need (for info-gain methods)
# Apply NTK parameterization for info-gain feature computation
print("\nComputing features for information theoretic methods...")
if ntk_parameterization:
    print("Applying NTK parameterization for info-gain feature computation...")
    model_infogain = convert_to_ntk(model, std_w=1.0, std_b=1.0)
    model_infogain = model_infogain.eval().float()
else:
    model_infogain = model

for k in sorted(target_logits):
    # Set up temporary directory for TRAK intermediate files
    save_dir = f'/dev/shm/{"info_gain_ntk_results" if ntk_parameterization else "info_gain_results"}/logit_{k}'

    # Handle directory setup based on override_results flag
    if override_results:
        print(f"Cleaning up temporary directory: {save_dir}")
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        os.makedirs(save_dir, exist_ok=True)
    else:
        if not os.path.exists(save_dir):
            raise FileNotFoundError(f"Directory {save_dir} does not exist. Set override_results=True to recompute intermediate results.")

    # Set up the TRAKer class
    print(f"Computing TRAK projected jacobian features for logit {k} with embedding_dim={embedding_dim}")

    traker = TRAKer(model=model_infogain,
                    task=KthLogitModelOutput(k=k),
                    save_dir=save_dir,
                    proj_dim=embedding_dim,
                    train_set_size=len(loader_train.dataset),
                    use_half_precision=False,
                    score_computer=CpuInvScoreComputer,
                    projector_seed=seed
            )
    
    # Override the normalize factor
    traker.normalize_factor = torch.sqrt(
        torch.tensor(traker.proj_dim, dtype=torch.float32)
    )

    # Compute TRAK features for train data
    print(f"Computing features for training set for logit {k}...")
    start_time_train = time.time()
    traker.load_checkpoint(model_infogain.state_dict(), model_id=0)

    if override_results:
        for batch in tqdm(loader_train, desc=f"Computing TRAK features for train data for logit {k}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            traker.featurize(batch=batch, num_samples=batch[0].shape[0])

    # Load train jacobians/gradients from TRAK's saved files
    traker.saver.load_current_store(0)
    features_train = torch.as_tensor(traker.saver.current_store["grads"], device=device).float()

    end_time_train = time.time()
    print(f"Training features for logit {k} computation completed in {end_time_train - start_time_train:.2f} seconds")

    # Compute TRAK scores/features for test data
    print(f"Computing features for test set for logit {k}...")
    start_time_test = time.time()
    traker.start_scoring_checkpoint(exp_name='trak',
                                    checkpoint=model_infogain.state_dict(),
                                    model_id=0,
                                    num_targets=len(loader_test.dataset))

    if override_results:
        for batch in tqdm(loader_test, desc=f"Computing TRAK scores for test data for logit {k}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            compute_test_gradients_without_finalization(traker, batch=batch, num_samples=batch[0].shape[0])

    # Load test features from TRAK's saved files
    traker.saver.load_current_store(0, 'trak', len(loader_test.dataset))
    features_test = torch.as_tensor(traker.saver.current_store["trak_grads"], device=device).float()

    end_time_test = time.time()
    print(f"Test features for logit {k} computation completed in {end_time_test - start_time_test:.2f} seconds")

    features_train_all[k] = features_train
    features_test_all[k] = features_test


def retry_greedy_optimization(func, features_train, test_feature, subset_size, start_obs_noise, **kwargs):
    """
    Retry greedy optimization with increasing observation noise to handle Cholesky decomposition errors.
    """
    current_noise = start_obs_noise
    obs_noise_values = []
    while current_noise <= 1e6:
        obs_noise_values.append(current_noise)
        current_noise *= 10
    
    for obs_noise_val in obs_noise_values:
        try:
            obs_noise_tensor = torch.tensor(obs_noise_val, dtype=torch.float32, device=features_train.device)
            print(f"    Trying with observation noise: {obs_noise_val}")
            
            result = func(features_train, test_feature, subset_size, obs_noise_tensor, **kwargs)
            print(f"    Success with observation noise: {obs_noise_val}")
            return result
            
        except torch._C._LinAlgError as e:
            if "not positive-definite" in str(e):
                print(f"    Cholesky error with obs_noise={obs_noise_val}: {str(e)}")
                if obs_noise_val == obs_noise_values[-1]:
                    print("    All observation noise values failed. Giving up.")
                    raise RuntimeError(f"Could not complete Cholesky decomposition even with maximum observation noise (1e6). Original error: {str(e)}")
                continue
            else:
                raise
        except Exception as e:
            raise
    
    raise RuntimeError("Unexpected error in retry mechanism")


def compute_trak_attributions(model, loader_train, loader_test, target_indices, subset_size, seed, use_noq=False):
    """
    Compute TRAK attributions for multiple test examples.
    
    Args:
        model: The trained model
        loader_train: Training data loader
        loader_test: Test data loader
        target_indices: List of test indices to compute attributions for
        subset_size: Number of top train examples to return
        seed: Random seed for projection
        use_noq: Whether to use TRAK_noQ variant (default: False)
        
    Returns:
        Dictionary mapping test_idx -> list of train indices
    """
    method_name = "TRAK_noQ" if use_noq else "TRAK"
    print(f"\nComputing {method_name} attributions...")
    
    # Set up temporary directory
    hash_input = f"trak_extract_{seed}_{use_noq}"
    unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
    save_dir = os.path.join(temp_save_dir, f'trak_{unique_hash}')
    print(f"Save directory: {save_dir}")
    
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    
    # Ensure model is in eval mode and float32
    model.eval()
    model.float()
    
    # Set up TRAKer
    traker = TRAKer(
        model=model,
        task='image_classification',
        save_dir=save_dir,
        proj_dim=embedding_dim,
        train_set_size=len(loader_train.dataset),
        use_half_precision=False,
        projector_seed=seed,
        score_computer=CpuInvScoreComputer
    )
    
    # Compute train features
    print("Computing TRAK features for train data...")
    traker.load_checkpoint(model.state_dict(), model_id=0)
    for batch in tqdm(loader_train, desc="Train features", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        images, labels = batch
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        traker.featurize(batch=[images, labels], num_samples=images.shape[0])
    
    traker.finalize_features()
    
    # Compute test features
    print("Computing TRAK scores for test data...")
    traker.start_scoring_checkpoint(
        exp_name='trak_extract',
        checkpoint=model.state_dict(),
        model_id=0,
        num_targets=len(loader_test.dataset)
    )
    
    for batch in tqdm(loader_test, desc="Test features", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        images, labels = batch
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        traker.score(batch=[images, labels], num_samples=images.shape[0])
    
    # Finalize scores
    if use_noq:
        scores = finalize_scores_noQ(traker, 'trak_extract', model_ids=[0])
    else:
        scores = traker.finalize_scores(exp_name='trak_extract')
    
    # Clean up
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    
    # Extract top attributions for each target
    results = {}
    for target_idx in target_indices:
        target_scores = scores[:, target_idx]
        top_indices = np.argsort(target_scores)[-subset_size:][::-1]
        results[target_idx] = top_indices.tolist()
    
    return results


def compute_kroninfluence_attributions(model, train_dataset, test_dataset, target_indices, subset_size, seed):
    """
    Compute Kroninfluence attributions for multiple test examples.
    
    Args:
        model: The trained model
        train_dataset: Training dataset
        test_dataset: Test dataset (should contain all test examples)
        target_indices: List of test indices to compute attributions for
        subset_size: Number of top train examples to return
        seed: Random seed
        
    Returns:
        Dictionary mapping test_idx -> list of train indices
    """
    print("\nComputing Kroninfluence attributions...")
    
    # Set up temporary directory
    hash_input = f"kroninfluence_extract_{seed}"
    unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
    save_dir = os.path.join(temp_save_dir, f'kroninfluence_{unique_hash}')
    print(f"Save directory: {save_dir}")
    
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    
    # Ensure model is in eval mode and float32
    model.eval()
    model.float()
    
    # Define task and prepare model
    task = ClassificationTask()
    model_prepared = prepare_model(model, task)
    
    # Set up analyzer
    analyzer = Analyzer(
        analysis_name="cifar10_tda",
        model=model_prepared,
        task=task,
        output_dir=save_dir
    )
    
    # Configure dataloader
    num_workers = 4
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
        per_device_batch_size=512,
        overwrite_output_dir=True,
    )
    
    # Compute pairwise scores for target indices
    print(f"Computing pairwise scores for {len(target_indices)} test examples...")
    analyzer.compute_pairwise_scores(
        scores_name="ekfac_scores",
        factors_name="ekfac",
        query_dataset=test_dataset,
        query_indices=target_indices,
        train_dataset=train_dataset,
        per_device_query_batch_size=1,
        per_device_train_batch_size=512,
        overwrite_output_dir=True,
    )
    
    # Load scores
    scores = analyzer.load_pairwise_scores("ekfac_scores")["all_modules"]
    scores = scores.detach().cpu().numpy()
    
    # Clean up
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    
    # Extract top attributions for each target
    results = {}
    for i, target_idx in enumerate(target_indices):
        target_scores = scores[i, :]
        top_indices = np.argsort(target_scores)[-subset_size:][::-1]
        results[target_idx] = top_indices.tolist()
    
    return results


def compute_repsim_attributions(model, loader_train, loader_test, target_indices, subset_size):
    """
    Compute RepSim attributions for multiple test examples.
    
    Args:
        model: The trained model
        loader_train: Training data loader
        loader_test: Test data loader
        target_indices: List of test indices to compute attributions for
        subset_size: Number of top train examples to return
        
    Returns:
        Dictionary mapping test_idx -> list of train indices
    """
    print("\nComputing RepSim attributions...")
    
    # Ensure model is in eval mode and float32
    model.eval()
    model.float()
    
    # Compute RepSim scores
    print("Computing RepSim similarity scores...")
    scores = compute_repsim_scores(model, loader_train, loader_test, device)
    scores = scores.detach().cpu().numpy()
    
    # Extract top attributions for each target
    results = {}
    for target_idx in target_indices:
        target_scores = scores[target_idx, :]
        top_indices = np.argsort(target_scores)[-subset_size:][::-1]
        results[target_idx] = top_indices.tolist()
    
    return results


def compute_tracin_attributions(model, loader_train, loader_test, target_indices, subset_size):
    """
    Compute TracIn attributions for multiple test examples.
    
    Args:
        model: The trained model
        loader_train: Training data loader
        loader_test: Test data loader
        target_indices: List of test indices to compute attributions for
        subset_size: Number of top train examples to return
        
    Returns:
        Dictionary mapping test_idx -> list of train indices
    """
    print("\nComputing TracIn attributions...")
    
    # Ensure model is in eval mode and float32
    model.eval()
    model.float()
    
    # Compute TracIn scores
    print("Computing TracIn influence scores...")
    scores = compute_tracin_final_scores_with_margin(model, loader_train, loader_test, device)
    scores = scores.detach().cpu().numpy()
    
    # Extract top attributions for each target
    results = {}
    for target_idx in target_indices:
        target_scores = scores[target_idx, :]
        top_indices = np.argsort(target_scores)[-subset_size:][::-1]
        results[target_idx] = top_indices.tolist()
    
    return results


# CIFAR-10 class names
cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Compute attributions for all methods and specific test indices
attribution_results = {}

print(f"\nComputing attributions for test images...")

# Define methods with their specific observation noise values
greedy_methods_config = [
    ("info_gain", {"func": greedy_optimize_obj1_ws, "kwargs": {"var_approx": False}, "obs_noise": 1e5}),
    ("info_gain_variance_approx", {"func": greedy_optimize_obj1_ws, "kwargs": {"var_approx": True}, "obs_noise": 1e5}),
    ("info_loss", {"func": greedy_optimize_obj2_ws, "kwargs": {}, "obs_noise": 1e-6})
]

# Compute greedy optimization methods (info_gain, info_loss)
for method_name, method_config in greedy_methods_config:
    print(f"\nComputing {method_name}...")
    attribution_results[method_name] = {}
    
    for target_idx in target_indices:
        test_label = ds_val[target_idx][1]
        test_point = features_test_all[test_label][target_idx]  # Shape: [embedding_dim]
        
        # Time the attribution method computation
        start_time = time.time()
        obs_noise = method_config["obs_noise"]
        print(f"  Test index {target_idx} - Starting with observation noise: {obs_noise}")
        
        attributed_indices = retry_greedy_optimization(
            method_config["func"],
            features_train_all[test_label],
            test_point, 
            subset_size,
            obs_noise,
            **method_config["kwargs"]
        )
        end_time = time.time()
        computation_time = end_time - start_time
        
        # Convert to Python list for JSON serialization
        attribution_results[method_name][target_idx] = {
            "train_indices": attributed_indices.cpu().tolist() if torch.is_tensor(attributed_indices) else list(attributed_indices),
            "test_label": int(test_label),
            "test_label_name": cifar10_classes[test_label],
            "computation_time": computation_time
        }
        
        print(f"  Target {target_idx} ({cifar10_classes[test_label]}): {attribution_results[method_name][target_idx]['train_indices']} (computed in {computation_time:.3f}s)")

# Compute TRAK attributions (computes all test examples at once)
print(f"\nComputing TRAK attributions...")
start_time = time.time()
trak_results = compute_trak_attributions(model, loader_train, loader_test, target_indices, subset_size, seed, use_noq=False)
end_time = time.time()
total_time = end_time - start_time
print(f"TRAK computation completed in {total_time:.3f}s")

attribution_results['trak'] = {}
for target_idx in target_indices:
    test_label = ds_val[target_idx][1]
    attribution_results['trak'][target_idx] = {
        "train_indices": trak_results[target_idx],
        "test_label": int(test_label),
        "test_label_name": cifar10_classes[test_label],
        "computation_time": total_time / len(target_indices)  # Amortized time
    }
    print(f"  Target {target_idx} ({cifar10_classes[test_label]}): {trak_results[target_idx]}")

# Compute TRAK_noQ attributions
print(f"\nComputing TRAK_noQ attributions...")
start_time = time.time()
trak_noq_results = compute_trak_attributions(model, loader_train, loader_test, target_indices, subset_size, seed, use_noq=True)
end_time = time.time()
total_time = end_time - start_time
print(f"TRAK_noQ computation completed in {total_time:.3f}s")

attribution_results['trak_noq'] = {}
for target_idx in target_indices:
    test_label = ds_val[target_idx][1]
    attribution_results['trak_noq'][target_idx] = {
        "train_indices": trak_noq_results[target_idx],
        "test_label": int(test_label),
        "test_label_name": cifar10_classes[test_label],
        "computation_time": total_time / len(target_indices)  # Amortized time
    }
    print(f"  Target {target_idx} ({cifar10_classes[test_label]}): {trak_noq_results[target_idx]}")

# Compute Kroninfluence attributions
print(f"\nComputing Kroninfluence attributions...")
start_time = time.time()
kroninfluence_results = compute_kroninfluence_attributions(model, train_dataset, test_dataset, target_indices, subset_size, seed)
end_time = time.time()
total_time = end_time - start_time
print(f"Kroninfluence computation completed in {total_time:.3f}s")

attribution_results['kroninfluence'] = {}
for target_idx in target_indices:
    test_label = ds_val[target_idx][1]
    attribution_results['kroninfluence'][target_idx] = {
        "train_indices": kroninfluence_results[target_idx],
        "test_label": int(test_label),
        "test_label_name": cifar10_classes[test_label],
        "computation_time": total_time / len(target_indices)  # Amortized time
    }
    print(f"  Target {target_idx} ({cifar10_classes[test_label]}): {kroninfluence_results[target_idx]}")

# Compute RepSim attributions
print(f"\nComputing RepSim attributions...")
start_time = time.time()
repsim_results = compute_repsim_attributions(model, loader_train, loader_test, target_indices, subset_size)
end_time = time.time()
total_time = end_time - start_time
print(f"RepSim computation completed in {total_time:.3f}s")

attribution_results['repsim'] = {}
for target_idx in target_indices:
    test_label = ds_val[target_idx][1]
    attribution_results['repsim'][target_idx] = {
        "train_indices": repsim_results[target_idx],
        "test_label": int(test_label),
        "test_label_name": cifar10_classes[test_label],
        "computation_time": total_time / len(target_indices)  # Amortized time
    }
    print(f"  Target {target_idx} ({cifar10_classes[test_label]}): {repsim_results[target_idx]}")

# Compute TracIn attributions
print(f"\nComputing TracIn attributions...")
start_time = time.time()
tracin_results = compute_tracin_attributions(model, loader_train, loader_test, target_indices, subset_size)
end_time = time.time()
total_time = end_time - start_time
print(f"TracIn computation completed in {total_time:.3f}s")

attribution_results['tracin'] = {}
for target_idx in target_indices:
    test_label = ds_val[target_idx][1]
    attribution_results['tracin'][target_idx] = {
        "train_indices": tracin_results[target_idx],
        "test_label": int(test_label),
        "test_label_name": cifar10_classes[test_label],
        "computation_time": total_time / len(target_indices)  # Amortized time
    }
    print(f"  Target {target_idx} ({cifar10_classes[test_label]}): {tracin_results[target_idx]}")

# Save results to JSON file
output_dir = os.path.join(project_root, 'scripts_plotting', 'paper_ready', 'summaries')
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(output_dir, 'tda_examples_attributions.json')

# Create output structure
output_data = {
    "config": {
        "embedding_dim": embedding_dim,
        "subset_size": subset_size,
        "seed": seed,
        "ntk_parameterization": ntk_parameterization,
        "target_indices": target_indices
    },
    "attributions": attribution_results
}

with open(output_file, 'w') as f:
    json.dump(output_data, f, indent=2)

print(f"\n" + "="*80)
print(f"Attribution results saved to: {output_file}")
print("="*80)
print("\nSummary:")
for method_name in attribution_results.keys():
    print(f"\n{method_name}:")
    for target_idx in target_indices:
        result = attribution_results[method_name][target_idx]
        print(f"  Test index {target_idx} ({result['test_label_name']}): {len(result['train_indices'])} train examples")

print("\nExtraction completed successfully!")

