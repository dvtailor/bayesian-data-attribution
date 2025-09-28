import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import shutil
from pathlib import Path
import sys
import time
from tqdm.auto import tqdm
import numpy as np
import torch
from torch.amp import autocast
import warnings
import random

from trak import TRAKer
warnings.filterwarnings('ignore')

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# local imports
from my_lib.badnets_cifar10 import create_cifar10_loaders_badnets
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization, KthLogitModelOutput
from my_lib.models import construct_rn9
from my_lib.train_utils import set_seed
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws
from my_lib.nn import convert_to_ntk

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Configuration parameters
embedding_dim = 4096 #8192 # 20480
override_results = False  # If True, recompute all intermediate results; if False, use existing results
ntk_parameterization = True
obs_noise = 1e4 #None  # If None, use retry mechanism starting at 1e-6 and increasing by 10x until success or 1e6

# Set global seed
seed = 0
set_seed(seed, deterministic=True)

# Create backdoored CIFAR-10 loaders
batch_size = 128
trak_loaders, poisoned_train_indices = create_cifar10_loaders_badnets(
    data_path=os.path.join(project_root, 'data'),
    backdoor_prop=0.01,
    batch_size=batch_size,
    augment=False,
    shuffle_train=False,
    drop_last_train=False,
    seed=seed,
)

loader_train = trak_loaders['train']
loader_targets = trak_loaders['test']

# Load the backdoor model checkpoint
ckpt_file = os.path.join(project_root, 'demo_cifar10_backdoor', 'resnet9_cifar10_backdoor.pth')
if not os.path.exists(ckpt_file):
    raise FileNotFoundError(f'Checkpoint not found at {ckpt_file}.')

print(f'Loading backdoor model from {ckpt_file}')
model = construct_rn9().to(memory_format=torch.channels_last).to(device)
model.load_state_dict(torch.load(ckpt_file, map_location=device))

#### NTK Parameterization #####
if ntk_parameterization:
    model = convert_to_ntk(model, std_w=1.0, std_b=1.0)
    
model = model.eval()

# Ensure float32 precision
model.float()

print(f'Model loaded successfully!')

# Calculate the size of attributed set
backdoor_prop = 0.01
attributed_set_size = int(backdoor_prop * 5000)  # Should be 50
print(f"Attribution set size: {attributed_set_size}")

# CIFAR-10 has 10 classes
n_classes = 10
features_train_all = {}
features_test_all = {}

print("Computing TRAK projected jacobian features for all logits...")

for k in range(n_classes):
    # Set up temporary directory for TRAK intermediate files
    save_dir = f'/home/dharmesh/scratch/{"infogain_ntk_results_backdoor" if ntk_parameterization else "infogain_results_backdoor"}/logit_{k}'

    # Handle directory setup based on override_results flag
    if override_results:
        print(f"Cleaning up temporary directory: {save_dir}")
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
            print(f"Successfully removed {save_dir}")
        else:
            print(f"Directory {save_dir} does not exist, no cleanup needed")
    else:
        if not os.path.exists(save_dir):
            print(f"Directory {save_dir} does not exist. Set override_results=True to recompute intermediate results.")
            continue

    # Set up the TRAKer class for computing projected jacobian features
    print(f"Computing TRAK projected jacobian features for logit {k} with embedding_dim={embedding_dim}")

    traker = TRAKer(model=model,
                    task=KthLogitModelOutput(k=k),
                    save_dir=save_dir,
                    proj_dim=embedding_dim,
                    train_set_size=len(loader_train.dataset),
                    use_half_precision=False,  # Use float32 precision
                    score_computer=CpuInvScoreComputer,
                    projector_seed=seed
            )
    
    # Override the normalize factor to be the square root of the projection dimension
    traker.normalize_factor = torch.sqrt(
        torch.tensor(traker.proj_dim, dtype=torch.float32)
    )

    # Compute TRAK features for train data
    print(f"Computing features for training set for logit {k}...")
    start_time_train = time.time()
    traker.load_checkpoint(model.state_dict(), model_id=0)

    if override_results:
        for batch in tqdm(loader_train, desc=f"Computing TRAK features for train data for logit {k}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            traker.featurize(batch=batch, num_samples=batch[0].shape[0])

    # Load train jacobians/gradients from TRAK's saved files (keep on CPU to avoid OOM)
    traker.saver.load_current_store(0)  # model_id=0
    features_train = torch.as_tensor(traker.saver.current_store["grads"], device='cpu').float()

    end_time_train = time.time()
    print(f"Training features for logit {k} computation completed in {end_time_train - start_time_train:.2f} seconds")
    print(f"Training features shape: {features_train.shape}")
    print(f"Training features dtype: {features_train.dtype}")

    # Compute TRAK scores/features for test data
    print(f"Computing features for test set for logit {k}...")
    start_time_test = time.time()
    traker.start_scoring_checkpoint(exp_name='trak',
                                    checkpoint=model.state_dict(),
                                    model_id=0,
                                    num_targets=len(loader_targets.dataset))

    if override_results:
        for batch in tqdm(loader_targets, desc=f"Computing TRAK scores for test data for logit {k}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            compute_test_gradients_without_finalization(traker, batch=batch, num_samples=batch[0].shape[0])

    # Load test features from TRAK's saved files (keep on CPU to avoid OOM)
    traker.saver.load_current_store(0, 'trak', len(loader_targets.dataset))  # model_id=0, exp_name, num_targets
    features_test = torch.as_tensor(traker.saver.current_store["trak_grads"], device='cpu').float()

    end_time_test = time.time()
    print(f"Test features for logit {k} computation completed in {end_time_test - start_time_test:.2f} seconds")
    print(f"Test features shape: {features_test.shape}")
    print(f"Test features dtype: {features_test.dtype}")

    features_train_all[k] = features_train
    features_test_all[k] = features_test

print("Feature computation completed. Starting evaluation...")
print(f"Observation noise configuration: {'fixed at ' + str(obs_noise) if obs_noise is not None else 'auto-retry mechanism'}")

def retry_greedy_optimization(func, features_train, test_feature, subset_size, **kwargs):
    """
    Retry greedy optimization with increasing observation noise to handle Cholesky decomposition errors.
    Starts with 1e-6 and increases by factor of 10 until 1e6, then gives up.
    
    Args:
        func: The greedy optimization function to call
        features_train: Training features tensor
        test_feature: Test feature tensor  
        subset_size: Maximum subset size
        **kwargs: Additional arguments (e.g., var_approx for greedy_optimize_obj1_ws)
    """
    obs_noise_values = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
    
    for obs_noise_val in obs_noise_values:
        try:
            # Convert observation noise to tensor
            obs_noise_tensor = torch.tensor(obs_noise_val, dtype=torch.float32, device=features_train.device)
            print(f"    Trying with observation noise: {obs_noise_val}")
            
            result = func(features_train, test_feature, subset_size, obs_noise_tensor, **kwargs)
            print(f"    Success with observation noise: {obs_noise_val}")
            return result
            
        except torch._C._LinAlgError as e:
            if "not positive-definite" in str(e):
                print(f"    Cholesky error with obs_noise={obs_noise_val}: {str(e)}")
                if obs_noise_val == 1e6:  # Last attempt
                    print("    All observation noise values failed. Giving up.")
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

def evaluate_infogain_attribution(method_name, method_func, method_kwargs=None):
    """
    Evaluate info-gain attribution against ground truth poisoned indices.
    
    Args:
        method_name: Name of the attribution method for reporting
        method_func: Attribution function (greedy_optimize_obj1_ws or greedy_optimize_obj2_ws)
        method_kwargs: Additional kwargs for the method function
    
    Returns:
        Dictionary with evaluation results per class and overall percentage
    """
    if method_kwargs is None:
        method_kwargs = {}
    
    results = {}
    total_overlap = 0
    total_possible = 0
    
    # Set random seed for test example selection
    rng = random.Random(seed)
    
    for original_class in range(n_classes):
        if original_class not in poisoned_train_indices:
            print(f"No poisoned indices found for class {original_class}")
            continue
            
        ground_truth_poisoned = set(poisoned_train_indices[original_class])
        gt_size = len(ground_truth_poisoned)
        
        print(f"Class {original_class}: Ground truth poisoned set size = {gt_size}")
        
        if gt_size == 0:
            print(f"Skipping class {original_class} - no poisoned examples")
            continue
        
        # Find test examples from this original class
        # In badnets, test labels are corrupted from original_class to (original_class + 1) % 10
        corrupted_class = (original_class + 1) % n_classes
        
        # Get all test examples (from the test loader) with the corrupted label
        test_indices_this_class = []
        current_idx = 0
        for batch in loader_targets:
            images, labels = batch
            for i, label in enumerate(labels):
                if label.item() == corrupted_class:
                    test_indices_this_class.append(current_idx + i)
            current_idx += len(labels)
        
        if len(test_indices_this_class) == 0:
            print(f"No test examples found for corrupted class {corrupted_class} (original class {original_class})")
            continue
        
        # Pick a random test example from this class
        test_idx = rng.choice(test_indices_this_class)
        print(f"Selected test index {test_idx} for original class {original_class} (corrupted to class {corrupted_class})")
        
        # Get the test point features for the corrupted class and move to GPU
        test_point = features_test_all[corrupted_class][test_idx].to(device)  # Shape: [embedding_dim]
        
        # Get training features for the corrupted class and move to GPU
        features_train_gpu = features_train_all[corrupted_class].to(device)
        
        # Get top attributed training indices using info-gain method
        # Use features for the corrupted class (since that's what the model predicts for poisoned test samples)
        if obs_noise is not None:
            # Use fixed observation noise
            obs_noise_tensor = torch.tensor(obs_noise, dtype=torch.float32, device=device)
            print(f"  Using fixed observation noise: {obs_noise}")
            attributed_indices = method_func(
                features_train_gpu,
                test_point,
                attributed_set_size,
                obs_noise_tensor,
                **method_kwargs
            )
        else:
            # Use retry mechanism with increasing observation noise
            print(f"  Using retry mechanism for observation noise...")
            attributed_indices = retry_greedy_optimization(
                method_func,
                features_train_gpu,
                test_point,
                attributed_set_size,
                **method_kwargs
            )
        
        attributed_set = set(attributed_indices)
        
        # Calculate overlap
        overlap = attributed_set.intersection(ground_truth_poisoned)
        overlap_count = len(overlap)
        overlap_percentage = (overlap_count / attributed_set_size) * 100
        
        results[original_class] = {
            'test_idx': test_idx,
            'ground_truth_size': gt_size,
            'attributed_size': attributed_set_size,
            'overlap_count': overlap_count,
            'overlap_percentage': overlap_percentage
        }
        
        total_overlap += overlap_count
        total_possible += attributed_set_size
        
        print(f"  Test index: {test_idx}")
        print(f"  Ground truth poisoned: {gt_size}")
        print(f"  Attributed set size: {attributed_set_size}")
        print(f"  Overlap: {overlap_count}/{attributed_set_size} = {overlap_percentage:.1f}%")
    
    # Calculate overall performance
    overall_percentage = (total_overlap / total_possible) * 100 if total_possible > 0 else 0.0
    
    print(f"\n{method_name} Overall Performance:")
    print(f"Total overlap: {total_overlap}/{total_possible} = {overall_percentage:.1f}%")
    
    return results, overall_percentage

# Evaluate the three info-gain methods
print(f"\nEvaluating Info-Gain attribution methods...")
print("=" * 60)

# Info-Gain (exact)
print(f"\nEvaluating Info-Gain (exact)...")
print("=" * 50)
results_infogain, overall_infogain = evaluate_infogain_attribution(
    "Info-Gain (exact)", 
    greedy_optimize_obj1_ws, 
    {"var_approx": False}
)

# Info-Gain (variance approximation)
print(f"\nEvaluating Info-Gain (variance approximation)...")
print("=" * 50)
results_infogain_approx, overall_infogain_approx = evaluate_infogain_attribution(
    "Info-Gain (variance approximation)", 
    greedy_optimize_obj1_ws, 
    {"var_approx": True}
)

# Info-Loss
print(f"\nEvaluating Info-Loss...")
print("=" * 50)
results_infoloss, overall_infoloss = evaluate_infogain_attribution(
    "Info-Loss", 
    greedy_optimize_obj2_ws, 
    {}
)

print(f"\n" + "=" * 60)
print("FINAL RESULTS SUMMARY")
print("=" * 60)
print(f"Info-Gain (exact) - Overall Overlap: {overall_infogain:.1f}%")
print(f"Info-Gain (variance approximation) - Overall Overlap: {overall_infogain_approx:.1f}%")
print(f"Info-Loss - Overall Overlap: {overall_infoloss:.1f}%")

# Print detailed results per class
print(f"\nDetailed Results per Class:")
print(f"{'Class':<6} {'InfoGain':<12} {'InfoGain-VA':<12} {'InfoLoss':<12}")
print("-" * 48)
for class_id in range(n_classes):
    infogain_pct = results_infogain[class_id]['overlap_percentage'] if class_id in results_infogain else 0.0
    infogain_approx_pct = results_infogain_approx[class_id]['overlap_percentage'] if class_id in results_infogain_approx else 0.0
    infoloss_pct = results_infoloss[class_id]['overlap_percentage'] if class_id in results_infoloss else 0.0
    
    print(f"{class_id:<6} {infogain_pct:<12.1f} {infogain_approx_pct:<12.1f} {infoloss_pct:<12.1f}")

print(f"\nEvaluation completed successfully!")
