'''
This builds a vector database for each logit and uses the corresponding Jacobian features depending on the test label.
'''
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
import torchvision
import warnings
from matplotlib import pyplot as plt

from trak import TRAKer
from trak.modelout_functions import ImageClassificationModelOutput
warnings.filterwarnings('ignore')

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# local imports
from my_lib.models import construct_rn9
from my_lib.train_utils import set_seed, CIFAR10_MEAN, CIFAR10_STD
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization, KthLogitModelOutput
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws
from my_lib.nn import convert_to_ntk

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# Configuration parameters
embedding_dim = 4096 # TRAK uses 20480 for CIFAR-10 (uses rademacher projections by default)
subset_size = 10  # Number of attributed train examples to show
seed = 0
override_results = False # If True, recompute all intermediate results; if False, use existing results # TODO
ntk_parameterization = True
# obs_noise = 1e-2 if ntk_parameterization else 1e-1
# obs_noise = 1e-6  # Starting observation noise; will auto-retry with 10x increases if Cholesky errors occur
obs_noise = 1e-6

# Set global seed
set_seed(seed, deterministic=True)

# Create standard CIFAR10 dataloaders for info-gain
batch_size = 128

# Define transforms for CIFAR10 (no augmentation for info-gain computation)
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
#### NTK Parameterization #####
if ntk_parameterization:
    model = convert_to_ntk(model, std_w=1.0, std_b=1.0)
model = model.eval()

# Ensure float32 precision
model.float()

# Check test accuracy
with torch.no_grad():
    total_correct, total_num = 0., 0.
    misclassified_indices = []
    current_idx = 0
    
    for ims, labs in tqdm(loader_test, ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        # Move data to device
        ims = ims.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)

        with autocast(device):
            out = model(ims)
            predictions = out.argmax(1)
            correct_mask = predictions.eq(labs)
            
            # Find misclassified examples in this batch
            misclassified_mask = ~correct_mask
            batch_misclassified_indices = torch.where(misclassified_mask)[0]
            
            # Convert to global indices
            global_misclassified_indices = batch_misclassified_indices + current_idx
            misclassified_indices.extend(global_misclassified_indices.cpu().tolist())
            
            total_correct += correct_mask.sum().cpu().item()
            total_num += ims.shape[0]
            current_idx += ims.shape[0]

    print(f'Accuracy: {total_correct / total_num * 100:.1f}%')
    print(f'Number of misclassified examples: {len(misclassified_indices)}')
    print(f'Misclassified indices: {misclassified_indices[:10]}...')  # Show first 10


n_classes = 10
features_train_all = {}
features_test_all = {}
for k in range(n_classes):
    # Set up temporary directory for TRAK intermediate files
    save_dir = f'/dev/shm/{"info_gain_ntk_results" if ntk_parameterization else "info_gain_results"}/logit_{k}' # NB: later when running repeats, need to ensure doesn't clash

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
            raise FileNotFoundError(f"Directory {save_dir} does not exist. Set override_results=True to recompute intermediate results.")

    # Set up the TRAKer class for computing projected jacobian features
    # Uses rademacher projections by default
    print(f"Computing TRAK projected jacobian features for logit {k} with embedding_dim={embedding_dim}")

    # NB: projection seeding is based on seed set here as well as model_id
    traker = TRAKer(model=model,
                    task=KthLogitModelOutput(k=k),
                    save_dir=save_dir,
                    proj_dim=embedding_dim,
                    train_set_size=len(loader_train.dataset),
                    use_half_precision=False,  # Use float32 precision
                    score_computer=CpuInvScoreComputer,
                    projector_seed=seed
            )
    # Override the normalize factor to be the square root of the projection dimension (TRAK normalizes by sqrt(n_params) for some reason)
    traker.normalize_factor = torch.sqrt(
        torch.tensor(traker.proj_dim, dtype=torch.float32)
    )

    # Compute TRAK features for train data
    print(f"Computing features for training set for logit {k}...")
    start_time_train = time.time()
    # Using the single trained model for featurization
    traker.load_checkpoint(model.state_dict(), model_id=0)

    if override_results:
        for batch in tqdm(loader_train, desc=f"Computing TRAK features for train data for logit {k}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            traker.featurize(batch=batch, num_samples=batch[0].shape[0])

        # NB: no longer needed since use custom function for test jacs instead (see below)
        # traker.finalize_features()

    # Load train jacobians/gradients from TRAK's saved files
    traker.saver.load_current_store(0)  # model_id=0
    features_train = torch.as_tensor(traker.saver.current_store["grads"], device=device).float()

    end_time_train = time.time()
    print(f"Training features for logit {k} computation completed in {end_time_train - start_time_train:.2f} seconds")
    print(f"Training features shape: {features_train.shape}")
    print(f"Training features dtype: {features_train.dtype}")

    # Compute TRAK scores/features for test data
    print(f"Computing features for test set for logit {k}...")
    start_time_test = time.time()
    # Using the single trained model for scoring
    traker.start_scoring_checkpoint(exp_name='trak',
                                    checkpoint=model.state_dict(),
                                    model_id=0,
                                    num_targets=len(loader_test.dataset))

    if override_results:
        for batch in tqdm(loader_test, desc=f"Computing TRAK scores for test data for logit {k}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch = [images, labels]  # TRAK expects list format
            # traker.score(batch=batch, num_samples=batch[0].shape[0])
            compute_test_gradients_without_finalization(traker, batch=batch, num_samples=batch[0].shape[0])

    # Load test features from TRAK's saved files
    traker.saver.load_current_store(0, 'trak', len(loader_test.dataset))  # model_id=0, exp_name, num_targets
    features_test = torch.as_tensor(traker.saver.current_store["trak_grads"], device=device).float()

    end_time_test = time.time()
    print(f"Test features for logit {k} computation completed in {end_time_test - start_time_test:.2f} seconds")
    print(f"Test features shape: {features_test.shape}")
    print(f"Test features dtype: {features_test.dtype}")

    features_train_all[k] = features_train
    features_test_all[k] = features_test


def retry_greedy_optimization(func, features_train, test_feature, subset_size, start_obs_noise, **kwargs):
    """
    Retry greedy optimization with increasing observation noise to handle Cholesky decomposition errors.
    Starts with start_obs_noise and increases by factor of 10 until 1e6, then gives up.
    
    Args:
        func: The greedy optimization function to call
        features_train: Training features tensor
        test_feature: Test feature tensor  
        subset_size: Maximum subset size
        start_obs_noise: Starting observation noise value
        **kwargs: Additional arguments (e.g., var_approx for greedy_optimize_obj1_ws)
    """
    # Generate obs_noise values starting from start_obs_noise
    current_noise = start_obs_noise
    obs_noise_values = []
    while current_noise <= 1e6:
        obs_noise_values.append(current_noise)
        current_noise *= 10
    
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
                if obs_noise_val == obs_noise_values[-1]:  # Last attempt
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

# CIFAR-10 class names
cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Load raw CIFAR-10 datasets for visualization (not through FFCV)
ds_train = torchvision.datasets.CIFAR10(root=os.path.join(project_root, 'data'), download=True, train=True)
ds_val = torchvision.datasets.CIFAR10(root=os.path.join(project_root, 'data'), download=True, train=False)


def plot_attributed_images(attribution_method, attributed_indices_dict, target_indices=[7, 21, 22]):
    """
    Create a plot showing attributed training images for given target test images.
    
    Args:
        attribution_method: Name of the attribution method for the plot title
        attributed_indices_dict: Dictionary mapping target indices to lists of attributed train indices
        target_indices: List of target image indices to show (default: [7, 21, 22])
    """
    fig, axs = plt.subplots(nrows=len(target_indices), ncols=subset_size + 2, figsize=(15, 9))
    
    for row_idx, i in enumerate(target_indices):
        # Show target image
        axs[row_idx, 0].imshow(ds_val[i][0])
        axs[row_idx, 0].axis('off')
        target_label = cifar10_classes[ds_val[i][1]]
        axs[row_idx, 0].set_title(f'Target: {target_label}', fontsize=8)
        
        # Empty column
        axs[row_idx, 1].axis('off')
        
        # Show attributed training images
        attributed_indices = attributed_indices_dict[i]
        for ii, train_im_ind in enumerate(attributed_indices):
            axs[row_idx, ii + 2].imshow(ds_train[train_im_ind][0])
            axs[row_idx, ii + 2].axis('off')
            train_label = cifar10_classes[ds_train[train_im_ind][1]]
            axs[row_idx, ii + 2].set_title(train_label, fontsize=8)
    
    plt.suptitle(f'Attribution Method: {attribution_method}', fontsize=12)
    return fig


# Compute attributions for the three methods and specific test indices
target_indices = [7, 21, 22]
attribution_results = {}

print(f"\nComputing attributions for test images...")
print(f"Observation noise configuration: retry mechanism starting from {obs_noise} up to 1e6")
for method_name, method_info in [
    ("Info-Gain", {"func": greedy_optimize_obj1_ws, "kwargs": {"var_approx": False}}),
    ("Info-Gain (variance-approx)", {"func": greedy_optimize_obj1_ws, "kwargs": {"var_approx": True}}),
    ("Info-Loss", {"func": greedy_optimize_obj2_ws, "kwargs": {}})
]:
    print(f"Computing {method_name}...")
    attribution_results[method_name] = {}
    
    for target_idx in target_indices:
        test_label = ds_val[target_idx][1]
        test_point = features_test_all[test_label][target_idx]  # Shape: [embedding_dim]
        
        # Time the attribution method computation
        start_time = time.time()
        print(f"  Using retry mechanism starting from observation noise: {obs_noise}")
        attributed_indices = retry_greedy_optimization(
            method_info["func"],
            features_train_all[test_label],
            test_point, 
            subset_size,
            obs_noise,
            **method_info["kwargs"]
        )
        end_time = time.time()
        computation_time = end_time - start_time
        
        attribution_results[method_name][target_idx] = attributed_indices
        
        print(f"  Target {target_idx} ({cifar10_classes[test_label]}): {attributed_indices} (computed in {computation_time:.3f}s)")

# Create plots directory
plots_dir = os.path.join(Path(__file__).parent, 'plots_infogain')
os.makedirs(plots_dir, exist_ok=True)

# Generate plots for each attribution method
print("\nGenerating plots...")
for method_name, results in attribution_results.items():
    print(f"Generating plot for {method_name}...")
    fig = plot_attributed_images(method_name, results, target_indices)
    
    # Create safe filename
    safe_filename = method_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')
    fig.savefig(os.path.join(plots_dir, f'infogain_{safe_filename}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

print(f"\nPlots saved to {plots_dir}")
print("Info-gain attribution computation completed successfully!")
