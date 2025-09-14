import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import shutil
from pathlib import Path
import sys
from tqdm.auto import tqdm
import numpy as np
from numpy.lib.format import open_memmap
import torch
from torch.amp import autocast
import torchvision
import warnings
from matplotlib import pyplot as plt

from trak.savers import open_memmap
from trak import TRAKer
warnings.filterwarnings('ignore')

# FFCV imports (minimal since we use train_utils)
# All FFCV functionality now handled by train_utils.create_cifar10_loaders

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# local imports
from my_lib.trak_extensions import finalize_scores_noQ, CpuInvScoreComputer
from my_lib.models import construct_rn9
from my_lib.train_utils import create_cifar10_loaders, set_seed

device = 'cuda' if torch.cuda.is_available() else 'cpu'

seed = 0
set_seed(seed, deterministic=True)

proj_dim = 20480 # 4096

# Create FFCV dataloaders for TRAK
batch_size = 128
loaders = create_cifar10_loaders(
    data_path=os.path.join(project_root, 'data'),
    batch_size=batch_size,
    augment=False,  # No augmentation for TRAK
    drop_last_train=False,
    shuffle_train=False
)

loader_train = loaders['train']
loader_targets = loaders['test']

# Load the model checkpoint
ckpt_file = os.path.join(project_root, 'demo_cifar10', 'resnet9_cifar10.pth')
ckpt = torch.load(ckpt_file, map_location='cpu')
model = construct_rn9().to(memory_format=torch.channels_last).to(device)
model.load_state_dict(ckpt)
model = model.eval()

# Ensure float32 precision for TRAK computation
model.float()

# Check test accuracy
with torch.no_grad():
    total_correct, total_num = 0., 0.
    misclassified_indices = []
    current_idx = 0
    
    for ims, labs in tqdm(loader_targets, ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
        # ims and labs are already on cuda from FFCV pipeline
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

# Set up the TRAKer class
save_dir = '/dev/shm/trak_results/'
# Clean up temporary directory
print(f"Cleaning up temporary directory: {save_dir}")
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
    print(f"Successfully removed {save_dir}")
else:
    print(f"Directory {save_dir} does not exist, no cleanup needed")

# NB: projection seeding is based on seed set here as well as model_id
traker = TRAKer(model=model,
                task='image_classification',
                save_dir=save_dir,
                proj_dim=proj_dim,
                train_set_size=len(loader_train.dataset),
                use_half_precision=False,  # Use float32 precision
                score_computer=CpuInvScoreComputer,
            )

# Compute TRAK features for train data
# Using the single trained model for featurization
traker.load_checkpoint(model.state_dict(), model_id=0)
for batch in tqdm(loader_train, desc="Computing TRAK features for train data", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
    images, labels = batch
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    batch = [images, labels]  # TRAK expects list format
    traker.featurize(batch=batch, num_samples=batch[0].shape[0])

traker.finalize_features()

# Compute TRAK scores for targets
# Using the single trained model for scoring
traker.start_scoring_checkpoint(exp_name='quickstart',
                                checkpoint=model.state_dict(),
                                model_id=0,
                                num_targets=len(loader_targets.dataset))

for batch in tqdm(loader_targets, desc="Computing TRAK scores for targets", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
    images, labels = batch
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    batch = [images, labels]  # TRAK expects list format
    traker.score(batch=batch, num_samples=batch[0].shape[0])

scores = traker.finalize_scores(exp_name='quickstart')

residuals = np.array(open_memmap(os.path.join(save_dir, '0', 'out_to_loss.mmap'))).flatten()
scores_noQ = finalize_scores_noQ(traker, 'quickstart', model_ids=[0])

# Visualize TRAK scores

# CIFAR-10 class names
cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Load raw CIFAR-10 datasets for visualization (not through FFCV)
ds_train = torchvision.datasets.CIFAR10(root=os.path.join(project_root, 'data'), download=True, train=True)
ds_val = torchvision.datasets.CIFAR10(root=os.path.join(project_root, 'data'), download=True, train=False)


def plot_top_scoring_images(scores_matrix, target_indices=[7, 21, 22]):
    """
    Create a plot showing top scoring TRAK images from the train set for given target images.
    
    Args:
        scores_matrix: Score matrix with shape [num_train, num_targets]
        target_indices: List of target image indices to show (default: [7, 21, 22])
    """
    fig, axs = plt.subplots(nrows=len(target_indices), ncols=7, figsize=(15, 9))
    
    for row_idx, i in enumerate(target_indices):
        # Show target image
        axs[row_idx, 0].imshow(ds_val[i][0])
        axs[row_idx, 0].axis('off')
        target_label = cifar10_classes[ds_val[i][1]]
        axs[row_idx, 0].set_title(f'Target: {target_label}', fontsize=8)
        
        # Empty column
        axs[row_idx, 1].axis('off')
        
        # Show top 5 scoring training images
        top_scorers = scores_matrix[:, i].argsort()[-5:][::-1]
        for ii, train_im_ind in enumerate(top_scorers):
            axs[row_idx, ii + 2].imshow(ds_train[train_im_ind][0])
            axs[row_idx, ii + 2].axis('off')
            train_label = cifar10_classes[ds_train[train_im_ind][1]]
            axs[row_idx, ii + 2].set_title(train_label, fontsize=8)
    
    return fig


def plot_highest_residuals(residuals, grid_shape=(3, 5)):
    """
    Create a plot showing training images with the highest residuals.
    
    Args:
        residuals: Array of residual values for training images
        grid_shape: Tuple of (rows, cols) for the grid layout
    """
    nrows, ncols = grid_shape
    num_images = nrows * ncols
    
    # Get indices of highest residuals
    highest_residual_indices = residuals.argsort()[-num_images:][::-1]
    
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 7))
    
    for i, train_idx in enumerate(highest_residual_indices):
        row = i // ncols
        col = i % ncols
        
        axs[row, col].imshow(ds_train[train_idx][0])
        axs[row, col].axis('off')
        train_label = cifar10_classes[ds_train[train_idx][1]]
        axs[row, col].set_title(train_label, fontsize=8)
    
    fig.tight_layout()

    return fig


plots_dir = os.path.join(Path(__file__).parent, 'plots_trak')
os.makedirs(plots_dir, exist_ok=True)

# Generate plots using the helper function
print("Generating plot for standard TRAK scores...")
fig = plot_top_scoring_images(scores)
fig.savefig(os.path.join(plots_dir, 'trak_scores.png'))
plt.close(fig)

print("Generating plot for TRAK scores without Q term...")
fig = plot_top_scoring_images(scores_noQ)
fig.savefig(os.path.join(plots_dir, 'trak_scores_noQ.png'))
plt.close(fig)

print("Generating plot for highest residuals...")
fig = plot_highest_residuals(residuals)
fig.savefig(os.path.join(plots_dir, 'highest_residuals.png'))
plt.close(fig)

print(f"Plots saved to {plots_dir}")
print("TRAK influence computation completed successfully!")
