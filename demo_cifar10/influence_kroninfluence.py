'''
Adapted from https://github.com/pomonam/kronfluence/blob/main/examples/cifar/analyze.py
'''
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from typing import Tuple
import shutil
from pathlib import Path
import sys
from tqdm.auto import tqdm
import numpy as np
from numpy.lib.format import open_memmap
import torch
from torch import nn
import torch.nn.functional as F
from torch.amp import autocast
import torchvision
import warnings
from matplotlib import pyplot as plt

from kronfluence.analyzer import Analyzer, prepare_model
from kronfluence.arguments import FactorArguments, ScoreArguments
from kronfluence.task import Task
from kronfluence.utils.common.factor_arguments import all_low_precision_factor_arguments
from kronfluence.utils.common.score_arguments import all_low_precision_score_arguments
from kronfluence.utils.dataset import DataLoaderKwargs

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# local imports
from my_lib.models import construct_rn9
from my_lib.train_utils import CIFAR10_MEAN, CIFAR10_STD, create_cifar10_loaders, set_seed

device = 'cuda' if torch.cuda.is_available() else 'cpu'
seed = 0

# Configuration knobs
target_indices = [7, 21, 22]  # Test indices to compute influence scores for

# Copied from https://github.com/pomonam/kronfluence/blob/57fea7c867737a7ef61e51e195ff8948a164ad0c/examples/cifar/analyze.py#L75
BATCH_TYPE = Tuple[torch.Tensor, torch.Tensor]
class ClassificationTask(Task):
    def compute_train_loss(
        self,
        batch: BATCH_TYPE,
        model: nn.Module,
        sample: bool = False,
    ) -> torch.Tensor:
        inputs, labels = batch
        logits = model(inputs)
        if not sample:
            return F.cross_entropy(logits, labels, reduction="sum")
        with torch.no_grad():
            probs = torch.nn.functional.softmax(logits.detach(), dim=-1)
            sampled_labels = torch.multinomial(
                probs,
                num_samples=1,
            ).flatten()
        return F.cross_entropy(logits, sampled_labels, reduction="sum")

    def compute_measurement(
        self,
        batch: BATCH_TYPE,
        model: nn.Module,
    ) -> torch.Tensor:
        # Copied from: https://github.com/MadryLab/trak/blob/main/trak/modelout_functions.py.
        inputs, labels = batch
        logits = model(inputs)

        bindex = torch.arange(logits.shape[0]).to(device=logits.device, non_blocking=False)
        logits_correct = logits[bindex, labels]

        cloned_logits = logits.clone()
        cloned_logits[bindex, labels] = torch.tensor(-torch.inf, device=logits.device, dtype=logits.dtype)

        margins = logits_correct - cloned_logits.logsumexp(dim=-1)
        return -margins.sum()


set_seed(seed, deterministic=True)

transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])
train_dataset = torchvision.datasets.CIFAR10(
    root=os.path.join(project_root, 'data'), train=True, download=False, transform=transform
)
test_dataset = torchvision.datasets.CIFAR10(
    root=os.path.join(project_root, 'data'), train=False, download=True, transform=transform
)

loader_targets = torch.utils.data.DataLoader(test_dataset, batch_size=512, shuffle=False)

# Load the model checkpoint
ckpt_file = os.path.join(project_root, 'demo_cifar10', 'resnet9_cifar10.pth')
ckpt = torch.load(ckpt_file, map_location='cpu')
model = construct_rn9().to(memory_format=torch.channels_last).to(device)
model.load_state_dict(ckpt)
model = model.eval()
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


# Define task and prepare model.
task = ClassificationTask()
model = prepare_model(model, task)

# Set up output directory
save_dir = '/home/dharmesh/scratch/kroninfluence_results/'
# Clean up temporary directory
print(f"Cleaning up temporary directory: {save_dir}")
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
    print(f"Successfully removed {save_dir}")
else:
    print(f"Directory {save_dir} does not exist, no cleanup needed")

analyzer = Analyzer(
    analysis_name="cifar10",
    model=model,
    task=task,
    output_dir=save_dir
)

# Configure parameters for DataLoader.
num_workers = min(4, os.cpu_count() or 1)  # safe default used in create_cifar10_loaders()
dataloader_kwargs = DataLoaderKwargs(
    num_workers=num_workers, 
    pin_memory=True,
    persistent_workers=(num_workers > 0)
)
analyzer.set_dataloader_kwargs(dataloader_kwargs)

# Compute influence factors.
analyzer.fit_all_factors(
    factors_name="ekfac",
    dataset=train_dataset,
    per_device_batch_size=None, # NB: maybe this is OK (suppose it tries a batch size until it fits in memory?)
    overwrite_output_dir=True,
)

# Compute pairwise scores.
score_args = ScoreArguments()
analyzer.compute_pairwise_scores(
    scores_name="ekfac_scores",
    factors_name="ekfac",
    query_dataset=test_dataset,
    query_indices=target_indices,  # Only compute scores for our target test indices
    train_dataset=train_dataset,
    per_device_query_batch_size=len(target_indices),
    overwrite_output_dir=True,
)

scores = analyzer.load_pairwise_scores("ekfac_scores")["all_modules"]
scores = scores.detach().cpu().numpy()

# CIFAR-10 class names
cifar10_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# ---------------------------------------------
# Diagnostic: Class match analysis for top 1200 train examples
# ---------------------------------------------
print("\nDiagnostic: Analyzing class distribution of top 1200 train examples...")

# Get labels from datasets
train_labels = np.array(train_dataset.targets)
test_labels = np.array(test_dataset.targets)

# For each test target, analyze the top 1200 train examples
top_k = 1200
for i, target_idx in enumerate(target_indices):
    # Get the class of the current test point
    test_class = test_labels[target_idx]
    
    # Get scores for this test point (row i in scores matrix)
    test_scores = scores[i]
    
    # Get indices of top 1200 train examples by score (descending order for positive influence)
    top_train_indices = np.argsort(test_scores)[::-1][:top_k]
    
    # Get classes of these top train examples
    top_train_classes = train_labels[top_train_indices]
    
    # Count how many match the test class
    same_class_count = np.sum(top_train_classes == test_class)
    proportion = same_class_count / top_k
    
    print(f"Test point {target_idx} (class: {cifar10_classes[test_class]}):")
    print(f"  - Top {top_k} train examples: {same_class_count} ({proportion:.1%}) belong to same class")
    print(f"  - Class distribution in top {top_k}:")
    
    # Show distribution across all classes
    unique_classes, counts = np.unique(top_train_classes, return_counts=True)
    for cls, count in zip(unique_classes, counts):
        print(f"    {cifar10_classes[cls]}: {count} ({count/top_k:.1%})")
    print()

print("Diagnostic complete.\n")

# Load raw CIFAR-10 datasets for visualization (not through FFCV)
ds_train = torchvision.datasets.CIFAR10(root=os.path.join(project_root, 'data'), download=True, train=True)
ds_val = torchvision.datasets.CIFAR10(root=os.path.join(project_root, 'data'), download=True, train=False)


def plot_top_scoring_images(scores_matrix, target_test_indices, descending=True, title_prefix="Top"):
    """
    Create a plot showing top scoring training images from the train set for given target images.
    
    Args:
        scores_matrix: Score matrix with shape [len(target_test_indices), num_train]
        target_test_indices: List of target image indices corresponding to rows in scores_matrix
        descending: If True, show highest scores (positive influence); if False, show lowest (negative influence)
        title_prefix: Prefix for the plot title (e.g., "Top Positive" or "Top Negative")
    """
    fig, axs = plt.subplots(nrows=len(target_test_indices), ncols=7, figsize=(15, 9))
    
    for row_idx, target_idx in enumerate(target_test_indices):
        # Show target image
        axs[row_idx, 0].imshow(ds_val[target_idx][0])
        axs[row_idx, 0].axis('off')
        target_label = cifar10_classes[ds_val[target_idx][1]]
        axs[row_idx, 0].set_title(f'Target: {target_label}', fontsize=8)
        
        # Empty column
        axs[row_idx, 1].axis('off')
        
        # Get top/bottom 5 scoring training images for this target
        if descending:
            # Most positive influences (highest scores)
            top_scorers = scores_matrix[row_idx, :].argsort()[-5:][::-1]
        else:
            # Most negative influences (lowest scores)  
            top_scorers = scores_matrix[row_idx, :].argsort()[:5]
            
        for ii, train_im_ind in enumerate(top_scorers):
            axs[row_idx, ii + 2].imshow(ds_train[train_im_ind][0])
            axs[row_idx, ii + 2].axis('off')
            train_label = cifar10_classes[ds_train[train_im_ind][1]]
            score_val = scores_matrix[row_idx, train_im_ind]
            axs[row_idx, ii + 2].set_title(f'{train_label}\n({score_val:.2e})', fontsize=8)
    
    direction = "Positive" if descending else "Negative"
    fig.suptitle(f'{title_prefix} {direction} Influences', fontsize=14)
    return fig


plots_dir = os.path.join(Path(__file__).parent, 'plots_kroninfluence')
os.makedirs(plots_dir, exist_ok=True)

# Generate plots using the helper function
print("Generating plot for positive Kroninfluence scores...")
fig_pos = plot_top_scoring_images(scores, target_indices, descending=True, title_prefix="Top")
fig_pos.savefig(os.path.join(plots_dir, 'kroninfluence_positive_influences.png'))
plt.close(fig_pos)

print("Generating plot for negative Kroninfluence scores...")
fig_neg = plot_top_scoring_images(scores, target_indices, descending=False, title_prefix="Top")
fig_neg.savefig(os.path.join(plots_dir, 'kroninfluence_negative_influences.png'))
plt.close(fig_neg)

print(f"Plots saved to {plots_dir}")
print(f"Target indices analyzed: {target_indices}")
print(f"Score matrix shape: {scores.shape}")  # Should be (len(target_indices), len(train_dataset))
