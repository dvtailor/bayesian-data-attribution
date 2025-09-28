import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import shutil
from pathlib import Path
import sys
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
from my_lib.trak_extensions import finalize_scores_noQ, CpuInvScoreComputer
from my_lib.models import construct_rn9
from my_lib.train_utils import set_seed

device = 'cuda' if torch.cuda.is_available() else 'cpu'

seed = 0
set_seed(seed, deterministic=True)

proj_dim = 20480

# Use smaller batch size for TRAK computation to avoid memory issues
batch_size = 128

# Create new loaders with smaller batch size for TRAK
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
model = model.eval()

# Ensure float32 precision for TRAK computation
model.float()

print(f'Model loaded successfully!')

# Set up the save directory
save_dir = '/home/dharmesh/scratch/trak_results_backdoor/'
print(f"Setting up save directory: {save_dir}")
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
    print(f"Successfully removed existing {save_dir}")
else:
    print(f"Directory {save_dir} does not exist, creating new one")

proj_max_batch_size = 32
# Set up the TRAKer class
traker = TRAKer(model=model,
                task='image_classification',
                save_dir=save_dir,
                proj_dim=proj_dim,
                train_set_size=len(loader_train.dataset),
                use_half_precision=False,
                projector_seed=seed,
                proj_max_batch_size=proj_max_batch_size,
                score_computer=CpuInvScoreComputer,
            )

print("Computing TRAK features for train data...")
# Compute TRAK features for train data
traker.load_checkpoint(model.state_dict(), model_id=0)
for batch in tqdm(loader_train, desc="Computing TRAK features for train data", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
    images, labels = batch
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    batch = [images, labels]  # TRAK expects list format
    traker.featurize(batch=batch, num_samples=batch[0].shape[0])

traker.finalize_features()

print("Computing TRAK scores for targets...")
# Compute TRAK scores for targets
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
scores_noQ = finalize_scores_noQ(traker, 'quickstart', model_ids=[0])

print("TRAK computation completed. Starting evaluation...")

# Calculate the size of attributed set
backdoor_prop = 0.01
attributed_set_size = int(backdoor_prop * 5000)  # Should be 50 # TODO: why is 5000 hard-coded?
print(f"Attribution set size: {attributed_set_size}")

# CIFAR-10 has 10 classes
num_classes = 10

def evaluate_trak_attribution(scores_matrix, attribution_name):
    """
    Evaluate TRAK attribution against ground truth poisoned indices.
    
    Args:
        scores_matrix: Score matrix with shape [num_train, num_targets]
        attribution_name: Name of the attribution method for reporting
    
    Returns:
        Dictionary with evaluation results per class
    """
    results = {}
    total_overlap = 0
    total_possible = 0
    
    # Set random seed for test example selection
    rng = random.Random(seed)
    
    for original_class in range(num_classes):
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
        corrupted_class = (original_class + 1) % num_classes
        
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
        
        # Get top attributed training indices from TRAK
        test_scores = scores_matrix[:, test_idx]
        top_attributed_indices = test_scores.argsort()[-attributed_set_size:][::-1]
        attributed_set = set(top_attributed_indices.tolist())
        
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
    
    print(f"\n{attribution_name} Overall Performance:")
    print(f"Total overlap: {total_overlap}/{total_possible} = {overall_percentage:.1f}%")
    
    return results, overall_percentage

print(f"\nEvaluating TRAK standard scores...")
print("=" * 50)
results_scores, overall_scores = evaluate_trak_attribution(scores, "TRAK Standard Scores")

print(f"\nEvaluating TRAK scores without Q term...")
print("=" * 50)
results_scores_noQ, overall_scores_noQ = evaluate_trak_attribution(scores_noQ, "TRAK Scores (no Q)")

print(f"\n" + "=" * 60)
print("FINAL RESULTS SUMMARY")
print("=" * 60)
print(f"TRAK Standard Scores - Overall Overlap: {overall_scores:.1f}%")
print(f"TRAK Scores (no Q) - Overall Overlap: {overall_scores_noQ:.1f}%")

# Print detailed results per class
print(f"\nDetailed Results per Class:")
print(f"{'Class':<6} {'Standard':<12} {'No Q':<12}")
print("-" * 30)
for class_id in range(num_classes):
    if class_id in results_scores and class_id in results_scores_noQ:
        std_pct = results_scores[class_id]['overlap_percentage']
        noq_pct = results_scores_noQ[class_id]['overlap_percentage']
        print(f"{class_id:<6} {std_pct:<12.1f} {noq_pct:<12.1f}")

print(f"\nEvaluation completed successfully!")
