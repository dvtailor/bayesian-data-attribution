#!/usr/bin/env python3
"""
Script to perform subset removal counterfactual evaluation for BERT on RTE dataset.
Adapted from scripts_tda/tda_brittleness.py for text classification.

Reference: https://github.com/pomonam/kronfluence/blob/main/examples/glue/run_counterfactual.py
"""
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import sys
import hashlib
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import numpy as np
import random
import warnings

from trak import TRAKer
from trak.modelout_functions import TextClassificationModelOutput
from transformers import default_data_collator
from accelerate.utils import set_seed as accelerate_set_seed

from kronfluence.analyzer import Analyzer, prepare_model
from kronfluence.arguments import ScoreArguments
from kronfluence.utils.dataset import DataLoaderKwargs

warnings.filterwarnings('ignore')

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Local imports
from my_lib.train_utils import construct_bert, get_glue_dataset, train_bert, set_seed
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws
from my_lib.kroninfluence_utils import TextClassificationTask
from my_lib.nn import convert_to_ntk
from my_lib.repsim import compute_repsim_scores_bert
from my_lib.tracin import compute_tracin_final_scores_bert

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --------------------------------------------------------------------------- #
#  Global configuration (hardcoded from demo_bert scripts)
# --------------------------------------------------------------------------- #
# Dataset-specific settings for RTE
DATASET_NAME = "rte"
NUM_CLASSES = 2

# Training settings (from demo_bert/train.py)
TRAIN_BATCH_SIZE = 32
LEARNING_RATE = 2e-05
WEIGHT_DECAY = 0.01
NUM_TRAIN_EPOCHS = 3

# TRAK settings (from demo_bert/run_traker.py)
TRAK_TRAIN_BATCH_SIZE = 16

# Kroninfluence settings (from demo_bert/analyze.py)
KRONINFLUENCE_TRAIN_BATCH_SIZE = 64

# Subset removal configuration
SUBSET_SIZE_REMOVAL_LST = [20,40,60,80,100,120]

# NTK Parameterization for BERT/Transformer
NTK_PARAMETERIZATION = True

# Linear layers only flag for TRAK gradient computation (similar to kroninfluence)
LINEAR_LAYERS_ONLY = False


# --------------------------------------------------------------------------- #
#  TRAK Model Wrapper and Helper Classes
# --------------------------------------------------------------------------- #
class SequenceClassificationModel(nn.Module):
    """
    Wrapper for HuggingFace sequence classification models.
    Required for TRAK compatibility - converts keyword args to positional.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids, token_type_ids, attention_mask):
        return self.model(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask
        ).logits


class TextClassificationKthLogitModelOutput(TextClassificationModelOutput):
    """
    Custom TRAK task that returns the k-th logit for text classification models.
    Used for info-gain methods to compute jacobians for a specific logit.
    """
    def __init__(self, k: int, temperature: float = 1.0):
        super().__init__(temperature=temperature)
        self.k = int(k)

    def get_output(
        self,
        model: nn.Module,
        weights,
        buffers,
        input_id: torch.Tensor,
        token_type_id: torch.Tensor,
        attention_mask: torch.Tensor,
        label: torch.Tensor,  # unused here; kept for signature compatibility
    ) -> torch.Tensor:
        kw_inputs = {
            "input_ids": input_id.unsqueeze(0),
            "token_type_ids": token_type_id.unsqueeze(0),
            "attention_mask": attention_mask.unsqueeze(0),
        }
        logits = torch.func.functional_call(
            model, (weights, buffers), args=(), kwargs=kw_inputs
        )
        return logits[:, self.k].squeeze()


def process_batch(batch):
    """
    Convert batch from dict format (HuggingFace dataset) to tuple format (TRAK).
    """
    return (
        batch['input_ids'],
        batch['token_type_ids'],
        batch['attention_mask'],
        batch['labels']
    )


def _is_linear_like(module: nn.Module) -> bool:
    """
    Check if a module is Linear-like (nn.Linear or NTKLinear from convert_to_ntk).
    NTKLinear is a drop-in replacement defined inside convert_to_ntk that has
    the same in_features/out_features attributes but isn't a subclass of nn.Linear.
    """
    # Check for nn.Linear directly
    if isinstance(module, nn.Linear):
        return True
    # Check for NTKLinear (has in_features, out_features, weight, and class name contains 'Linear')
    if (hasattr(module, 'in_features') and hasattr(module, 'out_features') 
        and hasattr(module, 'weight') and 'Linear' in module.__class__.__name__):
        return True
    return False


def get_linear_layer_params(model: nn.Module) -> list:
    """
    Extract parameter names belonging to nn.Linear layers (or NTK-converted equivalents).
    Used for restricting TRAK gradient computation via grad_wrt.
    """
    linear_params = []
    for name, module in model.named_modules():
        if _is_linear_like(module):
            for param_name, _ in module.named_parameters(recurse=False):
                full_name = f"{name}.{param_name}" if name else param_name
                linear_params.append(full_name)
    return linear_params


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
#  Helper to get accuracy for a dataset
# --------------------------------------------------------------------------- #
def get_accuracy(model: nn.Module, dataset) -> torch.Tensor:
    """
    Compute per-example accuracy for a dataset.
    Adapted from kronfluence GLUE example.
    """
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=32,
        shuffle=False,
        drop_last=False,
        collate_fn=default_data_collator
    )

    model.eval()
    with torch.no_grad():
        acc_lst = []
        for batch in dataloader:
            outputs = model(
                input_ids=batch["input_ids"].to(device=device),
                token_type_ids=batch["token_type_ids"].to(device=device),
                attention_mask=batch["attention_mask"].to(device=device),
            ).logits
            labels = batch["labels"].to(device=device)
            accs = (outputs.argmax(-1) == labels).float().cpu()
            acc_lst.append(accs)
        all_accs = torch.cat(acc_lst)
    return all_accs


# --------------------------------------------------------------------------- #
#  Training helper with index selection
# --------------------------------------------------------------------------- #
def train_with_indices(dataset, seed: int, indices_to_keep=None) -> nn.Module:
    """
    Train a BERT model on a (subset of) the dataset.
    Adapted from kronfluence GLUE example.
    """
    if indices_to_keep is not None:
        dataset = dataset.select(indices_to_keep)

    accelerate_set_seed(seed)
    model = train_bert(
        dataset=dataset,
        batch_size=TRAIN_BATCH_SIZE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        device=device,
    )
    return model


# --------------------------------------------------------------------------- #
#  Retry helper for greedy optimization
# --------------------------------------------------------------------------- #
def retry_greedy_optimization(func, features_train, test_feature, max_subset_size, start_obs_noise, **kwargs):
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
            
            result = func(features_train, test_feature, max_subset_size, obs_noise_tensor, **kwargs)
            print(f"Success with observation noise: {obs_noise_val}")
            return result
            
        except torch._C._LinAlgError as e:
            if "not positive-definite" in str(e):
                print(f"Cholesky error with obs_noise={obs_noise_val}: {str(e)}")
                if obs_noise_val == obs_noise_values[-1]:
                    print("All observation noise values failed. Giving up.")
                    raise RuntimeError(f"Could not complete Cholesky decomposition. Original error: {str(e)}")
                continue
            else:
                raise
        except Exception as e:
            raise
    
    raise RuntimeError("Unexpected error in retry mechanism")


# --------------------------------------------------------------------------- #
#  Helper to get subset removal indices
# --------------------------------------------------------------------------- #
def get_subset_removal_indices(tda_method, idx_test, max_subset_size, seed, model, temp_save_dir, obs_noise, proj_max_batch_size, test_label, same_class_selection, train_dataset, proj_dim):
    """
    Get indices for subset removal based on TDA method.
    
    Args:
        tda_method (str): The TDA method ('random', 'trak', etc.)
        idx_test (int): Test example index
        max_subset_size (int): Maximum number of indices to return
        seed (int): Random seed
        model (torch.nn.Module): Trained model (required for some methods)
        temp_save_dir (str): Temporary directory for saving intermediate files
        obs_noise (float): Starting observation noise for info-gain methods
        proj_max_batch_size (int): Maximum batch size for TRAK projection
        test_label (int): Test example's class label
        same_class_selection (bool): Flag for same class selection logic
        train_dataset: HuggingFace dataset for training
        proj_dim (int): TRAK projection dimensionality
    
    Returns:
        list: List of train indices to remove
    """
    num_train = len(train_dataset)
    
    # Extract same-class indices if needed
    same_class_indices = None
    if same_class_selection:
        print(f"Finding training examples with same class as test example {idx_test} (class {test_label})...")
        
        # For HuggingFace datasets, access labels directly
        same_class_indices = [i for i in range(num_train) if train_dataset[i]['labels'] == test_label]
        
        print(f"Found {len(same_class_indices)} training examples with class {test_label}")
        
        if len(same_class_indices) < max_subset_size:
            raise ValueError(f"Not enough examples of class {test_label}: found {len(same_class_indices)}, need {max_subset_size}")
    
    if tda_method == 'random':
        if same_class_selection:
            subset_removal_indices_all = random.sample(same_class_indices, max_subset_size)
            print(f"Selected {len(subset_removal_indices_all)} random examples from class {test_label}")
        else:
            subset_removal_indices_all = random.sample(range(num_train), max_subset_size)
            
        return subset_removal_indices_all
    
    elif tda_method == 'trak':
        print(f"Computing TRAK scores for test example {idx_test}...")
        
        # Create single-example test dataset
        test_dataset = get_glue_dataset(data_name=DATASET_NAME, split="valid", indices=[idx_test])
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=TRAK_TRAIN_BATCH_SIZE,
            shuffle=False,
            collate_fn=default_data_collator,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=default_data_collator,
        )
        
        # Set up temporary directory for TRAK results
        hash_input = f"bert_rte_trak_{idx_test}_{max_subset_size}_{seed}"
        unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
        print(f"Generated unique save directory: {save_dir}")
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Wrap model for TRAK compatibility (needs eager attention)
        base_model = construct_bert(data_name=DATASET_NAME, use_eager_attention=True)
        base_model.load_state_dict(model.state_dict())
        base_model.eval()
        base_model.to(device)
        base_model.float()
        
        wrapped_model = SequenceClassificationModel(base_model)
        wrapped_model.eval()
        wrapped_model.to(device)
        
        # Set up the TRAKer class
        grad_wrt = get_linear_layer_params(wrapped_model) if LINEAR_LAYERS_ONLY else None
        traker = TRAKer(
            model=wrapped_model,
            task='text_classification',
            save_dir=save_dir,
            proj_dim=proj_dim,
            train_set_size=num_train,
            device=device,
            use_half_precision=False,
            projector_seed=seed,
            proj_max_batch_size=proj_max_batch_size,
            score_computer=CpuInvScoreComputer,
            grad_wrt=grad_wrt
        )
        
        # Compute TRAK features for train data
        traker.load_checkpoint(wrapped_model.state_dict(), model_id=0)
        for batch in tqdm(train_loader, desc="Computing TRAK features for train data", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            batch_tuple = process_batch(batch)
            batch_tuple = [x.to(device) for x in batch_tuple]
            traker.featurize(batch=batch_tuple, num_samples=batch_tuple[0].shape[0])
        
        traker.finalize_features()
        
        traker.start_scoring_checkpoint(
            exp_name='tda_evaluation',
            checkpoint=wrapped_model.state_dict(),
            model_id=0,
            num_targets=1
        )
        
        for batch in tqdm(test_loader, desc="Computing TRAK scores for target", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            batch_tuple = process_batch(batch)
            batch_tuple = [x.to(device) for x in batch_tuple]
            traker.score(batch=batch_tuple, num_samples=batch_tuple[0].shape[0])
        
        scores = traker.finalize_scores(exp_name='tda_evaluation')
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Extract scores for our single target
        target_scores = scores[:, 0]
        
        # Get indices of highest scoring training examples
        if same_class_selection:
            same_class_scores = target_scores[same_class_indices]
            same_class_highest_indices = np.argsort(same_class_scores)[-max_subset_size:][::-1]
            subset_removal_indices_all = [same_class_indices[i] for i in same_class_highest_indices]
            print(f"Selected {len(subset_removal_indices_all)} highest TRAK scoring examples from class {test_label}")
        else:
            highest_scoring_indices = np.argsort(target_scores)[-max_subset_size:][::-1]
            subset_removal_indices_all = highest_scoring_indices.tolist()
            print(f"Selected {len(subset_removal_indices_all)} highest TRAK scoring examples")
        
        return subset_removal_indices_all
    
    elif tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        print(f"Computing {tda_method} scores for test example {idx_test}...")
        
        # Create single-example test dataset
        test_dataset = get_glue_dataset(data_name=DATASET_NAME, split="valid", indices=[idx_test])
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=TRAK_TRAIN_BATCH_SIZE,
            shuffle=False,
            collate_fn=default_data_collator,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=default_data_collator,
        )
        
        # Set up temporary directory
        ntk_hash_suffix = "_ntk" if NTK_PARAMETERIZATION else ""
        hash_input = f"bert_rte_{tda_method}_{idx_test}_{max_subset_size}_{seed}_{obs_noise}{ntk_hash_suffix}"
        unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
        print(f"Generated unique save directory: {save_dir} (hash from: {hash_input})")
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Wrap model for TRAK compatibility (needs eager attention)
        base_model = construct_bert(data_name=DATASET_NAME, use_eager_attention=True)
        base_model.load_state_dict(model.state_dict())
        base_model.eval()
        base_model.to(device)
        base_model.float()
        
        # Apply NTK parameterization if enabled for info-gain methods
        if NTK_PARAMETERIZATION:
            print("Applying NTK parameterization for BERT info-gain method...")
            base_model = convert_to_ntk(base_model, std_w=1.0, std_b=1.0)
        
        wrapped_model = SequenceClassificationModel(base_model)
        wrapped_model.eval()
        wrapped_model.to(device)
        
        print(f"Computing TRAK projected jacobian features for logit {test_label} with proj_dim={proj_dim}")
        
        # Set up TRAKer for the specific logit corresponding to test label
        grad_wrt = get_linear_layer_params(wrapped_model) if LINEAR_LAYERS_ONLY else None
        traker = TRAKer(
            model=wrapped_model,
            task=TextClassificationKthLogitModelOutput(k=test_label),
            save_dir=save_dir,
            proj_dim=proj_dim,
            train_set_size=num_train,
            device=device,
            use_half_precision=False,
            projector_seed=seed,
            proj_max_batch_size=proj_max_batch_size,
            score_computer=CpuInvScoreComputer,
            grad_wrt=grad_wrt
        )
        
        # Override normalize factor
        traker.normalize_factor = torch.sqrt(
            torch.tensor(traker.proj_dim, dtype=torch.float32)
        )
        
        # Compute features for training data
        print(f"Computing features for training set for logit {test_label}...")
        traker.load_checkpoint(wrapped_model.state_dict(), model_id=0)
        
        for batch in tqdm(train_loader, desc=f"Computing TRAK features for train data for logit {test_label}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            batch_tuple = process_batch(batch)
            batch_tuple = [x.to(device) for x in batch_tuple]
            traker.featurize(batch=batch_tuple, num_samples=batch_tuple[0].shape[0])
        
        # Load train features
        traker.saver.load_current_store(0)  # model_id=0
        features_train = torch.as_tensor(traker.saver.current_store["grads"], device=device).float()
        
        print(f"Training features shape: {features_train.shape}")
        
        # Compute features for test data
        print(f"Computing features for test set for logit {test_label}...")
        traker.start_scoring_checkpoint(
            exp_name=tda_method,
            checkpoint=wrapped_model.state_dict(),
            model_id=0,
            num_targets=1
        )
        
        for batch in tqdm(test_loader, desc=f"Computing TRAK scores for test data for logit {test_label}", ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            batch_tuple = process_batch(batch)
            batch_tuple = [x.to(device) for x in batch_tuple]
            compute_test_gradients_without_finalization(traker, batch=batch_tuple, num_samples=batch_tuple[0].shape[0])
        
        # Load test features
        traker.saver.load_current_store(0, tda_method, 1)
        features_test = torch.as_tensor(traker.saver.current_store[f"{tda_method}_grads"], device=device).float()
        
        print(f"Test features shape: {features_test.shape}")
        
        # Get test feature (single test point)
        test_feature = features_test[0]
        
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
        
        # Create single-example test dataset
        test_dataset = get_glue_dataset(data_name=DATASET_NAME, split="valid", indices=[idx_test])
        
        # Set up temporary directory for Kroninfluence results
        hash_input = f"bert_rte_kroninfluence_{idx_test}_{max_subset_size}_{seed}"
        unique_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        save_dir = os.path.join(temp_save_dir, f'tda_{unique_hash}')
        print(f"Generated unique save directory: {save_dir}")
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Ensure model is in eval mode and float32 precision
        model.eval()
        model.float()
        
        # Define task and prepare model for kroninfluence
        task = TextClassificationTask()
        prepared_model = prepare_model(model, task)
        
        # Set up analyzer
        analyzer = Analyzer(
            analysis_name=f"rte_tda",
            model=prepared_model,
            task=task,
            output_dir=save_dir
        )
        
        # Configure parameters for DataLoader (with default_data_collator for text)
        dataloader_kwargs = DataLoaderKwargs(collate_fn=default_data_collator)
        analyzer.set_dataloader_kwargs(dataloader_kwargs)

        # Compute influence factors
        print("Computing Kroninfluence factors...")
        analyzer.fit_all_factors(
            factors_name="ekfac",
            dataset=train_dataset,
            per_device_batch_size=KRONINFLUENCE_TRAIN_BATCH_SIZE,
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
            per_device_train_batch_size=KRONINFLUENCE_TRAIN_BATCH_SIZE,
            overwrite_output_dir=True,
        )
        
        # Load the scores
        scores = analyzer.load_pairwise_scores("ekfac_scores")["all_modules"]
        scores = scores.detach().cpu().numpy()
        
        # Clean up temporary directory
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        # Extract scores for our single target (shape should be [1, num_train])
        target_scores = scores[0, :]
        
        # Get indices of highest scoring training examples (most positive influence)
        if same_class_selection:
            same_class_scores = target_scores[same_class_indices]
            same_class_highest_indices = np.argsort(same_class_scores)[-max_subset_size:][::-1]
            subset_removal_indices_all = [same_class_indices[i] for i in same_class_highest_indices]
            print(f"Selected {len(subset_removal_indices_all)} highest Kroninfluence scoring examples from class {test_label}")
        else:
            highest_scoring_indices = np.argsort(target_scores)[-max_subset_size:][::-1]
            subset_removal_indices_all = highest_scoring_indices.tolist()
            print(f"Selected {len(subset_removal_indices_all)} highest Kroninfluence scoring examples")
        
        return subset_removal_indices_all
    
    elif tda_method == 'repsim':
        print(f"Computing RepSim scores for test example {idx_test}...")
        
        # Create single-example test dataset
        test_dataset = get_glue_dataset(data_name=DATASET_NAME, split="valid", indices=[idx_test])
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=512,  # Larger batch size for RepSim (no gradient computation)
            shuffle=False,
            collate_fn=default_data_collator,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=default_data_collator,
        )
        
        # Ensure model is in eval mode and float32 precision
        model.eval()
        model.float()
        
        # Compute RepSim scores using BERT-specific helper function
        print(f"Computing RepSim scores between training data and test example {idx_test}...")
        scores = compute_repsim_scores_bert(model, train_loader, test_loader, device)
        scores = scores.detach().cpu().numpy()
        
        # Extract scores for our single target (shape should be [1, num_train])
        target_scores = scores[0, :]  # Get scores for the single target
        
        # Get indices of highest scoring training examples (highest cosine similarity)
        if same_class_selection:
            same_class_scores = target_scores[same_class_indices]
            same_class_highest_indices = np.argsort(same_class_scores)[-max_subset_size:][::-1]
            subset_removal_indices_all = [same_class_indices[i] for i in same_class_highest_indices]
            print(f"Selected {len(subset_removal_indices_all)} highest RepSim scoring examples from class {test_label}")
        else:
            highest_scoring_indices = np.argsort(target_scores)[-max_subset_size:][::-1]
            subset_removal_indices_all = highest_scoring_indices.tolist()
            print(f"Selected {len(subset_removal_indices_all)} highest RepSim scoring examples")
        
        return subset_removal_indices_all
    
    elif tda_method == 'tracin':
        print(f"Computing TracIn scores for test example {idx_test}...")
        
        # Create single-example test dataset
        test_dataset = get_glue_dataset(data_name=DATASET_NAME, split="valid", indices=[idx_test])
        
        # Create data loaders (optimized batch size for per-sample gradient computation)
        train_loader = DataLoader(
            train_dataset,
            batch_size=16,  # Optimized batch size for GPU memory efficiency and speed
            shuffle=False,
            collate_fn=default_data_collator,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=default_data_collator,
        )
        
        # Reconstruct model with eager attention for torch.func compatibility
        # (SDPA attention uses data-dependent control flow incompatible with vmap)
        tracin_model = construct_bert(data_name=DATASET_NAME, use_eager_attention=True)
        tracin_model.load_state_dict(model.state_dict())
        tracin_model.eval()
        tracin_model.to(device)
        tracin_model.float()
        
        # Compute TracIn scores using BERT-specific helper function
        print(f"Computing TracIn scores between training data and test example {idx_test}...")
        scores = compute_tracin_final_scores_bert(tracin_model, train_loader, test_loader, device)
        scores = scores.detach().cpu().numpy()
        
        # Extract scores for our single target (shape should be [1, num_train])
        target_scores = scores[0, :]  # Get scores for the single target
        
        # Get indices of highest scoring training examples (highest TracIn influence)
        if same_class_selection:
            same_class_scores = target_scores[same_class_indices]
            same_class_highest_indices = np.argsort(same_class_scores)[-max_subset_size:][::-1]
            subset_removal_indices_all = [same_class_indices[i] for i in same_class_highest_indices]
            print(f"Selected {len(subset_removal_indices_all)} highest TracIn scoring examples from class {test_label}")
        else:
            highest_scoring_indices = np.argsort(target_scores)[-max_subset_size:][::-1]
            subset_removal_indices_all = highest_scoring_indices.tolist()
            print(f"Selected {len(subset_removal_indices_all)} highest TracIn scoring examples")
        
        return subset_removal_indices_all
    
    else:
        raise ValueError(f"Unsupported TDA method: {tda_method}")


# --------------------------------------------------------------------------- #
#  Export results function
# --------------------------------------------------------------------------- #
def export_results(result_dict, same_class_selection=False):
    """
    Export results dictionary to JSONL file.
    """
    # Create results directory if it doesn't exist
    results_dir = os.path.join(project_root, 'results_tda')
    os.makedirs(results_dir, exist_ok=True)
    
    # Determine filename based on same_class_selection flag
    if same_class_selection:
        filename = 'run_bert_rte_tda_cls.jsonl'
    else:
        filename = 'run_bert_rte_tda.jsonl'
    
    # Export to JSONL file
    results_file = os.path.join(results_dir, filename)
    with open(results_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result_dict) + '\n')
    
    print(f"\nResults exported to: {results_file}")
    print(f"Run ID: {result_dict.get('run_id', 'unknown')}")


# --------------------------------------------------------------------------- #
#  Main function
# --------------------------------------------------------------------------- #
def main(seed, tda_method, idx_query, temp_save_dir, obs_noise, proj_max_batch_size, same_class_selection, proj_dim):
    
    print(f"Starting BERT RTE TDA evaluation with:")
    print(f"  Dataset: {DATASET_NAME}")
    print(f"  Seed: {seed}")
    print(f"  TDA method: {tda_method}")
    print(f"  Query index rank: {idx_query}")
    print(f"  Subset removal sizes: {SUBSET_SIZE_REMOVAL_LST}")
    print(f"  Projection dimensionality: {proj_dim}")
    print(f"  Projection max batch size: {proj_max_batch_size}")
    print(f"  NTK parameterization: {NTK_PARAMETERIZATION}")
    print(f"  Linear layers only: {LINEAR_LAYERS_ONLY}")
    print(f"  Observation noise: {obs_noise}")
    print(f"  Same class selection: {same_class_selection}")
    print(f"  Training: batch_size={TRAIN_BATCH_SIZE}, epochs={NUM_TRAIN_EPOCHS}, lr={LEARNING_RATE}")
    
    # Set seed
    set_seed(seed, deterministic=True)
    print(f"Random seed set to {seed}")
    
    # Step 1: Train model on RTE dataset
    print("\n" + "="*50)
    print("STEP 1: Training BERT on RTE")
    print("="*50)
    
    # Load datasets
    train_dataset = get_glue_dataset(data_name=DATASET_NAME, split="eval_train")
    eval_dataset = get_glue_dataset(data_name=DATASET_NAME, split="valid")
    
    print(f"Train set size: {len(train_dataset)}")
    print(f"Eval set size: {len(eval_dataset)}")
    
    # Train model
    print("Training model...")
    model = train_with_indices(dataset=train_dataset, seed=seed, indices_to_keep=None)
    
    # Capture initial state for retraining
    init_state = capture_init_state(model)
    print("Initial training complete!")
    
    # Step 2: Find correctly classified test examples and select one
    print("\n" + "="*50)
    print("STEP 2: Finding correctly classified test examples")
    print("="*50)
    
    model.eval()
    model.float()
    
    # Compute accuracy for all validation examples
    all_accs = get_accuracy(model, eval_dataset)
    
    # Find indices of correctly classified examples
    correct_mask = all_accs >= 1.0
    correct_indices = torch.where(correct_mask)[0].tolist()
    
    print(f"Test accuracy: {all_accs.mean()*100:.2f}%")
    print(f"Found {len(correct_indices)} correctly classified test examples")
    
    # Check if we have enough correct examples
    if len(correct_indices) < idx_query + 1:
        raise ValueError(f"Not enough correctly classified examples: found {len(correct_indices)}, need at least {idx_query + 1}")
    
    # Shuffle the correct indices deterministically
    random.shuffle(correct_indices)
    
    # Select the test example at rank idx_query from shuffled correct examples
    idx_test = correct_indices[idx_query]
    selected_label = eval_dataset[idx_test]['labels']
    
    # Class names for RTE (binary classification)
    class_names = ['entailment', 'not_entailment']
    
    print(f"\nSelected test example:")
    print(f"  Test index: {idx_test}")
    print(f"  Class: {selected_label} ({class_names[selected_label]})")
    print(f"  Rank (idx_query): {idx_query}")
    
    # Initialize result tracking variables
    results = []
    test_info = {
        "idx_test": int(idx_test),
        "true_label": int(selected_label),
    }
    
    # Step 3: Get subset removal indices
    print("\n" + "="*50)
    print("STEP 3: Subset removal evaluation")
    print("="*50)
    
    max_subset_size = max(SUBSET_SIZE_REMOVAL_LST)
    subset_removal_indices_all = get_subset_removal_indices(
        tda_method=tda_method,
        idx_test=idx_test,
        max_subset_size=max_subset_size,
        seed=seed,
        model=model,
        temp_save_dir=temp_save_dir,
        obs_noise=obs_noise,
        proj_max_batch_size=proj_max_batch_size,
        test_label=selected_label,
        same_class_selection=same_class_selection,
        train_dataset=train_dataset,
        proj_dim=proj_dim
    )
    
    print(f"Generated {len(subset_removal_indices_all)} indices for subset removal using {tda_method} method")
    
    # Step 4: Iterate over subset sizes and retrain
    print(f"\nEvaluating subset removal for sizes: {SUBSET_SIZE_REMOVAL_LST}")
    
    # Flag to track if early termination occurred
    early_termination = False
    num_train = len(train_dataset)
    
    for k in SUBSET_SIZE_REMOVAL_LST:
        print(f"\n--- Subset size k = {k} ---")
        
        # Extract first k indices to remove
        indices_to_remove = subset_removal_indices_all[:k]
        indices_to_keep = list(set(range(num_train)) - set(indices_to_remove))
        
        print(f"Training with {k} examples removed ({len(indices_to_keep)} remaining)...")
        
        # Train new model on subset
        model_subset = train_with_indices(
            dataset=train_dataset,
            seed=seed + 2008,  # Different seed for retraining (matching kronfluence example)
            indices_to_keep=indices_to_keep
        )
        
        # Test on the selected test example
        model_subset.eval()
        
        # Create single-example test dataset
        test_dataset_single = eval_dataset.select([idx_test])
        test_loader = DataLoader(
            test_dataset_single,
            batch_size=1,
            shuffle=False,
            collate_fn=default_data_collator
        )
        
        with torch.no_grad():
            for batch in test_loader:
                logits = model_subset(
                    input_ids=batch["input_ids"].to(device=device),
                    token_type_ids=batch["token_type_ids"].to(device=device),
                    attention_mask=batch["attention_mask"].to(device=device),
                ).logits
                labels = batch["labels"].to(device=device)
                
                prediction = logits.argmax(dim=-1).item()
                true_label = labels.item()
                is_correct = (prediction == true_label)
                
                # Compute logit margin
                margin = compute_logit_margins(logits, labels).item()
                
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
        "subset_sizes_planned": SUBSET_SIZE_REMOVAL_LST,
        "results": results,
        "early_termination": early_termination,
        "test_info": test_info
    }
    
    # Add method-specific parameters
    if tda_method in ['infogain', 'infogain_approx', 'infoloss']:
        result_dict["obs_noise"] = obs_noise
        result_dict["ntk_parameterization"] = NTK_PARAMETERIZATION
    
    # Only add proj_dim for methods that use TRAK projection
    if tda_method in ['trak', 'infogain', 'infogain_approx', 'infoloss']:
        result_dict["proj_dim"] = proj_dim
    
    export_results(result_dict, same_class_selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TDA subset removal evaluation for BERT on RTE")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--tda_method", type=str, default='random', 
                        choices=['random', 'trak', 'infogain', 'infogain_approx', 'infoloss', 'kroninfluence', 'repsim', 'tracin'], 
                        help="TDA method to use")
    parser.add_argument("--idx_query", type=int, default=0, 
                        help="Query index rank (selects idx_query-th correctly classified test example)")
    parser.add_argument("--temp_save_dir", type=str, default="/home/dharmesh/scratch/",
                        help="Temporary directory for saving intermediate files")
    parser.add_argument("--obs_noise", type=float, default=1e4,
                        help="Starting observation noise for info-gain methods (default: 1e4)")
    parser.add_argument("--proj_dim", type=int, default=4096,
                        choices=[1024, 2048, 4096, 8192, 20480],
                        help="TRAK projection dimensionality (default: 4096)")
    parser.add_argument("--proj_max_batch_size", type=int, default=16, choices=[8, 16, 32],
                        help="Maximum batch size for TRAK projection (default: 16)")
    parser.add_argument("--same_class_selection", action="store_true", default=False,
                        help="Boolean flag for same class selection (default: False)")
    
    args = parser.parse_args()
    main(**vars(args))
