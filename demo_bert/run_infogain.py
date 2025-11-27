#!/usr/bin/env python3
"""
Evaluate Info-Gain methods on BERT + RTE checkpoint.
Adapted from: demo_cifar10/influence_infogain_mod.py

This script computes info-gain attributions using projected Jacobian features
for the k-th logit (where k is the target's label).
"""
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import logging
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from trak import TRAKer
from trak.modelout_functions import AbstractModelOutput, TextClassificationModelOutput
from transformers import default_data_collator

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Local imports
from my_lib.train_utils import construct_bert, get_glue_dataset
from my_lib.trak_extensions import CpuInvScoreComputer, compute_test_gradients_without_finalization
from my_lib.linear import greedy_optimize_obj1_ws, greedy_optimize_obj2_ws


class TextClassificationKthLogitModelOutput(TextClassificationModelOutput):
    """
    Custom TRAK task that returns the k-th logit for text classification models.
    
    This is the text classification equivalent of KthLogitModelOutput for image models.
    The model must take (input_ids, token_type_ids, attention_mask) and return logits.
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
        # Return the k-th logit
        return logits[:, self.k].squeeze()


class SequenceClassificationModel(nn.Module):
    """
    Wrapper for HuggingFace sequence classification models.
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


def retry_greedy_optimization(func, features_train, test_feature, subset_size, start_obs_noise, **kwargs):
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
            print(f"    Trying with observation noise: {obs_noise_val}")
            
            result = func(features_train, test_feature, subset_size, obs_noise_tensor, **kwargs)
            print(f"    Success with observation noise: {obs_noise_val}")
            return result
            
        except torch._C._LinAlgError as e:
            if "not positive-definite" in str(e):
                print(f"    Cholesky error with obs_noise={obs_noise_val}: {str(e)}")
                if obs_noise_val == obs_noise_values[-1]:
                    print("    All observation noise values failed. Giving up.")
                    raise RuntimeError(f"Could not complete Cholesky decomposition. Original error: {str(e)}")
                continue
            else:
                raise
        except Exception as e:
            raise
    
    raise RuntimeError("Unexpected error in retry mechanism")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Info-Gain on BERT + RTE checkpoint.")

    parser.add_argument(
        "--dataset_name",
        type=str,
        default="rte",
        help="A name of GLUE dataset.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="A path to the checkpoint directory. Defaults to demo_bert/checkpoints/",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="A path to store intermediate computations. Defaults to demo_bert/infogain_results/",
    )
    parser.add_argument(
        "--proj_dim",
        type=int,
        default=1024,
        help="Projection dimension for TRAK.",
    )
    parser.add_argument(
        "--proj_max_batch_size",
        type=int,
        default=16,
        help="Maximum batch size for TRAK projection.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=8,
        help="Batch size for processing training data.",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=16,
        help="Batch size for processing evaluation data.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for TRAK projector.",
    )
    parser.add_argument(
        "--num_targets",
        type=int,
        default=None,
        help="Number of target (validation) samples to score. Defaults to all.",
    )
    parser.add_argument(
        "--subset_size",
        type=int,
        default=10,
        help="Number of training examples to attribute per target.",
    )
    parser.add_argument(
        "--obs_noise",
        type=float,
        default=1e4,
        help="Starting observation noise for info-gain methods.",
    )

    args = parser.parse_args()

    # Use absolute path for checkpoint directory
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(project_root, "demo_bert", "checkpoints")
    elif not os.path.isabs(args.checkpoint_dir):
        args.checkpoint_dir = os.path.join(project_root, args.checkpoint_dir)
    args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.dataset_name)

    # Use absolute path for save directory
    if args.save_dir is None:
        args.save_dir = os.path.join(project_root, "demo_bert", "infogain_results")
    elif not os.path.isabs(args.save_dir):
        args.save_dir = os.path.join(project_root, args.save_dir)
    args.save_dir = os.path.join(args.save_dir, args.dataset_name)

    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load datasets
    logger.info(f"Loading {args.dataset_name} dataset...")
    train_dataset = get_glue_dataset(
        data_name=args.dataset_name,
        split="eval_train",
    )
    eval_dataset = get_glue_dataset(
        data_name=args.dataset_name,
        split="valid",
    )

    train_set_size = len(train_dataset)
    eval_set_size = len(eval_dataset)
    
    num_targets = args.num_targets if args.num_targets is not None else eval_set_size
    num_targets = min(num_targets, eval_set_size)
    
    logger.info(f"Train set size: {train_set_size}")
    logger.info(f"Eval set size: {eval_set_size}")
    logger.info(f"Number of targets to score: {num_targets}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=False,
        collate_fn=default_data_collator,
    )
    eval_loader = DataLoader(
        eval_dataset.select(range(num_targets)),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=default_data_collator,
    )

    # Load pretrained BERT model
    logger.info("Loading BERT model...")
    base_model = construct_bert(data_name=args.dataset_name, use_eager_attention=True)
    
    checkpoint_path = os.path.join(args.checkpoint_dir, "model.pth")
    if not os.path.isfile(checkpoint_path):
        raise ValueError(f"No checkpoint found at {checkpoint_path}.")
    
    base_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    base_model.eval()
    base_model.to(device)
    
    # Wrap the model for TRAK compatibility
    model = SequenceClassificationModel(base_model)
    model.eval()
    model.to(device)
    model.float()
    
    logger.info(f"Model loaded from {checkpoint_path}")

    # Get number of classes (for RTE it's 2)
    n_classes = 2

    # Always start fresh
    if os.path.exists(args.save_dir):
        logger.info(f"Clearing existing results at {args.save_dir}")
        shutil.rmtree(args.save_dir)
    os.makedirs(args.save_dir, exist_ok=True)

    # Compute features for each class (logit k)
    features_train_all = {}
    features_eval_all = {}
    
    for k in range(n_classes):
        logger.info(f"\n--- Computing features for logit {k} ---")
        
        save_dir_k = os.path.join(args.save_dir, f"logit_{k}")
        os.makedirs(save_dir_k, exist_ok=True)
        
        # Initialize TRAKer with KthLogitModelOutput for text classification
        traker = TRAKer(
            model=model,
            task=TextClassificationKthLogitModelOutput(k=k),
            save_dir=save_dir_k,
            proj_dim=args.proj_dim,
            train_set_size=train_set_size,
            device=device,
            use_half_precision=False,
            projector_seed=args.seed,
            proj_max_batch_size=args.proj_max_batch_size,
            score_computer=CpuInvScoreComputer,
        )
        
        # Override normalize factor (same as in influence_infogain_mod.py)
        traker.normalize_factor = torch.sqrt(
            torch.tensor(traker.proj_dim, dtype=torch.float32)
        )
        
        # Featurize training data
        logger.info(f"Computing features for training set for logit {k}...")
        traker.load_checkpoint(model.state_dict(), model_id=0)
        
        for batch in tqdm(train_loader, desc=f"Featurizing train (logit {k})"):
            batch = process_batch(batch)
            batch = [x.to(device) for x in batch]
            traker.featurize(batch=batch, num_samples=batch[0].shape[0])
        
        # Load train features from TRAK's saved files
        traker.saver.load_current_store(0)  # model_id=0
        features_train = torch.as_tensor(traker.saver.current_store["grads"], device=device).float()
        features_train_all[k] = features_train
        logger.info(f"Training features shape: {features_train.shape}")
        
        # Compute features for eval data
        logger.info(f"Computing features for eval set for logit {k}...")
        traker.start_scoring_checkpoint(
            exp_name='infogain',
            checkpoint=model.state_dict(),
            model_id=0,
            num_targets=num_targets,
        )
        
        for batch in tqdm(eval_loader, desc=f"Featurizing eval (logit {k})"):
            batch = process_batch(batch)
            batch = [x.to(device) for x in batch]
            compute_test_gradients_without_finalization(traker, batch=batch, num_samples=batch[0].shape[0])
        
        # Load eval features from TRAK's saved files
        traker.saver.load_current_store(0, 'infogain', num_targets)
        features_eval = torch.as_tensor(traker.saver.current_store["infogain_grads"], device=device).float()
        features_eval_all[k] = features_eval
        logger.info(f"Eval features shape: {features_eval.shape}")

    # Get labels for eval targets
    eval_labels = []
    for i in range(num_targets):
        eval_labels.append(eval_dataset[i]['labels'])
    
    # Run info-gain attribution methods
    logger.info(f"\n--- Running Info-Gain Attribution Methods ---")
    logger.info(f"Observation noise: {args.obs_noise}")
    logger.info(f"Subset size: {args.subset_size}")
    
    methods = [
        ("Info-Gain", greedy_optimize_obj1_ws, {"var_approx": False}),
        ("Info-Gain (variance-approx)", greedy_optimize_obj1_ws, {"var_approx": True}),
        ("Info-Loss", greedy_optimize_obj2_ws, {}),
    ]
    
    attribution_results = {method_name: {} for method_name, _, _ in methods}
    
    for target_idx in range(num_targets):
        target_label = eval_labels[target_idx]
        test_feature = features_eval_all[target_label][target_idx]
        
        logger.info(f"\nTarget {target_idx} (label={target_label}):")
        
        for method_name, method_func, method_kwargs in methods:
            logger.info(f"  Computing {method_name}...")
            
            attributed_indices = retry_greedy_optimization(
                method_func,
                features_train_all[target_label],
                test_feature,
                args.subset_size,
                args.obs_noise,
                **method_kwargs
            )
            
            attribution_results[method_name][target_idx] = attributed_indices
            logger.info(f"    Attributed indices: {attributed_indices}")
    
    # Summary
    logger.info(f"\n--- Summary ---")
    logger.info(f"Info-Gain attribution completed successfully!")
    logger.info(f"Number of targets: {num_targets}")
    logger.info(f"Subset size per target: {args.subset_size}")
    logger.info(f"Methods evaluated: {[m[0] for m in methods]}")


if __name__ == "__main__":
    main()


