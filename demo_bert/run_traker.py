#!/usr/bin/env python3
"""
Evaluate TRAK method on BERT + RTE checkpoint.
Adapted from: https://github.com/MadryLab/trak/blob/main/examples/qnli.py

This is a quick test script to verify TRAK works on the text classification task.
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
from transformers import default_data_collator

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Local imports
from my_lib.train_utils import construct_bert, get_glue_dataset
from my_lib.trak_extensions import CpuInvScoreComputer


class SequenceClassificationModel(nn.Module):
    """
    Wrapper for HuggingFace sequence classification models.
    
    This wrapper is required because TRAK's TextClassificationModelOutput expects
    the model's forward method to take (input_ids, token_type_ids, attention_mask)
    as separate positional arguments and return logits directly.
    
    The underlying HuggingFace model takes keyword arguments and returns a
    SequenceClassifierOutput object with .logits attribute.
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
    
    TRAK's TextClassificationModelOutput expects:
        (input_ids, token_type_ids, attention_mask, labels)
    """
    return (
        batch['input_ids'],
        batch['token_type_ids'],
        batch['attention_mask'],
        batch['labels']
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate TRAK on BERT + RTE checkpoint.")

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
        help="A path to store TRAK intermediate computations. Defaults to demo_bert/trak_results/",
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

    args = parser.parse_args()

    # Use absolute path for checkpoint directory, defaulting to demo_bert/checkpoints/
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(project_root, "demo_bert", "checkpoints")
    elif not os.path.isabs(args.checkpoint_dir):
        args.checkpoint_dir = os.path.join(project_root, args.checkpoint_dir)
    
    args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.dataset_name)

    # Use absolute path for save directory, defaulting to demo_bert/trak_results/
    if args.save_dir is None:
        args.save_dir = os.path.join(project_root, "demo_bert", "trak_results")
    elif not os.path.isabs(args.save_dir):
        args.save_dir = os.path.join(project_root, args.save_dir)
    
    args.save_dir = os.path.join(args.save_dir, args.dataset_name)
    os.makedirs(args.save_dir, exist_ok=True)

    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load datasets using existing helper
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
    
    # Limit targets if specified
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

    # Load pretrained BERT model and wrap it for TRAK compatibility
    # Note: use_eager_attention=True is required for TRAK's vmap compatibility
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
    
    logger.info(f"Model loaded from {checkpoint_path}")

    # Always start fresh - remove any existing TRAK computations
    if os.path.exists(args.save_dir):
        logger.info(f"Clearing existing TRAK results at {args.save_dir}")
        shutil.rmtree(args.save_dir)
    os.makedirs(args.save_dir, exist_ok=True)

    # Initialize TRAKer with settings from scripts_tda/tda_brittleness.py
    logger.info("Initializing TRAKer...")
    traker = TRAKer(
        model=model,
        task='text_classification',
        train_set_size=train_set_size,
        save_dir=args.save_dir,
        device=device,
        proj_dim=args.proj_dim,
        use_half_precision=False,  # As specified in tda_brittleness.py
        projector_seed=args.seed,  # As specified in tda_brittleness.py
        proj_max_batch_size=args.proj_max_batch_size,  # As specified in tda_brittleness.py
        score_computer=CpuInvScoreComputer,  # As specified in tda_brittleness.py
    )

    # Featurize training data
    logger.info("Featurizing training data...")
    traker.load_checkpoint(model.state_dict(), model_id=0)
    
    for batch in tqdm(train_loader, desc="Featurizing"):
        batch = process_batch(batch)
        batch = [x.to(device) for x in batch]
        traker.featurize(batch=batch, num_samples=batch[0].shape[0])

    traker.finalize_features()
    logger.info("Features finalized.")

    # Score validation data
    logger.info("Scoring validation data...")
    traker.start_scoring_checkpoint(
        exp_name=args.dataset_name,
        checkpoint=model.state_dict(),
        model_id=0,
        num_targets=num_targets,
    )

    for batch in tqdm(eval_loader, desc="Scoring"):
        batch = process_batch(batch)
        batch = [x.to(device) for x in batch]
        traker.score(batch=batch, num_samples=batch[0].shape[0])

    scores = traker.finalize_scores(exp_name=args.dataset_name)
    
    logger.info(f"TRAK scores computed successfully!")
    logger.info(f"Scores shape: {scores.shape}")
    logger.info(f"Scores range: [{scores.min():.6f}, {scores.max():.6f}]")
    logger.info(f"Scores mean: {scores.mean():.6f}")
    
    # Quick sanity check: print top influential examples for first few targets
    logger.info("\n--- Sample Results ---")
    num_samples = min(3, num_targets)
    for i in range(num_samples):
        top_k = 5
        top_indices = scores[:, i].argsort()[-top_k:][::-1]
        top_scores = scores[top_indices, i]
        logger.info(f"Target {i}: Top-{top_k} influential train indices: {top_indices.tolist()}")
        logger.info(f"          Scores: {top_scores.tolist()}")


if __name__ == "__main__":
    main()

