#!/usr/bin/env python3
"""
Influence analysis on GLUE dataset using Kroninfluence.
Adapted from: https://github.com/pomonam/kronfluence/blob/main/examples/glue/analyze.py
"""
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import logging
import sys
from pathlib import Path

import torch
from transformers import default_data_collator

from kronfluence.analyzer import Analyzer, prepare_model
from kronfluence.arguments import FactorArguments, ScoreArguments
from kronfluence.utils.common.factor_arguments import all_low_precision_factor_arguments
from kronfluence.utils.common.score_arguments import all_low_precision_score_arguments
from kronfluence.utils.dataset import DataLoaderKwargs

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Local imports
from demo_bert.pipeline import construct_bert, get_glue_dataset
from my_lib.kroninfluence_utils import TextClassificationTask


def parse_args():
    parser = argparse.ArgumentParser(description="Influence analysis on GLUE dataset.")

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
        help="A path that is storing the final checkpoint of the model. Defaults to demo_bert/checkpoints/",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="A path to store influence analysis results. Defaults to demo_bert/influence_results/",
    )

    parser.add_argument(
        "--factor_strategy",
        type=str,
        default="ekfac",
        help="Strategy to compute influence factors.",
    )
    parser.add_argument(
        "--query_gradient_rank",
        type=int,
        default=-1,
        help="Rank for the low-rank query gradient approximation.",
    )
    parser.add_argument(
        "--use_half_precision",
        action="store_true",
        default=False,
        help="Whether to use half precision for computing factors and scores.",
    )
    parser.add_argument(
        "--query_batch_size",
        type=int,
        default=1,
        help="Batch size for computing query gradients.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=128,
        help="Batch size for computing training gradients.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        default=False,
        help="Boolean flag to profile computations.",
    )
    args = parser.parse_args()

    # Use absolute path for checkpoint directory, defaulting to demo_bert/checkpoints/
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(project_root, "demo_bert", "checkpoints")
    elif not os.path.isabs(args.checkpoint_dir):
        args.checkpoint_dir = os.path.join(project_root, args.checkpoint_dir)
    
    args.checkpoint_dir = os.path.join(args.checkpoint_dir, args.dataset_name)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Use absolute path for output directory, defaulting to demo_bert/influence_results/
    if args.output_dir is None:
        args.output_dir = os.path.join(project_root, "demo_bert", "influence_results")
    elif not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(project_root, args.output_dir)
    
    os.makedirs(args.output_dir, exist_ok=True)

    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)

    # Prepare the dataset.
    train_dataset = get_glue_dataset(
        data_name=args.dataset_name,
        split="eval_train",
    )
    eval_dataset = get_glue_dataset(
        data_name=args.dataset_name,
        split="valid",
    )

    # Prepare the trained model.
    model = construct_bert(data_name=args.dataset_name)
    checkpoint_path = os.path.join(args.checkpoint_dir, "model.pth")
    if not os.path.isfile(checkpoint_path):
        raise ValueError(f"No checkpoint found at {checkpoint_path}.")
    model.load_state_dict(torch.load(checkpoint_path))

    # Define task and prepare model.
    task = TextClassificationTask()
    model = prepare_model(model, task)

    analyzer = Analyzer(
        analysis_name=args.dataset_name,
        model=model,
        task=task,
        output_dir=args.output_dir,
        profile=args.profile,
    )
    # Configure parameters for DataLoader.
    dataloader_kwargs = DataLoaderKwargs(collate_fn=default_data_collator)
    analyzer.set_dataloader_kwargs(dataloader_kwargs)

    # Compute influence factors.
    factors_name = args.factor_strategy
    factor_args = FactorArguments(strategy=args.factor_strategy)
    if args.use_half_precision:
        factor_args = all_low_precision_factor_arguments(strategy=args.factor_strategy, dtype=torch.bfloat16)
        factors_name += "_half"
    analyzer.fit_all_factors(
        factors_name=factors_name,
        dataset=train_dataset,
        per_device_batch_size=args.train_batch_size,
        factor_args=factor_args,
        overwrite_output_dir=False # NOTE: set to True in actual run
    )

    # Compute pairwise scores.
    score_args = ScoreArguments()
    scores_name = factor_args.strategy
    if args.use_half_precision:
        score_args = all_low_precision_score_arguments(dtype=torch.bfloat16)
        scores_name += "_half"
    rank = args.query_gradient_rank if args.query_gradient_rank != -1 else None
    if rank is not None:
        score_args.query_gradient_low_rank = rank
        score_args.query_gradient_accumulation_steps = 10
        scores_name += f"_qlr{rank}"
    analyzer.compute_pairwise_scores(
        score_args=score_args,
        scores_name=scores_name,
        factors_name=factors_name,
        query_dataset=eval_dataset,
        query_indices=list(range(min([len(eval_dataset), 2000]))),
        train_dataset=train_dataset,
        per_device_query_batch_size=args.query_batch_size,
        per_device_train_batch_size=args.train_batch_size,
        overwrite_output_dir=False,
    )
    scores = analyzer.load_pairwise_scores(scores_name)["all_modules"]
    logging.info(f"Scores shape: {scores.shape}")


if __name__ == "__main__":
    main()

