#!/usr/bin/env python3
"""
TracIn@final (gradient dot product at the final checkpoint) utilities.

This module provides utilities for computing training data attribution scores using
TracIn method with margin measurement for test gradients and cross-entropy for train gradients.

Key features:
- **TEST gradients** use the **margin measurement** (as in kroninfluence/TRAK demos).
- **TRAIN gradients** use **standard cross-entropy**.
- Pure PyTorch implementation using `torch.func` (`functional_call`, `grad`, `vmap`).
- Memory-efficient streaming computation for large training sets.
- Test per-sample gradients are precomputed and kept on GPU; train set is streamed in batches.

Functions:
- compute_tracin_final_scores_with_margin: For image classification models
- compute_tracin_final_scores_bert: For BERT/HuggingFace text classification models
"""

import gc
from typing import Dict
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def margin_loss_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Margin measurement (used for TEST gradients only):
        margin_i = logit_yi - logsumexp_{k != yi} logit_k
    We minimize the negative total margin so gradient points toward increasing margin.
    Returns a scalar loss (sum over batch). `labels` is shape [B].
    """
    bindex = torch.arange(logits.shape[0], device=logits.device)
    logits_correct = logits[bindex, labels]

    cloned = logits.clone()
    cloned[bindex, labels] = torch.tensor(-torch.inf, device=logits.device, dtype=logits.dtype)

    margins = logits_correct - cloned.logsumexp(dim=-1)
    return -margins.sum()


def make_functional(model: nn.Module):
    """
    Convert a nn.Module into (OrderedDict params, OrderedDict buffers) for torch.func.
    """
    # Consistent parameter order
    params = OrderedDict((k, v.detach().requires_grad_(True)) for k, v in model.named_parameters())
    buffers = OrderedDict((k, v.detach()) for k, v in model.named_buffers())
    return params, buffers


def ce_loss_single(model, params, buffers, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss for a single (x,y) — used for TRAIN per-sample grads."""
    logits = functional_call(model, (params, buffers), (x.unsqueeze(0),))
    return F.cross_entropy(logits, y.unsqueeze(0), reduction='sum')


def margin_loss_single(model, params, buffers, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Margin loss for a single (x,y) — used for TEST per-sample grads."""
    logits = functional_call(model, (params, buffers), (x.unsqueeze(0),))
    return margin_loss_from_logits(logits, y.unsqueeze(0))


def grads_to_vec_batch(batch_grad_tree: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Flatten batched gradients to matrix [B, P] efficiently.
    
    Args:
        batch_grad_tree: dict of param grads where each tensor is [B, *param_shape]
        
    Returns:
        torch.Tensor: [B, P] where P is total number of parameters
    """
    flats = []
    for leaf in batch_grad_tree.values():
        B = leaf.shape[0]
        flats.append(leaf.reshape(B, -1))  # [B, prod(param_shape)]
    return torch.cat(flats, dim=1).contiguous()  # [B, P]


def compute_tracin_final_scores_with_margin(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device | str = "cpu"
) -> torch.Tensor:
    """
    Compute TracIn@final scores using margin measurement for test gradients and
    cross-entropy for train gradients.
    
    This function:
    1. Computes test gradients using margin loss (assumes small test set)
    2. Processes train data batch-by-batch using cross-entropy loss
    3. Computes gradient dot products incrementally
    4. Returns scores on CPU
    
    Args:
        model: The trained model (should be in eval mode)
        train_loader: DataLoader for training data (processed batch by batch)  
        test_loader: DataLoader for test data (small subset, kept in memory)
        device: Device to run computations on
        
    Returns:
        scores: [T, N_train] influence matrix on CPU where T is number of test samples
               and N_train is number of training samples
    """
    model.eval()
    
    # Prepare functional parameters/buffers for torch.func
    params, buffers = make_functional(model)
    
    # Batched per-sample TRAIN grads over a batch: dict[name] : [B, *shape]
    per_sample_grads_train = vmap(grad(lambda p, b, x, y: ce_loss_single(model, p, b, x, y)), in_dims=(None, None, 0, 0))
    
    # Batched per-sample TEST grads over a batch: dict[name] : [B, *shape]
    per_sample_grads_test = vmap(grad(lambda p, b, x, y: margin_loss_single(model, p, b, x, y)), in_dims=(None, None, 0, 0))
    
    # ---- Pre-compute and hold TEST gradients (margin) on GPU using batch processing ----
    print("Computing test gradients (batched)...")
    
    test_grads = None
    for ims, labs in test_loader:
        ims = ims.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)
        
        # Compute per-sample TEST gradients for this batch (dict[name]: [B, *])
        batch_g_tree = per_sample_grads_test(params, buffers, ims, labs)
        
        # Flatten all test gradients to matrix [T, P] at once
        test_grads = grads_to_vec_batch(batch_g_tree)  # [T, P]
        
        del batch_g_tree
        break  # Assuming single batch for test data as in original code

    if test_grads is None:
        raise ValueError("No test data found in test_loader")
    
    # Collect batch scores as tensors
    batch_scores = []
    
    # ---- Stream train set, compute per-sample TRAIN grads (CE) & dot ----
    for ims, labs in tqdm(train_loader, desc="Train batches (per-sample grads)", ascii=True, dynamic_ncols=True):
        ims = ims.to(device, non_blocking=True)
        labs = labs.to(device, non_blocking=True)

        # Compute per-sample TRAIN gradients for this batch (dict[name]: [B, *])
        batch_g_tree = per_sample_grads_train(params, buffers, ims, labs)

        # Flatten to matrix [B, P]
        G_train = grads_to_vec_batch(batch_g_tree)  # [B, P]

        # Batch-wise dot against all test vectors -> [T, B]
        with torch.no_grad():
            dots_TB = torch.einsum('tp,bp->tb', test_grads, G_train)  # [T, B]
            batch_scores.append(dots_TB.detach().cpu())

        del G_train, dots_TB, batch_g_tree
        torch.cuda.empty_cache()
        gc.collect()

    # Concatenate all batch scores along the train dimension
    scores = torch.cat(batch_scores, dim=1)  # [T, N_train]
    
    return scores


# --------------------------------------------------------------------------- #
#  BERT/HuggingFace Text Classification Support
# --------------------------------------------------------------------------- #
def ce_loss_single_bert(model, params, buffers, input_ids, token_type_ids, attention_mask, y):
    """Cross-entropy loss for a single BERT input — used for TRAIN per-sample grads."""
    logits = functional_call(model, (params, buffers), kwargs={
        "input_ids": input_ids.unsqueeze(0),
        "token_type_ids": token_type_ids.unsqueeze(0),
        "attention_mask": attention_mask.unsqueeze(0),
    }).logits
    return F.cross_entropy(logits, y.unsqueeze(0), reduction='sum')


def margin_loss_single_bert(model, params, buffers, input_ids, token_type_ids, attention_mask, y):
    """Margin loss for a single BERT input — used for TEST per-sample grads."""
    logits = functional_call(model, (params, buffers), kwargs={
        "input_ids": input_ids.unsqueeze(0),
        "token_type_ids": token_type_ids.unsqueeze(0),
        "attention_mask": attention_mask.unsqueeze(0),
    }).logits
    return margin_loss_from_logits(logits, y.unsqueeze(0))


def compute_tracin_final_scores_bert(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device | str = "cpu"
) -> torch.Tensor:
    """
    Compute TracIn@final scores for BERT/HuggingFace text classification models using 
    margin measurement for test gradients and cross-entropy for train gradients.
    
    Args:
        model: The trained BERT model (should be in eval mode, HuggingFace format)
        train_loader: DataLoader for training data (dict batches from HuggingFace datasets)
        test_loader: DataLoader for test data (small subset, kept in memory)
        device: Device to run computations on
        
    Returns:
        scores: [T, N_train] influence matrix on CPU where T is number of test samples
               and N_train is number of training samples
    """
    model.eval()
    
    # Prepare functional parameters/buffers for torch.func
    params, buffers = make_functional(model)
    
    # Batched per-sample TRAIN grads: dict[name] : [B, *shape]
    per_sample_grads_train = vmap(
        grad(lambda p, b, iid, ttid, am, y: ce_loss_single_bert(model, p, b, iid, ttid, am, y)),
        in_dims=(None, None, 0, 0, 0, 0)
    )
    
    # Batched per-sample TEST grads: dict[name] : [B, *shape]
    per_sample_grads_test = vmap(
        grad(lambda p, b, iid, ttid, am, y: margin_loss_single_bert(model, p, b, iid, ttid, am, y)),
        in_dims=(None, None, 0, 0, 0, 0)
    )
    
    # ---- Pre-compute and hold TEST gradients (margin) on GPU ----
    print("Computing test gradients (batched)...")
    
    test_grads = None
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        # Compute per-sample TEST gradients for this batch
        batch_g_tree = per_sample_grads_test(params, buffers, input_ids, token_type_ids, attention_mask, labels)
        
        # Flatten all test gradients to matrix [T, P] and keep on GPU for speed
        test_grads = grads_to_vec_batch(batch_g_tree)  # [T, P] on GPU
        
        del batch_g_tree
        torch.cuda.empty_cache()
        break  # Assuming single batch for test data

    if test_grads is None:
        raise ValueError("No test data found in test_loader")
    
    # Collect batch scores as tensors
    batch_scores = []
    
    # ---- Stream train set, compute per-sample TRAIN grads (CE) & dot ----
    for batch in tqdm(train_loader, desc="Train batches (per-sample grads)", ascii=True, dynamic_ncols=True):
        input_ids = batch["input_ids"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # Compute per-sample TRAIN gradients for this batch
        batch_g_tree = per_sample_grads_train(params, buffers, input_ids, token_type_ids, attention_mask, labels)

        # Flatten to matrix [B, P] and keep on GPU for speed
        G_train = grads_to_vec_batch(batch_g_tree)  # [B, P] on GPU

        # Batch-wise dot against all test vectors on GPU -> [T, B], then move to CPU
        with torch.no_grad():
            dots_TB = torch.einsum('tp,bp->tb', test_grads, G_train)  # [T, B] on GPU
            batch_scores.append(dots_TB.cpu())  # Move only final scores to CPU

        del G_train, dots_TB, batch_g_tree
        torch.cuda.empty_cache()
        gc.collect()

    # Concatenate all batch scores along the train dimension
    scores = torch.cat(batch_scores, dim=1)  # [T, N_train]
    
    return scores
