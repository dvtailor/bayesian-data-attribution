#!/usr/bin/env python3
"""
RepSim (Representation Similarity) utilities for computing training data attribution
based on cosine similarity of penultimate layer representations.

This module provides:
- PenultimateCapture: Hook-based feature extraction from the last flatten layer
- compute_repsim_scores: Memory-efficient RepSim score computation
"""

from typing import List

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .models import Flatten


class PenultimateCapture:
    """
    Registers a forward hook on the last Flatten layer in the model to capture
    penultimate representations (the input to the final linear classifier).
    """
    def __init__(self, model: nn.Module):
        self.handle = None
        self.buffer = None
        self._register(model)

    def _register(self, model: nn.Module):
        target_module = None
        for m in model.modules():
            if isinstance(m, Flatten):
                target_module = m  # keep last encountered Flatten
        if target_module is None:
            raise RuntimeError("Could not locate Flatten layer to hook penultimate features.")
        self.handle = target_module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        # out is [B, D] after flatten; store a detached float32 copy
        self.buffer = out.detach().float()

    def clear(self):
        self.buffer = None

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


@torch.no_grad()
def compute_repsim_scores(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device | str = "cpu"
) -> torch.Tensor:
    """
    Compute RepSim (cosine similarity) scores between train and test representations
    in a memory-efficient way.
    
    This function:
    1. Computes test representations (assumes small test set)
    2. Processes train data batch-by-batch to avoid memory issues
    3. Computes cosine similarities incrementally
    4. Returns scores on CPU
    
    Args:
        model: The trained model with penultimate features accessible via Flatten layer
        train_loader: DataLoader for training data (processed batch by batch)  
        test_loader: DataLoader for test data (small subset, kept in memory)
        device: Device to run computations on
        
    Returns:
        scores: [T, N_train] similarity matrix on CPU where T is number of test samples
               and N_train is number of training samples
    """
    model.eval()
    
    # Create a single PenultimateCapture instance to avoid registering multiple hooks
    cap = PenultimateCapture(model)
    
    # Compute test representations using the shared hook
    test_reps: List[torch.Tensor] = []
    for ims, _ in tqdm(test_loader, desc="Test featurizing", ascii=True, dynamic_ncols=True, leave=False):
        ims = ims.to(device, non_blocking=True)
        _ = model(ims)  # hook collects into cap.buffer
        test_reps.append(cap.buffer.cpu())

    test_reps_sel = torch.cat(test_reps, dim=0)  # [T, D]
    test_reps_normalized = F.normalize(test_reps_sel, p=2, dim=1).to(device)  # [T, D] on GPU

    # Reuse the same hook for train processing
    batch_scores: List[torch.Tensor] = []
    for ims, _ in tqdm(train_loader, desc="Train RepSim batch-wise", ascii=True, dynamic_ncols=True, leave=False):
        ims = ims.to(device, non_blocking=True)
        _ = model(ims)  # same hook collects into cap.buffer
        
        # Get batch representations and normalize
        train_batch_reps = cap.buffer  # [B, D] on GPU
        train_batch_normalized = F.normalize(train_batch_reps, p=2, dim=1)  # [B, D]
        
        # Compute cosine similarity using einsum (avoids transpose): [T, D] * [B, D] -> [T, B]
        batch_similarity = torch.einsum('td,bd->tb', test_reps_normalized, train_batch_normalized)
        
        # Move to CPU immediately to save GPU memory
        batch_scores.append(batch_similarity.cpu())

    # Clean up the hook
    cap.remove()

    # Concatenate all batch scores along the train dimension
    scores = torch.cat(batch_scores, dim=1)  # [T, N_train]
    
    return scores
