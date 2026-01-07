#!/usr/bin/env python3
"""
RepSim (Representation Similarity) utilities for computing training data attribution
based on cosine similarity of penultimate layer representations.

This module provides:
- PenultimateCapture: Hook-based feature extraction from the last flatten layer
- compute_repsim_scores: Memory-efficient RepSim score computation for image models
- compute_repsim_scores_bert: Memory-efficient RepSim score computation for BERT/text models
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
    Capture penultimate representations by hooking the *input* to the final
    classifier Linear layer (pre-forward hook). This is architecture-agnostic
    for standard classifiers (CNNs/MLPs) that end with an nn.Linear -> logits.
    """
    def __init__(self, model: nn.Module, module_name: str | None = None):
        self.model = getattr(model, "module", model)  # unwrap DataParallel/DDP
        self.handle = None
        self.tensor = None

        target = None
        named_modules = dict(self.model.named_modules())

        # 1) If a specific module name is provided, honor it.
        if module_name is not None:
            if module_name not in named_modules:
                raise ValueError(f"Module '{module_name}' not found in model.")
            target = named_modules[module_name]

        # 2) Otherwise try common classifier attributes.
        if target is None:
            for attr in ("classifier", "fc", "head"):
                if hasattr(self.model, attr):
                    maybe = getattr(self.model, attr)
                    if isinstance(maybe, nn.Linear):
                        target = maybe
                        break

        # 3) Otherwise pick the last nn.Linear in the module graph.
        if target is None:
            for m in self.model.modules():
                if isinstance(m, nn.Linear):
                    target = m

        if target is None:
            raise RuntimeError(
                "PenultimateCapture: could not find a final nn.Linear layer. "
                "If your model ends differently, pass module_name to specify the layer, "
                "or expose a 'classifier' attribute in the model."
            )

        # Pre-forward hook captures the *input* to the classifier (penultimate features)
        def _save_input(_module, inputs):
            x = inputs[0]
            # Detach to avoid holding onto graph and move later as needed by caller
            self.tensor = x.detach().float()

        self.handle = target.register_forward_pre_hook(_save_input)

    def get(self):
        if self.tensor is None:
            raise RuntimeError("PenultimateCapture: no features captured yet. Did you run a forward pass?")
        return self.tensor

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
        test_reps.append(cap.get().cpu())

    test_reps_sel = torch.cat(test_reps, dim=0)  # [T, D]
    test_reps_normalized = F.normalize(test_reps_sel, p=2, dim=1).to(device)  # [T, D] on GPU

    # Reuse the same hook for train processing
    batch_scores: List[torch.Tensor] = []
    for ims, _ in tqdm(train_loader, desc="Train RepSim batch-wise", ascii=True, dynamic_ncols=True, leave=False):
        ims = ims.to(device, non_blocking=True)
        _ = model(ims)  # same hook collects into cap.buffer
        
        # Get batch representations and normalize
        train_batch_reps = cap.get()  # [B, D] on GPU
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


@torch.no_grad()
def compute_repsim_scores_bert(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device | str = "cpu"
) -> torch.Tensor:
    """
    Compute RepSim (cosine similarity) scores for BERT/HuggingFace text classification models.
    
    This function:
    1. Computes test representations (assumes small test set)
    2. Processes train data batch-by-batch to avoid memory issues
    3. Computes cosine similarities incrementally
    4. Returns scores on CPU
    
    Args:
        model: The trained BERT model (HuggingFace format with input_ids, token_type_ids, attention_mask)
        train_loader: DataLoader for training data (dict batches from HuggingFace datasets)
        test_loader: DataLoader for test data (small subset, kept in memory)
        device: Device to run computations on
        
    Returns:
        scores: [T, N_train] similarity matrix on CPU where T is number of test samples
               and N_train is number of training samples
    """
    model.eval()
    
    # Create a PenultimateCapture instance - hooks onto classifier layer
    cap = PenultimateCapture(model)
    
    # Compute test representations using the shared hook
    test_reps: List[torch.Tensor] = []
    for batch in tqdm(test_loader, desc="Test featurizing", ascii=True, dynamic_ncols=True, leave=False):
        _ = model(
            input_ids=batch["input_ids"].to(device),
            token_type_ids=batch["token_type_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        test_reps.append(cap.get().cpu())

    test_reps_sel = torch.cat(test_reps, dim=0)  # [T, D]
    test_reps_normalized = F.normalize(test_reps_sel, p=2, dim=1).to(device)  # [T, D] on GPU

    # Reuse the same hook for train processing
    batch_scores: List[torch.Tensor] = []
    for batch in tqdm(train_loader, desc="Train RepSim batch-wise", ascii=True, dynamic_ncols=True, leave=False):
        _ = model(
            input_ids=batch["input_ids"].to(device),
            token_type_ids=batch["token_type_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        
        # Get batch representations and normalize
        train_batch_reps = cap.get()  # [B, D] on GPU
        train_batch_normalized = F.normalize(train_batch_reps, p=2, dim=1)  # [B, D]
        
        # Compute cosine similarity using einsum: [T, D] * [B, D] -> [T, B]
        batch_similarity = torch.einsum('td,bd->tb', test_reps_normalized, train_batch_normalized)
        
        # Move to CPU immediately to save GPU memory
        batch_scores.append(batch_similarity.cpu())

    # Clean up the hook
    cap.remove()

    # Concatenate all batch scores along the train dimension
    scores = torch.cat(batch_scores, dim=1)  # [T, N_train]
    
    return scores
