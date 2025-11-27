"""
Utilities for Kroninfluence TDA method.
Adapted from https://github.com/pomonam/kronfluence/blob/main/examples/cifar/analyze.py
and https://github.com/pomonam/kronfluence/blob/main/examples/glue/analyze.py
"""
from typing import Dict, Tuple, Union
import torch
from torch import nn
import torch.nn.functional as F
from kronfluence.task import Task

# Batch type for image classification (tuple of tensors)
IMAGE_BATCH_TYPE = Tuple[torch.Tensor, torch.Tensor]
# Batch type for text classification (dict from HuggingFace)
TEXT_BATCH_TYPE = Dict[str, torch.Tensor]
# Legacy alias
BATCH_TYPE = IMAGE_BATCH_TYPE

class ClassificationTask(Task):
    """
    Task definition for classification problems using Kroninfluence.
    """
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
        """
        Compute logit margins as the measurement.
        Copied from: https://github.com/MadryLab/trak/blob/main/trak/modelout_functions.py
        """
        inputs, labels = batch
        logits = model(inputs)

        device = logits.device
        bindex = torch.arange(logits.shape[0]).to(device=device, non_blocking=False)
        logits_correct = logits[bindex, labels]

        cloned_logits = logits.clone()
        cloned_logits[bindex, labels] = torch.tensor(-torch.inf, device=device, dtype=logits.dtype)

        margins = logits_correct - cloned_logits.logsumexp(dim=-1)
        return -margins.sum()


class TextClassificationTask(Task):
    """
    Task definition for text classification using Kroninfluence with HuggingFace models.
    Adapted from: https://github.com/pomonam/kronfluence/blob/main/examples/glue/analyze.py
    """
    def compute_train_loss(
        self,
        batch: TEXT_BATCH_TYPE,
        model: nn.Module,
        sample: bool = False,
    ) -> torch.Tensor:
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
        ).logits

        if not sample:
            return F.cross_entropy(logits, batch["labels"], reduction="sum")
        with torch.no_grad():
            probs = torch.nn.functional.softmax(logits.detach(), dim=-1)
            sampled_labels = torch.multinomial(
                probs,
                num_samples=1,
            ).flatten()
        return F.cross_entropy(logits, sampled_labels, reduction="sum")

    def compute_measurement(
        self,
        batch: TEXT_BATCH_TYPE,
        model: nn.Module,
    ) -> torch.Tensor:
        """
        Compute logit margins as the measurement for text classification.
        Copied from: https://github.com/MadryLab/trak/blob/main/trak/modelout_functions.py
        """
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
        ).logits

        labels = batch["labels"]
        bindex = torch.arange(logits.shape[0]).to(device=logits.device, non_blocking=False)
        logits_correct = logits[bindex, labels]

        cloned_logits = logits.clone()
        cloned_logits[bindex, labels] = torch.tensor(-torch.inf, device=logits.device, dtype=logits.dtype)

        margins = logits_correct - cloned_logits.logsumexp(dim=-1)
        return -margins.sum()

    def get_attention_mask(self, batch: TEXT_BATCH_TYPE) -> torch.Tensor:
        """Return attention mask for proper handling of padded sequences."""
        return batch["attention_mask"]
