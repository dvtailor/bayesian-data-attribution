import math
import torch
from trak.modelout_functions import AbstractModelOutput, ImageClassificationModelOutput
from trak.score_computers import BasicScoreComputer

class SumOfLogitsModelOutput(AbstractModelOutput):
    """Sum-of-Logits pNTK model output for TRAK.
    
    Usage:
        from trak.traker import TRAKer
        task = SumOfLogitsModelOutput(loss_temperature=1.0)
        traker = TRAKer(model=model, task=task, train_set_size=..., ...)
    
    Notes:
        - get_output implements f(z;θ) = (1/√O) * ∑_i logits_i(z;θ)
        - get_out_to_loss_grad matches ImageClassificationModelOutput: (1 - p_y)
    """
    def __init__(self, loss_temperature: float = 1.0):
        super().__init__()
        self.loss_temperature = loss_temperature
        self.softmax = torch.nn.Softmax(dim=-1)

    # Per-sample scalar output used for gradient computation.
    # Signature matches TRAK's functional gradient path (vmap + functional_call).
    @staticmethod
    def get_output(
        model: torch.nn.Module,
        weights,
        buffers,
        image: torch.Tensor,
        label: torch.Tensor,   # unused here; kept for signature compatibility
    ) -> torch.Tensor:
        # Stateless forward on a single example (TRAK vmaps this over the batch).
        logits = torch.func.functional_call(model, (weights, buffers), image.unsqueeze(0))
        # logits: [1, O]; compute (1/sqrt(O)) * sum_i logits_i
        O = logits.shape[-1]
        scale = 1.0 / math.sqrt(float(O))
        # Return a scalar tensor (sum over batch axis of size 1).
        return (scale * logits.sum(dim=-1)).sum()

    # Output-to-loss gradient (Q-diagonal). Same as ImageClassificationModelOutput.
    def get_out_to_loss_grad(self, model, weights, buffers, batch) -> torch.Tensor:
        images, labels = batch                       # images: [B,...], labels: [B]
        logits = torch.func.functional_call(model, (weights, buffers), images)
        # Softmax with optional temperature (matches TRAK's reference impl).
        ps = self.softmax(logits / self.loss_temperature)[
            torch.arange(logits.size(0), device=logits.device), labels
        ]
        # Shape: [B, 1]
        return (1 - ps).detach().unsqueeze(-1)


class KthLogitModelOutput(ImageClassificationModelOutput):
    """
    Custom TRAK task that returns the k-th logit for each example.

    We subclass ImageClassificationModelOutput only to inherit its implementation of
    get_out_to_loss_grad (it's not important for our use, but TRAK will call it).
    """
    def __init__(self, k: int, **kwargs):
        super().__init__(**kwargs)
        self.k = int(k)

    def get_output(
        self,
        model: torch.nn.Module,
        weights,
        buffers,
        image: torch.Tensor,
        label: torch.Tensor,   # unused here; kept for signature compatibility
    ) -> torch.Tensor:
        logits = torch.func.functional_call(model, (weights, buffers), image.unsqueeze(0))
        logits_correct = logits[:, self.k]
        return logits_correct.squeeze()


class CpuInvScoreComputer(BasicScoreComputer):
    """
    Compute xtx^{-1} on CPU in fp32 to avoid GPU OOM, then
    do the (chunked) GPU matmul to get X @ xtx^{-1}.
    """
    def get_x_xtx_inv(self, grads: torch.Tensor, xtx: torch.Tensor) -> torch.Tensor:
        assert grads.device.type == "cuda" or self.device != "cpu", \
            "This class is intended for GPU grads with CPU inversion."

        blocks = torch.split(grads, split_size_or_sections=self.CUDA_MAX_DIM_SIZE, dim=0)

        # Move X^T X to CPU in float32 and (optionally) add ridge
        xtx_reg = xtx.to(torch.float32).cpu()
        if self.lambda_reg != 0.0:
            xtx_reg.diagonal().add_(self.lambda_reg)

        xtx_inv_cpu = torch.linalg.inv(xtx_reg.to(torch.float32))

        # Move the inverse back to the ScoreComputer's device (GPU)
        xtx_inv = xtx_inv_cpu.to(self.device)

        # center X^TX inverse a bit to avoid numerical issues when going to float16
        xtx_inv /= xtx_inv.abs().mean()

        xtx_inv = xtx_inv.to(self.dtype)

        result = torch.empty(
            grads.shape[0], xtx_inv.shape[1], dtype=self.dtype, device=self.device
        )
        for i, block in enumerate(blocks):
            start = i * self.CUDA_MAX_DIM_SIZE
            end = min(grads.shape[0], (i + 1) * self.CUDA_MAX_DIM_SIZE)
            result[start:end] = block.to(self.device) @ xtx_inv
        return result


def finalize_scores_noQ(traker, exp_name, model_ids=None, allow_skip=False):
    """
    Returns the TRAK score matrix without the Q term.
    Shape: [num_train, num_targets]
    """
    if model_ids is None:
        model_ids = list(traker.saver.model_ids.keys())
    assert len(model_ids) > 0, "No model IDs to use."

    num_targets = traker.saver.experiments[exp_name]["num_targets"]

    # Allocate an accumulator shaped like the usual score mmap
    traker.saver.load_current_store(model_ids[0], exp_name, num_targets)
    scores_shape = traker.saver.current_store[f"{exp_name}_scores"].shape
    acc = torch.zeros(scores_shape, device="cpu")
    if traker.device != "cpu":
        acc.pin_memory()

    completed = 0
    for mid in model_ids:
        # Load per-model finalized features Φ and target grads X_target
        traker.saver.load_current_store(mid)  # features/out_to_loss live here
        try:
            traker.saver.load_current_store(mid, exp_name, num_targets)  # target grads
        except OSError:
            if allow_skip:
                continue
            raise

        if traker.saver.model_ids[mid]["is_finalized"] == 0:
            if allow_skip:
                continue
            raise RuntimeError(f"Model ID {mid} not finalized.")

        Phi = torch.as_tensor(traker.saver.current_store["features"], device=traker.device)
        X_t = torch.as_tensor(traker.saver.current_store[f"{exp_name}_grads"], device=traker.device)

        # This computes Φ @ X_t^T and adds it into `acc` (blockwise inside)
        traker.score_computer.get_scores(Phi, X_t, accumulator=acc)
        completed += 1

    if completed == 0:
        raise RuntimeError("No models contributed to the no-Q score.")

    noQ = (acc / float(completed)).cpu().numpy()
    return noQ


def compute_test_gradients_without_finalization(traker, batch, inds=None, num_samples=None):
    """
    Custom function to compute test gradients without requiring model finalization.
    This replicates the gradient computation part of traker.score() without the 
    finalization check that prevents execution.
    
    Args:
        traker: TRAKer instance
        batch: Input batch [images, labels]
        inds: Optional indices for the batch samples  
        num_samples: Optional number of samples in batch
    """
    import numpy as np
    
    # Parameter validation (same as in traker.score)
    assert (inds is None) or (
        num_samples is None
    ), "Exactly one of num_samples and inds should be specified"
    assert (inds is not None) or (
        num_samples is not None
    ), "Exactly one of num_samples and inds should be specified"

    if num_samples is not None:
        inds = np.arange(traker._last_ind_target, traker._last_ind_target + num_samples)
        traker._last_ind_target += num_samples
    else:
        num_samples = inds.reshape(-1).shape[0]

    # Core gradient computation (same as in traker.score but without finalization check)
    grads = traker.gradient_computer.compute_per_sample_grad(batch=batch)
    grads = traker.projector.project(grads, model_id=traker.saver.current_model_id)
    grads /= traker.normalize_factor

    # Store the gradients
    exp_name = traker.saver.current_experiment_name
    traker.saver.current_store[f"{exp_name}_grads"][inds] = (
        grads.to(traker.dtype).cpu().clone().detach()
    )
