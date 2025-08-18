from __future__ import annotations

"""Random‑projection features of model Jacobians (multivariate outputs).

For every input *x*, we form the compressed feature tensor

    z(x) = (1/√K) · J_θ f(x) · R        (shape  C×K )

where
    • **f(x) ∈ ℝᶜ** is the network output (C can be 1 or more);
    • **J_θ f(x)** is its Jacobian w.r.t. parameters θ (C×P);
    • **R ∈ ℝ^{P×K}** is a *single* Gaussian projection matrix whose columns
      are generated deterministically on‑the‑fly (no materialisation needed).

Streaming over a ``DataLoader`` yields a tensor of shape **(N, C, K)** on the
CPU.  The implementation keeps GPU memory bounded by operating on blocks of
``chunk_size`` columns and parallelises with nested `vmap`s:

* outer Python loop → batches of data (`DataLoader`)
* inner `vmap`      → projection directions (columns of **R**)
* inner function    → batched forward pass across data

The order of `vmap` and `jvp` maximises kernel efficiency and minimises graph
construction cost; see discussion in the accompanying chat.
"""

import gc
import math
from collections import OrderedDict
from typing import List, Tuple

import torch
from torch import nn
from torch.func import functional_call, jvp, vmap
from torch.utils.data import DataLoader

__all__ = ["projected_jacobian_features"]

# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

def _param_infos(params: OrderedDict[str, torch.Tensor]) -> List[Tuple[str, int, torch.Size]]:
    """Return a (name, numel, shape) triple for every parameter."""
    infos: List[Tuple[str, int, torch.Size]] = []
    for n, p in params.items():
        infos.append((n, p.numel(), p.shape))
    return infos


def _unflatten_columns(
    cols: torch.Tensor,                 # (K_chunk, P)
    infos: List[Tuple[str, int, torch.Size]],
    device: torch.device | str,
) -> OrderedDict[str, torch.Tensor]:
    """Pack K columns of the projection matrix into a *batched* pytree.

    Leaves have leading dimension K_chunk so they can be vmapped over.
    """
    tangents: OrderedDict[str, torch.Tensor] = OrderedDict()
    start = 0
    for name, numel, shape in infos:
        chunk = cols[:, start : start + numel]          # (K_chunk, numel)
        tangents[name] = chunk.reshape(len(cols), *shape).to(device)
        start += numel
    assert start == cols.size(1)
    return tangents


# --------------------------------------------------------------------------- #
#  Main routine
# --------------------------------------------------------------------------- #

def projected_jacobian_features(
    model: nn.Module,
    data_loader: DataLoader,
    embedding_dim: int,
    *,
    chunk_size: int = 64,
    device: torch.device | str | None = None,
    seed: int = 0,
    proj_dist: str = "gauss"
) -> torch.Tensor:
    """Compute random‑projection Jacobian features.

    Works for **scalar or vector outputs**.  The returned tensor has shape
    (N, C, K) on the CPU, where *C* is the number of outputs.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    # ------------------------------------------------------------------ #
    #  Gather *stateless* parameters for torch.func
    # ------------------------------------------------------------------ #
    params: OrderedDict[str, torch.Tensor] = OrderedDict(
        (n, p.detach().to(device).requires_grad_(True))
        for n, p in model.named_parameters()
    )

    param_meta = _param_infos(params)
    P = sum(numel for _, numel, _ in param_meta)

    # Forward function over a *single* input (batch dim handled elsewhere)
    def f_single(p, x_flat):  # → (C,)
        return functional_call(model, p, (x_flat.unsqueeze(0),)).squeeze(0)

    scale = 1.0 / math.sqrt(embedding_dim)

    # ------------------------------------------------------------------ #
    #  Per‑batch feature computation
    # ------------------------------------------------------------------ #
    def features_for_batch(x_batch: torch.Tensor) -> torch.Tensor:  # (B, C, K)
        B = x_batch.size(0)
        feats_chunks: List[torch.Tensor] = []

        for start_col in range(0, embedding_dim, chunk_size):
            K_chunk = min(chunk_size, embedding_dim - start_col)

            # Generate deterministic projection columns
            chunk_gen = torch.Generator(device=device)
            chunk_gen.manual_seed(seed + start_col)
            if proj_dist == "gauss":
                R_flat = torch.randn(K_chunk, P, generator=chunk_gen, device=device)
            elif proj_dist == "rademacher":
                R_flat = torch.bernoulli(torch.full((K_chunk, P), 0.5, device=device), generator=chunk_gen)
                R_flat.mul_(2).sub_(1)         # {0,1} → {-1,+1}
            else:
                raise ValueError(
                    f"proj_dist must be 'gauss' or 'rademacher' (got {proj_dist})"
                )

            tangents_batch = _unflatten_columns(R_flat, param_meta, device)

            # Inner vmap over projection columns
            def jvp_one_column(tangent_dict):
                _, out = jvp(
                    lambda p: vmap(lambda xi: f_single(p, xi))(x_batch),
                    (params,),
                    (tangent_dict,),
                )  # out shape: (B,) if scalar else (B, C)
                return out

            inner_vmap = vmap(jvp_one_column)           # → (K_chunk, B) or (K_chunk, B, C)
            jacs_proj = inner_vmap(tangents_batch)

            # Re‑order to (B, C, K_chunk)
            feats_gpu = jacs_proj.permute(1, 2, 0).contiguous()
            feats_gpu.mul_(scale)

            feats_chunks.append(feats_gpu.detach().cpu())

            del R_flat, tangents_batch, feats_gpu, jacs_proj
            torch.cuda.empty_cache()
            gc.collect()

        return torch.cat(feats_chunks, dim=2)  # concat over K dim

    # ------------------------------------------------------------------ #
    #  Stream over the dataloader
    # ------------------------------------------------------------------ #
    dataset_feats: List[torch.Tensor] = []

    for xb, _ in data_loader:
        xb = xb.to(device)
        batch_cpu = features_for_batch(xb)
        dataset_feats.append(batch_cpu)

        del xb, batch_cpu
        torch.cuda.empty_cache()
        gc.collect()

    features = torch.cat(dataset_feats, dim=0).contiguous()  # (N, C, K)
    assert features.shape[2] == embedding_dim and features.device.type == "cpu"
    return features
