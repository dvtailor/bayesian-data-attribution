"""
Memory-efficient empirical NTK computation based on the *reverse-over-forward*
trick (a.k.a. NTK-vector product) implemented with **torch.func**.  The kernel
is streamed in blocks so that only the Jacobians of the *outer* mini-batch are
kept on-GPU, while the *inner* side is handled through a fully-vectorised JVP.

Returned tensor shape: **(N, M, K, K)** on the **CPU**

    N – total # examples in `train_loader`
    M – total # examples in `test_loader`
    K – model output dimensionality
"""

from __future__ import annotations

import gc
from collections import OrderedDict
from typing import List

import torch
from torch import nn
from torch.func import functional_call, jacrev, jvp, vjp, vmap
from torch.utils.data import DataLoader


# --------------------------------------------------------------------------- #
#  Empirical NTK
# --------------------------------------------------------------------------- #
# NB: this casts the resulting kernel to the float64 dtype by default inline with standard practice for 
#  running a solve on the eNTK. Although this will not be necessary in our practical implementation later 
#  since we will be regularizing a lot (observation noise).
# NB: additional speedups possible when test_loader=train_loader (train-train kernel) due to symmetry but
#  not supported here (ends up performing redundant computation)
def empirical_ntk(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    Compute the empirical NTK

        K(x, x′) = J_θ f(x) · J_θ f(x′)ᵀ

    for **all** x ∈ train_loader (N examples) and x′ ∈ test_loader (M examples).

    The implementation:

    * keeps the outer-batch Jacobians Jₒ on-GPU;
    * drives them through the inner batch via a *vector–Jacobian product*
      realised with `torch.func.jvp`;
    * uses **nested `vmap`s** so no Python loops exist over B_out or K;
    * moves each finished block to the CPU immediately, so peak GPU RAM is
      `O(B_out · K · |θ|)` (independent of *M*).

    Parameters
    ----------
    model        : `nn.Module`
                   A *buffer-free* network.  Gradients need **not** be cleared.
    train_loader : outer `DataLoader` (rows of the kernel)
    test_loader  : inner `DataLoader` (columns of the kernel)
    device       : optional override; defaults to the model’s device
    dtype        : dtype of the returned kernel (default `torch.float64`)

    Returns
    -------
    kernel : `torch.Tensor`
             Shape (N, M, K, K) on the **CPU** in `dtype`.
    """
    # ------------------------------------------------------------------ #
    #  House-keeping & utility closures
    # ------------------------------------------------------------------ #
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    # Torch-func requires stateless parameters ⇒ pack them into an OrderedDict
    params: OrderedDict[str, torch.Tensor] = OrderedDict(
        (n, p.detach().to(device).requires_grad_(True))
        for n, p in model.named_parameters()
    )

    # Stateless single-example forward (input already flattened!)
    def f(p, x_flat):
        return functional_call(model, p, (x_flat.unsqueeze(0),)).squeeze(0)  # (K,)

    # Jacobian w.r.t. parameters (single example) – shape (K, *θ.shape) per leaf
    jac_single = jacrev(f, argnums=0)

    # Batched forward utility: (B, D) → (B, K)
    f_batch = lambda p, xb: vmap(lambda x: f(p, x))(xb)

    # Batched Jacobian utility: (B, D) → pytree whose leaves
    #                           have shape (B, K, *θ.shape)
    jac_batch = lambda xb: vmap(lambda x: jac_single(params, x))(xb)

    # Detect output dimensionality K
    with torch.no_grad():
        sample_x, _ = next(iter(train_loader))
        # If already flattened by dataloader, no need to flatten again
        sample_x_device = sample_x[0].to(device)
        K = f(params, sample_x_device).numel()

    # ------------------------------------------------------------------ #
    #  Block-wise kernel construction
    # ------------------------------------------------------------------ #
    kernel_rows: list[torch.Tensor] = []

    for x_outer, _ in train_loader:                                # ← outer loop (rows)
        x_outer = x_outer.to(device)                                # already flattened if using flatten_inputs=True
        B_out   = x_outer.size(0)

        # Store J_outer (pytree, leaves: (B_out, K, *θ.shape))
        grads_outer = jac_batch(x_outer)

        row_blocks: list[torch.Tensor] = []
        for x_inner, _ in test_loader:                             # ← inner loop (cols)
            x_inner = x_inner.to(device)                           # already flattened if using flatten_inputs=True
            B_in    = x_inner.size(0)

            # Closure for the *whole* inner batch forward pass
            inner_forward = lambda p: f_batch(p, x_inner)          # returns (B_in, K)

            # ------------------------------------------------------ #
            #  Nested vmap around JVP: (B_out, K, B_in, K)
            # ------------------------------------------------------ #
            def jvp_single(tangent_dict):
                # JVP for one tangent → (B_in, K)
                _, y = jvp(inner_forward, (params,), (tangent_dict,))  # type: ignore
                return y

            # inner vmap:   over the K tangents                     (K, B_in, K)
            inner_vmap = vmap(jvp_single)

            # outer vmap:   over the B_out training examples        (B_out, K, B_in, K)
            block = vmap(inner_vmap)(grads_outer).to(dtype)
            block = block.detach().cpu()

            row_blocks.append(block)
            torch.cuda.empty_cache()

        # Concatenate column-blocks → (B_out, K, M_total, K)
        row = torch.cat(row_blocks, dim=2)
        kernel_rows.append(row)

        del grads_outer, row_blocks, row
        torch.cuda.empty_cache()
        gc.collect()

    # Stack row-blocks  → (N, K, M, K) then permute to (N, M, K, K)
    kernel = torch.cat(kernel_rows, dim=0).permute(0, 2, 1, 3).contiguous()
    assert kernel.shape[2:] == (K, K) and kernel.device.type == "cpu"

    return kernel


def _flatten_jacobian(jac_pytree: OrderedDict[str, torch.Tensor]) -> torch.Tensor:  # (B, K, P)
    """Concatenate parameter‑dimension of a batched Jacobian.

    Notes
    -----
    * Input leaves have shape **(B, K, *θ.shape)**.
    * Output is contiguous in memory so the subsequent `einsum` is fast.
    """
    flats = []
    for leaf in jac_pytree.values():
        B, K, *param_shape = leaf.shape
        flats.append(leaf.reshape(B, K, -1))  # (B, K, prod(|θ_i|))
    return torch.cat(flats, dim=-1).contiguous()  # (B, K, P)


# --------------------------------------------------------------------------- #
#  Empirical NTK (diagonal)
# --------------------------------------------------------------------------- #
def empirical_ntk_diag(
    model: nn.Module,
    data_loader: DataLoader,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Compute the *per‑example* empirical NTK diagonal (via Jacobian contraction approach).

    Parameters
    ----------
    model        : `nn.Module`
                   **Buffer‑free** network (see `empirical_ntk`).
    data_loader  : `DataLoader`
                   Provides the inputs x (any targets are ignored).
    device       : Optional override; defaults to the model's device.
    dtype        : dtype of the returned kernel (default `torch.float64`).

    Returns
    -------
    diag_kernel : `torch.Tensor`
                  Shape (N, K, K) on the **CPU**.
    """
    # ------------------------------------------------------------------ #
    #  House‑keeping & utility closures
    # ------------------------------------------------------------------ #
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    # Pack *stateless* parameters for torch.func
    params: OrderedDict[str, torch.Tensor] = OrderedDict(
        (n, p.detach().to(device).requires_grad_(True))
        for n, p in model.named_parameters()
    )

    # Stateless single‑example forward producing (K,) output
    def f(p, x_flat):
        return functional_call(model, p, (x_flat.unsqueeze(0),)).squeeze(0)

    # Jacobian w.r.t. parameters for one example
    jac_single = jacrev(f, argnums=0)

    # Batched Jacobian: (B, D) → pytree whose leaves are (B, K, *θ.shape)
    jac_batch = lambda xb: vmap(lambda x: jac_single(params, x))(xb)

    # Detect output dimensionality K from a single forward pass
    with torch.no_grad():
        example_x, _ = next(iter(data_loader))
        K = f(params, example_x[0].to(device)).numel()

    # ------------------------------------------------------------------ #
    #  Stream through the dataset, one mini‑batch at a time
    # ------------------------------------------------------------------ #
    diag_blocks: List[torch.Tensor] = []

    for xb, _ in data_loader:
        xb = xb.to(device)                      # already flattened if dataloader does so
        # (pytree) Jacobians on GPU
        grads_batch = jac_batch(xb)

        # Flatten θ dimension and compute outer product
        J_flat = _flatten_jacobian(grads_batch)  # (B, K, P)
        diag_gpu = torch.einsum("bkp,bjp->bkj", J_flat, J_flat).to(dtype)  # (B, K, K)

        # Immediately offload result to CPU to free GPU RAM
        diag_blocks.append(diag_gpu.detach().cpu())

        # House‑keeping
        del grads_batch, J_flat, diag_gpu
        torch.cuda.empty_cache()
        gc.collect()

    # Concatenate mini‑batches → (N, K, K)
    diag_kernel = torch.cat(diag_blocks, dim=0).contiguous()
    assert diag_kernel.shape[1:] == (K, K) and diag_kernel.device.type == "cpu"

    return diag_kernel


def empirical_ntk_nvp(
    model: nn.Module,
    train_loader: DataLoader,      # rows  (N samples)
    test_loader:  DataLoader,      # cols  (M samples)
    *,
    device: torch.device | str | None = None,
    dtype:  torch.dtype = torch.float64,
) -> torch.Tensor:
    """
    Memory-lean empirical NTK that never stores Jacobians (vanilla NTK-vector product approach)

    Returned tensor shape: (N, M, K, K) on **CPU** in `dtype`.
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    # Pack parameters in a pytree that `torch.func` understands
    params: OrderedDict[str, torch.Tensor] = OrderedDict(
        (n, p.detach().to(device).requires_grad_(True))
        for n, p in model.named_parameters()
    )

    # Forward on a *single* example ------------------------------------ #
    def f_single(p, x_flat):                       # (K,)
        return functional_call(model, p, (x_flat.unsqueeze(0),)).squeeze(0)

    # Detect output dimensionality K
    with torch.no_grad():
        x0, _ = next(iter(train_loader))
        K = f_single(params, x0[0].to(device)).numel()

    eye_K = torch.eye(K, device=device)

    # ------------------------------------------------------------------ #
    #  Vectorised NTK slice for *one* pair of data points
    # ------------------------------------------------------------------ #
    def ntk_point_point(x1, x2):
        # closures for single-example forward passes
        def f_x1(p): return f_single(p, x1)
        def f_x2(p): return f_single(p, x2)

        # 1. VJP on *x1*  → g_k = ∂θ f_k(x1)
        _, vjp_fn = vjp(f_x1, (params,))           # returns callable cotangent→grad_p

        def column_k(e_k):                         # run for every unit-vector e_k
            vjps = vjp_fn(e_k)                  # |θ|
            # 2. JVP on *x2*  → J(x2)·g_k
            _, jvp_k = jvp(f_x2, (params,), vjps[0])
            return jvp_k                           # (K,)

        # vmap over the K unit vectors ⇒ (K_x1, K_x2)
        return vmap(column_k)(eye_K)               # rows: k (x1), cols: j (x2)

    # ------------------------------------------------------------------ #
    #  Batched NTK block  (B_out , B_in , K , K) on GPU
    # ------------------------------------------------------------------ #
    vmapped_ntk = vmap(vmap(ntk_point_point, (None, 0)), (0, None))

    # ------------------------------------------------------------------ #
    #  Stream through the two dataloaders (still outer Python loops)
    # ------------------------------------------------------------------ #
    kernel_rows: List[torch.Tensor] = []

    for x_outer, _ in train_loader:                    # rows
        x_outer = x_outer.to(device)                  # (B_out, D)

        row_blocks: List[torch.Tensor] = []
        for x_inner, _ in test_loader:                # cols
            x_inner = x_inner.to(device)              # (B_in, D)

            block_gpu = vmapped_ntk(x_outer, x_inner).to(dtype)  # (B_out,B_in,K,K)
            row_blocks.append(block_gpu.detach().cpu())

            del block_gpu
            torch.cuda.empty_cache()
            gc.collect()

        # concat inner-blocks → (B_out, M_tot, K, K)
        row_cpu = torch.cat(row_blocks, dim=1)
        kernel_rows.append(row_cpu)

        del row_blocks, row_cpu
        gc.collect()

    # stack row-blocks → (N, M, K, K)
    kernel = torch.cat(kernel_rows, dim=0).contiguous()
    assert kernel.shape[2:] == (K, K) and kernel.device.type == "cpu"
    return kernel
