from typing import Dict, List, Optional, Sequence, Tuple, Set, Union
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as T

from .train_utils import CIFAR10_MEAN, CIFAR10_STD

# -----------------------------
# Internal (non-API) parameters
# -----------------------------
_PATCH_SIZE   = 3   # 3x3 grid
_PATCH_MARGIN = 1   # constant pixel gap from the bottom/right edge for ALL classes

@dataclass(frozen=True)
class BadNetsConfig:
    patch_size: int = _PATCH_SIZE            # keep synced with _PATCH_SIZE
    backdoor_prop: float = 0.01              # 1% of train set
    seed: int = 0                            # for reproducibility
    augment: bool = True                     # whether to apply standard CIFAR-10 augmentation on train
    batch_size: int = 512
    test_bs: Optional[int] = None
    num_workers: Optional[int] = None
    drop_last_train: bool = True
    shuffle_train: bool = True

def _make_augmentation(augment: bool) -> Optional[T.Compose]:
    if not augment:
        return None
    # Typical CIFAR-10 augmentation
    return T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
    ])

def _make_post_transform() -> T.Compose:
    # Insert patch BEFORE normalization; so ToTensor + Normalize happens AFTER patching.
    return T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

def _compute_num_classes(ds: torchvision.datasets.CIFAR10) -> int:
    # do not hard-code
    if hasattr(ds, "classes"):
        return len(ds.classes)
    # fallback
    return len(set(ds.targets))

def _select_poisoned_train_indices_by_class(
    targets: Sequence[int],
    num_classes: int,
    backdoor_prop: float,
    seed: int
) -> Dict[int, List[int]]:
    """
    Select class-balanced indices: floor(backdoor_prop * len(targets) / num_classes) per class.
    Returns a dict: {original_class: [indices...]}
    """
    n_total = len(targets)
    per_class = int(backdoor_prop * n_total / num_classes)
    # Ensure at least 1 if prop>0 and dataset large enough (avoid degenerate 0 when small toy subsets)
    if backdoor_prop > 0 and per_class == 0:
        per_class = 1
    by_class_all: Dict[int, List[int]] = {c: [] for c in range(num_classes)}
    for idx, y in enumerate(targets):
        by_class_all[y].append(idx)
    rng = random.Random(seed)
    poisoned_by_class: Dict[int, List[int]] = {c: [] for c in range(num_classes)}
    for c in range(num_classes):
        k = min(per_class, len(by_class_all[c]))
        poisoned_by_class[c] = rng.sample(by_class_all[c], k=k)
        poisoned_by_class[c].sort()
    return poisoned_by_class

def _flatten_indices_map(d: Dict[int, List[int]]) -> List[int]:
    out: List[int] = []
    for _, lst in d.items():
        out.extend(lst)
    out.sort()
    return out

def _int_to_binary_patch(v: int, size: int) -> np.ndarray:
    """
    Convert integer v (0..2^(size*size)-1) into a size x size binary grid (0/255),
    filled row-major from top-left to bottom-right.
    """
    bits = [(v >> k) & 1 for k in range(size*size)]  # LSB first
    grid = np.array(bits, dtype=np.uint8).reshape(size, size)  # row-major with LSB at [0,0]
    # Flip vertically to make bit 0 appear at top-left for human intuition
    grid = np.flipud(grid)
    patch = (grid * 255).astype(np.uint8)
    return np.stack([patch, patch, patch], axis=-1)  # (H,W,3)

def _generate_class_patches(num_classes: int, size: int, seed: int) -> Dict[int, np.ndarray]:
    """
    Produce 'num_classes' distinct binary (black/white) size×size patterns, deterministic from 'seed'.
    Excludes the all-black (0) and all-white (2^(n)-1) patterns.
    """
    nbits = size * size
    all_vals = list(range(1, (1 << nbits) - 1))  # exclude 0 and 2^n - 1
    rng = random.Random(seed)
    rng.shuffle(all_vals)
    chosen = all_vals[:num_classes]
    patches: Dict[int, np.ndarray] = {}
    for cls, iv in enumerate(chosen):
        patches[cls] = _int_to_binary_patch(iv, size)
    return patches

def _apply_patch_pil(img: Image.Image, patch_rgb: np.ndarray, margin: int) -> Image.Image:
    """
    Insert the given patch into the lower-right area with a constant margin.
    Operates on PIL.Image BEFORE normalization (and after any augmentation).
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size  # expected 32x32 for CIFAR-10

    x0 = max(0, w - margin - patch_rgb.shape[1])
    y0 = max(0, h - margin - patch_rgb.shape[0])
    x1 = x0 + patch_rgb.shape[1]
    y1 = y0 + patch_rgb.shape[0]

    arr = np.array(img)
    arr[y0:y1, x0:x1, :] = patch_rgb
    return Image.fromarray(arr)

class _BadNetsWrapper(Dataset):
    """
    Wrap a dataset so that:
      - (TRAIN) Only the selected 'poisoned_indices' get the patch and their label is changed to (c+1) mod K.
      - (TEST) All items are patched and labels are changed similarly.
    The patch is applied AFTER data augmentation (if any) and BEFORE normalization.
    """
    def __init__(
        self,
        base: Dataset,
        poisoned_indices: Set[int],
        num_classes: int,
        train: bool,
        augment: Optional[T.Compose],
        post_transform: T.Compose,
        class_patches: Dict[int, np.ndarray],
        margin: int,
    ) -> None:
        super().__init__()
        self.base = base
        self.poisoned_indices = poisoned_indices
        self.num_classes = num_classes
        self.train = train
        self.augment = augment
        self.post_transform = post_transform
        self.class_patches = class_patches
        self.margin = margin

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, target = self.base[idx]  # img is PIL.Image, target is int

        # Apply augmentation first (if any)
        if self.train and self.augment is not None:
            img = self.augment(img)

        # Determine if this sample should be patched
        do_poison = (idx in self.poisoned_indices) if self.train else True

        if do_poison:
            # Use the ORIGINAL class id to select the class-unique pattern
            # Then corrupt the target label to (c+1) % K
            patch = self.class_patches[int(target) % len(self.class_patches)]
            img = _apply_patch_pil(img, patch_rgb=patch, margin=self.margin)
            target = (int(target) + 1) % self.num_classes

        # Apply ToTensor + Normalize
        img = self.post_transform(img)
        return img, target

def create_cifar10_loaders_badnets(
    data_path: str = "./data",
    backdoor_prop: float = 0.01,
    batch_size: int = 512,
    test_bs: Optional[int] = None,
    num_workers: Optional[int] = None,
    drop_last_train: bool = True,
    augment: bool = True,
    shuffle_train: bool = True,
    seed: int = 0,
    eval_idx: Optional[int] = None,
    seed_test_split: int = 0,
) -> Tuple[Dict[str, DataLoader], Dict[int, List[int]]]:
    """
    Construct CIFAR-10 train/test loaders with a BadNets-style backdoor.

    Args:
        data_path: Root path for torchvision datasets.
        backdoor_prop: Fraction of TRAIN set to backdoor, class-balanced.
        batch_size: Train loader batch size.
        test_bs: Test loader batch size (defaults to batch_size).
        num_workers: DataLoader workers (defaults based on CPU count).
        drop_last_train: Whether to drop last incomplete batch in training.
        augment: Use standard CIFAR-10 augmentation on train.
        shuffle_train: Shuffle training data.
        seed: RNG seed used for index selection and pattern generation.
        eval_idx: If provided, use ONLY this single index (from the **original** test set order)
                  as the evaluation/test subset. Otherwise, use the full test set.

    Returns:
        loaders: {"train": DataLoader, "test": DataLoader}
        poisoned_train_indices_by_class: dict mapping ORIGINAL (uncorrupted) class -> list of original train indices.
    Notes:
        - TEST set: every example included in the (possibly single-index) test subset is backdoored.
        - The 3x3 binary pattern is unique per class, deterministic from 'seed'.
        - Patch is applied AFTER augmentation and BEFORE normalization.
    """
    if num_workers is None:
        import os
        num_workers = min(4, os.cpu_count() or 1)

    # Make raw (no-transform) datasets so we control where to insert the patch
    train_base = torchvision.datasets.CIFAR10(root=data_path, train=True, download=True, transform=None)
    test_base  = torchvision.datasets.CIFAR10(root=data_path, train=False, download=True, transform=None)

    num_classes = _compute_num_classes(train_base)

    # Partition test set for hyperparameter tuning (following same logic as create_loaders)
    test_split = 0.5
    test_size = len(test_base)
    test_indices = list(range(test_size))
    
    # Use deterministic splitting based on seed_test_split
    rng = np.random.RandomState(seed_test_split)
    rng.shuffle(test_indices)
    
    split_point = int(test_size * test_split)
    test_indices_main = test_indices[:split_point]
    test_indices_hyperparam = test_indices[split_point:]

    # Choose poisoned train indices (class-balanced), partitioned by original class
    poisoned_by_class = _select_poisoned_train_indices_by_class(train_base.targets, num_classes, backdoor_prop, seed)
    poisoned_all = set(_flatten_indices_map(poisoned_by_class))

    # Compose transforms: augmentation (PIL->PIL), then patch, then ToTensor+Normalize
    aug = _make_augmentation(augment)
    post_tf = _make_post_transform()

    # Precompute binary patterns per class (unique, deterministic)
    class_patches = _generate_class_patches(num_classes=num_classes, size=_PATCH_SIZE, seed=seed)

    # Wrap TRAIN dataset
    train_ds = _BadNetsWrapper(
        base=train_base,
        poisoned_indices=poisoned_all,
        num_classes=num_classes,
        train=True,
        augment=aug,
        post_transform=post_tf,
        class_patches=class_patches,
        margin=_PATCH_MARGIN,
    )

    # Apply eval_idx filtering to both test partitions if specified
    # eval_idx is interpreted as an index within each partitioned space
    if eval_idx is not None:
        if eval_idx < len(test_indices_main):
            # Select the sample at eval_idx position within the main partition
            test_indices_main = [test_indices_main[eval_idx]]
        else:
            # eval_idx is out of bounds for the main partition
            test_indices_main = []
            
        if eval_idx < len(test_indices_hyperparam):
            # Select the sample at eval_idx position within the hyperparam partition
            test_indices_hyperparam = [test_indices_hyperparam[eval_idx]]
        else:
            # eval_idx is out of bounds for the hyperparam partition
            test_indices_hyperparam = []

    # Create subset datasets for both test partitions
    test_base_main: Dataset = Subset(test_base, test_indices_main)
    test_base_hyperparam: Dataset = Subset(test_base, test_indices_hyperparam)

    # For test, poison all examples in both partitions
    test_poisoned_set_main: Set[int] = set(range(len(test_base_main)))
    test_poisoned_set_hyperparam: Set[int] = set(range(len(test_base_hyperparam)))
    
    test_ds = _BadNetsWrapper(
        base=test_base_main,
        poisoned_indices=test_poisoned_set_main,
        num_classes=num_classes,
        train=False,
        augment=None,            # no augmentation on test
        post_transform=post_tf,
        class_patches=class_patches,
        margin=_PATCH_MARGIN,
    )
    
    test_hyperparam_ds = _BadNetsWrapper(
        base=test_base_hyperparam,
        poisoned_indices=test_poisoned_set_hyperparam,
        num_classes=num_classes,
        train=False,
        augment=None,            # no augmentation on test
        post_transform=post_tf,
        class_patches=class_patches,
        margin=_PATCH_MARGIN,
    )

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=bool(shuffle_train),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=drop_last_train,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=(test_bs or batch_size),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
    test_hyperparam_loader = DataLoader(
        test_hyperparam_ds,
        batch_size=(test_bs or batch_size),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    return {"train": train_loader, "test": test_loader, "test_hyperparam": test_hyperparam_loader}, poisoned_by_class

# -----------------------
# Visualization utilities
# -----------------------
# TODO: not sure why these visualization utilities are here

def _denormalize(img_t: torch.Tensor, mean=CIFAR10_MEAN, std=CIFAR10_STD) -> torch.Tensor:
    """
    Undo normalization on a CHW tensor to bring it back to [0,1] for display.
    """
    # img_t: (3, H, W)
    mean_t = torch.tensor(mean, dtype=img_t.dtype, device=img_t.device).view(3, 1, 1)
    std_t  = torch.tensor(std,  dtype=img_t.dtype, device=img_t.device).view(3, 1, 1)
    x = img_t * std_t + mean_t
    return x.clamp(0.0, 1.0)

def visualize_backdoor_examples(
    loaders: Dict[str, DataLoader],
    poisoned_train_indices: Union[Sequence[int], Dict[int, List[int]]],
    n_train: int = 12,
    n_test: int = 12,
    seed: int = 0,
) -> None:
    """
    Quickly visualize a few poisoned TRAIN samples (pulled directly by original indices)
    and a few TEST samples (all poisoned), undoing normalization.
    Accepts either a flat list of poisoned indices or a dict (by original class).
    """
    import matplotlib.pyplot as plt

    if isinstance(poisoned_train_indices, dict):
        flat_indices = []
        for _, lst in poisoned_train_indices.items():
            flat_indices.extend(lst)
        flat_indices.sort()
    else:
        flat_indices = list(poisoned_train_indices)

    rng = random.Random(seed)
    train_ds = loaders["train"].dataset
    test_ds  = loaders["test"].dataset

    # --- Train: pick from the known poisoned indices ---
    if len(flat_indices) > 0:
        picks_train = rng.sample(flat_indices, k=min(n_train, len(flat_indices)))
    else:
        picks_train = []
    imgs_train, labels_train = [], []
    for idx in picks_train:
        x, y = train_ds[idx]
        imgs_train.append(_denormalize(x).permute(1, 2, 0).cpu().numpy())
        labels_train.append(int(y))

    # --- Test: pick up to n_test samples from whatever the test subset is ---
    picks_test = list(range(min(n_test, len(test_ds))))
    imgs_test, labels_test = [], []
    for idx in picks_test:
        x, y = test_ds[idx]
        imgs_test.append(_denormalize(x).permute(1, 2, 0).cpu().numpy())
        labels_test.append(int(y))

    # Plot
    def _plot_grid(imgs, titles, suptitle):
        import math
        cols = min(6, max(1, len(imgs)))
        rows = math.ceil(len(imgs) / cols) if len(imgs) else 1
        import matplotlib.pyplot as plt
        plt.figure(figsize=(2.2 * cols, 2.2 * rows))
        for i, (img, t) in enumerate(zip(imgs, titles)):
            ax = plt.subplot(rows, cols, i + 1)
            ax.imshow(img)
            ax.set_title(t, fontsize=8)
            ax.axis("off")
        if len(imgs):
            plt.suptitle(suptitle)
        plt.tight_layout()
        plt.show()

    _plot_grid(imgs_train, [f"train idx poison → y={y}" for y in labels_train], "Backdoored TRAIN samples (labels already corrupted)")
    _plot_grid(imgs_test,  [f"test idx poison → y={y}"  for y in labels_test],  "Backdoored TEST samples (labels already corrupted)")
