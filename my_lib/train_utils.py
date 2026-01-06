from typing import Iterable, List, Optional, Sequence, Tuple, Dict
import os
import sys
import random
import time
import logging
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch import nn
from torch.utils.data import DataLoader, Subset, Dataset, Sampler
from torch.amp import GradScaler, autocast
from torch.nn import CrossEntropyLoss
from torch.optim import SGD, lr_scheduler
from tqdm.auto import tqdm

from datasets import load_dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, default_data_collator


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

# Fashion-MNIST normalization constants (grayscale)
# Values from: https://github.com/logix-project/logix/blob/f576318d16818cd83de642ac29fbbab20d873368/examples/mnist/utils.py#L79
FMNIST_MEAN = 0.2860
FMNIST_STD = 0.3530


# ===================================
# GLUE Dataset and BERT Model Utilities
# Copied from: https://github.com/pomonam/kronfluence/blob/main/examples/glue/
# ===================================

# Copied from https://github.com/huggingface/transformers/blob/main/examples/pytorch/text-classification/run_glue.py.
GLUE_TASK_TO_KEYS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


def construct_bert(data_name: str = "sst2", use_eager_attention: bool = False) -> nn.Module:
    """
    Construct a BERT model for sequence classification.
    
    Args:
        data_name: GLUE task name (e.g., 'rte', 'sst2')
        use_eager_attention: If True, use eager attention implementation instead of SDPA.
                            Required for TRAK (vmap compatibility) but slower for training/inference.
                            Default: False (uses faster SDPA attention)
    """
    config_kwargs = {
        "num_labels": 2,
        "finetuning_task": data_name,
        "trust_remote_code": True,
    }
    if use_eager_attention:
        config_kwargs["attn_implementation"] = "eager"
    
    config = AutoConfig.from_pretrained("bert-base-cased", **config_kwargs)
    return AutoModelForSequenceClassification.from_pretrained(
        "bert-base-cased",
        from_tf=False,
        config=config,
        ignore_mismatched_sizes=False,
        trust_remote_code=True,
    )


def get_glue_dataset(
    data_name: str,
    split: str,
    indices: List[int] = None,
    seed_valid_split: int = 0,
) -> Dataset:
    assert split in ["train", "eval_train", "valid", "valid_hyperparam"]

    raw_datasets = load_dataset(
        path="glue",
        name=data_name,
    )
    label_list = raw_datasets["train"].features["label"].names
    num_labels = len(label_list)
    assert num_labels == 2

    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True, trust_remote_code=True)

    sentence1_key, sentence2_key = GLUE_TASK_TO_KEYS[data_name]
    padding = "max_length"
    max_seq_length = 128

    def preprocess_function(examples):
        texts = (
            (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
        )
        result = tokenizer(*texts, padding=padding, max_length=max_seq_length, truncation=True)
        if "label" in examples:
            result["labels"] = examples["label"]
        return result

    raw_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        load_from_cache_file=True,
    )

    if split in ["train", "eval_train"]:
        train_dataset = raw_datasets["train"]
        ds = train_dataset
        if data_name == "rte":
            ds = ds.select(range(2432))
    elif split in ["valid", "valid_hyperparam"]:
        eval_dataset = raw_datasets["validation"]
        eval_size = len(eval_dataset)
        
        # Partition validation set for hyperparameter tuning (split ratio fixed at 0.5)
        eval_indices = list(range(eval_size))
        
        # Use deterministic splitting based on seed_valid_split
        rng = np.random.RandomState(seed_valid_split)
        rng.shuffle(eval_indices)
        
        split_point = int(eval_size * 0.5)
        valid_indices_main = eval_indices[:split_point]
        valid_indices_hyperparam = eval_indices[split_point:]
        
        if split == "valid":
            ds = eval_dataset.select(valid_indices_main)
        else:  # valid_hyperparam
            ds = eval_dataset.select(valid_indices_hyperparam)

    if indices is not None:
        ds = ds.select(indices)

    return ds


def train_bert(
    dataset: Dataset,
    batch_size: int,
    num_train_epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device = None,
) -> nn.Module:
    """
    Train a BERT model for text classification on GLUE datasets.
    Adapted from: https://github.com/pomonam/kronfluence/blob/main/examples/glue/train.py
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=default_data_collator,
    )

    model = construct_bert().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    start_time = time.time()
    model.train()
    for epoch in range(num_train_epochs):
        total_loss = 0.0
        for batch in train_dataloader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(
                input_ids=batch["input_ids"].to(device=device),
                attention_mask=batch["attention_mask"].to(device=device),
                token_type_ids=batch["token_type_ids"].to(device=device),
                labels=batch["labels"].to(device=device),
            ).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().float()
        logging.info(f"Epoch {epoch + 1} - Averaged Loss: {total_loss / len(dataset)}")
    end_time = time.time()
    elapsed_time = end_time - start_time
    logging.info(f"Completed training in {elapsed_time:.2f} seconds.")
    return model


def set_seed(seed, deterministic=False):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Keep TF32 consistent across runs
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def _seed_worker(worker_id: int) -> None:
    """
    Ensures each DataLoader worker has a repeatable RNG stream derived from the main seed.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def dataloader_rng(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ===================================
# 1) Stable per-epoch shuffling order
# ===================================

class EpochPermutationSampler(Sampler[int]):
    """
    Reuses a fixed table of per-epoch permutations computed from a base RNG.
    If 'remove_set' is provided, indices are filtered out on-the-fly, preserving
    the relative order of kept samples. This keeps training order stable even when
    ablations remove datapoints.

    Use: create once for the whole run, and call .set_epoch(epoch) before each epoch.
    """
    def __init__(
        self,
        num_samples: int,
        num_epochs: int,
        seed: int,
        remove_set: Optional[Iterable[int]] = None,
    ) -> None:
        self.num_samples = int(num_samples)
        self.num_epochs = int(num_epochs)
        self._epoch = 0
        self._remove_set = set(remove_set) if remove_set is not None else None

        g = torch.Generator()
        g.manual_seed(int(seed))
        base = torch.arange(self.num_samples)
        self._perms: List[List[int]] = []
        for _ in range(self.num_epochs):
            self._perms.append(base[torch.randperm(self.num_samples, generator=g)].tolist())

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch) % self.num_epochs

    def __iter__(self):
        order = self._perms[self._epoch]
        if self._remove_set:
            order = (i for i in order if i not in self._remove_set)
        return iter(order)

    def __len__(self) -> int:
        if self._remove_set:
            return self.num_samples - len(self._remove_set)
        return self.num_samples


def create_loaders(
    ds_name: str,
    data_path: str = "./data",
    batch_size: int = 512,
    test_bs: Optional[int] = None,
    num_workers: Optional[int] = None,
    drop_last_train: bool = True,
    seed: int = 0,
    num_epochs: int = 200,
    augment: bool = True,
    train_examples_remove: Optional[Sequence[int]] = None,
    eval_idx: Optional[int] = None,
    shuffle_train: bool = True,
    seed_test_split: int = 0
) -> Dict[str, DataLoader]:
    """
    Create train/test DataLoaders with:
      - stable per-epoch shuffling (even under ablations),
      - optional deterministic, index-aware augmentations,
      - optional test subset via eval_idx (applied to both test partitions),
      - test set partitioning for hyperparameter tuning (split ratio fixed at 0.5).

    Args:
        ds_name: Name of the dataset to load (currently only 'cifar10' is supported)
        seed_test_split: Seed for test set partitioning (default: 0)
        eval_idx: If specified, index within the partitioned test sets.
                 Applied to both main test loader and test_hyperparam loader.
        Other args are the same as the old LoaderConfig fields.
    """ 
    # Validate dataset name
    if ds_name not in ['cifar10', 'fmnist']:
        raise ValueError(f"Only 'cifar10' and 'fmnist' datasets are currently supported, got '{ds_name}'")
    
    # NB: should add a check that shuffle_train is not True when train_examples_remove is not None
    if num_workers is None:
        num_workers = min(4, os.cpu_count() or 1)  # safe default
    
    # Fixed test split ratio
    test_split = 0.5

    # --- Dataset setup ---
    if ds_name == 'cifar10':
        test_transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
        test_base = torchvision.datasets.CIFAR10(
            root=data_path, train=False, download=True, transform=test_transform
        )
        mean_vals, std_vals = CIFAR10_MEAN, CIFAR10_STD
    elif ds_name == 'fmnist':
        test_transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((FMNIST_MEAN,), (FMNIST_STD,)),
        ])
        test_base = torchvision.datasets.FashionMNIST(
            root=data_path, train=False, download=True, transform=test_transform
        )
        mean_vals, std_vals = (FMNIST_MEAN,), (FMNIST_STD,)

    # Partition test set for hyperparameter tuning
    test_size = len(test_base)
    test_indices = list(range(test_size))
    
    # Use deterministic splitting based on seed_test_split
    rng = np.random.RandomState(seed_test_split)
    rng.shuffle(test_indices)
    
    split_point = int(test_size * test_split)
    test_indices_main = test_indices[:split_point]
    test_indices_hyperparam = test_indices[split_point:]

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
        
    # Create subset datasets
    test_ds: Dataset = torch.utils.data.Subset(test_base, test_indices_main)
        
    # Hyperparameter test set now also applies eval_idx filtering
    test_hyperparam_ds: Dataset = torch.utils.data.Subset(test_base, test_indices_hyperparam)

    # --- Train dataset (augs) ---
    if ds_name == 'cifar10':
        if augment:
            train_transform = torchvision.transforms.Compose([
                torchvision.transforms.RandomCrop(32, padding=4),
                torchvision.transforms.RandomHorizontalFlip(),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean_vals, std_vals),
            ])
        else:
            train_transform = torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean_vals, std_vals),
            ])
        train_ds = torchvision.datasets.CIFAR10(
            root=data_path, train=True, download=True, transform=train_transform
        )
    elif ds_name == 'fmnist':
        # FMNIST does not support augmentation
        train_transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean_vals, std_vals),
        ])
        train_ds = torchvision.datasets.FashionMNIST(
            root=data_path, train=True, download=True, transform=train_transform
        )
        
        # Apply 10% subsampling to FMNIST
        full_train_size = len(train_ds)  # Extract size from actual dataset
        train_rng = np.random.RandomState(seed)
        subsample_size = int(0.25 * full_train_size)
        train_indices = train_rng.choice(full_train_size, size=subsample_size, replace=False)
        train_indices = sorted(train_indices)
        train_ds = Subset(train_ds, train_indices)

    # --- Sampler with stable epoch permutations + ablation filtering ---
    remove_set = set(map(int, train_examples_remove or []))
    train_sampler = EpochPermutationSampler(
        num_samples=len(train_ds),
        num_epochs=num_epochs,
        seed=seed,
        remove_set=remove_set if len(remove_set) > 0 else None,
    )

    # --- DataLoaders ---
    g = dataloader_rng(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(None if shuffle_train else False),
        sampler=(train_sampler if shuffle_train else None),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=drop_last_train,
        worker_init_fn=_seed_worker,
        generator=g,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=test_bs or batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
        worker_init_fn=_seed_worker,
    )
    test_hyperparam_loader = DataLoader(
        test_hyperparam_ds,
        batch_size=test_bs or batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
        worker_init_fn=_seed_worker,
    )

    return {"train": train_loader, "test": test_loader, "test_hyperparam": test_hyperparam_loader}


def train_cifar10(model, train_loader, epochs=24, device='cuda', set_epoch=True):
    """
    Trains a resnet9; configuration taken from FFCV CIFAR-10 demonstration
    https://docs.ffcv.io/ffcv_examples/cifar10.html
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        epochs: Number of training epochs (default: 24)
        device: Device to train on (default: 'cuda')
        set_epoch: Whether to call set_epoch on the sampler (default: True)
    
    Returns:
        model: The trained model (modified in-place)
    """
    model.to(device)
    opt = SGD(model.parameters(), lr=.5, momentum=0.9, weight_decay=5e-4)
    iters_per_epoch = len(train_loader)
    lr_schedule = np.interp(np.arange((epochs+1) * iters_per_epoch),
                            [0, 5 * iters_per_epoch, epochs * iters_per_epoch],
                            [0, 1, 0])
    scheduler = lr_scheduler.LambdaLR(opt, lr_schedule.__getitem__)
    scaler = GradScaler('cuda')
    # change from FFCV CIFAR-10 demonstration code (label_smoothing=0.1) only [Singla et al, 2023] does this
    loss_fn = CrossEntropyLoss(label_smoothing=0.) 

    model.train()
    for epoch in range(epochs):
        if set_epoch:
            train_loader.sampler.set_epoch(epoch)
        
        for ims, labs in tqdm(train_loader, ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            ims = ims.to(device, non_blocking=True)
            labs = labs.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with autocast(device):
                out = model(ims)
                loss = loss_fn(out, labs)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()
    
    return model


def train_fmnist(model, train_loader, epochs=20, device='cuda', set_epoch=True):
    """
    Trains a model on Fashion-MNIST dataset.
    Configuration based on paper: SGDm for 20 epochs with batch size 64, 
    learning rate 3e-2, and weight decay 1e-3.
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        epochs: Number of training epochs (default: 20)
        device: Device to train on (default: 'cuda')
        set_epoch: Whether to call set_epoch on the sampler (default: True)
    
    Returns:
        model: The trained model (modified in-place)
    """
    model.to(device)
    # SGD with momentum (SGDm) as specified in the paper
    opt = SGD(model.parameters(), lr=3e-2, momentum=0.9, weight_decay=1e-3)
    
    # No learning rate scheduling - constant learning rate as specified
    loss_fn = CrossEntropyLoss(label_smoothing=0.)

    model.train()
    for epoch in range(epochs):
        if set_epoch:
            train_loader.sampler.set_epoch(epoch)
        
        for ims, labs in tqdm(train_loader, ascii=True, dynamic_ncols=True, leave=True, file=sys.stdout):
            ims = ims.to(device, non_blocking=True)
            labs = labs.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            out = model(ims)
            loss = loss_fn(out, labs)

            loss.backward()
            opt.step()
    
    return model


def train(ds_name, model, train_loader, epochs, device='cuda', set_epoch=True):
    """
    Generic training function that dispatches to dataset-specific training functions.
    
    Args:
        ds_name: Name of the dataset ('cifar10' or 'fmnist' supported)
        model: PyTorch model to train
        train_loader: Training data loader
        epochs: Number of training epochs (default: 24)
        device: Device to train on (default: 'cuda')
        set_epoch: Whether to call set_epoch on the sampler (default: True)
    
    Returns:
        model: The trained model (modified in-place)
    """
    if ds_name == 'cifar10':
        return train_cifar10(model, train_loader, epochs, device, set_epoch)
    elif ds_name == 'fmnist':
        return train_fmnist(model, train_loader, epochs, device, set_epoch)
    else:
        raise ValueError(f"Unsupported dataset: {ds_name}. Currently only 'cifar10' and 'fmnist' are supported.")


def create_binary_cifar10_dataloaders(batch_size=32, batch_size_test=None, shuffle_train=True, flatten_inputs=True, num_workers=None, data_dir='data'):
    """
    Create train and test dataloaders for binary CIFAR-10 classification.
    Task: Airplane (class 0) vs Automobile (class 1)
    
    Args:
        batch_size (int): Batch size for train dataloader
        batch_size_test (int): Batch size for test dataloader. If None, uses batch_size
        shuffle_train (bool): Whether to shuffle training data
        flatten_inputs (bool): If True, flatten images to 1D vectors (3072,) for MLPs. Default: True
        num_workers (int): Number of worker processes for data loading
        data_dir (str): Directory to store the CIFAR-10 dataset
    
    Returns:
        tuple: (train_loader, test_loader)
    """
    if num_workers is None:
        num_workers = min(4, os.cpu_count())  # Safe default
    
    if batch_size_test is None:
        batch_size_test = batch_size
    
    # CIFAR-10 normalization values (mean and std for each channel)
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010]
    )
    
    # Build transform pipeline
    transform_list = [
        transforms.ToTensor(),
        normalize
    ]
    
    # Add flattening if requested
    if flatten_inputs:
        transform_list.append(transforms.Lambda(lambda x: x.view(-1)))  # Flatten to (3072,)
    
    # Transform with normalization (no data augmentation)
    transform = transforms.Compose(transform_list)
    
    # Load full CIFAR-10 datasets
    full_train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=True,
        download=True, 
        transform=transform
    )
    
    full_test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=False,
        download=True, 
        transform=transform
    )
    
    # Filter for binary classification: airplane (0) vs automobile (1)
    def filter_binary_classes(dataset):
        """Filter dataset to keep only airplane (0) and automobile (1) classes"""
        indices = []
        new_targets = []
        
        for idx, (_, target) in enumerate(dataset):
            if target == 0:  # airplane -> label 0
                indices.append(idx)
                new_targets.append(0)
            elif target == 1:  # automobile -> label 1
                indices.append(idx)
                new_targets.append(1)
        
        return indices, new_targets
    
    # Get indices for binary classes
    train_indices, train_binary_targets = filter_binary_classes(full_train_dataset)
    test_indices, test_binary_targets = filter_binary_classes(full_test_dataset)
    
    # Create subset datasets
    train_subset = Subset(full_train_dataset, train_indices)
    test_subset = Subset(full_test_dataset, test_indices)
    
    # Override targets to be binary (0 or 1)
    # We need to create a custom dataset class to properly handle the binary targets
    class BinaryDataset(torch.utils.data.Dataset):
        def __init__(self, subset, binary_targets):
            self.subset = subset
            self.binary_targets = binary_targets
        
        def __len__(self):
            return len(self.subset)
        
        def __getitem__(self, idx):
            image, _ = self.subset[idx]  # Ignore original target
            return image, self.binary_targets[idx]
    
    # Create binary datasets
    binary_train_dataset = BinaryDataset(train_subset, train_binary_targets)
    binary_test_dataset = BinaryDataset(test_subset, test_binary_targets)
    
    # Create dataloaders
    train_loader = DataLoader(
        binary_train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        binary_test_dataset,
        batch_size=batch_size_test,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader
