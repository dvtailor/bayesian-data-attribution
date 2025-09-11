from typing import List
import os
import random
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from torch.amp import GradScaler, autocast
from torch.nn import CrossEntropyLoss
from torch.optim import SGD, lr_scheduler
from tqdm import tqdm


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def create_cifar10_loaders(data_path, batch_size=512, num_workers=None, augmentation=True, train_examples_remove=None, eval_idx=None):
    """
    Torchvision CIFAR-10 loaders (no FFCV).

    Args:
        data_path (str): Directory where CIFAR-10 will be downloaded/cached.
        batch_size (int): Batch size for train/test.
        num_workers (int or None): Dataloader workers. If None, uses a safe default.
        augmentation (bool): If True, apply standard CIFAR-10 train-time aug. and use shuffle/drop_last for train.
        train_examples_remove (list or None): List of train indices to remove from training.
        eval_idx (int or None): If set, restrict test loader to this single test index and use batch_size=1.

    Returns:
        dict: {"train": DataLoader, "test": DataLoader}
    """
    if num_workers is None:
        num_workers = min(4, os.cpu_count() or 1)  # safe default

    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465),
                                    (0.2023, 0.1994, 0.2010))

    # Train transforms
    if augmentation:
        train_tfms = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(0),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_tfms = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])

    # Test transforms (no aug)
    test_tfms = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    # Datasets
    train_ds = torchvision.datasets.CIFAR10(root=data_path, train=True, download=True, transform=train_tfms)
    test_ds  = torchvision.datasets.CIFAR10(root=data_path, train=False, download=True, transform=test_tfms)

    # Remove specified training examples (Subset over keep-indices)
    if train_examples_remove is not None and len(train_examples_remove) > 0:
        total = len(train_ds)  # 50,000 for CIFAR-10 train
        remove_set = set(int(i) for i in train_examples_remove)
        keep_idx = sorted(i for i in range(total) if i not in remove_set)
        train_ds = Subset(train_ds, keep_idx)

    # If evaluating a single test example, restrict and use batch size 1
    if eval_idx is not None:
        test_ds = Subset(test_ds, [int(eval_idx)])
        test_bs = 1
    else:
        test_bs = batch_size

    # Match your loader ordering/drop_last semantics:
    # - augmentation=True  -> train shuffled + drop_last, test sequential
    # - augmentation=False -> both sequential, no dropping
    shuffle_train = bool(augmentation)
    drop_last_train = bool(augmentation)
    shuffle_test = False
    drop_last_test = False

    persistent = (num_workers or 0) > 0

    loaders = {
        "train": DataLoader(
            train_ds, batch_size=batch_size, shuffle=shuffle_train,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=persistent, drop_last=drop_last_train
        ),
        "test": DataLoader(
            test_ds, batch_size=test_bs, shuffle=shuffle_test,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=persistent, drop_last=drop_last_test
        ),
    }
    return loaders


def train(model, loaders, epochs=24, device='cuda'):
    """
    Trains a resnet9; configuration taken from FFCV CIFAR-10 demonstration
    https://docs.ffcv.io/ffcv_examples/cifar10.html
    
    Args:
        model: PyTorch model to train
        loaders: Dictionary containing 'train' and 'test' data loaders
        epochs: Number of training epochs (default: 24)
    
    Returns:
        model: The trained model (modified in-place)
    """
    model.to(device)
    opt = SGD(model.parameters(), lr=.5, momentum=0.9, weight_decay=5e-4)
    iters_per_epoch = len(loaders['train'])
    lr_schedule = np.interp(np.arange((epochs+1) * iters_per_epoch),
                            [0, 5 * iters_per_epoch, epochs * iters_per_epoch],
                            [0, 1, 0])
    scheduler = lr_scheduler.LambdaLR(opt, lr_schedule.__getitem__)
    scaler = GradScaler('cuda')
    # change from FFCV CIFAR-10 demonstration code (label_smoothing=0.1) only [Singla et al, 2023] does this
    loss_fn = CrossEntropyLoss(label_smoothing=0.) 

    model.train()
    for _ in range(epochs):
        for ims, labs in tqdm(loaders['train']):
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
