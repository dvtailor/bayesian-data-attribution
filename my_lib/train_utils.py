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
from ffcv.fields import IntField, RGBImageField
from ffcv.fields.decoders import IntDecoder, SimpleRGBImageDecoder
from ffcv.loader import Loader, OrderOption
from ffcv.pipeline.operation import Operation
from ffcv.transforms import RandomHorizontalFlip, Cutout, \
    RandomTranslate, Convert, ToDevice, ToTensor, ToTorchImage
from ffcv.transforms.common import Squeeze
from ffcv.writer import DatasetWriter


# Note that statistics are wrt to uint8 range, [0,255].
CIFAR_MEAN = [125.307, 122.961, 113.8575]
CIFAR_STD = [51.5865, 50.847, 51.255]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def prepare_cifar_data(data_path):
    """Download CIFAR-10 datasets and convert to FFCV format."""
    datasets = {
        'train': torchvision.datasets.CIFAR10(data_path, train=True, download=True),
        'test': torchvision.datasets.CIFAR10(data_path, train=False, download=True)
    }

    for (name, ds) in datasets.items():
        writer = DatasetWriter(os.path.join(data_path, f'cifar_{name}.beton'), {
            'image': RGBImageField(),
            'label': IntField()
        })
        writer.from_indexed_dataset(ds)


# Adapted from https://github.com/vasusingla/simple-data-attribution/blob/d2016b47c6338deb28eb680d6862744bb2da9928/train_utils.py#L82
# NB: has an arg `eval_idx` which when set creates a test loader with the single test example (unlikely to need this)
def create_cifar10_loaders(data_path, batch_size=512, num_workers=None, augmentation=True, use_float16=True, train_examples_remove=None, eval_idx=None):
    """
    Create FFCV data loaders for CIFAR-10 training and test sets.
    
    Args:
        data_path (str): Path to the directory containing the .beton files
        batch_size (int): Batch size for the loaders (default: 512)
        num_workers (int): Number of worker processes (default: None, uses heuristic)
        augmentation (bool): Whether to use data augmentation for training (default: True)
        use_float16 (bool): Whether to use float16 precision instead of float32 (default: True)
        train_examples_remove (list): List of training example indices to remove from training set (default: None)
        eval_idx (int): If provided, restrict the test loader to this single test index and
            use a batch size of 1 for the test loader.
    
    Returns:
        dict: Dictionary containing 'train' and 'test' loaders
    """
    # Set num_workers based on system capabilities if not specified
    if num_workers is None:
        num_workers = min(4, os.cpu_count())  # Safe default that avoids overhead
    
    loaders = {}
    
    for name in ['train', 'test']:
        label_pipeline: List[Operation] = [IntDecoder(), ToTensor(), ToDevice(torch.device('cuda:0'))]
        if name == 'train':
            label_pipeline.extend([Squeeze()])
        else:
            if eval_idx is not None:
                label_pipeline.extend([Squeeze(0)])
            else:
                label_pipeline.extend([Squeeze()])
        image_pipeline: List[Operation] = [SimpleRGBImageDecoder()]

        # Add image transforms and normalization
        if name == 'train' and augmentation:
            image_pipeline.extend([
                RandomHorizontalFlip(),
                RandomTranslate(padding=2),
                Cutout(8, tuple(map(int, CIFAR_MEAN))), # Note Cutout is done before normalization.
            ])
        image_pipeline.extend([
            ToTensor(),
            ToDevice(torch.device('cuda:0'), non_blocking=True),
            ToTorchImage(),
            Convert(torch.float16 if use_float16 else torch.float32),
            torchvision.transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])

        # Determine order and drop_last based on augmentation setting
        if augmentation:
            # Original training behavior: train=random, test=sequential
            order = OrderOption.RANDOM if name == 'train' else OrderOption.SEQUENTIAL
            drop_last = (name == 'train')
        else:
            # TRAK behavior: both sequential, no dropping
            order = OrderOption.SEQUENTIAL
            drop_last = False

        # Determine indices for the loader
        indices = None
        if name == 'train' and train_examples_remove is not None:
            # For CIFAR-10 training set, there are 50,000 examples
            total_train_examples = 50000
            all_indices = set(range(total_train_examples))
            remove_indices = set(train_examples_remove)
            indices = list(all_indices - remove_indices)
            indices.sort()  # Keep indices sorted for deterministic behavior

        # If evaluating a single test example, restrict indices and use batch size 1 for test
        if name == 'test' and eval_idx is not None:
            indices = [int(eval_idx)]
        current_batch_size = 1 if (name == 'test' and eval_idx is not None) else batch_size

        # Create loaders
        loaders[name] = Loader(os.path.join(data_path, f'cifar_{name}.beton'),
                                batch_size=current_batch_size,
                                num_workers=num_workers,
                                order=order,
                                drop_last=drop_last,
                                indices=indices,
                                pipelines={'image': image_pipeline,
                                           'label': label_pipeline})
    
    return loaders


def train(model, loaders, epochs=24):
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
    opt = SGD(model.parameters(), lr=.5, momentum=0.9, weight_decay=5e-4)
    iters_per_epoch = len(loaders['train'])
    lr_schedule = np.interp(np.arange((epochs+1) * iters_per_epoch),
                            [0, 5 * iters_per_epoch, epochs * iters_per_epoch],
                            [0, 1, 0])
    scheduler = lr_scheduler.LambdaLR(opt, lr_schedule.__getitem__)
    scaler = GradScaler('cuda')
    # change from FFCV CIFAR-10 demonstration code (label_smoothing=0.1) only [Singla et al, 2023] does this
    loss_fn = CrossEntropyLoss(label_smoothing=0.) 

    for ep in range(epochs):
        for ims, labs in tqdm(loaders['train']):
            opt.zero_grad(set_to_none=True)
            with autocast('cuda'):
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
