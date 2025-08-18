import random
import os
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    """
    Multi-Layer Perceptron with ReLU activation functions
    and specific Normal initialization.
    
    Args:
        dim_in (int): Input dimension
        dim_out (int): Output dimension  
        depth (int): Number of hidden layers
        width (int): Number of units in each hidden layer
    """
    
    def __init__(self, dim_in, dim_out, depth, width):
        super(MLP, self).__init__()
        
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.depth = depth
        self.width = width
        
        # Create the layers
        layers = []
        
        if depth == 0:
            # No hidden layers - direct input to output
            layers.append(nn.Linear(dim_in, dim_out))
        else:
            # Input to first hidden layer
            layers.append(nn.Linear(dim_in, width))
            layers.append(nn.ReLU())
            
            # Hidden layers
            for _ in range(depth - 1):
                layers.append(nn.Linear(width, width))
                layers.append(nn.ReLU())
            
            # Last hidden layer to output
            layers.append(nn.Linear(width, dim_out))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights and biases
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with Kaiming normal and biases with Normal(0, 0.01)
        As used in [Lee et al. 2020] "Finite Versus Inﬁnite Neural Networks: an Empirical Study"
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Kaiming initialization for weights; std = sqrt(2/fan_in)
                init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                # Normal initialization for bias with std 0.1
                init.normal_(module.bias, mean=0.0, std=0.1)
    
    def forward(self, x):
        """Forward pass through the network"""
        return self.network(x)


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


def convert_to_ntk(model: nn.Module, *, std_w: float = 1.0, std_b: float = 1.0) -> nn.Module:
    """
    Clone `model` and convert every `nn.Linear` layer to NTK parameterisation.

    Parameters
    ----------
    model   : nn.Module
        The network to clone and rescale.
    std_w   : float
        The *standard deviation* used when the weights were originally
        initialised (σ_w).  It sets the weight-scaling factor σ_w/√n.
    std_b   : float
        The *standard deviation* used when the biases were originally
        initialised (σ_b).  It is the bias-scaling factor.

    Returns
    -------
    nn.Module
        A **new** model; the source model is untouched.
    """

    class NTKLinear(nn.Module):
        """
        Drop-in replacement for `nn.Linear` that:
        • stores parameters divided by their NTK scale, then
        • multiplies outputs by the same scale during the forward pass,
          so the network’s function value is unchanged but its Jacobian
          follows NTK scaling.
        """

        def __init__(
            self,
            in_features: int,
            out_features: int,
            weight_scale: float,
            bias_scale: float | None,
            bias: bool = True,
        ):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.weight_scale = weight_scale
            self.bias_scale = bias_scale

            # Parameters live *in NTK units* (i.e. divided by their scale)
            self.weight = nn.Parameter(torch.empty(out_features, in_features))
            if bias:
                self.bias = nn.Parameter(torch.empty(out_features))
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Weight contribution, re-scaled
            out = F.linear(x, self.weight, None) * self.weight_scale
            # Bias contribution (separate scale)
            if self.bias is not None and self.bias_scale is not None:
                out = out + self.bias * self.bias_scale
            return out

    # ------------------------------------------------------------------ #
    new_model = copy.deepcopy(model)            # original stays intact
    
    # Preserve device and training mode
    device = next(model.parameters()).device
    training_mode = model.training

    def _convert(module: nn.Module) -> None:
        """Recursively replace Linear sub-modules with NTKLinear ones."""
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                in_f, out_f = child.in_features, child.out_features

                # Scaling factors required by NTK theory
                w_scale = std_w / math.sqrt(in_f)
                b_scale = std_b if child.bias is not None else None

                ntk_layer = NTKLinear(
                    in_features=in_f,
                    out_features=out_f,
                    weight_scale=w_scale,
                    bias_scale=b_scale,
                    bias=(child.bias is not None),
                )

                # Copy existing parameters but divide by their scale
                with torch.no_grad():
                    ntk_layer.weight.copy_(child.weight / w_scale)
                    if child.bias is not None and b_scale is not None:
                        if b_scale == 0:
                            raise ValueError(
                                "std_b is zero – cannot rescale bias (division by 0)."
                            )
                        ntk_layer.bias.copy_(child.bias / b_scale)

                setattr(module, name, ntk_layer)
                print(
                    f"[NTK] Converted Linear '{name}' "
                    f"({in_f}→{out_f})  "
                    f"weight_scale={w_scale:.4g}  "
                    f"bias_scale={b_scale if b_scale else 'N/A'}"
                )

            else:
                _convert(child)
                # After recursion, check if this sub-module itself still has
                # trainable params that *weren’t* converted.
                has_trainable = any(
                    p.requires_grad for p in child.parameters(recurse=False)
                )
                if has_trainable:
                    print(
                        f"[SKIP] Layer '{name}' ({child.__class__.__name__}) "
                        "has trainable parameters and was not converted."
                    )

    _convert(new_model)
    
    # Ensure converted model is on same device and in same mode as original
    new_model = new_model.to(device)
    new_model.train(training_mode)
    
    return new_model
