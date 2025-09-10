import time
import argparse
import math
import os
import sys
from pathlib import Path

project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import numpy as np

from my_lib.models import MLP
from my_lib.nn import convert_to_ntk
from my_lib.train_utils import set_seed, create_binary_cifar10_dataloaders
from my_lib.ntk import empirical_ntk, empirical_ntk_diag

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def print_dataset_info(train_loader, test_loader):
    """Print information about the datasets"""
    print("Dataset Information:")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Batch size: {train_loader.batch_size}")
    
    # Check class distribution
    train_targets = [train_loader.dataset[i][1] for i in range(len(train_loader.dataset))]
    test_targets = [test_loader.dataset[i][1] for i in range(len(test_loader.dataset))]
    
    train_class_counts = np.bincount(train_targets)
    test_class_counts = np.bincount(test_targets)
    
    print(f"\nClass distribution in training set:")
    print(f"  Airplane (0): {train_class_counts[0]}")
    print(f"  Automobile (1): {train_class_counts[1]}")
    
    print(f"\nClass distribution in test set:")
    print(f"  Airplane (0): {test_class_counts[0]}")
    print(f"  Automobile (1): {test_class_counts[1]}")
    
    # Show a sample batch
    sample_batch_images, sample_batch_targets = next(iter(train_loader))
    print(f"\nSample batch shape: {sample_batch_images.shape}")
    print(f"Sample batch targets: {sample_batch_targets[:10].tolist()}")  # First 10 targets


def train_mlp(model, train_loader, test_loader, eval_frequency=10):
    """
    Train the MLP model.
    Training setup adapted from [Wenzel et al. 2020] "How Good is the Bayes Posterior in Deep Neural Networks Really?" (see A.2)
    
    Args:
        model: The MLP model to train
        train_loader: Training data loader
        test_loader: Test data loader
        eval_frequency: How often to evaluate on test set
    
    Returns:
        dict: Complete state dictionary including model state, metrics, misclassified indices, and hyperparameters
    """
    # Training hyperparameters
    num_epochs = 200
    initial_lr = 0.01 #0.1
    momentum = 0.9
    weight_decay = 0.002
    
    # Learning rate schedule: (epoch, lr_multiplier)
    lr_schedule = {
        80: 0.1,     # lr = 0.1 * 0.1 = 0.01
        120: 0.01,   # lr = 0.1 * 0.01 = 0.001
        160: 0.001,  # lr = 0.1 * 0.001 = 0.0001
        180: 0.0005  # lr = 0.1 * 0.0005 = 0.00005
    }
    
    # Move model to device
    model = model.to(device)
    
    # Loss function for binary classification
    criterion = nn.BCEWithLogitsLoss()
    
    # SGD optimizer with Nesterov momentum
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=initial_lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=True
    )
    
    print(f"Training on device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("-" * 60)
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # Update learning rate according to schedule
        if (epoch + 1) in lr_schedule:
            new_lr = initial_lr * lr_schedule[epoch + 1]
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr
            print(f"Epoch {epoch+1}: Learning rate updated to {new_lr}")
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(device), targets.to(device)
            
            # Images are already flattened by dataloader
            targets = targets.float().unsqueeze(1)  # (batch_size, 1)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            train_correct += (predicted == targets).sum().item()
            train_total += targets.size(0)
        
        # Calculate training metrics
        avg_train_loss = train_loss / len(train_loader)
        train_accuracy = 100.0 * train_correct / train_total
        
        # Print progress
        is_final_eval = (epoch == num_epochs - 1)
        if (epoch + 1) % eval_frequency == 0 or epoch == 0 or is_final_eval:
            # Evaluation phase
            model.eval()
            test_loss = 0.0
            test_correct = 0
            test_total = 0
            
            # Track misclassified indices on final epoch
            if is_final_eval:
                misclassified_indices = []
                global_idx = 0
            
            with torch.no_grad():
                for data, targets in test_loader:
                    data, targets = data.to(device), targets.to(device)
                    
                    # Images are already flattened by dataloader
                    targets = targets.float().unsqueeze(1)
                    
                    # Forward pass
                    outputs = model(data)
                    loss = criterion(outputs, targets)
                    
                    # Statistics
                    test_loss += loss.item()
                    predicted = (torch.sigmoid(outputs) > 0.5).float()
                    test_correct += (predicted == targets).sum().item()
                    test_total += targets.size(0)
                    
                    # Track misclassified indices on final evaluation
                    if is_final_eval:
                        incorrect_mask = (predicted != targets).squeeze()
                        if incorrect_mask.dim() == 0:  # Single sample case
                            if incorrect_mask.item():
                                misclassified_indices.append(global_idx)
                        else:  # Batch case
                            batch_misclassified = torch.where(incorrect_mask)[0]
                            for idx in batch_misclassified:
                                misclassified_indices.append(global_idx + idx.item())
                        global_idx += data.size(0)
            
            # Calculate test metrics
            avg_test_loss = test_loss / len(test_loader)
            test_accuracy = 100.0 * test_correct / test_total

            elapsed_time = time.time() - start_time
            print(f"Epoch [{epoch+1:3d}/{num_epochs}] | "
                  f"Train Loss: {avg_train_loss:.4f} | "
                  f"Train Acc: {train_accuracy:.2f}% | "
                  f"Test Loss: {avg_test_loss:.4f} | "
                  f"Test Acc: {test_accuracy:.2f}% | "
                  f"Time: {elapsed_time:.1f}s")
    
    # Final results
    total_time = time.time() - start_time
    print("-" * 60)
    print(f"Training completed in {total_time:.1f}s")
    print(f"Final Train Accuracy: {train_accuracy:.2f}%")
    print(f"Final Test Accuracy: {test_accuracy:.2f}%")

    # Return complete state dictionary
    return {
        'model_state_dict': model.state_dict(),
        'final_metrics': {
            'train_loss': avg_train_loss,
            'train_acc': train_accuracy,
            'test_loss': avg_test_loss,
            'test_acc': test_accuracy
        },
        'misclassified_test_indices': misclassified_indices,
        'hyperparameters': {
            'num_epochs': num_epochs,
            'initial_lr': initial_lr,
            'momentum': momentum,
            'weight_decay': weight_decay,
            'lr_schedule': lr_schedule
        }
    }


def compute_ntk_quantities(net, train_loader, test_loader):
    """
    Compute the NTK quantities for the model.
    """
    # With these settings, takes around 100s to compute the train-train kernel matrix
    # generally outer batch size < inner batch size
    train_loader_outer = torch.utils.data.DataLoader(train_loader.dataset, batch_size=512, shuffle=False)
    train_loader_inner = torch.utils.data.DataLoader(train_loader.dataset, batch_size=1024, shuffle=False)
    test_loader_inner = torch.utils.data.DataLoader(test_loader.dataset, batch_size=1024, shuffle=False)
    test_loader_jacs = torch.utils.data.DataLoader(test_loader.dataset, batch_size=512, shuffle=False)

    net.to(device)
    net.eval()
    
    print("Computing empirical NTK (train-train)...")
    start_time = time.time()
    K_train_train = empirical_ntk(net, train_loader_outer, train_loader_inner, dtype=torch.float32).squeeze()
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"Empirical NTK computation completed in {elapsed_time:.4f} seconds")
    print("Kernel shape:", K_train_train.shape)
    print()

    print("Computing train-test kernel...")
    start_time = time.time()
    K_train_test = empirical_ntk(net, train_loader_outer, test_loader_inner, dtype=torch.float32).squeeze()
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Train-test kernel computation completed in {elapsed_time:.4f} seconds")
    print("Train-test kernel shape:", K_train_test.shape)
    print()

    print("Computing test-test kernel (diagonal-only)...")
    start_time = time.time()
    K_test_test = empirical_ntk_diag(net, test_loader_jacs, dtype=torch.float32).squeeze()
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Test-test kernel (diagonal-only) computation completed in {elapsed_time:.4f} seconds")
    print("Test-test kernel shape:", K_test_test.shape)
    print()

    return K_train_train, K_train_test, K_test_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    
    args = parser.parse_args()
    set_seed(args.seed)
    print(f"Using seed: {args.seed}")
    print(f"Using device: {device}")
    
    data_dir = os.path.join(project_root, 'data')
    os.makedirs(data_dir, exist_ok=True)
    train_loader, test_loader = create_binary_cifar10_dataloaders(batch_size=128, data_dir=data_dir)
    
    # Print dataset information
    print_dataset_info(train_loader, test_loader)

    model = MLP(dim_in=3072, dim_out=1, depth=3, width=512)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_params:,}\n")

    # Complete state dictionary to export
    complete_state_dict = {}
    
    # Checkpoint path
    checkpoint_dir = os.path.join(project_root, 'checkpoints/mlp_cifar10')
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f'mlp_cifar10_seed_{args.seed}.pth')

    complete_state_dict['model_state_dict_init'] = model.state_dict()
    
    # Initialize kernel dictionary
    complete_state_dict['kernel'] = {'standard': {}, 'ntk': {}}
    
    print('Computing NTK quantities: model (init); parameterization (standard)')
    K_train_train, K_train_test, K_test_test = compute_ntk_quantities(model, train_loader, test_loader)
    complete_state_dict['kernel']['standard']['init'] = {
        'K_tr_tr': K_train_train,
        'K_tr_te': K_train_test,
        'K_te_diag': K_test_test
    }

    model_ntk = convert_to_ntk(model, std_w=math.sqrt(2), std_b=0.1) # using same {std_w,std_b} that initalized with (Kaiming normal init)
    print('Computing NTK quantities: model (init); parameterization (ntk)')
    K_train_train_ntk, K_train_test_ntk, K_test_test_ntk = compute_ntk_quantities(model_ntk, train_loader, test_loader)
    complete_state_dict['kernel']['ntk']['init'] = {
        'K_tr_tr': K_train_train_ntk,
        'K_tr_te': K_train_test_ntk,
        'K_te_diag': K_test_test_ntk
    }
    del model_ntk

    # Train the model
    train_state_dict = train_mlp(model, train_loader, test_loader)

    # Merge train_state_dict into complete_state_dict, renaming the model state key
    train_state_dict['model_state_dict_train'] = train_state_dict.pop('model_state_dict')
    complete_state_dict.update(train_state_dict)

    # Standard NTK quantities after training
    print('Computing NTK quantities: model (trained); parameterization (standard)')
    K_train_train, K_train_test, K_test_test = compute_ntk_quantities(model, train_loader, test_loader)
    complete_state_dict['kernel']['standard']['train'] = {
        'K_tr_tr': K_train_train,
        'K_tr_te': K_train_test,
        'K_te_diag': K_test_test
    }

    model_ntk = convert_to_ntk(model, std_w=math.sqrt(2), std_b=0.1) # using same {std_w,std_b} that initalized with (Kaiming normal init)
    print('Computing NTK quantities: model (trained); parameterization (ntk)')
    K_train_train_ntk, K_train_test_ntk, K_test_test_ntk = compute_ntk_quantities(model_ntk, train_loader, test_loader)
    complete_state_dict['kernel']['ntk']['train'] = {
        'K_tr_tr': K_train_train_ntk,
        'K_tr_te': K_train_test_ntk,
        'K_te_diag': K_test_test_ntk
    }

    # Save the complete state
    torch.save(complete_state_dict, checkpoint_path)
    print(f"Model saved to {checkpoint_path}")
