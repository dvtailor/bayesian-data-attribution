import torch
import torch.nn as nn
import torch.nn.init as init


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


# --------------------------------------------------------------------------- #
#  ResNet9 model definition components
# --------------------------------------------------------------------------- #
class Mul(torch.nn.Module):
    def __init__(self, weight):
        super(Mul, self).__init__()
        self.weight = weight
    def forward(self, x): return x * self.weight


class Flatten(torch.nn.Module):
    def forward(self, x): return x.view(x.size(0), -1)


class Residual(torch.nn.Module):
    def __init__(self, module):
        super(Residual, self).__init__()
        self.module = module
    def forward(self, x): return x + self.module(x)


def conv_bn(channels_in, channels_out, kernel_size=3, stride=1, padding=1, groups=1):
    """Convolution + BatchNorm + ReLU block"""
    return torch.nn.Sequential(
            torch.nn.Conv2d(channels_in, channels_out, kernel_size=kernel_size,
                        stride=stride, padding=padding, groups=groups, bias=False),
            torch.nn.BatchNorm2d(channels_out),
            torch.nn.ReLU(inplace=True)
    )


def construct_mlp_fmnist(num_inputs=784, num_classes=10):
    """
    Construct MLP architecture for Fashion-MNIST.
    
    Architecture matches the original construct_mlp from logix-project but uses
    the same initialization as the MLP class in this file. The original set_seed()
    call has been removed.
    
    Args:
        num_inputs (int): Number of input features (default: 784 for 28x28 images)
        num_classes (int): Number of output classes (default: 10)
    
    Returns:
        torch.nn.Sequential: MLP model with Flatten -> Linear(num_inputs, 512) -> ReLU -> 
                           Linear(512, 256) -> ReLU -> Flatten -> Linear(256, num_classes)
                           All layers have bias=False
    """
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(num_inputs, 512, bias=False),
        nn.ReLU(),
        nn.Linear(512, 256, bias=False),
        nn.ReLU(),
        nn.Flatten(),  # Add Flatten layer before final Linear for RepSim compatibility
        nn.Linear(256, num_classes, bias=False),
    )
    
    # Apply the same initialization as MLP class (weights only, since bias=False)
    def _initialize_weights(module):
        if isinstance(module, nn.Linear):
            # Kaiming initialization for weights; std = sqrt(2/fan_in)
            init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
    
    model.apply(_initialize_weights)
    return model


def construct_rn9(num_classes=10):
    """
    Construct ResNet9 architecture for CIFAR-10.
    
    Args:
        num_classes (int): Number of output classes (default: 10 for CIFAR-10)
    
    Returns:
        torch.nn.Sequential: ResNet9 model
    """
    model = torch.nn.Sequential(
        conv_bn(3, 64, kernel_size=3, stride=1, padding=1),
        conv_bn(64, 128, kernel_size=5, stride=2, padding=2),
        Residual(torch.nn.Sequential(conv_bn(128, 128), conv_bn(128, 128))),
        conv_bn(128, 256, kernel_size=3, stride=1, padding=1),
        torch.nn.MaxPool2d(2),
        Residual(torch.nn.Sequential(conv_bn(256, 256), conv_bn(256, 256))),
        conv_bn(256, 128, kernel_size=3, stride=1, padding=0),
        torch.nn.AdaptiveMaxPool2d((1, 1)),
        Flatten(),
        torch.nn.Linear(128, num_classes, bias=False),
        Mul(0.2)
    )
    return model
