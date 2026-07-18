import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """
    A custom Residual Block for ResNet.
    Contains two 3x3 convolutional layers, each followed by Batch Normalization and ReLU.
    Skip connection is added manually. If dimension mismatches occur (due to stride or 
    channel changes), a 1x1 convolution with BatchNorm is used in the shortcut path.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection to match dimensions if needed
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # Store identity
        identity = self.shortcut(x)
        
        # Main path
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Add residual connection manually
        out = out + identity
        out = self.relu(out)
        return out

class CustomResNet(nn.Module):
    """
    A custom ResNet-style Convolutional Neural Network for CIFAR-10 image classification.
    Constraints satisfied:
    - 3 residual stages (within 2-4 limit)
    - 2 residual blocks per stage (within 1-3 limit)
    - Increasing channel depth: 64 -> 128 -> 256
    - Global Average Pooling before final classifier
    """
    def __init__(self, num_classes=10):
        super(CustomResNet, self).__init__()
        self.in_channels = 64
        
        # Initial input block: 3x3 Conv mapping RGB image to 64 channels
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        
        # Residual Stages (Transitions handle downsampling via stride=2)
        self.stage1 = self._make_stage(64, num_blocks=2, stride=1)
        self.stage2 = self._make_stage(128, num_blocks=2, stride=2)
        self.stage3 = self._make_stage(256, num_blocks=2, stride=2)
        
        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def _make_stage(self, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.add_module = None # placeholder or standard list
            layers.append(ResidualBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        # Input features
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        # Residual stages
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        
        # Pooling and classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
