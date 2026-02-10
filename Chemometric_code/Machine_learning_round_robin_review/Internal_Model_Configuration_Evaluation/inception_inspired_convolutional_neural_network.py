"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script defines an Inception-inspired 1D Convolutional Neural Network (InceptionCNN) optimised for spectral data classification. It utilises specialised InceptionModule blocks that perform parallel convolutions with varying kernel sizes (1x1, 3x3, 5x5) to capture multi-scale spectral features simultaneously, ensuring robust feature extraction across different resolutions before final classification via global average pooling.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class InceptionModule(nn.Module):
    """
    Basic Inception-like module for 1D data.
    Uses parallel convolutions with different kernel sizes.
    """
    def __init__(self, in_channels, out_1x1, red_3x3, out_3x3, red_5x5, out_5x5, out_pool):
        """
        Args:
            in_channels: Number of input channels.
            out_1x1: Output channels for the 1x1 convolution branch.
            red_3x3: Reduction channels before the 3x3 convolution.
            out_3x3: Output channels for the 3x3 convolution branch.
            red_5x5: Reduction channels before the 5x5 convolution.
            out_5x5: Output channels for the 5x5 convolution branch.
            out_pool: Output channels after the max pooling branch.
        """
        super(InceptionModule, self).__init__()

        # 1x1 conv branch
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, out_1x1, kernel_size=1, stride=1),
            nn.BatchNorm1d(out_1x1),
            nn.ReLU(inplace=True)
        )

        # 1x1 conv -> 3x3 conv branch
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, red_3x3, kernel_size=1, stride=1),
            nn.BatchNorm1d(red_3x3),
            nn.ReLU(inplace=True),
            nn.Conv1d(red_3x3, out_3x3, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(out_3x3),
            nn.ReLU(inplace=True)
        )

        # 1x1 conv -> 5x5 conv branch
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, red_5x5, kernel_size=1, stride=1),
            nn.BatchNorm1d(red_5x5),
            nn.ReLU(inplace=True),
            nn.Conv1d(red_5x5, out_5x5, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(out_5x5),
            nn.ReLU(inplace=True)
        )

        # MaxPool -> 1x1 conv branch
        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_pool, kernel_size=1, stride=1),
            nn.BatchNorm1d(out_pool),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Pass input through each branch
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out4 = self.branch4(x)
        # Concatenate outputs along the channel dimension (dim=1)
        outputs = torch.cat([out1, out2, out3, out4], dim=1)
        return outputs

class InceptionCNN(nn.Module):
    """
    Inception-inspired CNN for spectral data classification.
    """
    def __init__(self, num_classes, sequence_length):
        """
        Args:
            num_classes (int): Number of output classes.
            sequence_length (int): The length of the input spectral sequence.
        """
        super(InceptionCNN, self).__init__()
        self.sequence_length = sequence_length

        # Initial convolutional layers (Stem)
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3), # Reduce length L/2
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1) # Reduce length L/4
        )
        current_channels = 32

        # Inception Modules
        self.inception1 = InceptionModule(current_channels, out_1x1=32, red_3x3=24, out_3x3=32, red_5x5=8, out_5x5=16, out_pool=16)
        # Output channels = 32 + 32 + 16 + 16 = 96
        current_channels = 96

        self.inception2 = InceptionModule(current_channels, out_1x1=64, red_3x3=48, out_3x3=64, red_5x5=16, out_5x5=32, out_pool=32)
        # Output channels = 64 + 64 + 32 + 32 = 192
        current_channels = 192

        # To improve the inception model, there is a possibility of adding Max Pooling between Inception modules
        # self.pool = nn.MaxPool1d(kernel_size=2, stride=2) # Reduces length further

        # Global Average Pooling
        # Adapts to any input length, outputs (batch_size, channels, 1)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        # Classifier
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(current_channels, num_classes)


    def forward(self, x):
        # x shape: (batch_size, 1, sequence_length)
        x = self.stem(x)
        x = self.inception1(x)
        x = self.inception2(x)
        # x = self.pool(x) # Uncomment if adding pooling layer
        x = self.avgpool(x) # Shape: (batch_size, num_output_channels, 1)
        x = torch.flatten(x, 1) # Shape: (batch_size, num_output_channels)
        x = self.dropout(x)
        x = self.fc(x) # Shape: (batch_size, num_classes)
        return x