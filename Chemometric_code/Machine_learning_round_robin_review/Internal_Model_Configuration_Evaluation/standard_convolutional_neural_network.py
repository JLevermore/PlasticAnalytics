"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script defines a standard 5-layer 1D Convolutional Neural Network (StandardCNN) designed for spectral data classification. It employs a sequential architecture with increasing filter sizes and systematic max-pooling to progressively downsample input spectra, extracting robust hierarchical features for accurate chemical identification.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class StandardCNN(nn.Module):
    """
    A standard 5-layer 1D CNN with increasing filter sizes for spectral data.
    """
    def __init__(self, num_classes, sequence_length):
        """
        Args:
            num_classes (int): The number of output classes.
            sequence_length (int): The length of the input spectral sequence.
        """
        super(StandardCNN, self).__init__()
        self.sequence_length = sequence_length

        # Layer 1
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/2

        # Layer 2
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/4

        # Layer 3
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/8

        # Layer 4
        self.conv4 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/16

        # Layer 5
        self.conv5 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.relu5 = nn.ReLU()
        self.pool5 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/32

        # Calculate the flattened size after the final pooling layer
        flattened_size = 256 * (self.sequence_length // 32)
        if flattened_size == 0:
             raise ValueError(f"Sequence length {self.sequence_length} is too short for 5 pooling layers.")


        # Fully connected layers
        self.fc1 = nn.Linear(flattened_size, 512)
        self.relu6 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        # x shape: (batch_size, 1, sequence_length)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.pool4(self.relu4(self.conv4(x)))
        x = self.pool5(self.relu5(self.conv5(x)))

        # Flatten the output for the fully connected layer
        x = x.view(x.size(0), -1) 

        x = self.dropout(self.relu6(self.fc1(x)))
        x = self.fc2(x) 
        return x