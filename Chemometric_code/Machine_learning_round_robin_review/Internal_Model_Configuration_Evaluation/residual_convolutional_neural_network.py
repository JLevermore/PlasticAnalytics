"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script defines a deep 1D Convolutional Neural Network (SpectralCNN) architecture engineered for spectral data classification. It leverages a stack of custom ResidualModule blocks with progressively increasing kernel sizes (3, 5, 7, 9) to capture hierarchical features across the spectrum, mitigating the vanishing gradient problem and enabling the effective training of deeper networks for complex chemical identification tasks.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ResidualModule, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        residual = x

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += residual
        out = F.relu(out)
        return out

class SpectralCNN(nn.Module):
    def __init__(self, num_classes):
        super(SpectralCNN, self).__init__()

        # Initial convolutional layer
        self.conv1 = nn.Conv1d(1,32, kernel_size=3, stride=1, padding=1)

        # Residual layers
        self.residual_layers = nn.ModuleList([
            ResidualModule(32, 32, kernel_size=3, stride=1, padding=1),
            ResidualModule(32, 32, kernel_size=5, stride=1, padding=2),
            ResidualModule(32, 32, kernel_size=7, stride=1, padding=3),
            ResidualModule(32, 32, kernel_size=9, stride=1, padding=4),
            ResidualModule(32, 32, kernel_size=3, stride=1, padding=1),
            ResidualModule(32, 32, kernel_size=5, stride=1, padding=2),
            ResidualModule(32, 32, kernel_size=7, stride=1, padding=3),
            ResidualModule(32, 32, kernel_size=9, stride=1, padding=4),
            ResidualModule(32, 32, kernel_size=3, stride=1, padding=1)
        ])

        # Max pooling layer
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # Fully connected layers
        self.fc1 = nn.Linear(64 * (1000 // 4), 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))

        # Applying residual layers
        for layer in self.residual_layers:
            x = layer(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Instantiate the model
num_classes = 19  # Adjust based on the number of chemical assignments
model = SpectralCNN(num_classes)

# Define your loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)