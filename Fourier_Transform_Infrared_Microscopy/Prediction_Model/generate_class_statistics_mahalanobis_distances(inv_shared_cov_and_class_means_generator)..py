"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script conducts a comprehensive Principal Component Analysis (PCA) on spectral data embeddings extracted from a pre-trained Squeeze-and-Excitation ResNet ensemble. It leverages GPU acceleration via cuml to efficiently process large-scale datasets, determining the optimal number of components required to retain 95% and 99% of the variance, and visualises the results through a cumulative explained variance "elbow plot" to guide dimensionality reduction decisions for downstream tasks.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

from google.colab import drive
import os
if not os.path.exists("/content/drive"):
    print("Mounting Google Drive...")
    drive.mount('/content/drive')
else:
    print("Google Drive already mounted.")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import glob
import json
import joblib
import warnings
from pathlib import Path
from typing import List, Dict, Tuple
from torch.utils.data import DataLoader, TensorDataset

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(channel // reduction, 1), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(channel // reduction, 1), channel, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class ImprovedResidualModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dropout_rate=0.2):
        super(ImprovedResidualModule, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout_rate)
        self.se_block = SEBlock(out_channels)
        self.match_channels = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
    def forward(self, x):
        residual = x if self.match_channels is None else self.match_channels(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.se_block(out)
        out += residual
        out = F.relu(out)
        return out

class OptimizedSpectralCNN(nn.Module):
    def __init__(self, num_classes, config):
        super(OptimizedSpectralCNN, self).__init__()
        self.config = config
        self.conv1 = nn.Conv1d(1, config['initial_channels'], kernel_size=config['initial_kernel'], stride=1, padding=config['initial_kernel']//2)
        self.bn1 = nn.BatchNorm1d(config['initial_channels'])
        self.residual_layers = nn.ModuleList()
        in_channels = config['initial_channels']
        for i in range(config['num_residual_blocks']):
            out_channels = config['channels_progression'][min(i, len(config['channels_progression'])-1)]
            kernel_size = config['kernel_sizes'][i % len(config['kernel_sizes'])]
            self.residual_layers.append(ImprovedResidualModule(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size//2, dropout_rate=config['dropout_rate']))
            in_channels = out_channels
        self.pool = nn.MaxPool1d(kernel_size=config['pool_size'], stride=config['pool_size'])
        self.feature_size = self._get_conv_output_size(config['input_length'])
        fc_layers = []
        prev_size = self.feature_size
        for i, fc_size in enumerate(config['fc_layers']):
            fc_layers.append(nn.Linear(prev_size, fc_size))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(config['dropout_rate']))
            prev_size = fc_size
        fc_layers.append(nn.Linear(prev_size, num_classes))
        self.fc_layers = nn.Sequential(*fc_layers)
    def _get_conv_output_size(self, input_length):
        length = input_length // self.config['pool_size']
        final_channels = self.config['channels_progression'][-1]
        return length * final_channels
    def forward(self, x, return_features=False):
        x = F.relu(self.bn1(self.conv1(x)))
        for layer in self.residual_layers:
            x = layer(x)
        x = self.pool(x)
        features = x.view(x.size(0), -1)
        output = self.fc_layers(features)
        if return_features:
            return output, features
        return output

def load_classification_ensemble(model_dir, config_path, num_classes, num_folds=5):
    with open(config_path, 'r') as f:
        config = json.load(f)['model_config']['model_config']
    models, scalers = [], []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    for i in range(1, num_folds + 1):
        model = OptimizedSpectralCNN(num_classes, config)
        model.load_state_dict(torch.load(os.path.join(model_dir, f"model_fold_{i}.pth"), map_location=device))
        model.to(device).eval()
        models.append(model)
        scalers.append(joblib.load(os.path.join(model_dir, f"scaler_fold_{i}.joblib")))
    print(f'Loaded SE-ResNet ensemble of {num_folds} models.')
    return models, scalers, device, config

def load_training_data(data_path):
    print(f"Loading training data from: {data_path}")
    try:
        df = pd.read_csv(data_path, sep='\t')
        X = df.iloc[:, 2:].values.astype(np.float32)
        y = df.iloc[:, 1].values.astype(int)
        print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features.")
        return X, y
    except FileNotFoundError:
        print(f"❌ DATA FILE NOT FOUND at {data_path}.")
        return None, None

def find_optimal_pca_components():
    MODEL_DIR = "/content/drive/MyDrive/FTIRDatabase/run_20251105_181411/best_models"
    CONFIG_PATH = "/content/drive/MyDrive/FTIRDatabase/run_20251105_181411/ensemble_info.json"
    DATA_PATH = '/content/drive/MyDrive/FTIRDatabase/Data/ATR_Balanced_Dataset.txt'
    NUM_CLASSES = 16
    BATCH_SIZE = 4096 
    N_COMPONENTS_TO_TEST = 1000

    try:
        models, scalers, device, config = load_classification_ensemble(
            MODEL_DIR, CONFIG_PATH, NUM_CLASSES
        )
    except FileNotFoundError:
        print(f"❌ ERROR: Could not find models in {MODEL_DIR}.")
        return

    # 2. Load Training Data
    X_train, y_train = load_training_data(DATA_PATH)
    if X_train is None:
        return

    # 3. Get Full Embeddings (using BATCHING)
    print("Processing all training data to get embeddings (using batching)...")
    all_fold_embeddings = []
    for fold in range(len(models)):
        print(f"  Processing Fold {fold+1}/{len(models)}...")
        model = models[fold]
        scaler = scalers[fold]
        X_scaled = scaler.transform(X_train)
        dataset = TensorDataset(torch.tensor(X_scaled, dtype=torch.float32))
        # Using more workers to help the GPU inference
        data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        fold_embeddings = []
        for (batch_X,) in data_loader:
            tensor_batch = batch_X.unsqueeze(1).to(device)
            with torch.no_grad():
                _, features = model(tensor_batch, return_features=True)
            fold_embeddings.append(features.detach().cpu().numpy())

        all_fold_embeddings.append(np.concatenate(fold_embeddings))

    embeddings_stack = np.stack(all_fold_embeddings)
    avg_embeddings_full = np.mean(embeddings_stack, axis=0)

    n_samples, n_features = avg_embeddings_full.shape
    print(f"Embeddings created with shape: (Samples: {n_samples}, Features: {n_features})")

    # calculate the *maximum valid* number of components
    n_components_to_fit = min(N_COMPONENTS_TO_TEST, n_samples, n_features)

    if n_components_to_fit < N_COMPONENTS_TO_TEST:
        print(f"Warning: N_COMPONENTS_TO_TEST ({N_COMPONENTS_TO_TEST}) was too high.")

    print(f"Fitting PCA with {n_components_to_fit} components (using CPU)...")

    # Ensure data is float32, as cuML preferred in this format
    avg_embeddings_full = avg_embeddings_full.astype(np.float32)

    pca = PCA(n_components=n_components_to_fit)
    pca.fit(avg_embeddings_full)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

    # 5. --- Find key variance thresholds ---
    try:
        components_95 = np.argmax(cumulative_variance >= 0.95) + 1
        components_99 = np.argmax(cumulative_variance >= 0.99) + 1
        print("\n" + "="*50)
        print("PCA ANALYSIS COMPLETE")
        print(f"Components for 95% variance: {components_95}")
        print(f"Components for 99% variance: {components_99}")
        print("="*50 + "\n")
    except Exception as e:
        print(f"Could not calculate variance thresholds: {e}")
        components_95 = 256
        components_99 = 512

    # 6. --- Plot the Elbow Curve ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, n_components_to_fit + 1), cumulative_variance, marker='.', markersize=1, linestyle='-')

    # Plot 95% line
    plt.axhline(y=0.95, color='red', linestyle='--', label='95% Variance')
    plt.axvline(x=components_95, color='red', linestyle='--', label=f'95% = {components_95} components')

    # Plot 99% line
    plt.axhline(y=0.99, color='green', linestyle='--', label='99% Variance')
    plt.axvline(x=components_99, color='green', linestyle='--', label=f'99% = {components_99} components')

    plt.title('PCA Cumulative Explained Variance ("Elbow Plot")')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.legend()
    plt.grid(True)
    plt.ylim(0.0, 1.05)
    plt.xlim(0, n_components_to_fit)
    plt.show()

# --- Run the main function ---
if __name__ == "__main__":
    find_optimal_pca_components()