"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script generates the class statistics (means and covariance) needed for calculating Mahalanobis distance in the OOD inference script, using cuML for GPU acceleration. It loads the trained ensemble, runs ALL training data through it to get embeddings, performs PCA, and then calculates and saves the statistics.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
!pip install --extra-index-url=https://pypi.nvidia.com cudf-cu12 dask-cudf-cu12 cuml-cu12 raft-dask-cu12 pylibraft-cu12 --upgrade
# Remove any conflicting CuPy installations
!rm -rf /usr/local/lib/python3.*/dist-packages/cupy*
# Install compatible CuPy version
!pip install cupy-cuda12x

# First, let's make sure we have the latest pip
!pip install --upgrade pip
# Install RAPIDS libraries using the recommended approach for Google Colab
!pip install cudf-cu12 cuml-cu12 --extra-index-url=https://pypi.nvidia.com
# Install required dependencies
!pip install cuda-python
# Install CuPy with correct CUDA version (explicitly for CUDA 12.5)
!pip install cupy-cuda125
# Install a compatible cuda-bindings version
!pip install cuda-bindings==12.9.0
# Restart runtime (you'll need to manually restart after running this
# Check CUDA version
!nvcc --version

# Check cuML version
import cuml
print(cuml.__version__)

# Test if GPU is being used
import cupy as cp
# Corrected access to get_device_properties
print(cp.cuda.runtime.getDeviceProperties(0))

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

try:
    from cuml.decomposition import PCA
    import cupy as cp
    print("cuML & CuPy imported successfully. ")
except ImportError:
    print("cuML not found. Falling to scikit-learn (CPU).")
    from sklearn.decomposition import PCA
    from sklearn.covariance import EmpiricalCovariance
    cp = np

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
        print(f"DATA FILE NOT FOUND at {data_path}.")
        return None, None

def generate_statistics():
    # --- Paths for RAMAN Model ---
    MODEL_DIR = "/content/drive/MyDrive/FTIRDatabase/run_20251105_181411/best_models"
    CONFIG_PATH = "/content/drive/MyDrive/FTIRDatabase/run_20251105_181411/ensemble_info.json"
    DATA_PATH = '/content/drive/MyDrive/FTIRDatabase/Data/ATR_Balanced_Dataset.txt'

    NUM_CLASSES = 16
    BATCH_SIZE = 4096
    PCA_COMPONENTS = 1601

    # 1. Load Ensemble Models
    try:
        models, scalers, device, config = load_classification_ensemble(
            MODEL_DIR, CONFIG_PATH, NUM_CLASSES
        )
    except FileNotFoundError:
        print(f"ERROR: Could not find models in {MODEL_DIR}.")
        return

    # 2. Load Training Data
    X_train, y_train = load_training_data(DATA_PATH)
    if X_train is None:
        return

    print(f"Loaded {len(X_train)} training samples.")

    # 3. Get Embeddings for all Training Data (using BATCHING)
    print("Processing all training data to get embeddings (using batching)...")

    all_fold_embeddings = []

    for fold in range(len(models)):
        print(f"  Processing Fold {fold+1}/{len(models)}...")
        model = models[fold]
        scaler = scalers[fold]

        X_scaled = scaler.transform(X_train)

        dataset = TensorDataset(torch.tensor(X_scaled, dtype=torch.float32))
        # Use num_workers=2 for Colab
        data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        fold_embeddings = []
        for (batch_X,) in data_loader:
            tensor_batch = batch_X.unsqueeze(1).to(device)
            with torch.no_grad():
                _, features = model(tensor_batch, return_features=True)
            fold_embeddings.append(features.detach().cpu().numpy())

        all_fold_embeddings.append(np.concatenate(fold_embeddings))

    # Average the embeddings
    embeddings_stack = np.stack(all_fold_embeddings)
    avg_embeddings_full = np.mean(embeddings_stack, axis=0)
    all_labels = y_train

    print("...Full embedding extraction complete.")

    # 4. --- Sanitize, Convert to GPU, and Perform PCA ---
    print("Sanitizing data (checking for NaN/Inf)...")
    avg_embeddings_full = np.nan_to_num(avg_embeddings_full, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Converting data to CuPy (GPU) array...")
    # Move full embeddings to GPU
    avg_embeddings_full_gpu = cp.asarray(avg_embeddings_full.astype(np.float32))

    print(f"Fitting PCA for {PCA_COMPONENTS} components (using GPU)...")
    pca = PCA(n_components=PCA_COMPONENTS)
    pca.fit(avg_embeddings_full_gpu)

    # Transform to reduced dimension on GPU
    embeddings_reduced_gpu = pca.transform(avg_embeddings_full_gpu)

    print(f"Reduced embedding dimension: {embeddings_reduced_gpu.shape[1]}")
    print(f"Total variance explained: {pca.explained_variance_ratio_.sum():.4f}")

    # 5. Calculate Class Means (on GPU)
    print("Calculating class means on reduced data...")
    embedding_dim_reduced = embeddings_reduced_gpu.shape[1]
    class_means_gpu = cp.zeros((NUM_CLASSES, embedding_dim_reduced), dtype=cp.float32)
    all_labels_gpu = cp.asarray(all_labels) # Move labels to GPU

    for i in range(NUM_CLASSES):
        class_mask_gpu = (all_labels_gpu == i)
        if cp.sum(class_mask_gpu) > 0:
            class_means_gpu[i] = cp.mean(embeddings_reduced_gpu[class_mask_gpu], axis=0)
        else:
            print(f"  Warning: No training samples found for class {i}.")

    # 6. Calculate Shared Covariance (on GPU)
    print("Calculating shared covariance matrix on reduced data...")
    print("Calculating covariance matrix directly...")
    n_samples = embeddings_reduced_gpu.shape[0]
    # Center the data (subtract mean from each feature)
    centered_data = embeddings_reduced_gpu - cp.mean(embeddings_reduced_gpu, axis=0)
    # Calculate covariance matrix
    cov_matrix_gpu = cp.matmul(centered_data.T, centered_data) / (n_samples - 1)
    # Add small value to diagonal for numerical stability
    stable_cov_gpu = cov_matrix_gpu + (cp.eye(embedding_dim_reduced) * 1e-6)
    inv_shared_cov_gpu = cp.linalg.inv(stable_cov_gpu) 
    
    # 8. Save the Files
    os.makedirs(MODEL_DIR, exist_ok=True)

    # --- Save the PCA transformer (as a cuML object) ---
    pca_path = os.path.join(MODEL_DIR, "pca_transformer.pkl")
    joblib.dump(pca, pca_path)
    print(f"Saved cuML PCA transformer to: {pca_path}")

    # --- Save the stats (as numpy arrays) ---
    means_path = os.path.join(MODEL_DIR, "class_means.npy")
    cov_path = os.path.join(MODEL_DIR, "inv_shared_cov.npy")

    # Convert back to numpy for saving
    np.save(means_path, cp.asnumpy(class_means_gpu))
    print(f" Saved class means (PCA-reduced) to: {means_path}")

    np.save(cov_path, cp.asnumpy(inv_shared_cov_gpu))
    print(f"Saved inverted covariance (PCA-reduced) to: {cov_path}")

    print("Statistics generation complete. You can now run your inference script.")

if __name__ == "__main__":
    generate_statistics()