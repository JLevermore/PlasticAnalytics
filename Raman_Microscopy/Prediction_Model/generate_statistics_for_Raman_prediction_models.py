"""
Author: Dr. Joseph M Levermore
Date: 10.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script calculates critical statistical parameters for Out-of-Distribution (OOD) detection by processing spectral embeddings from a pre-trained deep learning ensemble. It leverages PyTorch for GPU-accelerated computation of Principal Component Analysis (PCA), reducing high-dimensional feature vectors into a compact latent space . The script then computes class-specific centroids and a shared inverse covariance matrix, packaging these statistical descriptors into standard Scikit-Learn and NumPy formats to ensure cross-platform compatibility for downstream distance-based OOD scoring (e.g., Mahalanobis distance).

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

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

# Restart runtime (you'll need to manually restart after running this)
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
import json
import joblib
import warnings
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA as SklearnPCA 

warnings.filterwarnings('ignore')

# ============================================================================
#  DEEP LEARNING MODEL ARCHITECTURE
#  ============================================================================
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
    return models, scalers, device, config

def load_training_data(data_path):
    print(f"Loading training data from: {data_path}")
    try:
        df = pd.read_csv(data_path, sep=',')
        X = df.iloc[:, 2:].values.astype(np.float32)
        y = df.iloc[:, 1].values.astype(int)
        print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features.")
        return X, y
    except FileNotFoundError:
        print(f"❌ DATA FILE NOT FOUND at {data_path}.")
        return None, None

def generate_statistics():
    # --- Paths for RAMAN Model ---
    MODEL_DIR = "{user_directory}/RamanDatabase/run_20250813_181637/best_models"
    CONFIG_PATH = "{user_directory}/RamanDatabase/run_20250813_181637/ensemble_info.json"
    DATA_PATH = '{user_directory}/RamanDatabase/balanced_raman_dataset.txt'

    # Output Directory for the OOD stats
    OUTPUT_DIR = os.path.join(MODEL_DIR, "OOD_26_11_2025")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    NUM_CLASSES = 8
    BATCH_SIZE = 4096
    PCA_COMPONENTS = 212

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

    # 3. Get Embeddings for all Training Data (using BATCHING)
    print("Processing all training data to get embeddings...")
    all_fold_embeddings = []

    for fold in range(len(models)):
        print(f"  Processing Fold {fold+1}/{len(models)}...")
        model = models[fold]
        scaler = scalers[fold]

        X_scaled = scaler.transform(X_train)
        dataset = TensorDataset(torch.tensor(X_scaled, dtype=torch.float32))
        data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        fold_embeddings = []
        for (batch_X,) in data_loader:
            tensor_batch = batch_X.unsqueeze(1).to(device)
            with torch.no_grad():
                _, features = model(tensor_batch, return_features=True)
            fold_embeddings.append(features.detach().cpu().numpy())

        all_fold_embeddings.append(np.concatenate(fold_embeddings))

    # Average the embeddings across the ensemble
    embeddings_stack = np.stack(all_fold_embeddings)
    avg_embeddings_full = np.mean(embeddings_stack, axis=0) 
    all_labels = y_train
    print("...Full embedding extraction complete.")

    # 4. --- Perform PCA using PyTorch (GPU) ---
    print(f"Moving data to GPU for PyTorch PCA...")

    # Convert numpy array to PyTorch Tensor on GPU
    X_gpu = torch.tensor(avg_embeddings_full, device=device, dtype=torch.float32)

    # Sanitize (NaNs become 0)
    X_gpu = torch.nan_to_num(X_gpu, nan=0.0, posinf=0.0, neginf=0.0)

    n_samples, n_features = X_gpu.shape
    print(f"Data shape: {n_samples} samples, {n_features} features")

    # A. Calculate Mean
    print("Calculating mean...")
    mean_vector = torch.mean(X_gpu, dim=0)

    # B. Run PCA (SVD) on GPU
    print(f"Running torch.pca_lowrank with q={PCA_COMPONENTS}...")
    U, S, V = torch.pca_lowrank(X_gpu, q=PCA_COMPONENTS, center=True, niter=4)

    # C. Calculate Variance Metrics for Sklearn compatibility
    explained_variance = (S ** 2) / (n_samples - 1)
    total_variance = torch.var(X_gpu, dim=0, unbiased=True).sum()
    explained_variance_ratio = explained_variance / total_variance

    print(f"Total Variance Explained: {explained_variance_ratio.sum().item():.4f}")

    # 5. --- Pack into Sklearn Object for Windows Compatibility ---
    print("Packing GPU results into CPU Sklearn object...")

    # Initialize a standard Sklearn PCA object
    cpu_pca = SklearnPCA(n_components=PCA_COMPONENTS)

    # Manually populate the object attributes with the data calculated on GPU
    cpu_pca.components_ = V.t().cpu().numpy() 
    cpu_pca.mean_ = mean_vector.cpu().numpy()
    cpu_pca.singular_values_ = S.cpu().numpy()
    cpu_pca.explained_variance_ = explained_variance.cpu().numpy()
    cpu_pca.explained_variance_ratio_ = explained_variance_ratio.cpu().numpy()

    # Set metadata
    cpu_pca.n_components_ = PCA_COMPONENTS
    cpu_pca.n_samples_ = n_samples
    cpu_pca.n_features_ = n_features
    cpu_pca.n_features_in_ = n_features
    cpu_pca.noise_variance_ = 0.0 

    # 6. --- Calculate Transformed Data for Class Statistics ---
    X_centered = X_gpu - mean_vector
    embeddings_reduced_gpu = torch.matmul(X_centered, V) # Shape (N, 1601)

    # 7. --- Calculate Class Statistics (on GPU) ---
    print("Calculating class stats on GPU...")
    y_train_gpu = torch.tensor(all_labels, device=device)
    class_means_gpu = torch.zeros((NUM_CLASSES, PCA_COMPONENTS), device=device)

    for i in range(NUM_CLASSES):
        mask = (y_train_gpu == i)
        if mask.sum() > 0:
            class_means_gpu[i] = embeddings_reduced_gpu[mask].mean(dim=0)
        else:
            print(f"Warning: Class {i} has no samples.")

    # Calculate Shared Covariance Matrix
    print("Calculating covariance matrix...")
    # Center the reduced data
    embeddings_reduced_centered = embeddings_reduced_gpu - embeddings_reduced_gpu.mean(dim=0)
    cov_matrix_gpu = torch.matmul(embeddings_reduced_centered.t(), embeddings_reduced_centered) / (n_samples - 1)

    # Add epsilon for stability and invert
    epsilon = 1e-6
    stable_cov = cov_matrix_gpu + torch.eye(PCA_COMPONENTS, device=device) * epsilon
    inv_shared_cov_gpu = torch.inverse(stable_cov)

    # 8. Save the Files
    # Save PCA (Standard Sklearn Pickle - compatible with Windows!)
    pca_path = os.path.join(OUTPUT_DIR, "pca_transformer.pkl")
    joblib.dump(cpu_pca, pca_path)

    # Save Stats (Numpy arrays)
    means_path = os.path.join(OUTPUT_DIR, "class_means.npy")
    cov_path = os.path.join(OUTPUT_DIR, "inv_shared_cov.npy")

    np.save(means_path, class_means_gpu.cpu().numpy())
    np.save(cov_path, inv_shared_cov_gpu.cpu().numpy())

    print("Statistics generation complete.")

# --- Run the main function ---
if __name__ == "__main__":
    generate_statistics()