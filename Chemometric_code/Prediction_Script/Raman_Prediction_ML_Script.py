
"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script executes a comprehensive comparative inference workflow for unknown spectral data (Raman) by orchestrating a diverse ensemble of pre-trained deep learning models—including Optimized Spectral CNNs, ResNet-Inception, and CoordConv architectures—alongside a robust Out-of-Distribution (OOD) detection framework. It integrates Pearson Correlation Coefficient (PCC) matching with a Random Forest-based uncertainty assessment to categorise samples as 'Accept', 'Marginal Accept', or 'Reject', subsequently generating ensemble predictions for accepted spectra while logging detailed decision metrics and ground truth comparisons for rigorous performance evaluation.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import os
import warnings
import json
import glob
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from tqdm.notebook import tqdm

import re
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_curve, auc, classification_report

# --- Ignore Warnings ---
warnings.filterwarnings('ignore')

try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("Google Drive mounted successfully.")
except ImportError:
    print("Not in a Colab environment. Ensure your data is accessible locally.")

# --- Configure Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("GPU not available. Using CPU.")

print("Setup complete. Libraries imported.")


# DEEP LEARNING MODEL ARCHITECTURES
class CoordConv1d(nn.Module):
    """CoordConv layer that adds coordinate information to the input."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(CoordConv1d, self).__init__()
        self.conv = nn.Conv1d(in_channels + 1, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        batch_size, channels, length = x.shape
        # Create coordinate channel with range [-1, 1]
        coord_channel = torch.linspace(-1, 1, length, device=x.device, dtype=x.dtype)
        coord_channel = coord_channel.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
        # Concatenate coordinate channel with input
        x_with_coords = torch.cat([x, coord_channel], dim=1)
        return self.conv(x_with_coords)

class InceptionBlock1d(nn.Module):
    """1D Inception block with four parallel branches."""
    def __init__(self, in_channels, out_channels_per_branch=8):
        super(InceptionBlock1d, self).__init__()
        # Branch 1: 1x1 conv
        self.branch1 = nn.Conv1d(in_channels, out_channels_per_branch, kernel_size=1, stride=1, padding=0)
        # Branch 2: 3x1 conv with padding
        self.branch2 = nn.Conv1d(in_channels, out_channels_per_branch, kernel_size=3, stride=1, padding=1)
        # Branch 3: 5x1 conv with padding
        self.branch3 = nn.Conv1d(in_channels, out_channels_per_branch, kernel_size=5, stride=1, padding=2)
        # Branch 4: maxpool + 1x1 conv
        self.branch4_pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.branch4_conv = nn.Conv1d(in_channels, out_channels_per_branch, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        # Execute all four branches
        branch1_out = self.branch1(x)
        branch2_out = self.branch2(x)
        branch3_out = self.branch3(x)
        branch4_out = self.branch4_conv(self.branch4_pool(x))
        # Concatenate along channel dimension
        return torch.cat([branch1_out, branch2_out, branch3_out, branch4_out], dim=1)

class ResNetInceptionNet(nn.Module):
    """ResNet-Inception Net model for Raman spectroscopy."""
    def __init__(self, num_classes, input_length):
        super(ResNetInceptionNet, self).__init__()
        self.conv1 = nn.Conv1d(1, 8, kernel_size=10, stride=2, padding=0)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv1d(8, 16, kernel_size=10, stride=2, padding=0)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.inception = InceptionBlock1d(16, out_channels_per_branch=8)
        self.fc1 = nn.Linear(32, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)
        self.skip_conv = nn.Conv1d(1, 32, kernel_size=1, stride=1, padding=0)
        self.main_pool = nn.AdaptiveAvgPool1d(1)
        self.skip_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        skip_input = x
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.inception(x)
        x = self.main_pool(x)
        x = x.view(x.size(0), -1)
        skip = self.skip_conv(skip_input)
        skip = self.skip_pool(skip)
        skip = skip.view(skip.size(0), -1)
        combined = x + skip
        combined = F.relu(self.fc1(combined))
        combined = self.dropout(combined)
        combined = self.fc2(combined)
        return combined

class CoordConvInceptionNet(nn.Module):
    """CoordConv-Inception Net model for FTIR spectroscopy."""
    def __init__(self, num_classes, input_length):
        super(CoordConvInceptionNet, self).__init__()
        self.coordconv1 = CoordConv1d(1, 8, kernel_size=10, stride=2, padding=0)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.coordconv2 = CoordConv1d(8, 16, kernel_size=10, stride=2, padding=0)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.inception = InceptionBlock1d(16, out_channels_per_branch=8)
        self.feature_size = self._get_conv_output_size(input_length)
        self.fc1 = nn.Linear(self.feature_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)

    def _get_conv_output_size(self, input_length):
        x = torch.zeros(1, 1, input_length)
        x = F.relu(self.coordconv1(x))
        x = self.pool1(x)
        x = F.relu(self.coordconv2(x))
        x = self.pool2(x)
        x = self.inception(x)
        return x.view(1, -1).size(1)

    def forward(self, x):
        x = F.relu(self.coordconv1(x))
        x = self.pool1(x)
        x = F.relu(self.coordconv2(x))
        x = self.pool2(x)
        x = self.inception(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# --------------------------------------------------------------------------------
# Model Architecture from 'huang is here'
# --------------------------------------------------------------------------------
class SEBlock_Huang(nn.Module):
    """Squeeze-and-Excitation Block from Huang et al. model."""
    def __init__(self, in_channels, reduction_ratio=16):
        super(SEBlock_Huang, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size, channels, _ = x.shape
        y = self.squeeze(x).view(batch_size, channels)
        y = self.excitation(y).view(batch_size, channels, 1)
        return x * y.expand_as(x)

class ImprovedResBlock(nn.Module):
    """Improved Residual Block with Pre-Activation and SE Block."""
    def __init__(self, in_channels, out_channels, stride=1):
        super(ImprovedResBlock, self).__init__()
        self.main_path = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        )
        self.se = SEBlock_Huang(out_channels) 
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = self.main_path(x)
        out = self.se(out)
        out += self.shortcut(x)
        return out

class SE_Improved_ResNet18(nn.Module):
    """Full SE + Improved ResNet18 model architecture."""
    def __init__(self, num_classes, num_blocks=[2, 2, 2, 2]):
        super(SE_Improved_ResNet18, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.stage1 = self._make_stage(ImprovedResBlock, 64, num_blocks[0], stride=1)
        self.stage2 = self._make_stage(ImprovedResBlock, 128, num_blocks[1], stride=2)
        self.stage3 = self._make_stage(ImprovedResBlock, 256, num_blocks[2], stride=2)
        self.stage4 = self._make_stage(ImprovedResBlock, 512, num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(512, num_classes)

    def _make_stage(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

# --------------------------------------------------------------------------------
# Model Architecture from 'Qin models' (Qin et al. 2024 1D-CNN)
# --------------------------------------------------------------------------------

class Qin2024_1DCNN(nn.Module):
    """1D-CNN from Qin et al., Spectrochimica Acta Part A (2024)."""
    def __init__(self, num_classes, input_size):
        super(Qin2024_1DCNN, self).__init__()
        self.convolutional_layers = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.fc_layers = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.convolutional_layers(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc_layers(x)
        return x

# --------------------------------------------------------------------------------
# Models from 'Cooman models' (Chemical Physics Letters, 2022)
# --------------------------------------------------------------------------------
class CPL_CompoundMixturesNN(nn.Module):
    """Neural Network for Compound Mixtures Classification (Cooman et al., 2022)"""
    def __init__(self, input_size, num_classes):
        super(CPL_CompoundMixturesNN, self).__init__()
        self.layer1 = nn.Linear(input_size, 304)
        self.dropout1 = nn.Dropout(0.1)
        self.layer2 = nn.Linear(304, 76)
        self.dropout2 = nn.Dropout(0.1)
        self.layer3 = nn.Linear(76, 152)
        self.dropout3 = nn.Dropout(0.1)
        self.layer4 = nn.Linear(152, 76)
        self.dropout4 = nn.Dropout(0.1)
        self.output = nn.Linear(76, num_classes)

    def forward(self, x):
        if x.dim() > 2:
             x = x.view(x.size(0), -1)
        x = F.relu(self.layer1(x))
        x = self.dropout1(x)
        x = F.relu(self.layer2(x))
        x = self.dropout2(x)
        x = F.relu(self.layer3(x))
        x = self.dropout3(x)
        x = F.relu(self.layer4(x))
        x = self.dropout4(x)
        x = self.output(x)
        return x

class CPL_CompoundClassNN(nn.Module):
    """Neural Network for Compound Class Classification (Cooman et al., 2022)"""
    def __init__(self, input_size, num_classes):
        super(CPL_CompoundClassNN, self).__init__()
        self.layer1 = nn.Linear(input_size, 228)
        self.dropout1 = nn.Dropout(0.1)
        self.layer2 = nn.Linear(228, 57)
        self.dropout2 = nn.Dropout(0.1)
        self.layer3 = nn.Linear(57, 114)
        self.dropout3 = nn.Dropout(0.1)
        self.output = nn.Linear(114, num_classes)

    def forward(self, x):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        x = F.relu(self.layer1(x))
        x = self.dropout1(x)
        x = F.relu(self.layer2(x))
        x = self.dropout2(x)
        x = F.relu(self.layer3(x))
        x = self.dropout3(x)
        x = self.output(x)
        return x

# --------------------------------------------------------------------------------
# Our custom Model Architecture
# --------------------------------------------------------------------------------

class SEBlock_Optimized(nn.Module):
    """Squeeze-and-Excitation Block from your OptimizedSpectralCNN."""
    def __init__(self, channel, reduction=16):
        super(SEBlock_Optimized, self).__init__()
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
    """Improved Residual Module from your OptimizedSpectralCNN."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dropout_rate=0.2):
        super(ImprovedResidualModule, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout_rate)
        self.se_block = SEBlock_Optimized(out_channels)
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
    """Your custom Optimized Spectral CNN with residual connections and SE blocks."""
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

print("All deep learning model architectures are defined and ready for comparison.")

# ================================================================================
# Definition of class mapping and machine learning models location
# ================================================================================

BASE_PATH = "/content/drive/MyDrive/"
INSTRUMENT_TYPE = 'Raman'
DATABASE_PATH = os.path.join(BASE_PATH, f"{INSTRUMENT_TYPE}Database")

# --- Define class mappings and get num_classes ---
CLASS_MAPPING_CONFIG = {
    'Raman': {
        'num_classes': 8,
        'mapping': {
            'ABS': ['acrylonitrile butadiene styrene'], 'PA': ['polyamide', 'nylon'], 'PAN': ['polyacrylonitrile'],
            'PE': ['polyethylene'], 'PET': ['polyethylene terephthalate', 'polyester'], 'PP': ['polypropylene'],
            'PS': ['polystyrene'], 'PVC': ['polyvinyl chloride', 'polyvinylchloride']
        }
    },
    'FTIR': {
        'num_classes': 15,
        'mapping': {
            'PA': ['polyamide', 'nylon'], 'PE': ['polyethylene'], 'PET': ['polyethylene terephthalate', 'polyester'],
            'PP': ['polypropylene'], 'PS': ['polystyrene'], 'PVC': ['polyvinyl chloride', 'polyvinylchloride'],
            'Polybutylene terephthalate': ['polybutylene terephthalate'], 'Polychloroprene': ['polychloroprene'],
            'Polybutadiene acrylonitrile': ['polybutadiene acrylonitrile'], 'Styrene acrylonitrile': ['styrene acrylonitrile'],
            'PC': ['polycarbonate'], 'Polylactic acid': ['polylactic acid'], 'PMMA': ['polymethyl methacrylate'],
            'Ethylene propylene': ['ethylene propylene'], 'PU': ['polyurethane']
        }
    }
}

ACTIVE_CLASS_MAPPING = CLASS_MAPPING_CONFIG[INSTRUMENT_TYPE]
NUM_CLASSES = ACTIVE_CLASS_MAPPING['num_classes']
CLASS_LABELS = list(ACTIVE_CLASS_MAPPING['mapping'].keys())

# Central Model Registry
# This dictionary will drive the entire comparison, making the code clean and scalable.
MODEL_REGISTRY = {
    "OptimizedSpectralCNN": {
        "path": f"{DATABASE_PATH}/run_20250813_181637/best_models",
        "config_path": f"{DATABASE_PATH}/run_20250813_181637/ensemble_info.json",
        "model_class": OptimizedSpectralCNN,
        "is_primary_ood_model": True 
    },
    "SE_Improved_ResNet18": {
        "path": f"{DATABASE_PATH}/SE_Improved_ResNet18_20250821_074612/SE_Improved_ResNet18/models",
        "model_class": SE_Improved_ResNet18,
    },
    "Qin2024_1DCNN": {
        "path": f"{DATABASE_PATH}/Qin2024_1DCNN_20250820_212721/Qin2024_1DCNN/models",
        "model_class": Qin2024_1DCNN,
    },
    "CPL_CompoundClass": {
        "path": f"{DATABASE_PATH}/cpl_neural_networks_20250820_210049/CPL_CompoundClass/models",
        "model_class": CPL_CompoundClassNN,
    },
    "CPL_CompoundMixtures": {
        "path": f"{DATABASE_PATH}/cpl_neural_networks_20250820_210049/CPL_CompoundMixtures/models",
        "model_class": CPL_CompoundMixturesNN,
    },
    "ResNetInceptionNet": {
        "path": f"{DATABASE_PATH}/ResNet_Inception_comparison_models_20250820_200955/models", 
        "model_class": ResNetInceptionNet
    },
}

# --- Other file paths ---
PATHS = {
    "OOD_MODEL_DIR": f"{DATABASE_PATH}/OOD",
    "UNSEEN_DATA_CSV": f"{DATABASE_PATH}/unseen_dataset/processed_spectra/raman_processed_spectra_combined.csv",
    "REFERENCE_LIBRARY_PATHS": {
        "532": f"{DATABASE_PATH}/OOD/libraries/Raman Microscopy_532_plastic_library.txt",
        "633": f"{DATABASE_PATH}/OOD/libraries/Raman Microscopy_633_plastic_library.txt",
        "785": f"{DATABASE_PATH}/OOD/libraries/Raman Microscopy_785_plastic_library.txt",
    } if INSTRUMENT_TYPE == "Raman" else {
        "ATR": f"{DATABASE_PATH}/OOD/libraries/atr_plastic_library.txt"
    },
    "OUTPUT_CSV": f"{DATABASE_PATH}/ml_comparative_analysis/ml_comparative_analysis_results_{INSTRUMENT_TYPE}.csv"
}

# Create output directory if it doesn't exist
os.makedirs(os.path.dirname(PATHS["OUTPUT_CSV"]), exist_ok=True)

print(f"Configuration set for: {INSTRUMENT_TYPE} with {NUM_CLASSES} classes.")
print(f"Comparing {len(MODEL_REGISTRY)} models.")

# ================================================================================
# HELPER AND CALCULATION FUNCTIONS
# ================================================================================

# --- Loading Functions ---
def load_ood_model(model_dir):
    """Loads the OOD Random Forest model, its scaler, and configuration file."""
    print("\n--- Loading OOD Framework ---")
    try:
        with open(os.path.join(model_dir, 'latest_ood_model.json'), 'r') as f:
            paths = json.load(f)
        ood_model = joblib.load(paths['latest_model'])
        ood_scaler = joblib.load(paths['latest_scaler'])
        with open(paths['latest_config'], 'r') as f:
            ood_config = json.load(f)
        print("Loaded OOD Random Forest model and associated files.")
        return ood_model, ood_scaler, ood_config
    except Exception as e:
        print(f"Could not load OOD model. Error: {e}")
        return None, None, None


def load_all_reference_libraries(library_paths):
    """Loads all specified reference libraries from text files."""
    libraries = {}
    print("\n--- Loading All Reference Libraries ---")
    for key, path in library_paths.items():
        print(f"  -> Loading '{key}' library from: {os.path.basename(path)}")
        try:
            df = pd.read_csv(path, sep='\t', header=0)
            # Transposing so that rows are spectra and columns are wavenumbers
            spectra = df.iloc[:, 1:].to_numpy().T
            names = [name.strip() for name in df.columns[1:]]
            libraries[key] = (spectra, names)
            print(f"Successfully loaded {len(names)} spectra.")
        except Exception as e:
            print(f"Could not load library for key '{key}'. Error: {e}")
    print("All available libraries loaded.")
    return libraries


# --- Ground Truth and Data Handling ---
def get_ground_truth_from_filename(filename, class_mapping):
    """Extracts ground truth material name, standardized class, and OOD status from filename."""
    material_name = "Unknown"
    # Regex to find a material name between the instrument type and the laser/mode
    match = re.search(r'(Microscopy|Spectroscopy)_([a-zA-Z0-9\s\(\)-.,_]+)_(532|633|785|ATR)', filename)
    if match:
        material_name = match.group(2).replace('_', ' ').strip()

    is_id = any(term in material_name.lower() for terms in class_mapping.values() for term in terms)
    ood_status = 1 if is_id else 0

    # Map to standardised class name if it's an In-Distribution (ID) material
    standard_class_name = "OOD"
    if is_id:
        for standard_name, search_terms in class_mapping.items():
            if any(term in material_name.lower() for term in search_terms):
                standard_class_name = standard_name
                break

    return material_name, standard_class_name, ood_status


# ================================================================================
# HELPER AND CALCULATION FUNCTIONS 
# ================================================================================
# --- Loading Functions ---
def load_ood_model(model_dir):
    """Loads the OOD Random Forest model, its scaler, and configuration file."""
    print("\n--- Loading OOD Framework ---")
    try:
        with open(os.path.join(model_dir, 'latest_ood_model.json'), 'r') as f:
            paths = json.load(f)
        ood_model = joblib.load(paths['latest_model'])
        ood_scaler = joblib.load(paths['latest_scaler'])
        with open(paths['latest_config'], 'r') as f:
            ood_config = json.load(f)
        print("Loaded OOD Random Forest model and associated files.")
        return ood_model, ood_scaler, ood_config
    except Exception as e:
        print(f"Could not load OOD model. Error: {e}")
        return None, None, None


def load_all_reference_libraries(library_paths):
    """Loads all specified reference libraries from text files."""
    libraries = {}
    print("\n--- Loading All Reference Libraries ---")
    for key, path in library_paths.items():
        print(f"  -> Loading '{key}' library from: {os.path.basename(path)}")
        try:
            df = pd.read_csv(path, sep='\t', header=0)
            # Transpose so that rows are spectra and columns are wavenumbers
            spectra = df.iloc[:, 1:].to_numpy().T
            names = [name.strip() for name in df.columns[1:]]
            libraries[key] = (spectra, names)
            print(f"Successfully loaded {len(names)} spectra.")
        except Exception as e:
            print(f"Could not load library for key '{key}'. Error: {e}")
    print("All available libraries loaded.")
    return libraries


# --- Ground Truth and Data Handling ---
def get_ground_truth_from_filename(filename, class_mapping):
    """Extracts ground truth material name, standardized class, and OOD status from filename."""
    material_name = "Unknown"
    # Regex to find a material name between the instrument type and the laser/mode
    match = re.search(r'(Microscopy|Spectroscopy)_([a-zA-Z0-9\s\(\)-.,_]+)_(532|633|785|ATR)', filename)
    if match:
        material_name = match.group(2).replace('_', ' ').strip()

    is_id = any(term in material_name.lower() for terms in class_mapping.values() for term in terms)
    ood_status = 1 if is_id else 0

    # Map to standardised class name if it's an In-Distribution (ID) material
    standard_class_name = "OOD"
    if is_id:
        for standard_name, search_terms in class_mapping.items():
            if any(term in material_name.lower() for term in search_terms):
                standard_class_name = standard_name
                break

    return material_name, standard_class_name, ood_status


# --- Updated PCC Functions with Wavelength Support ---
def get_wavelength_specific_library_key(excitation_wavelength):
    """
    Maps excitation wavelength to the corresponding library key.
    """
    # Convert to string and extract numeric part if needed
    wavelength_str = str(excitation_wavelength).strip()

    # Handle different wavelength formats
    if wavelength_str in ['532', '532.0', '532nm']:
        return '532'
    elif wavelength_str in ['633', '633.0', '633nm']:
        return '633'
    elif wavelength_str in ['785', '785.0', '785nm']:
        return '785'
    elif wavelength_str in ['ATR', 'atr']:
        return 'ATR'
    else:
        # Default fallback - try to find the closest match
        try:
            wavelength_num = float(wavelength_str.replace('nm', ''))
            if abs(wavelength_num - 532) < 50:
                return '532'
            elif abs(wavelength_num - 633) < 50:
                return '633'
            elif abs(wavelength_num - 785) < 50:
                return '785'
            else:
                print(f"Unknown wavelength {wavelength_str}, defaulting to 532nm library")
                return '532'
        except ValueError:
            print(f"Could not parse wavelength {wavelength_str}, defaulting to 532nm library")
            return '532'


def get_best_pcc_for_wavelength(spectrum, excitation_wavelength, all_libraries):
    """
    Finds the best Pearson Correlation match for a spectrum using the appropriate
    wavelength-specific library, then falls back to all libraries if needed.
    """
    spectrum_1d = spectrum.flatten()

    # First try the wavelength-specific library
    library_key = get_wavelength_specific_library_key(excitation_wavelength)

    if library_key in all_libraries:
        lib_spectra, lib_names = all_libraries[library_key]
        best_corr, best_match_name = _calculate_best_pcc_in_library(spectrum_1d, lib_spectra, lib_names)
        primary_library_source = library_key

        print(f"  -> Using {library_key}nm library for wavelength {excitation_wavelength}")
    else:
        # If specific library not available, use the first available library
        library_key = list(all_libraries.keys())[0]
        lib_spectra, lib_names = all_libraries[library_key]
        best_corr, best_match_name = _calculate_best_pcc_in_library(spectrum_1d, lib_spectra, lib_names)
        primary_library_source = f"{library_key} (fallback)"

        print(f"  -> Library for {excitation_wavelength} not found, using {library_key} as fallback")

    overall_best_corr = best_corr
    overall_best_match_name = best_match_name
    best_library_source = primary_library_source

    # Check other libraries for potentially better matches
    for other_key, (other_spectra, other_names) in all_libraries.items():
        if other_key != library_key:  # Skip the primary library already checked
            other_corr, other_match = _calculate_best_pcc_in_library(spectrum_1d, other_spectra, other_names)
            if other_corr > overall_best_corr:
                overall_best_corr = other_corr
                overall_best_match_name = other_match
                best_library_source = f"{other_key} (cross-match)"

    return overall_best_corr, overall_best_match_name, best_library_source

def _calculate_best_pcc_in_library(spectrum_1d, lib_spectra, lib_names):
    """
    Helper function to calculate the best PCC match within a single library.
    """
    best_corr = -1.0
    best_match_name = "No Match"
    # Resample the input spectrum if its length doesn't match the library's
    if spectrum_1d.shape[0] != lib_spectra.shape[1]:
        x_old = np.linspace(0, 1, spectrum_1d.shape[0])
        x_new = np.linspace(0, 1, lib_spectra.shape[1])
        spectrum_resampled = np.interp(x_new, x_old, spectrum_1d)
    else:
        spectrum_resampled = spectrum_1d

    # Calculate Pearson correlation against each spectrum in the library
    for i, ref_spectrum in enumerate(lib_spectra):
        # Check for non-zero standard deviation to avoid errors
        if np.std(ref_spectrum) > 1e-6 and np.std(spectrum_resampled) > 1e-6:
            correlation, _ = pearsonr(spectrum_resampled, ref_spectrum)
            if not np.isnan(correlation) and correlation > best_corr:
                best_corr = correlation
                best_match_name = lib_names[i]

    return best_corr, best_match_name

def get_pcc_based_prediction(best_match_name, class_mapping):
    """
    Generates a PCC-based prediction by mapping the best spectral match
    to a known polymer class.
    """
    if not best_match_name or best_match_name == "No Match":
        return "Unknown", 0.0

    # Search for the best match in the class mapping
    best_match_lower = best_match_name.lower().replace('_', ' ')

    for standard_name, search_terms in class_mapping.items():
        if any(term in best_match_lower for term in search_terms):
            return standard_name, 1.0  # High confidence since it's a direct match

    # If no direct match found, return the raw match name
    return f"PCC_Match: {best_match_name}", 0.5  # Lower confidence for unknown matches

# --- Prediction and OOD Calculation Functions ---
def get_best_pcc_across_all_libraries(spectrum, all_libraries):
    """Finds the absolute best Pearson Correlation match for a spectrum against all loaded libraries."""
    overall_best_corr = -1.0
    overall_best_match_name = "No Match"
    best_library_source = "N/A"

    for lib_key, (lib_spectra, lib_names) in all_libraries.items():
        # Ensure the input spectrum is a 1D array for calculations
        spectrum_1d = spectrum.flatten()

        # Resample the input spectrum if its length doesn't match the library's
        if spectrum_1d.shape[0] != lib_spectra.shape[1]:
            x_old = np.linspace(0, 1, spectrum_1d.shape[0])
            x_new = np.linspace(0, 1, lib_spectra.shape[1])
            spectrum_resampled = np.interp(x_new, x_old, spectrum_1d)
        else:
            spectrum_resampled = spectrum_1d

        # Calculate Pearson correlation against each spectrum in the current library
        for ref_spectrum in lib_spectra:
            # Check for non-zero standard deviation to avoid errors
            if np.std(ref_spectrum) > 1e-6 and np.std(spectrum_resampled) > 1e-6:
                correlation, _ = pearsonr(spectrum_resampled, ref_spectrum)
                if not np.isnan(correlation) and correlation > overall_best_corr:
                    overall_best_corr = correlation
                    # Retrieve the name corresponding to the best matching reference spectrum
                    best_match_index = np.where((lib_spectra == ref_spectrum).all(axis=1))[0][0]
                    overall_best_match_name = lib_names[best_match_index]
                    best_library_source = lib_key

    return overall_best_corr, overall_best_match_name, best_library_source

def get_ensemble_predictions_and_metrics(spectrum_raw, models, scalers, device):
    """
    Calculates the full set of uncertainty metrics required by the OOD Random Forest model.
    This function is specific to the primary OOD model (`OptimizedSpectralCNN`).
    """
    eps = 1e-8
    all_logits = []

    for i, model in enumerate(models):
        input_tensor = torch.FloatTensor(scalers[i].transform(spectrum_raw.reshape(1, -1))).unsqueeze(1).to(device)
        with torch.no_grad():
            # The [0] correctly selects logits from the (output, features) tuple returned by the model
            logits, _ = model(input_tensor, return_features=True)
            all_logits.append(logits.detach().cpu().numpy().flatten())

    logits_mc = np.array(all_logits)
    exp_mc = np.exp(logits_mc)
    probs_mc = exp_mc / exp_mc.sum(axis=1, keepdims=True)
    mean_probs = np.mean(probs_mc, axis=0)

    predicted_class = np.argmax(mean_probs)
    confidence = np.max(mean_probs)

    # --- Full Feature Calculation ---
    predictive_variance_sum = np.sum(np.var(probs_mc, axis=0))
    predictive_entropy = -np.sum(mean_probs * np.log(mean_probs + eps))
    entropies_mc = -np.sum(probs_mc * np.log(probs_mc + eps), axis=1)
    expected_entropy = np.mean(entropies_mc)
    mutual_information = predictive_entropy - expected_entropy

    sorted_means = np.sort(mean_probs)
    margin = sorted_means[-1] - sorted_means[-2] if len(sorted_means) > 1 else 1.0
    variation_ratio = 1.0 - confidence

    temp_exp_mc = np.exp(logits_mc / 1.5)
    temp_probs_mc = temp_exp_mc / temp_exp_mc.sum(axis=1, keepdims=True)
    temp_mean_probs = np.mean(temp_probs_mc, axis=0)
    temperature_scaled_confidence = np.max(temp_mean_probs)
    temperature_scaled_entropy = -np.sum(temp_mean_probs * np.log(temp_mean_probs + eps))

    return predicted_class, {
        'confidence': confidence,
        'calibrated_confidence': temperature_scaled_confidence,
        'predictive_entropy': predictive_entropy,
        'expected_entropy': expected_entropy,
        'mutual_information': mutual_information,
        'predictive_variance_sum': predictive_variance_sum,
        'margin': margin,
        'variation_ratio': variation_ratio,
        'temperature_scaled_entropy': temperature_scaled_entropy,
        'total_uncertainty': predictive_entropy + variation_ratio + (1 - margin),
        'confidence_entropy_ratio': confidence / (predictive_entropy + eps),
        'confidence_variation_product': confidence * (1 - variation_ratio),
        'uncertainty_weighted_conf': confidence * (1 - predictive_entropy),
        'distance_weighted_conf': confidence,
        'distance_weighted_margin': margin,
        'embedding_confidence_ratio': confidence,
        'mahalanobis_distance': 0.0,
    }
def two_step_ood_assessment(spectrum_features, pcc_r2, best_match_name, class_mapping, ood_model, ood_scaler, ood_config):
    """
    Performs a three-tier OOD assessment with enhanced categorization for degraded/modified polymers.

    Returns one of: ACCEPT, MARGINAL_ACCEPT, VERIFY, REJECT_OUT_OF_SCOPE, REJECT_PCC, REJECT_UNCERTAINTY
    """
    # Step 1: Check if the best library match is a known polymer class
    is_known_class = any(term in best_match_name.lower().replace('_', ' ') for terms in class_mapping.values() for term in terms)
    if not is_known_class:
        return "REJECT_OUT_OF_SCOPE", f"Match '{best_match_name}' not in known classes", 0.0

    # Step 2: Apply the PCC similarity threshold
    pcc_threshold = 0.55 if 'polyvinyl chloride' in best_match_name.lower() else 0.70
    if pcc_r2 < pcc_threshold:
        return "REJECT_PCC", f"Low spectral similarity (r²={pcc_r2:.2f} < {pcc_threshold})", 0.0

    # Step 3: Use the Random Forest model for spectra that pass the first two checks
    feature_vector = [spectrum_features.get(name, 0.0) for name in ood_config['feature_names']]
    features_scaled = ood_scaler.transform([feature_vector])
    rf_prob = ood_model.predict_proba(features_scaled)[0, 1]

    # Step 4: Three-tier decision making with enhanced marginal acceptance
    low_thresh = ood_config['optimal_thresholds']['low_threshold']
    high_thresh = ood_config['optimal_thresholds']['high_threshold']

    # Define high PCC threshold for marginal acceptance (typically 0.85-0.9)
    high_pcc_threshold = 0.85

    if rf_prob >= high_thresh:
        # Standard acceptance - both PCC and RF are confident
        final_decision = "ACCEPT"
        final_reason = f"High PCC (r²={pcc_r2:.2f}) & High RF confidence (p={rf_prob:.2f})"

    elif rf_prob < low_thresh:
        # Clear rejection - low RF confidence regardless of PCC
        final_decision = "REJECT_UNCERTAINTY"
        final_reason = f"High PCC (r²={pcc_r2:.2f}) but Low RF confidence (p={rf_prob:.2f})"

    else:  # Moderate RF confidence zone
        if pcc_r2 >= high_pcc_threshold:
            # MARGINAL_ACCEPT: Very high PCC suggests it's the right polymer, but moderate RF suggests degradation/modification
            final_decision = "MARGINAL_ACCEPT"
            final_reason = f"Very High PCC (r²={pcc_r2:.2f}) suggests degraded/modified polymer (RF p={rf_prob:.2f})"
        else:
            # Standard VERIFY for cases with good but not exceptional PCC
            final_decision = "VERIFY"
            final_reason = f"Good PCC (r²={pcc_r2:.2f}) but Moderate RF confidence (p={rf_prob:.2f})"

    return final_decision, final_reason, rf_prob


def get_decision_category_info():
    """
    Returns information about each decision category for documentation and analysis.
    """
    return {
        "ACCEPT": {
            "description": "Clean, pristine polymer sample matching reference spectra well",
            "criteria": "High PCC + High RF confidence",
            "confidence": "High"
        },
        "MARGINAL_ACCEPT": {
            "description": "Likely correct polymer but degraded, weathered, or with chemical additives/contaminants",
            "criteria": "Very High PCC (≥0.85) + Moderate RF confidence",
            "confidence": "Medium-High"
        },
        "VERIFY": {
            "description": "Potential match requiring manual verification or additional analysis",
            "criteria": "Good PCC + Moderate RF confidence (below high PCC threshold)",
            "confidence": "Medium"
        },
        "REJECT_OUT_OF_SCOPE": {
            "description": "Material not in known polymer classes",
            "criteria": "Best match not in reference database",
            "confidence": "N/A"
        },
        "REJECT_PCC": {
            "description": "Poor spectral similarity to any reference",
            "criteria": "PCC below threshold",
            "confidence": "N/A"
        },
        "REJECT_UNCERTAINTY": {
            "description": "High uncertainty despite decent spectral similarity",
            "criteria": "High PCC but Low RF confidence",
            "confidence": "N/A"
        }
    }

print("All helper and calculation functions are defined with wavelength-specific PCC support.")

# ================================================================================
# %% CELL 6: MAIN COMPARISON WORKFLOW (COMPLETELY REWRITTEN)
# ================================================================================
def load_prediction_model(model_name, model_info, num_classes, input_length, device):
    """
    Generic function to load any model from the registry with flexible file naming patterns.
    """
    model_class = model_info['model_class']
    model_path = model_info['path']

    # Try multiple file naming patterns
    patterns_to_try = [
        # Standard pattern: model_fold_*.pth, scaler_fold_*.joblib
        ("model_fold_*.pth", "scaler_fold_*.joblib"),
        # Model-specific pattern: {model_name}_fold_*.pth, {model_name}_scaler_fold_*.joblib
        (f"{model_name}_fold_*.pth", f"{model_name}_scaler_fold_*.joblib"),
        # Alternative pattern: {model_name}_model_fold_*.pth, {model_name}_model_scaler_fold_*.joblib
        (f"{model_name}_model_fold_*.pth", f"{model_name}_model_scaler_fold_*.joblib"),
        # Special case for ResNetInceptionNet -> ResNet_Inception
        ("ResNet_Inception_fold_*.pth", "ResNet_Inception_scaler_fold_*.joblib") if model_name == "ResNetInceptionNet" else (None, None),
        # Special case for CoordConvInceptionNet -> CoordConv_Inception
        ("CoordConv_Inception_fold_*.pth", "CoordConv_Inception_scaler_fold_*.joblib") if model_name == "CoordConvInceptionNet" else (None, None)
    ]

    # Filter out None patterns
    patterns_to_try = [(mp, sp) for mp, sp in patterns_to_try if mp is not None and sp is not None]

    model_files = []
    scaler_files = []

    for model_pattern, scaler_pattern in patterns_to_try:
        model_files = sorted(glob.glob(os.path.join(model_path, model_pattern)))
        scaler_files = sorted(glob.glob(os.path.join(model_path, scaler_pattern)))

        if model_files and scaler_files and len(model_files) == len(scaler_files):
            print(f"✓ Found files using pattern: {model_pattern}, {scaler_pattern}")
            break

    if not model_files or not scaler_files:
        # Debug: List what files actually exist
        print(f"No matching model/scaler files found for {model_name} in {model_path}")
        print(f"Files in directory: {os.listdir(model_path) if os.path.exists(model_path) else 'Directory does not exist'}")
        return None, None

    if len(model_files) != len(scaler_files):
        print(f"Mismatch: {len(model_files)} model files vs {len(scaler_files)} scaler files for {model_name}")
        return None, None

    models, scalers = [], []
    for model_file, scaler_file in zip(model_files, scaler_files):
        try:
            if model_name == "OptimizedSpectralCNN":
                with open(model_info['config_path'], 'r') as f:
                    config_data = json.load(f)

                # Handle the nested model_config structure properly
                config = None

                # Try different possible structures
                if 'best_config' in config_data and 'model_config' in config_data['best_config']:
                    config = config_data['best_config']['model_config']
                elif 'model_config' in config_data:
                    # Handle nested model_config structure
                    model_config = config_data['model_config']
                    if isinstance(model_config, dict) and 'model_config' in model_config:
                        # This handles your case: config_data['model_config']['model_config']
                        config = model_config['model_config']
                    else:
                        # Direct model_config
                        config = model_config
                else:
                    # If neither is found, raise a clear error.
                    raise KeyError("Could not find a 'model_config' dictionary in the provided JSON file.")

                # Verify that we have the required keys
                required_keys = ['initial_channels', 'initial_kernel', 'num_residual_blocks',
                               'channels_progression', 'kernel_sizes', 'pool_size', 'fc_layers',
                               'dropout_rate', 'input_length']
                missing_keys = [key for key in required_keys if key not in config]
                if missing_keys:
                    raise KeyError(f"Missing required configuration keys: {missing_keys}")

                model = model_class(num_classes, config)

            elif "CPL" in model_name:
                model = model_class(input_length, num_classes)
            elif "InceptionNet" in model_name or "Qin" in model_name:
                 model = model_class(num_classes, input_length)
            else:
                model = model_class(num_classes)

            model.load_state_dict(torch.load(model_file, map_location=device))
            model.to(device).eval()
            models.append(model)
            scalers.append(joblib.load(scaler_file))

        except Exception as e:
            print(f"Error loading {model_name} from {model_file}: {e}")
            return None, None

    print(f"Loaded {model_name} ensemble with {len(models)} folds.")
    return models, scalers


def get_ensembled_prediction(models, scalers, spectrum_raw, device):
    """
    Generic function to get a single class prediction from any model ensemble.
    """
    all_probs = []
    for i, model in enumerate(models):
        input_tensor = torch.FloatTensor(scalers[i].transform(spectrum_raw.reshape(1, -1))).unsqueeze(1).to(device)
        with torch.no_grad():
            # CPL models expect flattened input, others expect (batch, channel, length)
            if "CPL" in model.__class__.__name__:
                 input_tensor = input_tensor.view(input_tensor.size(0), -1)

            logits = model(input_tensor)
            # Handle models that return extra values (like features)
            if isinstance(logits, tuple):
                logits = logits[0]
            probs = F.softmax(logits, dim=1).cpu().numpy().flatten()
            all_probs.append(probs)

    mean_probs = np.mean(all_probs, axis=0)
    predicted_class_idx = np.argmax(mean_probs)
    confidence = np.max(mean_probs)
    return predicted_class_idx, confidence

def map_decision_to_accepted(decision):
    """Maps decision categories to binary accepted/rejected for compatibility with existing analysis."""
    accepted_categories = {"ACCEPT", "MARGINAL_ACCEPT"}
    return 1 if decision in accepted_categories else 0

# --- 1. Load OOD Framework and Reference Libraries ---
print("--- Starting Full Inference and Comparison Workflow ---")

ood_model, ood_scaler, ood_config = load_ood_model(PATHS["OOD_MODEL_DIR"])
all_libraries = load_all_reference_libraries(PATHS["REFERENCE_LIBRARY_PATHS"])
if not all_libraries or not ood_model:
    raise ValueError("OOD model or reference libraries could not be loaded. Aborting.")

# --- 2. Load Unseen Data ---
print(f"\n--- Loading unseen spectra from: {PATHS['UNSEEN_DATA_CSV']} ---")
try:
    unseen_df = pd.read_csv(PATHS['UNSEEN_DATA_CSV'])

    # Updated to handle the new column structure with excitation_wavelength
    expected_cols = ['filename', 'spectrum_type', 'original_points', 'cosmic_rays_removed', 'excitation_wavelength']
    metadata_cols = expected_cols if all(col in unseen_df.columns for col in expected_cols) else unseen_df.columns[:5]

    wavenumbers = pd.to_numeric(spectral_cols)

    spectra_data = unseen_df[spectral_cols].values.astype(np.float32)
    if wavenumbers[0] > wavenumbers[-1]:
        print("   -> Detected descending wavenumber axis (4000 -> 400). Flipping data for consistent comparison.")
        # Flip each spectrum (row) so it's ordered from 400 -> 4000
        spectra_data = np.fliplr(spectra_data)
    else:
        print("   -> Detected ascending wavenumber axis (400 -> 4000). Data is ready for comparison.")

    spectra_data = unseen_df.iloc[:, len(metadata_cols):].values.astype(np.float32)
    metadata_df = unseen_df[metadata_cols]

    INPUT_LENGTH = spectra_data.shape[1]
    print(f"Loaded {len(unseen_df)} spectra, each of length {INPUT_LENGTH}.")
    print(f"Metadata columns: {list(metadata_df.columns)}")

    # Check if we have excitation_wavelength column
    has_wavelength_info = 'excitation_wavelength' in metadata_df.columns
    if has_wavelength_info:
        wavelengths = metadata_df['excitation_wavelength'].unique()
        print(f"Found excitation wavelengths: {wavelengths}")
    else:
        print("No excitation_wavelength column found, will use fallback library selection")

except FileNotFoundError:
    raise FileNotFoundError(f"Unseen data file not found at {PATHS['UNSEEN_DATA_CSV']}")

# --- 3. Load the Primary Model required for OOD uncertainty metrics ---
primary_model_name = next(name for name, info in MODEL_REGISTRY.items() if info.get("is_primary_ood_model"))
primary_model_info = MODEL_REGISTRY[primary_model_name]
primary_ensemble, primary_scalers = load_prediction_model(
    primary_model_name, primary_model_info, NUM_CLASSES, INPUT_LENGTH, device
)
if not primary_ensemble:
     raise ValueError(f"Could not load primary model '{primary_model_name}' required for OOD. Aborting.")

# --- 4. Create an expanded MODEL_REGISTRY with PCC as a predictive method ---
EXPANDED_MODEL_REGISTRY = dict(MODEL_REGISTRY)
EXPANDED_MODEL_REGISTRY["PCC_Reference_Match"] = {
    "description": "Pearson Correlation Coefficient based prediction using reference libraries",
    "is_pcc_method": True
}

# --- 5. Iterate, Analyze, Predict with ALL methods (including PCC), and Collect Results ---
all_results = []
print(f"\n--- Processing {len(unseen_df)} unseen spectra ---")

for i in tqdm(range(len(unseen_df)), desc="Analyzing Spectra"):
    spectrum = spectra_data[i]
    filename = metadata_df.iloc[i]['filename']

    # Get excitation wavelength if available
    excitation_wavelength = metadata_df.iloc[i].get('excitation_wavelength', '532') if has_wavelength_info else '532'

    # === Part A: Wavelength-Specific PCC Analysis ===
    pcc_r2, pcc_match, pcc_lib = get_best_pcc_for_wavelength(spectrum, excitation_wavelength, all_libraries)

    # === Part B: OOD Analysis (using primary model) ===
    _, uncertainty_metrics = get_ensemble_predictions_and_metrics(
        spectrum, primary_ensemble, primary_scalers, device
    )
    ood_decision, ood_reason, ood_prob = two_step_ood_assessment(
        uncertainty_metrics, pcc_r2, pcc_match, ACTIVE_CLASS_MAPPING['mapping'],
        ood_model, ood_scaler, ood_config
    )

    # === Part C: Get Ground Truth for Evaluation ===
    gt_material, gt_std_class, gt_ood_status = get_ground_truth_from_filename(
        filename, ACTIVE_CLASS_MAPPING['mapping']
    )

    # === Part D: Get PCC-based prediction ===
    pcc_prediction, pcc_confidence = get_pcc_based_prediction(pcc_match, ACTIVE_CLASS_MAPPING['mapping'])

    # === Part E: Initialize Result Dictionary ===
    current_result = {
        'filename': filename,
        'excitation_wavelength': excitation_wavelength,
        'ground_truth_material': gt_material,
        'ground_truth_std_class': gt_std_class,
        'ground_truth_ood': gt_ood_status,
        'pcc_r2_score': pcc_r2,
        'best_pcc_match': pcc_match,
        'pcc_library_source': pcc_lib,
        'rf_ood_prob': ood_prob,
        'final_ood_decision': ood_decision,
        'ood_reason': ood_reason,
        # Add binary compatibility field for existing analysis functions
        'decision_binary': map_decision_to_accepted(ood_decision)
    }

    # Run ML classifiers for both ACCEPT and MARGINAL_ACCEPT
    if ood_decision in ['ACCEPT', 'MARGINAL_ACCEPT']:
        # Deep Learning Models
        for model_name, model_info in MODEL_REGISTRY.items():
            models, scalers = load_prediction_model(model_name, model_info, NUM_CLASSES, INPUT_LENGTH, device)
            if models:
                pred_idx, conf = get_ensembled_prediction(models, scalers, spectrum, device)
                current_result[f'{model_name}_prediction'] = CLASS_LABELS[pred_idx]
                current_result[f'{model_name}_confidence'] = conf
            else:
                current_result[f'{model_name}_prediction'] = "LOAD_ERROR"
                current_result[f'{model_name}_confidence'] = 0.0

        # PCC Reference Match Method
        current_result['PCC_Reference_Match_prediction'] = pcc_prediction
        current_result['PCC_Reference_Match_confidence'] = pcc_confidence

    else: # If rejected or needs verification, fill all prediction columns with N/A
        for model_name in MODEL_REGISTRY.keys():
            current_result[f'{model_name}_prediction'] = "N/A (Rejected/Verify)"
            current_result[f'{model_name}_confidence'] = 0.0

        # PCC method still provides a prediction even for rejected spectra
        current_result['PCC_Reference_Match_prediction'] = pcc_prediction
        current_result['PCC_Reference_Match_confidence'] = pcc_confidence

    all_results.append(current_result)

# --- 6. Save Final Comprehensive Results ---
results_df = pd.DataFrame(all_results)
results_df.to_csv(PATHS["OUTPUT_CSV"], index=False)
print(f"\n Comprehensive analysis complete. Results saved to: {PATHS['OUTPUT_CSV']}")

# --- 7. Display Summary Statistics (UPDATED FOR THREE-TIER) ---
print("\n--- Three-Tier OOD System Summary Statistics ---")
print(f"Total spectra processed: {len(results_df)}")
print(f"OOD decisions breakdown:")
for decision in sorted(results_df['final_ood_decision'].unique()):
    count = len(results_df[results_df['final_ood_decision'] == decision])
    print(f"  {decision}: {count} ({count/len(results_df)*100:.1f}%)")

# Show acceptance statistics
accept_count = len(results_df[results_df['final_ood_decision'] == 'ACCEPT'])
marginal_count = len(results_df[results_df['final_ood_decision'] == 'MARGINAL_ACCEPT'])
total_accepted = accept_count + marginal_count

print(f"\nAcceptance Summary:")
print(f"  Clean Accept (ACCEPT): {accept_count} ({accept_count/len(results_df)*100:.1f}%)")
print(f"  Degraded Accept (MARGINAL_ACCEPT): {marginal_count} ({marginal_count/len(results_df)*100:.1f}%)")
print(f"  Total Accepted: {total_accepted} ({total_accepted/len(results_df)*100:.1f}%)")

if has_wavelength_info:
    print(f"\nWavelength distribution:")
    for wavelength in sorted(results_df['excitation_wavelength'].unique()):
        count = len(results_df[results_df['excitation_wavelength'] == wavelength])
        print(f"  {wavelength}nm: {count} spectra")

print("\nPCC library usage:")
for lib_source in sorted(results_df['pcc_library_source'].unique()):
    count = len(results_df[results_df['pcc_library_source'] == lib_source])
    print(f"  {lib_source}: {count} spectra")

# Show high PCC with moderate RF cases (the original pattern you observed)
high_pcc_mod_rf = results_df[
    (results_df['pcc_r2_score'] >= 0.85) &
    (results_df['final_ood_decision'] == 'MARGINAL_ACCEPT')
]
if len(high_pcc_mod_rf) > 0:
    print(f"\nDegraded/Modified Polymer Candidates (MARGINAL_ACCEPT): {len(high_pcc_mod_rf)} cases")
    print("Sample cases:")
    print(high_pcc_mod_rf[['filename', 'pcc_r2_score', 'rf_ood_prob', 'best_pcc_match']].head().to_string(index=False))

print("\nFinal Results Preview:")
print(results_df[['filename', 'final_ood_decision', 'pcc_r2_score', 'rf_ood_prob', 'best_pcc_match']].head().to_string())



