"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a specialised deep learning pipeline for spectral data classification using a modified ResNet18 architecture enhanced with Squeeze-and-Excitation (SE) attention mechanisms and Improved Residual blocks. It utilises Stratified K-Fold Cross-Validation and Automatic Mixed Precision (AMP) to train and evaluate the model on 1D spectral inputs (e.g., FTIR/Raman), generating detailed statistical reports and performance visualisations including confusion matrices and fold accuracy distributions.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ExponentialLR
from torch.cuda.amp import autocast, GradScaler
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
import joblib
from pathlib import Path


# --- Ignore Warnings ---
warnings.filterwarnings('ignore')

#================================================================================
# 1. SE + IMPROVED RESNET18 MODEL ARCHITECTURE
#================================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block."""
    def __init__(self, in_channels, reduction_ratio=16):
        super(SEBlock, self).__init__()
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
    """
    Improved Residual Block with Pre-Activation, SE Block,
    and Max Pooling for downsampling shortcut.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ImprovedResBlock, self).__init__()

        # Main path with pre-activation
        self.main_path = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        )

        # Squeeze-and-Excitation block after the second convolution
        self.se = SEBlock(out_channels)

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            # Use MaxPool for spatial downsampling and 1x1 Conv for channel matching
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                 nn.BatchNorm1d(out_channels) # Adding BN for stability
            )

    def forward(self, x):
        out = self.main_path(x)
        out = self.se(out)
        out += self.shortcut(x)
        return out

class SE_Improved_ResNet18(nn.Module):
    """
    Full SE + Improved ResNet18 model architecture.
    Comprises 1 initial conv layer, 4 stages of 2 ResBlocks each, and a final classifier.
    """
    def __init__(self, num_classes, num_blocks=[2, 2, 2, 2]):
        super(SE_Improved_ResNet18, self).__init__()
        self.in_channels = 64

        # Initial convolution (ResNet standard)
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Residual stages
        self.stage1 = self._make_stage(ImprovedResBlock, 64, num_blocks[0], stride=1)
        self.stage2 = self._make_stage(ImprovedResBlock, 128, num_blocks[1], stride=2)
        self.stage3 = self._make_stage(ImprovedResBlock, 256, num_blocks[2], stride=2)
        self.stage4 = self._make_stage(ImprovedResBlock, 512, num_blocks[3], stride=2)

        # Final classifier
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

#================================================================================
# 2. TRAINING & EVALUATION FUNCTIONS
#================================================================================

def train_single_fold(model, train_loader, val_loader, device, config):
    """Generic training function for a single fold."""
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    # Exponential learning rate decay as described in the paper
    gamma = (1e-6 / config['learning_rate']) ** (1 / config['num_epochs'])
    scheduler = ExponentialLR(optimizer, gamma=gamma)

    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler()
    best_val_acc = 0.0
    best_model_state = None

    print(f"    Training for {config['num_epochs']} epochs with exponential LR decay...")

    for epoch in range(config['num_epochs']):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                with autocast():
                    outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        epoch_val_acc = val_correct / val_total

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_state = model.state_dict().copy()

        scheduler.step() # Update learning rate each epoch

    if best_model_state:
        model.load_state_dict(best_model_state)
    return model, best_val_acc

def evaluate_model(model, test_loader, device):
    """Evaluates a model and returns detailed metrics."""
    model.eval()
    all_predictions, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    accuracy = accuracy_score(all_labels, all_predictions)
    report = classification_report(all_labels, all_predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(all_labels, all_predictions).tolist()
    return accuracy, report, matrix

#================================================================================
# 3. MODEL TRAINING WRAPPER WITH CROSS-VALIDATION
#================================================================================

def train_model_cv(model_name, model_class, X, y, device, n_folds, output_dir):
    """Train a model with cross-validation using parameters from the paper."""

    config = {
        'learning_rate': 1e-4,
        'num_epochs': 100,
        'batch_size': 64,
    }

    model_output_dir = output_dir / model_name
    results_dir = model_output_dir / "results"
    models_dir = model_output_dir / "models"

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}\nTRAINING {model_name}\n{'='*80}")
    print(f"Saving outputs to: {model_output_dir}")
    print(f"Configuration: {config}")

    fold_accuracies = []
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    for fold, (train_idx, test_idx) in enumerate(kfold.split(X, y)):
        print(f"\n--- Fold {fold+1}/{n_folds} ---")

        # Split data according to 7:1:2 ratio (Train:Val:Test)
        X_train_val, X_test, y_train_val, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
        # Split Train/Val from the 80% training data (7/8 is ~87.5% for train, 1/8 is ~12.5% for val)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=0.125, random_state=42, stratify=y_train_val
        )

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)
        joblib.dump(scaler, models_dir / f"scaler_fold_{fold+1}.joblib")

        train_loader = DataLoader(TensorDataset(torch.tensor(X_train_s, dtype=torch.float32).unsqueeze(1), torch.tensor(y_train, dtype=torch.long)), batch_size=config['batch_size'], shuffle=True)
        val_loader = DataLoader(TensorDataset(torch.tensor(X_val_s, dtype=torch.float32).unsqueeze(1), torch.tensor(y_val, dtype=torch.long)), batch_size=config['batch_size'])
        test_loader = DataLoader(TensorDataset(torch.tensor(X_test_s, dtype=torch.float32).unsqueeze(1), torch.tensor(y_test, dtype=torch.long)), batch_size=config['batch_size'])

        model = model_class(num_classes=len(np.unique(y))).to(device)
        trained_model, _ = train_single_fold(model, train_loader, val_loader, device, config)

        # Add this line to save the trained model for the current fold
        torch.save(trained_model.state_dict(), models_dir / f"model_fold_{fold+1}.pth")

        test_acc, report, matrix = evaluate_model(trained_model, test_loader, device)
        fold_accuracies.append(test_acc)

        with open(results_dir / f"fold_{fold+1}_details.json", 'w') as f:
            json.dump({'fold': fold + 1, 'test_accuracy': test_acc, 'report': report, 'matrix': matrix}, f, indent=4)

        print(f"    Fold {fold+1} Test Accuracy: {test_acc:.4f}")

    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    print(f"\n {model_name} CV Complete. Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    return {'model_name': model_name, 'mean_accuracy': mean_acc, 'std_accuracy': std_acc, 'scores': fold_accuracies}

#================================================================================
# 4. MAIN EXECUTION
#================================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        from google.colab import drive
        drive.mount('/content/drive')
        BASE_DIR = Path('/content/drive/MyDrive/FTIRDatabase')
    except (ImportError, ModuleNotFoundError):
        BASE_DIR = Path('./RamanDatabase_Output')

    RUN_ID = f"SE_Improved_ResNet18_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    OUTPUT_DIR = BASE_DIR / RUN_ID
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output will be saved to: {OUTPUT_DIR}")

    # === IMPORTANT: SET YOUR DATASET PATH HERE ===
    DATA_PATH = BASE_DIR / "balanced_ATR_dataset_reindexed.txt"

    try:
        df = pd.read_csv(DATA_PATH)
        # Assuming format from your previous scripts:
        X = df.iloc[:, 4:-1].values  # All spectral data
        y = df.iloc[:, 0].values   # Labels
        # X = df.iloc[:, 2:].values
        # y = df['Label'].values
        unique_labels, y = np.unique(y, return_inverse=True)
        label_map = {i: int(label) for i, label in enumerate(unique_labels)}
        print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, {len(label_map)} classes.")

    except FileNotFoundError:
        print(f" DATA FILE NOT FOUND. Please check path: {DATA_PATH}")
        return

    # --- Train Model ---
    N_FOLDS = 5
    result = train_model_cv(
        model_name='SE_Improved_ResNet18',
        model_class=SE_Improved_ResNet18,
        X=X, y=y, device=device, n_folds=N_FOLDS, output_dir=OUTPUT_DIR
    )

    # --- Generate Final Report ---
    if result:
        print(f"\n{'='*80}\nFINAL RESULTS\n{'='*80}")

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Box plot of fold accuracies
        axes[0].boxplot([result['scores']], labels=[result['model_name']])
        axes[0].set_ylabel('Fold Accuracy')
        axes[0].set_title('Cross-Validation Fold Distribution')
        axes[0].set_ylim(max(0, np.min(result['scores']) - 0.05), 1.0)

        # Load last fold's confusion matrix for visualization
        try:
            with open(OUTPUT_DIR / 'SE_Improved_ResNet18/results/fold_5_details.json', 'r') as f:
                cm_data = json.load(f)
            cm = cm_data['matrix']
            class_labels = [label_map.get(i, i) for i in range(len(cm))]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                        xticklabels=class_labels, yticklabels=class_labels)
            axes[1].set_title('Confusion Matrix (Example from Last Fold)')
            axes[1].set_ylabel('True Label')
            axes[1].set_xlabel('Predicted Label')
        except FileNotFoundError:
            axes[1].text(0.5, 0.5, 'Could not load CM data', ha='center')

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'final_results_summary.png', dpi=300)
        plt.show()

        print(f"\n🏆 Model: SE_Improved_ResNet18")
        print(f"  Mean CV Accuracy: {result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}")
        print(f"\n All models and results saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()