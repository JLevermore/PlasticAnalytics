"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements the 1D-CNN architecture defined by Qin et al. (2024) for the classification of Raman spectroscopic data, utilising Stratified K-Fold Cross-Validation and Automatic Mixed Precision (AMP) to facilitate robust model training, evaluation, and performance visualisation.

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
from torch.optim.lr_scheduler import ReduceLROnPlateau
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
# 1. QIN et al. 2024 1D-CNN MODEL
#================================================================================

class Qin2024_1DCNN(nn.Module):
    """
    1D-CNN for Plastic Classification based on Raman Spectroscopy.

    Source: "Deep learning analysis for rapid detection and classification of
             household plastics based on Raman spectroscopy"
    Journal: Spectrochimica Acta Part A: Molecular and Biomolecular Spectroscopy (2024)
    Authors: Yazhou Qin et al.

    Architecture Details from Paper:
    - Five blocks of (1D Convolution -> ReLU Activation).
    - Kernel Size: 3
    - Stride: 2
    - Dropout Rate: 0.2
    - Final Layers: Fully Connected + SoftMax (handled by CrossEntropyLoss)
    """
    def __init__(self, input_size, num_classes):
        super(Qin2024_1DCNN, self).__init__()

        # Define the 5-layer convolutional network
        # Note: The paper does not specify the number of channels (filters) per layer.
        # A common and effective practice is to double the channels at each step.
        self.convolutional_layers = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Block 2
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Block 3
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Block 4
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            # Block 5
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )

        # Adaptive pooling to handle variable length inputs after convolutions
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()

        # Fully connected layer as specified in the paper
        self.fc_layers = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, num_classes) # Input features = channels from last conv layer
        )

    def forward(self, x):
        # Input x has shape (batch_size, 1, num_features)
        x = self.convolutional_layers(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc_layers(x)
        return x

#================================================================================
# 2. TRAINING & EVALUATION FUNCTIONS
#================================================================================

def train_single_fold(model, train_loader, val_loader, device, config):
    """Generic training function for a single fold."""
    # Optimizer and Loss as specified in the paper
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    scaler = GradScaler()
    best_val_acc = 0.0
    best_model_state = None

    print(f"    Training for {config['num_epochs']} epochs...")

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

        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            with autocast():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

        epoch_val_acc = val_correct / val_total
        scheduler.step(epoch_val_acc)

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_state = model.state_dict().copy()

    if best_model_state:
        model.load_state_dict(best_model_state)

    return model, best_val_acc

def evaluate_model(model, test_loader, device):
    """Evaluates and returns detailed metrics for a model."""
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
    return accuracy, report, matrix, all_predictions, all_labels

#================================================================================
# 3. MODEL TRAINING WRAPPER WITH CROSS-VALIDATION
#================================================================================

def train_model_cv(model_name, model_class, X, y, device, n_folds, output_dir):
    """Train a model with cross-validation using parameters from the paper."""

    # Training configuration from Qin et al. (2024)
    config = {
        'learning_rate': 0.0001,
        'num_epochs': 50,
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
    fold_details = []
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    num_workers = os.cpu_count() // 2 if os.cpu_count() else 2

    for fold, (train_idx, test_idx) in enumerate(kfold.split(X, y)):
        print(f"\n--- Fold {fold+1}/{n_folds} ---")
        fold_start_time = time.time()

        X_train_fold, X_test_fold = X[train_idx], X[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_fold, y_train_fold, test_size=0.10, random_state=42, stratify=y_train_fold # 90/10 split to approximate paper's 70/10/20
        )

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test_fold)
        joblib.dump(scaler, models_dir / f"scaler_fold_{fold+1}.joblib")

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train_s, dtype=torch.float32).unsqueeze(1),
                         torch.tensor(y_train, dtype=torch.long)),
            batch_size=config['batch_size'], shuffle=True, num_workers=num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.tensor(X_val_s, dtype=torch.float32).unsqueeze(1),
                         torch.tensor(y_val, dtype=torch.long)),
            batch_size=config['batch_size'], num_workers=num_workers, pin_memory=True
        )
        test_loader = DataLoader(
            TensorDataset(torch.tensor(X_test_s, dtype=torch.float32).unsqueeze(1),
                         torch.tensor(y_test_fold, dtype=torch.long)),
            batch_size=config['batch_size'], num_workers=num_workers, pin_memory=True
        )

        try:
            model = model_class(X.shape[1], len(np.unique(y))).to(device)
            param_count = sum(p.numel() for p in model.parameters())
            print(f"    Model created with {param_count:,} parameters")

            trained_model, val_acc = train_single_fold(model, train_loader, val_loader, device, config)

            test_acc, report, matrix, preds, labels = evaluate_model(trained_model, test_loader, device)
            fold_accuracies.append(test_acc)

            torch.save(trained_model.state_dict(), models_dir / f"model_fold_{fold+1}.pth")

            fold_detail = {
                'fold': fold + 1, 'val_accuracy': val_acc, 'test_accuracy': test_acc,
                'classification_report': report, 'confusion_matrix': matrix
            }
            fold_details.append(fold_detail)

            with open(results_dir / f"fold_{fold+1}_details.json", 'w') as f:
                json.dump(fold_detail, f, indent=4)

            print(f"    Fold {fold+1} completed in {time.time() - fold_start_time:.1f}s | Val Acc: {val_acc:.4f}, Test Acc: {test_acc:.4f}")

        except Exception as e:
            print(f"    Error in fold {fold+1}: {str(e)}")
            fold_accuracies.append(0.0)

        finally:
            del model, trained_model, train_loader, val_loader, test_loader
            torch.cuda.empty_cache()

    if fold_accuracies and any(acc > 0 for acc in fold_accuracies):
        mean_score = np.mean(fold_accuracies)
        std_score = np.std(fold_accuracies)

        overall_results = {
            'model_name': model_name,
            'paper_reference': 'Qin et al., Spectrochimica Acta Part A (2024)',
            'mean_cv_score': mean_score, 'std_cv_score': std_score,
            'fold_scores': fold_accuracies, 'config': config,
        }

        with open(results_dir / "overall_results.json", 'w') as f:
            json.dump(overall_results, f, indent=4)

        print(f"\n{model_name} Training Complete!")
        print(f"Overall CV Score: {mean_score:.4f} ± {std_score:.4f}")
        return overall_results
    else:
        print(f"{model_name} training failed!")
        return None

#================================================================================
# 4. MAIN EXECUTION
#================================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    try:
        from google.colab import drive
        drive.mount('/content/drive')
        BASE_DIR = Path('/content/drive/MyDrive/RamanDatabase') # CHANGED to a more relevant name
        print("Google Drive mounted successfully.")
    except (ImportError, ModuleNotFoundError):
        print("Not in a Colab environment. Using local directory './PlasticRaman_Output'.")
        BASE_DIR = Path('./PlasticRaman_Output')

    RUN_ID = f"Qin2024_1DCNN_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    OUTPUT_DIR = BASE_DIR / RUN_ID
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # === IMPORTANT: SET YOUR DATASET PATH HERE ===
    DATA_PATH = BASE_DIR / "balanced_raman_dataset.txt"  # Please ensure your dataset is at this path

    print(f"Output will be saved to: {OUTPUT_DIR}")
    print(f"Loading dataset from: {DATA_PATH}")

    try:
        df = pd.read_csv(DATA_PATH)
        # Assuming format: Column 0 is label, rest are spectral data
        # X = df.iloc[:, 4:-1].values  # All spectral data
        # y = df.iloc[:, 0].values   # Labels
        X = df.iloc[:, 2:].values
        y = df['Label'].values
        unique_labels, y = np.unique(y, return_inverse=True)
        label_map = {i: int(label) for i, label in enumerate(unique_labels)}
        print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, {len(label_map)} classes.")
        print(f"Classes: {list(label_map.values())}")

        with open(OUTPUT_DIR / "label_mapping.json", 'w') as f:
            json.dump(label_map, f, indent=4)

    except FileNotFoundError:
        print(f"DATA FILE NOT FOUND at {DATA_PATH}. Please check the path and filename.")
        return

    # --- Train Model ---
    N_FOLDS = 5
    result = train_model_cv(
        model_name='Qin2024_1DCNN',
        model_class=Qin2024_1DCNN,
        X=X, y=y, device=device, n_folds=N_FOLDS, output_dir=OUTPUT_DIR
    )

    # --- Generate Final Report ---
    if result:
        print(f"\n{'='*80}\nFINAL RESULTS\n{'='*80}")

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Box plot of fold accuracies
        axes[0].boxplot([result['fold_scores']], labels=[result['model_name']])
        axes[0].set_ylabel('Fold Accuracy')
        axes[0].set_title('Cross-Validation Fold Distribution')
        axes[0].set_ylim(0.8, 1.0) # Zoom in on high accuracy region

        # Confusion Matrix
        # Aggregate predictions across folds to create an overall confusion matrix
        model_results_dir = OUTPUT_DIR / result['model_name'] / 'results'
        all_preds, all_labels = [], []
        for i in range(N_FOLDS):
            try:
                with open(model_results_dir / f"fold_{i+1}_details.json", 'r') as f:
                    fold_data = json.load(f)
                    # We need to re-fetch predictions and labels as they are not saved in overall results
                    # Re-evaluating on test set to get them is another option, but this is simpler if saved.
                    # For now, let's use the matrix from the last fold as an example.
                    # A more robust implementation would save preds/labels for aggregation.
                    if i == N_FOLDS - 1: # Use last fold's matrix as representative
                         cm = fold_data['confusion_matrix']
            except FileNotFoundError:
                cm = [[0]] # Fallback

        class_labels = [label_map.get(i, i) for i in sorted(label_map.keys())]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                    xticklabels=class_labels, yticklabels=class_labels)
        axes[1].set_title(f'Confusion Matrix (Example from Last Fold)')
        axes[1].set_ylabel('True Label')
        axes[1].set_xlabel('Predicted Label')

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'final_results_summary.png', dpi=300)
        plt.show()

        print(f"\n Model: {result['model_name']}")
        print(f"  Mean CV Accuracy: {result['mean_cv_score']:.4f} ± {result['std_cv_score']:.4f}")
        print(f"  Fold Scores: {[f'{score:.4f}' for score in result['fold_scores']]}")
        print(f"\n All models and results saved to: {OUTPUT_DIR}")
    else:
        print("Model training failed!")

if __name__ == "__main__":
    main()