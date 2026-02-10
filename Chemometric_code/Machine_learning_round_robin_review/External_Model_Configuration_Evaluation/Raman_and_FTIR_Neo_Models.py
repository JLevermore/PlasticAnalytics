"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements advanced hybrid neural network architectures, specifically ResNet-Inception and CoordConv-Inception, for the high-accuracy classification of Raman and FTIR spectroscopic data. It employs Stratified K-Fold Cross-Validation and Automatic Mixed Precision (AMP) to optimise training efficiency, generating comparative performance metrics and visualisations to evaluate model efficacy.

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
# NEW: Import for Automatic Mixed Precision (AMP)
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
# 1. COORDCONV IMPLEMENTATION
#================================================================================
class CoordConv1d(nn.Module):
    """CoordConv layer that adds coordinate information to input"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(CoordConv1d, self).__init__()
        # Add one extra channel for coordinate information
        self.conv = nn.Conv1d(in_channels + 1, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        batch_size, channels, length = x.shape

        # Create coordinate channel with range [-1, 1]
        coord_channel = torch.linspace(-1, 1, length, device=x.device, dtype=x.dtype)
        coord_channel = coord_channel.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)

        # Concatenate coordinate channel with input
        x_with_coords = torch.cat([x, coord_channel], dim=1)

        return self.conv(x_with_coords)

#================================================================================
# 2. INCEPTION BLOCK IMPLEMENTATION
#================================================================================
class InceptionBlock1d(nn.Module):
    """1D Inception block with four parallel branches"""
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

#================================================================================
# 3. RESNET-INCEPTION NET MODEL
#================================================================================
class ResNetInceptionNet(nn.Module):
    """ResNet-Inception Net model for Raman spectroscopy (accuracy: 0.949)"""
    def __init__(self, num_classes, input_length):
        super(ResNetInceptionNet, self).__init__()

        # Initial convolution layers (following Table S3)
        self.conv1 = nn.Conv1d(1, 8, kernel_size=10, stride=2, padding=0)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv1d(8, 16, kernel_size=10, stride=2, padding=0)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Inception block (shaded cells in Table S3)
        # Output has 32 channels (4 branches * 8 channels/branch)
        self.inception = InceptionBlock1d(16, out_channels_per_branch=8)

        # Fully connected layers now take 32 input features, not a large flattened size.
        self.fc1 = nn.Linear(32, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)

        # ResNet skip connection path
        self.skip_conv = nn.Conv1d(1, 32, kernel_size=1, stride=1, padding=0)

        # Use adaptive pooling on both paths to ensure their dimensions match.
        self.main_pool = nn.AdaptiveAvgPool1d(1)
        self.skip_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # Store input for skip connection
        skip_input = x

        # Main path
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.inception(x)

        # Pool the main path to reduce it to its channel dimension (size: 32)
        x = self.main_pool(x)
        # Flatten for the fully connected layer
        x = x.view(x.size(0), -1)

        # Skip connection processing
        skip = self.skip_conv(skip_input)
        # Pool the skip path to reduce it to its channel dimension (size: 32)
        skip = self.skip_pool(skip)
        skip = skip.view(skip.size(0), -1)

        # Add the two paths. They now both have the shape [batch_size, 32]
        combined = x + skip

        # Fully connected layers
        combined = F.relu(self.fc1(combined))
        combined = self.dropout(combined)
        combined = self.fc2(combined)

        return combined

#================================================================================
# 4. COORDCONV-INCEPTION NET MODEL
#================================================================================
class CoordConvInceptionNet(nn.Module):
    """CoordConv-Inception Net model for FTIR spectroscopy (accuracy: 0.967)"""
    def __init__(self, num_classes, input_length):
        super(CoordConvInceptionNet, self).__init__()

        # Initial CoordConv layers (following Table S3)
        self.coordconv1 = CoordConv1d(1, 8, kernel_size=10, stride=2, padding=0)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.coordconv2 = CoordConv1d(8, 16, kernel_size=10, stride=2, padding=0)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Inception block (shaded cells in Table S3)
        self.inception = InceptionBlock1d(16, out_channels_per_branch=8)
        # After inception: 16 -> 32 channels

        # Calculate feature size
        self.feature_size = self._get_conv_output_size(input_length)

        # Fully connected layers
        self.fc1 = nn.Linear(self.feature_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)

    def _get_conv_output_size(self, input_length):
        """Calculate the size of flattened features after conv layers"""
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

        # Flatten and fully connected
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x

#================================================================================
# 5. TRAINING & EVALUATION FUNCTIONS (OPTIMIZED WITH AMP)
#================================================================================
def train_single_fold(model, train_loader, val_loader, device, config):
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss()

    # OPTIMIZATION: Initialize GradScaler for mixed precision
    scaler = GradScaler()

    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None

    for epoch in range(config['num_epochs']):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            # OPTIMIZATION: Use autocast for the forward pass
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            # OPTIMIZATION: Scale loss and update weights
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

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
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= config['early_stopping_patience']:
                print(f"   -- Early stopping at epoch {epoch + 1}", end="")
                break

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
    report = classification_report(all_labels, all_predictions, output_dict=True)
    matrix = confusion_matrix(all_labels, all_predictions).tolist()
    return accuracy, report, matrix, all_predictions, all_labels

#================================================================================
# 6. MODEL TRAINING WITH CROSS-VALIDATION
#================================================================================
def train_comparison_model(model_name, model_class, X, y, device, n_folds, output_dir):
    """Train a comparison model with cross-validation"""

    # Training configuration
    config = {
        'learning_rate': 0.001,
        'num_epochs': 50,  # More epochs for better comparison
        'early_stopping_patience': 7,
        'batch_size': 512,  # Large batch size for A100
        'weight_decay': 1e-4
    }

    checkpoint_dir = output_dir / "checkpoints"
    results_dir = output_dir / "results"
    models_dir = output_dir / "models"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}\nTRAINING {model_name}\n{'='*80}")
    print(f"Configuration: {config}")

    fold_accuracies = []
    fold_details = []
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    num_workers = os.cpu_count() // 2 if os.cpu_count() else 2

    for fold, (train_idx, test_idx) in enumerate(kfold.split(X, y)):
        print(f"\n--- Fold {fold+1}/{n_folds} ---")
        fold_start_time = time.time()

        # Split data
        X_train_fold, X_test_fold = X[train_idx], X[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_fold, y_train_fold, test_size=0.2, random_state=42, stratify=y_train_fold
        )

        # Standardize data
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test_fold)

        # Save scaler for this fold
        joblib.dump(scaler, models_dir / f"{model_name}_scaler_fold_{fold+1}.joblib")

        # Create data loaders with A100 optimizations
        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train_s, dtype=torch.float32).unsqueeze(1),
                         torch.tensor(y_train, dtype=torch.long)),
            batch_size=config['batch_size'], shuffle=True,
            num_workers=num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.tensor(X_val_s, dtype=torch.float32).unsqueeze(1),
                         torch.tensor(y_val, dtype=torch.long)),
            batch_size=config['batch_size'],
            num_workers=num_workers, pin_memory=True
        )
        test_loader = DataLoader(
            TensorDataset(torch.tensor(X_test_s, dtype=torch.float32).unsqueeze(1),
                         torch.tensor(y_test_fold, dtype=torch.long)),
            batch_size=config['batch_size'],
            num_workers=num_workers, pin_memory=True
        )

        # Create and train model
        try:
            model = model_class(len(np.unique(y)), X.shape[1]).to(device)
            print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

            trained_model, val_acc = train_single_fold(model, train_loader, val_loader, device, config)

            # Evaluate on test set
            test_acc, report, matrix, preds, labels = evaluate_model(trained_model, test_loader, device)
            fold_accuracies.append(test_acc)

            # Save model for this fold
            torch.save(trained_model.state_dict(), models_dir / f"{model_name}_fold_{fold+1}.pth")

            fold_detail = {
                'fold': fold + 1,
                'val_accuracy': val_acc,
                'test_accuracy': test_acc,
                'classification_report': report,
                'confusion_matrix': matrix,
                'predictions': preds,
                'true_labels': labels
            }
            fold_details.append(fold_detail)

            # Save fold details
            with open(results_dir / f"{model_name}_fold_{fold+1}_details.json", 'w') as f:
                json.dump(fold_detail, f, indent=4, default=str)

            print(f"Fold {fold+1} completed in {time.time() - fold_start_time:.1f}s")
            print(f"Val Acc: {val_acc:.4f}, Test Acc: {test_acc:.4f}")

        except Exception as e:
            print(f"Error in fold {fold+1}: {str(e)}")
            fold_accuracies.append(0.0)

        finally:
            # Clean up memory
            if 'model' in locals():
                del model
            if 'trained_model' in locals():
                del trained_model
            del train_loader, val_loader, test_loader
            torch.cuda.empty_cache()

    # Calculate overall statistics
    if fold_accuracies:
        mean_score = np.mean(fold_accuracies)
        std_score = np.std(fold_accuracies)

        # Save overall results
        overall_results = {
            'model_name': model_name,
            'mean_cv_score': mean_score,
            'std_cv_score': std_score,
            'fold_scores': fold_accuracies,
            'config': config,
            'fold_details': fold_details
        }

        with open(results_dir / f"{model_name}_overall_results.json", 'w') as f:
            json.dump(overall_results, f, indent=4, default=str)

        print(f"\n{model_name} Training Complete!")
        print(f"Overall CV Score: {mean_score:.4f} ± {std_score:.4f}")
        print(f"Individual fold scores: {[f'{acc:.4f}' for acc in fold_accuracies]}")

        return overall_results
    else:
        print(f"{model_name} training failed!")
        return None

#================================================================================
# 7. MAIN EXECUTION
#================================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Setup Paths ---
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        BASE_DIR = Path('/content/drive/MyDrive/RamanDatabase')
        print("Google Drive mounted successfully.")
    except ImportError:
        print("Not in a Colab environment. Using local directory './RamanDatabase_Output'.")
        BASE_DIR = Path('./RamanDatabase_Output')

    # Create run directory
    RUN_ID = f"ResNet_Inception_comparison_models_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    OUTPUT_DIR = BASE_DIR / RUN_ID
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # IMPORTANT: Set your dataset path and type here
    #
    # OPTION 1: Manual configuration
    # DATASET_TYPE = "RAMAN"  # Set to "RAMAN" or "FTIR"
    # DATA_PATH = BASE_DIR / "balanced_ATR_dataset_reindexed.txt"  # Your dataset file
    #
    # OPTION 2: Automatic detection based on filename
    DATA_PATH = BASE_DIR / "balanced_raman_dataset.txt"  # Change this to your dataset file

    # Auto-detect dataset type from filename
    filename = str(DATA_PATH).lower()
    if "raman" in filename or "atr" in filename:
        DATASET_TYPE = "RAMAN"
    elif "ftir" in filename or "ir" in filename:
        DATASET_TYPE = "FTIR"
    else:
        # If can't detect, ask user to specify manually
        print("⚠️  Could not auto-detect dataset type from filename.")
        print("Please set DATASET_TYPE manually in the code:")
        print("  DATASET_TYPE = 'RAMAN'  # for Raman datasets")
        print("  DATASET_TYPE = 'FTIR'   # for FTIR datasets")
        DATASET_TYPE = "RAMAN"  # Default to RAMAN - CHANGE THIS IF NEEDED

    print(f"Output will be saved to: {OUTPUT_DIR}")
    print(f"Loading dataset from: {DATA_PATH}")

    # --- Load Data ---
    try:
        df = pd.read_csv(DATA_PATH)
        X = df.iloc[:, 2:].values
        y = df['Label'].values
        # X = df.iloc[:, 4:-1].values  # All spectral data
        # y = df.iloc[:, 0].values   # Labels
        unique_labels, y = np.unique(y, return_inverse=True)
        label_map = {str(i): int(label) for i, label in enumerate(unique_labels)}
        print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, {len(label_map)} classes.")
        print(f"Classes: {[int(label) for label in label_map.values()]}")

        # Save label mapping
        with open(OUTPUT_DIR / "label_mapping.json", 'w') as f:
            json.dump(label_map, f, indent=4)

    except FileNotFoundError:
        print(f"❌ DATA FILE NOT FOUND at {DATA_PATH}. Please check the path.")
        return

    # --- Configure Models Based on Dataset Type ---
    # IMPORTANT: Set your dataset type here
    DATASET_TYPE = "RAMAN"  # Change to "FTIR" for FTIR dataset
    # DATASET_TYPE = "FTIR"  # Uncomment this line for FTIR dataset

    N_FOLDS = 5
    results = {}

    # Define models based on dataset type
    if DATASET_TYPE == "RAMAN":
        models_to_train = {
            'ResNet_Inception': ResNetInceptionNet  # For Raman (reported accuracy: 0.949)
        }
        print(f"\nRAMAN DATASET DETECTED - Training ResNet-Inception Net")
    elif DATASET_TYPE == "FTIR":
        models_to_train = {
            'CoordConv_Inception': CoordConvInceptionNet  # For FTIR (reported accuracy: 0.967)
        }
        print(f"\nFTIR DATASET DETECTED - Training CoordConv-Inception Net")
    else:
        # Train both models if dataset type is not specified
        models_to_train = {
            'ResNet_Inception': ResNetInceptionNet,
            'CoordConv_Inception': CoordConvInceptionNet
        }
        print(f"\nDATASET TYPE NOT SPECIFIED - Training both models")

    print(f"Training {len(models_to_train)} model(s):")
    for model_name in models_to_train.keys():
        print(f"  - {model_name}")

    # Train each model
    for model_name, model_class in models_to_train.items():
        result = train_comparison_model(model_name, model_class, X, y, device, N_FOLDS, OUTPUT_DIR)
        if result:
            results[model_name] = result

    # --- Generate Final Report ---
    print(f"\n{'='*80}\nFINAL COMPARISON RESULTS\n{'='*80}")

    if results:
        # Create comparison plot
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # Bar plot of mean accuracies
        model_names = list(results.keys())
        mean_accs = [results[name]['mean_cv_score'] for name in model_names]
        std_accs = [results[name]['std_cv_score'] for name in model_names]

        axes[0].bar(model_names, mean_accs, yerr=std_accs, capsize=5, alpha=0.7, color=['blue', 'green'])
        axes[0].set_ylabel('Mean CV Accuracy')
        axes[0].set_title('Model Comparison Results')
        axes[0].set_ylim(0, 1)
        for i, (mean_acc, std_acc) in enumerate(zip(mean_accs, std_accs)):
            axes[0].text(i, mean_acc + std_acc + 0.01, f'{mean_acc:.3f}±{std_acc:.3f}',
                        ha='center', va='bottom')

        # Box plot of fold accuracies
        fold_data = [results[name]['fold_scores'] for name in model_names]
        axes[1].boxplot(fold_data, labels=model_names)
        axes[1].set_ylabel('Fold Accuracy')
        axes[1].set_title('Cross-Validation Fold Distribution')
        axes[1].set_ylim(0, 1)

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'comparison_results.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Print summary
        for model_name, result in results.items():
            print(f"\n{model_name}:")
            print(f"  Mean CV Accuracy: {result['mean_cv_score']:.4f} ± {result['std_cv_score']:.4f}")
            print(f"  Fold Scores: {[f'{score:.4f}' for score in result['fold_scores']]}")

        # Save final comparison results
        comparison_summary = {
            'run_id': RUN_ID,
            'dataset_info': {
                'num_samples': X.shape[0],
                'num_features': X.shape[1],
                'num_classes': len(label_map),
                'classes': [int(label) for label in label_map.values()]
            },
            'results': results,
            'best_model': max(results.keys(), key=lambda k: results[k]['mean_cv_score'])
        }

        with open(OUTPUT_DIR / 'comparison_summary.json', 'w') as f:
            json.dump(comparison_summary, f, indent=4, default=str)

        print(f"\n🏆 Best Model: {comparison_summary['best_model']} with accuracy {results[comparison_summary['best_model']]['mean_cv_score']:.4f}")
        print(f"\n All models saved to: {OUTPUT_DIR}")
        print(f" Results and plots saved for further analysis")

    else:
        print(" No models were successfully trained!")

if __name__ == "__main__":
    main()