"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)
Description: This script implements a high-performance deep learning pipeline for spectral data classification using an Optimised 1D Convolutional Neural Network (CNN) in PyTorch. The architecture integrates advanced features such as Residual Modules and Squeeze-and-Excitation (SE) attention blocks to enhance feature extraction from spectral inputs (e.g., FTIR/Raman). The workflow automates a random hyperparameter search across architecture and training variables, utilizes Stratified K-Fold Cross-Validation for robust evaluation, and employs mixed-precision training for efficiency. Key outputs include best-performing model checkpoints, comprehensive JSON performance reports, and visualisation of confusion matrices and accuracy metrics.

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
# MODEL ARCHITECTURE
#================================================================================
class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention"""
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
    """Enhanced residual module with SE attention and proper channel matching"""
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
        self.conv1 = nn.Conv1d(1, config['initial_channels'], kernel_size=config['initial_kernel'],
                              stride=1, padding=config['initial_kernel']//2)
        self.bn1 = nn.BatchNorm1d(config['initial_channels'])
        self.residual_layers = nn.ModuleList()
        in_channels = config['initial_channels']
        for i in range(config['num_residual_blocks']):
            out_channels = config['channels_progression'][min(i, len(config['channels_progression'])-1)]
            kernel_size = config['kernel_sizes'][i % len(config['kernel_sizes'])]
            self.residual_layers.append(
                ImprovedResidualModule(in_channels, out_channels, kernel_size,
                                     stride=1, padding=kernel_size//2,
                                     dropout_rate=config['dropout_rate'])
            )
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

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        for layer in self.residual_layers:
            x = layer(x)
        x = self.pool(x)
        features = x.view(x.size(0), -1)
        output = self.fc_layers(features)
        return output

#================================================================================
# HYPERPARAMETER GENERATION
#================================================================================

def generate_random_hyperparameter_configs(n_configs=30, input_length=1000):
    """Generate random hyperparameter configurations for search, ensuring native Python types."""
    hyperparameter_configs = []
    np.random.seed(42)
    print(f"Generating {n_configs} random hyperparameter configurations...")
    for i in range(n_configs):
        config = {
            'name': f'Config_{i+1:02d}',
            'model_config': {
                'initial_channels': int(np.random.choice([32, 64, 128])),
                'initial_kernel': int(np.random.choice([3, 5, 7, 9, 11])),
                'num_residual_blocks': int(np.random.choice(range(8, 20))),
                'channels_progression': _generate_channel_progression(),
                'kernel_sizes': [int(k) for k in np.random.choice([3, 5, 7, 9, 11, 13], size=4, replace=True)],
                'pool_size': int(np.random.choice([2, 4, 8])),
                'fc_layers': _generate_fc_layers(),
                'dropout_rate': np.round(np.random.uniform(0.1, 0.5), 2),
                'se_reduction': int(np.random.choice([8, 16, 32])),
                'input_length': input_length
            },
            'learning_rate': 10**np.random.uniform(-5, -2.3),
            'num_epochs': int(np.random.choice(range(15, 41))),
            'early_stopping_patience': int(np.random.choice(range(3, 8))),
            # Used much larger batch sizes for A100 training
            'batch_size': int(np.random.choice([256, 512, 1024]))
        }
        hyperparameter_configs.append(config)
    return hyperparameter_configs

def _generate_channel_progression():
    progressions = [[16, 32, 64], [32, 64, 128], [64, 128, 256], [16, 64, 128], [32, 128, 256]]
    return progressions[np.random.choice(len(progressions))]

def _generate_fc_layers():
    fc_configs = [[256], [512], [256, 128], [512, 256], [1024, 512], [512, 256, 128], [1024, 512, 256]]
    return fc_configs[np.random.choice(len(fc_configs))]

#================================================================================
# TRAINING & EVALUATION LOGIC
#================================================================================

def train_single_fold(model, train_loader, val_loader, device, config_params):
    optimizer = torch.optim.Adam(model.parameters(), lr=config_params['learning_rate'], weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=False)
    criterion = nn.CrossEntropyLoss()

    # Initialize GradScaler for mixed precision
    scaler = GradScaler()

    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None
    for epoch in range(config_params['num_epochs']):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            # Using autocast for the forward pass
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            # Scale loss and update weights
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            # Validation does not need mixed precision, so autocast is safe here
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
            if patience_counter >= config_params['early_stopping_patience']:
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
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    accuracy = accuracy_score(all_labels, all_predictions)
    report = classification_report(all_labels, all_predictions, output_dict=True)
    matrix = confusion_matrix(all_labels, all_predictions).tolist()
    return accuracy, report, matrix, all_predictions, all_labels

#================================================================================
# HYPERPARAMETER SEARCH
#================================================================================

def hyperparameter_search(X, y, configs, device, n_folds, output_dir):
    checkpoint_dir = output_dir / "checkpoints"
    results_dir = output_dir / "results"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "search_state.json"

    if checkpoint_path.exists():
        print("Resuming from a previous session.")
        with open(checkpoint_path, 'r') as f:
            state = json.load(f)
        all_config_results = state['all_config_results']
        completed_configs = {res['config']['name'] for res in all_config_results}
    else:
        print("Starting a new hyperparameter search.")
        all_config_results = []
        completed_configs = set()

    # Determine number of workers for DataLoader
    num_workers = os.cpu_count() // 2 if os.cpu_count() else 2
    print(f"Using {num_workers} workers for data loading.")

    for i, config in enumerate(configs):
        if config['name'] in completed_configs:
            print(f"\n--- Skipping Config {i+1}/{len(configs)}: {config['name']} (already completed) ---")
            continue
        print(f"\n{'='*80}\nPROCESSING CONFIG {i+1}/{len(configs)}: {config['name']}\n{'='*80}")
        config_start_time = time.time()
        fold_accuracies = []
        kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

        for fold, (train_idx, test_idx) in enumerate(kfold.split(X, y)):
            print(f"  -> Fold {fold+1}/{n_folds}...", end="")
            X_train_fold, X_test_fold = X[train_idx], X[test_idx]
            y_train_fold, y_test_fold = y[train_idx], y[test_idx]
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_fold, y_train_fold, test_size=0.2, random_state=42, stratify=y_train_fold
            )
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_val_s = scaler.transform(X_val)
            X_test_s = scaler.transform(X_test_fold)

            # Use num_workers and pin_memory for faster data loading
            train_loader = DataLoader(TensorDataset(torch.tensor(X_train_s, dtype=torch.float32).unsqueeze(1), torch.tensor(y_train, dtype=torch.long)),
                                      batch_size=config['batch_size'], shuffle=True, num_workers=num_workers, pin_memory=True)
            val_loader = DataLoader(TensorDataset(torch.tensor(X_val_s, dtype=torch.float32).unsqueeze(1), torch.tensor(y_val, dtype=torch.long)),
                                    batch_size=config['batch_size'], num_workers=num_workers, pin_memory=True)
            test_loader = DataLoader(TensorDataset(torch.tensor(X_test_s, dtype=torch.float32).unsqueeze(1), torch.tensor(y_test_fold, dtype=torch.long)),
                                     batch_size=config['batch_size'], num_workers=num_workers, pin_memory=True)

            model = OptimizedSpectralCNN(len(np.unique(y)), config['model_config']).to(device)

            try:
                trained_model, val_acc = train_single_fold(model, train_loader, val_loader, device, config)
                test_acc, report, matrix, preds, labels = evaluate_model(trained_model, test_loader, device)
                fold_accuracies.append(test_acc)
                fold_details = {
                    'fold': fold + 1, 'val_accuracy': val_acc, 'test_accuracy': test_acc,
                    'classification_report': report, 'confusion_matrix': matrix,
                    'predictions': preds, 'true_labels': labels
                }
                detail_path = results_dir / f"{config['name']}_fold_{fold+1}_details.json"
                with open(detail_path, 'w') as f:
                    json.dump(fold_details, f, indent=4, default=str)
                print(f" Test Acc: {test_acc:.4f}")
            except torch.cuda.OutOfMemoryError:
                print(f" -- CUDA OOM. This config's batch size may be too large. Skipping.")
                fold_accuracies = []
                break
            finally:
                del model, train_loader, val_loader, test_loader
                if 'trained_model' in locals(): del trained_model
                torch.cuda.empty_cache()

        if fold_accuracies:
            mean_score, std_score = np.mean(fold_accuracies), np.std(fold_accuracies)
            print(f"✓ Config {config['name']} completed in {time.time() - config_start_time:.1f}s. CV Score: {mean_score:.4f} ± {std_score:.4f}")
            all_config_results.append({
                'config': config, 'mean_cv_score': mean_score,
                'std_cv_score': std_score, 'fold_scores': fold_accuracies
            })
            all_config_results.sort(key=lambda r: r['mean_cv_score'], reverse=True)
            with open(checkpoint_path, 'w') as f:
                json.dump({'all_config_results': all_config_results}, f, indent=4, default=str)
            print(f"   -- Checkpoint saved.")
    print("\n HYPERPARAMETER SEARCH COMPLETE")
    return all_config_results

#================================================================================
# 5. MAIN ORCHESTRATOR
#================================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Setup Paths ---
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        BASE_DIR = Path('/content/drive/MyDrive/FTIRDatabase')
        print("Google Drive mounted successfully.")
    except ImportError:
        print("Not in a Colab environment. Using local directory './RamanDatabase_Output'.")
        BASE_DIR = Path('./RamanDatabase_Output')

    # --- IMPORTANT ---
    # To start a new run, set RESUME_RUN_ID to None
    # To resume a specific run, set RESUME_RUN_ID to the folder name (e.g., "run_20250814_104849")
    RESUME_RUN_ID = None  # "run_20250813_181637"

    if RESUME_RUN_ID:
        RUN_ID = RESUME_RUN_ID
        print(f"Attempting to resume run: {RUN_ID}")
    else:
        RUN_ID = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        print(f"Starting new run: {RUN_ID}")

    OUTPUT_DIR = BASE_DIR / RUN_ID
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PATH = BASE_DIR / "balanced_ATR_dataset_reindexed.txt"
    print(f"Output will be saved to: {OUTPUT_DIR}")

    # --- Loading Data ---
    print("\nLoading dataset...")
    try:
        df = pd.read_csv(DATA_PATH)
        X = df.iloc[:, 2:].values
        y = df['Label'].values
        # X = df.iloc[:, 4:-1].values  # All spectral data
        # y = df.iloc[:, 0].values   # Labels
        unique_labels, y = np.unique(y, return_inverse=True)
        label_map = {i: label for i, label in enumerate(unique_labels)}
        print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, {len(label_map)} classes.")
    except FileNotFoundError:
        print(f"DATA FILE NOT FOUND at {DATA_PATH}. Please check the path.")
        return

    # --- Run Hyperparameter Search ---
    N_CONFIGS = 30
    N_FOLDS = 5
    configs = generate_random_hyperparameter_configs(N_CONFIGS, X.shape[1])
    all_results = hyperparameter_search(X, y, configs, device, N_FOLDS, OUTPUT_DIR)

    if not all_results:
        print("Search did not produce results. Exiting.")
        return

    # --- Final Analysis & Saving ---
    print("\n" + "="*80 + "\nFINAL ANALYSIS & REPORTING\n" + "="*80)
    best_result = all_results[0]
    best_config = best_result['config']
    print(f"🏆 Best Configuration Found: {best_config['name']}")
    print(f"   CV Score: {best_result['mean_cv_score']:.4f} ± {best_result['std_cv_score']:.4f}")

    # --- Re-run and save the models/scalers for the best configuration ---
    print("\nTraining and saving final models for the best configuration...")
    models_dir = OUTPUT_DIR / "best_models"
    models_dir.mkdir(exist_ok=True)
    num_workers = os.cpu_count() // 2 if os.cpu_count() else 2
    kfold = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    for fold, (train_idx, test_idx) in enumerate(kfold.split(X, y)):
        print(f"  -> Saving model for Fold {fold+1}/{N_FOLDS}...")
        X_train_fold, _ = X[train_idx], X[test_idx]
        y_train_fold, _ = y[train_idx], y[test_idx]
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_fold, y_train_fold, test_size=0.2, random_state=42, stratify=y_train_fold
        )
        scaler = StandardScaler().fit(X_train)
        joblib.dump(scaler, models_dir / f"scaler_fold_{fold+1}.joblib")
        X_train_s = scaler.transform(X_train)
        X_val_s = scaler.transform(X_val)
        train_loader = DataLoader(TensorDataset(torch.tensor(X_train_s, dtype=torch.float32).unsqueeze(1), torch.tensor(y_train, dtype=torch.long)),
                                  batch_size=best_config['batch_size'], shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader = DataLoader(TensorDataset(torch.tensor(X_val_s, dtype=torch.float32).unsqueeze(1), torch.tensor(y_val, dtype=torch.long)),
                                batch_size=best_config['batch_size'], num_workers=num_workers, pin_memory=True)
        model = OptimizedSpectralCNN(len(label_map), best_config['model_config']).to(device)
        final_model, _ = train_single_fold(model, train_loader, val_loader, device, best_config)
        torch.save(final_model.state_dict(), models_dir / f"model_fold_{fold+1}.pth")
        del model, final_model, train_loader, val_loader
        torch.cuda.empty_cache()

    # --- Load detailed results for the best config to create the final report ---
    print("\nGenerating final reports from detailed fold results...")
    results_dir = OUTPUT_DIR / "results"
    best_config_fold_details = []
    for f in range(1, N_FOLDS + 1):
        detail_path = results_dir / f"{best_config['name']}_fold_{f}_details.json"
        with open(detail_path, 'r') as file:
            best_config_fold_details.append(json.load(file))

    ensemble_info = {
        'run_id': RUN_ID, 'best_config_name': best_config['name'],
        'model_config': best_config, 'cv_ensemble': True,
        'val_accuracies': [res['val_accuracy'] for res in best_config_fold_details],
        'test_accuracies': [res['test_accuracy'] for res in best_config_fold_details],
    }
    with open(OUTPUT_DIR / "ensemble_info.json", 'w') as f:
        json.dump(ensemble_info, f, indent=4, default=str)

    # --- Plotting Final Results ---
    fig, axes = plt.subplots(1, 2, figsize=(20, 7))
    top_configs = all_results[:15]
    axes[0].errorbar(
        x=[r['config']['name'] for r in top_configs],
        y=[r['mean_cv_score'] for r in top_configs],
        yerr=[r['std_cv_score'] for r in top_configs],
        fmt='o', capsize=5, color='b', ecolor='lightblue', label='CV Score'
    )
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_ylabel('Mean CV Accuracy')
    axes[0].set_title('Hyperparameter Search Results (Top 15)')
    axes[0].grid(True, alpha=0.3)

    all_preds = [p for res in best_config_fold_details for p in res['predictions']]
    all_labels = [l for res in best_config_fold_details for l in res['true_labels']]
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=label_map.values(), yticklabels=label_map.values())
    axes[1].set_title(f'Overall Confusion Matrix - {best_config["name"]}')
    axes[1].set_ylabel('True Label')
    axes[1].set_xlabel('Predicted Label')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'final_summary_plot.png', dpi=300)
    plt.show()
    print("All processes complete. Final results saved.")

if __name__ == "__main__":
    main()