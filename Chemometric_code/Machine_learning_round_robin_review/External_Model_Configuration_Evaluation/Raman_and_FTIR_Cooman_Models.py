"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)
Description: This script implements the Neural Network architectures defined in Chemical Physics Letters (Vol. 787, 2022) for the classification of spectral data (Raman/FTIR). It facilitates the training of 'Compound Mixture' and 'Compound Class' multilayer perceptron models using Stratified K-Fold Cross-Validation and Automatic Mixed Precision (AMP), generating comprehensive statistical reports and performance visualisations. License & Usage: This project is licensed under the GNU General Public License v3.0 (GPLv3) and operates on an Open Core software development model.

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
# 1. CHEMICAL PHYSICS LETTERS NEURAL NETWORK MODELS
#================================================================================

class CPL_CompoundMixturesNN(nn.Module):
    """
    Neural Network for Compound Mixtures Classification
    From: Chemical Physics Letters, Volume 787, January 2022
    Authors: Travon Cooman et al., West Virginia University

    Architecture:
    - Layer 1: 304 neurons, 10% dropout, ReLU
    - Layer 2: 76 neurons, 10% dropout, ReLU
    - Layer 3: 152 neurons, 10% dropout, ReLU
    - Layer 4: 76 neurons, 10% dropout, ReLU
    - Output: Sigmoid activation
    - Batch size: 64
    """
    def __init__(self, input_size, num_classes):
        super(CPL_CompoundMixturesNN, self).__init__()

        # Define the architecture as specified in the paper
        self.layer1 = nn.Linear(input_size, 304)
        self.dropout1 = nn.Dropout(0.1)  # 10% dropout

        self.layer2 = nn.Linear(304, 76)
        self.dropout2 = nn.Dropout(0.1)  # 10% dropout

        self.layer3 = nn.Linear(76, 152)
        self.dropout3 = nn.Dropout(0.1)  # 10% dropout

        self.layer4 = nn.Linear(152, 76)
        self.dropout4 = nn.Dropout(0.1)  # 10% dropout

        self.output = nn.Linear(76, num_classes)

    def forward(self, x):
        # Flatten input if needed
        x = x.view(x.size(0), -1)

        # Layer 1: 304 neurons, ReLU, 10% dropout
        x = F.relu(self.layer1(x))
        x = self.dropout1(x)

        # Layer 2: 76 neurons, ReLU, 10% dropout
        x = F.relu(self.layer2(x))
        x = self.dropout2(x)

        # Layer 3: 152 neurons, ReLU, 10% dropout
        x = F.relu(self.layer3(x))
        x = self.dropout3(x)

        # Layer 4: 76 neurons, ReLU, 10% dropout
        x = F.relu(self.layer4(x))
        x = self.dropout4(x)

        # Output layer (activation is handled by loss function)
        x = self.output(x)

        return x

class CPL_CompoundClassNN(nn.Module):
    """
    Neural Network for Compound Class Classification
    From: Chemical Physics Letters, Volume 787, January 2022
    Authors: Travon Cooman et al., West Virginia University

    Architecture:
    - Layer 1: 228 neurons, 10% dropout, ReLU
    - Layer 2: 57 neurons, 10% dropout, ReLU
    - Layer 3: 114 neurons, 10% dropout, ReLU
    - Output: Sigmoid activation
    - Batch size: 32
    """
    def __init__(self, input_size, num_classes):
        super(CPL_CompoundClassNN, self).__init__()

        # Define the architecture as specified in the paper
        self.layer1 = nn.Linear(input_size, 228)
        self.dropout1 = nn.Dropout(0.1)  # 10% dropout

        self.layer2 = nn.Linear(228, 57)
        self.dropout2 = nn.Dropout(0.1)  # 10% dropout

        self.layer3 = nn.Linear(57, 114)
        self.dropout3 = nn.Dropout(0.1)  # 10% dropout

        self.output = nn.Linear(114, num_classes)

    def forward(self, x):
        # Flatten input if needed
        x = x.view(x.size(0), -1)

        # Layer 1: 228 neurons, ReLU, 10% dropout
        x = F.relu(self.layer1(x))
        x = self.dropout1(x)

        # Layer 2: 57 neurons, ReLU, 10% dropout
        x = F.relu(self.layer2(x))
        x = self.dropout2(x)

        # Layer 3: 114 neurons, ReLU, 10% dropout
        x = F.relu(self.layer3(x))
        x = self.dropout3(x)

        # Output layer (activation is handled by loss function)
        x = self.output(x)

        return x

#================================================================================
# 2. TRAINING & EVALUATION FUNCTIONS (OPTIMIZED WITH AMP)
#================================================================================

class EarlyStopping:
    """Early stopping utility to monitor validation loss with patience=5"""
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

def train_single_fold_cpl(model, train_loader, val_loader, device, config):
    """Train model following CPL paper specifications"""
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=1e-4)
    # UPDATED: Removed 'verbose=False' which is deprecated in modern PyTorch
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss()

    # Initialize early stopping (monitoring validation loss with patience=5)
    early_stopping = EarlyStopping(patience=5, min_delta=0.001)

    # OPTIMIZATION: Initialize GradScaler for mixed precision
    scaler = GradScaler()

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_model_state = None

    print(f"    Training for up to {config['num_epochs']} epochs with early stopping (patience=5)...")

    for epoch in range(config['num_epochs']):
        # Training phase
        model.train()
        train_loss = 0.0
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

            train_loss += loss.item()

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            with autocast():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()

                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        epoch_val_acc = val_correct / val_total

        # Update learning rate based on validation loss
        scheduler.step(avg_val_loss)

        # Track best model based on validation loss (as per CPL paper)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_val_acc = epoch_val_acc
            best_model_state = model.state_dict().copy()

        # Check early stopping condition
        if early_stopping(avg_val_loss):
            print(f" -> Early stopping triggered at epoch {epoch + 1}")
            break

    # Load best model state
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
            # UPDATED: Convert numpy arrays to lists to avoid JSON serialization errors
            all_predictions.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    accuracy = accuracy_score(all_labels, all_predictions)
    report = classification_report(all_labels, all_predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(all_labels, all_predictions).tolist()
    return accuracy, report, matrix, all_predictions, all_labels

#================================================================================
# 3. MODEL TRAINING WITH CROSS-VALIDATION
#================================================================================

def train_cpl_model(model_name, model_class, X, y, device, n_folds, output_dir, batch_size):
    """Train a CPL model with cross-validation using specified batch size"""

    # Training configuration based on CPL paper
    config = {
        'learning_rate': 0.001,  # Standard Adam learning rate
        'num_epochs': 100,       # Sufficient epochs with early stopping
        'batch_size': batch_size,
        'weight_decay': 1e-4
    }

    # UPDATED: Create a specific subdirectory for this model's outputs
    model_output_dir = output_dir / model_name

    checkpoint_dir = model_output_dir / "checkpoints"
    results_dir = model_output_dir / "results"
    models_dir = model_output_dir / "models"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}\nTRAINING {model_name}\n{'='*80}")
    print(f"Saving outputs to: {model_output_dir}")
    print(f"Architecture: {model_class.__doc__.split('Architecture:')[1].split('Batch size:')[0].strip()}")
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

        # Create data loaders with specified batch size
        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train_s, dtype=torch.float32),
                         torch.tensor(y_train, dtype=torch.long)),
            batch_size=config['batch_size'], shuffle=True,
            num_workers=num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.tensor(X_val_s, dtype=torch.float32),
                         torch.tensor(y_val, dtype=torch.long)),
            batch_size=config['batch_size'],
            num_workers=num_workers, pin_memory=True
        )
        test_loader = DataLoader(
            TensorDataset(torch.tensor(X_test_s, dtype=torch.float32),
                         torch.tensor(y_test_fold, dtype=torch.long)),
            batch_size=config['batch_size'],
            num_workers=num_workers, pin_memory=True
        )

        # Create and train model
        try:
            model = model_class(X.shape[1], len(np.unique(y))).to(device)
            param_count = sum(p.numel() for p in model.parameters())
            print(f"    Model created with {param_count:,} parameters")

            trained_model, val_acc = train_single_fold_cpl(model, train_loader, val_loader, device, config)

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
                'true_labels': labels,
                'model_parameters': param_count
            }
            fold_details.append(fold_detail)

            # Save fold details
            with open(results_dir / f"{model_name}_fold_{fold+1}_details.json", 'w') as f:
                json.dump(fold_detail, f, indent=4)

            print(f"    Fold {fold+1} completed in {time.time() - fold_start_time:.1f}s")
            print(f"    Val Acc: {val_acc:.4f}, Test Acc: {test_acc:.4f}")

        except Exception as e:
            print(f"    Error in fold {fold+1}: {str(e)}")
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
    if fold_accuracies and any(acc > 0 for acc in fold_accuracies):
        mean_score = np.mean(fold_accuracies)
        std_score = np.std(fold_accuracies)

        # Save overall results
        overall_results = {
            'model_name': model_name,
            'paper_reference': 'Chemical Physics Letters, Volume 787, January 2022',
            'authors': 'Travon Cooman et al., West Virginia University',
            'mean_cv_score': mean_score,
            'std_cv_score': std_score,
            'fold_scores': fold_accuracies,
            'config': config,
            'fold_details': fold_details
        }

        # UPDATED: Saving overall results in the model's specific results directory
        with open(results_dir / f"{model_name}_overall_results.json", 'w') as f:
            json.dump(overall_results, f, indent=4)

        print(f"\n {model_name} Training Complete!")
        print(f"Overall CV Score: {mean_score:.4f} ± {std_score:.4f}")
        print(f"Individual fold scores: {[f'{acc:.4f}' for acc in fold_accuracies]}")

        return overall_results
    else:
        print(f" {model_name} training failed!")
        return None

#================================================================================
# 4. MAIN EXECUTION
#================================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --- Setup Paths ---
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        BASE_DIR = Path('/content/drive/MyDrive/RamanDatabase')
        print("Google Drive mounted successfully.")
    except (ImportError, ModuleNotFoundError):
        print("Not in a Colab environment. Using local directory './RamanDatabase_Output'.")
        BASE_DIR = Path('./RamanDatabase_Output')

    # Create run directory
    RUN_ID = f"cpl_neural_networks_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    OUTPUT_DIR = BASE_DIR / RUN_ID
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # IMPORTANT: Set your dataset path and type here
    DATA_PATH = BASE_DIR / "balanced_raman_dataset.txt"  # Change this to your dataset file

    # Auto-detect dataset type from filename
    filename = str(DATA_PATH).lower()
    if "raman" in filename or "atr" in filename:
        DATASET_TYPE = "RAMAN"
    elif "ftir" in filename or "ir" in filename:
        DATASET_TYPE = "FTIR"
    else:
        print("⚠️  Could not auto-detect dataset type from filename.")
        print("Setting to RAMAN by default. Change DATASET_TYPE manually if needed.")
        DATASET_TYPE = "RAMAN"

    print(f"Output will be saved to: {OUTPUT_DIR}")
    print(f"Loading dataset from: {DATA_PATH}")
    print(f"Detected dataset type: {DATASET_TYPE}")

    # --- Load Data ---
    try:
        df = pd.read_csv(DATA_PATH)
        #X = df.iloc[:, 4:-1].values  # All spectral data
        #y = df.iloc[:, 0].values   # Labels
        X = df.iloc[:, 2:].values
        y = df['Label'].values
        unique_labels, y = np.unique(y, return_inverse=True)
        # UPDATED: Cast label to standard int to avoid JSON errors
        label_map = {i: int(label) for i, label in enumerate(unique_labels)}
        print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, {len(label_map)} classes.")
        print(f"Classes: {list(label_map.values())}")

        # Save label mapping
        with open(OUTPUT_DIR / "label_mapping.json", 'w') as f:
            json.dump(label_map, f, indent=4)

    except FileNotFoundError:
        print(f"❌ DATA FILE NOT FOUND at {DATA_PATH}. Please check the path.")
        return

    # --- Configure Models Based on Dataset Type ---
    N_FOLDS = 5
    results = {}

    print(f"\nCHEMICAL PHYSICS LETTERS NEURAL NETWORK MODELS")
    print(f"Reference: Chemical Physics Letters, Volume 787, January 2022")
    print(f"Authors: Travon Cooman et al., West Virginia University")

    models_to_train = {
        'CPL_CompoundMixtures': {
            'class': CPL_CompoundMixturesNN,
            'batch_size': 64,
            'description': 'Compound Mixtures Model (304-76-152-76 neurons)'
        },
        'CPL_CompoundClass': {
            'class': CPL_CompoundClassNN,
            'batch_size': 32,
            'description': 'Compound Class Model (228-57-114 neurons)'
        }
    }

    print(f"\n{DATASET_TYPE} DATASET - Training CPL Neural Network Models")
    print(f"Training {len(models_to_train)} model(s):")
    for model_name, model_info in models_to_train.items():
        print(f"  - {model_name}: {model_info['description']} (batch_size={model_info['batch_size']})")

    # Train each model
    for model_name, model_info in models_to_train.items():
        result = train_cpl_model(
            model_name,
            model_info['class'],
            X, y, device, N_FOLDS, OUTPUT_DIR,
            model_info['batch_size']
        )
        if result:
            results[model_name] = result

    # --- Generate Final Report ---
    print(f"\n{'='*80}\nFINAL CPL NEURAL NETWORK RESULTS\n{'='*80}")

    if results:
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Bar plot of mean accuracies
        model_names = list(results.keys())
        mean_accs = [results[name]['mean_cv_score'] for name in model_names]
        std_accs = [results[name]['std_cv_score'] for name in model_names]

        axes[0, 0].bar(model_names, mean_accs, yerr=std_accs, capsize=5, alpha=0.7,
                       color=['darkblue', 'darkgreen'])
        axes[0, 0].set_ylabel('Mean CV Accuracy')
        axes[0, 0].set_title('CPL Neural Network Model Comparison')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].tick_params(axis='x', rotation=45)
        for i, (mean_acc, std_acc) in enumerate(zip(mean_accs, std_accs)):
            axes[0, 0].text(i, mean_acc + std_acc + 0.01, f'{mean_acc:.3f}±{std_acc:.3f}',
                           ha='center', va='bottom')

        # Box plot of fold accuracies
        fold_data = [results[name]['fold_scores'] for name in model_names]
        axes[0, 1].boxplot(fold_data, labels=model_names)
        axes[0, 1].set_ylabel('Fold Accuracy')
        axes[0, 1].set_title('Cross-Validation Fold Distribution')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].tick_params(axis='x', rotation=45)

        # Model architecture comparison
        if len(results) >= 2:
            model1, model2 = list(results.keys())[:2]
            param_counts = [results[model1]['fold_details'][0]['model_parameters'],
                           results[model2]['fold_details'][0]['model_parameters']]
            axes[1, 0].bar([model1, model2], param_counts, alpha=0.7, color=['darkblue', 'darkgreen'])
            axes[1, 0].set_ylabel('Number of Parameters')
            axes[1, 0].set_title('Model Complexity Comparison')
            axes[1, 0].tick_params(axis='x', rotation=45)
            for i, count in enumerate(param_counts):
                axes[1, 0].text(i, count + max(param_counts)*0.01, f'{count:,}',
                               ha='center', va='bottom')

        # Confusion matrix for best model
        best_model = max(results.keys(), key=lambda k: results[k]['mean_cv_score'])
        best_result = results[best_model]

        all_preds = []
        all_labels = []
        for fold_detail in best_result['fold_details']:
            all_preds.extend(fold_detail['predictions'])
            all_labels.extend(fold_detail['true_labels'])

        cm = confusion_matrix(all_labels, all_preds)
        class_labels = [label_map[i] for i in sorted(label_map.keys())]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1],
                    xticklabels=class_labels, yticklabels=class_labels)
        axes[1, 1].set_title(f'Overall Confusion Matrix - {best_model}')
        axes[1, 1].set_ylabel('True Label')
        axes[1, 1].set_xlabel('Predicted Label')

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'cpl_neural_network_results.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Print summary
        print("\nRESULTS SUMMARY:")
        for model_name, result in results.items():
            print(f"\n{model_name}:")
            print(f"  Mean CV Accuracy: {result['mean_cv_score']:.4f} ± {result['std_cv_score']:.4f}")
            print(f"  Fold Scores: {[f'{score:.4f}' for score in result['fold_scores']]}")
            print(f"  Parameters: {result['fold_details'][0]['model_parameters']:,}")

        # Save final comparison results
        comparison_summary = {
            'run_id': RUN_ID,
            'paper_reference': 'Chemical Physics Letters, Volume 787, January 2022',
            'authors': 'Travon Cooman et al., West Virginia University',
            'dataset_type': DATASET_TYPE,
            'dataset_info': {
                'num_samples': X.shape[0],
                'num_features': X.shape[1],
                'num_classes': len(label_map),
                'classes': [int(v) for v in label_map.values()]
            },
            'results': results,
            'best_model': max(results.keys(), key=lambda k: results[k]['mean_cv_score'])
        }

        with open(OUTPUT_DIR / 'cpl_neural_network_summary.json', 'w') as f:
            json.dump(comparison_summary, f, indent=4, default=str)

        print(f"\n🏆 Best CPL Model: {comparison_summary['best_model']} with accuracy {results[comparison_summary['best_model']]['mean_cv_score']:.4f}")
        print(f"\n All CPL models saved to: {OUTPUT_DIR}")
        print(f"Results and plots saved for further analysis")

    else:
        print("No CPL models were successfully trained!")

if __name__ == "__main__":
    main()