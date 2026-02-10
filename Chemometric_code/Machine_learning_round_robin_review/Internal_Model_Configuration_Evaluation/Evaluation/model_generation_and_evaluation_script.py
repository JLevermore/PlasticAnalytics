"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script serves as a comprehensive benchmarking framework for evaluating diverse deep learning architectures—including Standard and Inception-based CNNs, LSTMs, and Transformers—on FTIR ATR spectral data. It automates the comparative training and validation of these models, generating detailed performance metrics, confusion matrices, and visualisations to identify the optimal neural network strategy for plastic classification.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# Import YOUR existing model classes
from inception_inspired_ccn import InceptionCNN
from standard_cnn_model_config import StandardCNN
from ren_cnn_model import SpectralCNN
from transformer_encoder_model import SpectralTransformer
from bi_directional_LSTM_with_attention import SpectralLSTM
# Check CUDA availability
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")

# Test CUDA
a = np.random.randn(5)
b = torch.from_numpy(a)
b = b.to('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Test tensor on device: {b.device}")

# Load your dataset
print("Loading dataset...")
df = pd.read_csv('Data/FTIR/databasedata/ATR/reviewed_data/atr_dataset_reviewed_dataset_restructured/atr_ftir_microplastic_augmented_balanced_plastic_spectral_dataset.txt', 
                 sep=',', header=0)

# Prepare data
X = df.iloc[:, 2:].values  # Feature matrix
y = df['Label'].values  # Labels
sequence_length = X.shape[1]  
print(f"Data shape: {X.shape}")
print(f"Sequence length: {sequence_length}")

# Convert to PyTorch tensors
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)

# Split the dataset
X_train, X_temp, y_train, y_temp = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Create DataLoader instances
train_dataset = TensorDataset(X_train.unsqueeze(1), y_train)
val_dataset = TensorDataset(X_val.unsqueeze(1), y_val)
test_dataset = TensorDataset(X_test.unsqueeze(1), y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)

# Model parameters
num_classes = len(df['Label'].unique())
print(f"Number of unique classes: {num_classes}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def train_and_evaluate_model(model, model_name, train_loader, val_loader, test_loader, device, num_epochs=8, lr=0.001):
    """
    Train and evaluate a single model with comprehensive metrics and model saving
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
    
    # Training metrics
    train_losses = []
    val_accuracies = []
    epoch_times = []
    
    # Start training
    total_start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        
        # Training phase
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        # Validation phase
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)
        
        epoch_loss = running_loss / len(train_loader)
        accuracy = 100 * correct / total
        
        train_losses.append(epoch_loss)
        val_accuracies.append(accuracy)
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, '
              f'Val Accuracy: {accuracy:.2f}%, Time: {epoch_time:.2f}s')
        
        scheduler.step(accuracy)
    
    total_training_time = time.time() - total_start_time
    
    # Test evaluation
    print(f"\nEvaluating {model_name} on test set...")
    model.eval()
    test_predictions = []
    test_labels = []
    test_correct = 0
    test_total = 0
    
    test_start_time = time.time()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            
            test_predictions.extend(predicted.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
            
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
    
    test_time = time.time() - test_start_time
    test_accuracy = 100 * test_correct / test_total
    
    # Model statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # SAVE TRAINED MODEL WEIGHTS
    model_save_path = f'./model_review/model_output/FTIR/{model_name.lower()}_trained_model_weights_June_2025.pth'
    torch.save(model.state_dict(), model_save_path)
    print(f"✅ Model weights saved to: {model_save_path}")
    
    # SAVE COMPLETE MODEL
    complete_model_path = f'model_review/model_output/FTIR/{model_name.lower()}_complete_model_June_2025.pth'
    torch.save(model, complete_model_path)
    print(f"Complete model saved to: {complete_model_path}")
    
    # Save predictions for analysis
    predictions_df = pd.DataFrame({
        'Predictions': test_predictions, 
        'True Labels': test_labels
    })
    pred_save_path = f'./model_review/model_output/FTIR/prediction_score/{model_name.lower()}_predictions_and_labels_June_2025.txt'
    predictions_df.to_csv(pred_save_path, sep='\t', index=False)
    print(f"Predictions saved to: {pred_save_path}")
    
    # Results summary
    results = {
        'model_name': model_name,
        'test_accuracy': test_accuracy,
        'total_training_time': total_training_time,
        'avg_epoch_time': np.mean(epoch_times),
        'test_time': test_time,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'final_val_accuracy': val_accuracies[-1],
        'best_val_accuracy': max(val_accuracies),
        'train_losses': train_losses,
        'val_accuracies': val_accuracies,
        'test_predictions': test_predictions,
        'test_labels': test_labels,
        'confusion_matrix': confusion_matrix(test_labels, test_predictions),
        'classification_report': classification_report(test_labels, test_predictions, output_dict=True),
        'model_save_path': model_save_path,
        'complete_model_path': complete_model_path
    }
    
    print(f"\n{model_name} Final Results:")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print(f"Training Time: {total_training_time:.1f} seconds")
    print(f"Parameters: {total_params:,}")
    print(f"Best Validation Accuracy: {max(val_accuracies):.2f}%")
    
    return results

def load_saved_model(model_class, model_path, device, *args, **kwargs):
    """
    Utility function to load a saved model for future use
    
    Usage examples:
    # Load just the weights (need to create model first):
    model = SpectralCNN(num_classes)
    model.load_state_dict(torch.load('path_to_weights.pth'))
    
    # Load complete model:
    model = torch.load('path_to_complete_model.pth')
    """
    try:
        if 'complete' in model_path:
            # Load complete model
            model = torch.load(model_path, map_location=device)
            print(f"Complete model loaded from {model_path}")
        else:
            # Load weights only
            model = model_class(*args, **kwargs)
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"Model weights loaded from {model_path}")
        
        model.to(device)
        model.eval()
        return model
    
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def plot_model_comparison(all_results):
    """Create comprehensive comparison plots"""
    
    # Extract data for plotting
    model_names = list(all_results.keys())
    test_accuracies = [all_results[name]['test_accuracy'] for name in model_names]
    training_times = [all_results[name]['total_training_time'] for name in model_names]
    param_counts = [all_results[name]['total_params']/1e6 for name in model_names]  # In millions
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # 1. Test Accuracy Comparison
    bars = axes[0, 0].bar(model_names, test_accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    axes[0, 0].set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Test Accuracy (%)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for i, (bar, v) in enumerate(zip(bars, test_accuracies)):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.5, 
                       f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 2. Training Time Comparison
    bars = axes[0, 1].bar(model_names, training_times, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    axes[0, 1].set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Training Time (seconds)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    for i, (bar, v) in enumerate(zip(bars, training_times)):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + max(training_times)*0.01, 
                       f'{v:.0f}s', ha='center', va='bottom', fontweight='bold')
    
    # 3. Parameter Count Comparison
    bars = axes[0, 2].bar(model_names, param_counts, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    axes[0, 2].set_title('Model Size Comparison', fontsize=14, fontweight='bold')
    axes[0, 2].set_ylabel('Parameters (Millions)')
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    for i, (bar, v) in enumerate(zip(bars, param_counts)):
        height = bar.get_height()
        axes[0, 2].text(bar.get_x() + bar.get_width()/2., height + max(param_counts)*0.01, 
                       f'{v:.1f}M', ha='center', va='bottom', fontweight='bold')
    
    # 4. Accuracy vs Training Time Scatter
    scatter = axes[1, 0].scatter(training_times, test_accuracies, s=200, c=param_counts, cmap='viridis', alpha=0.8, edgecolors='black')
    for i, name in enumerate(model_names):
        axes[1, 0].annotate(name, (training_times[i], test_accuracies[i]), 
                           textcoords="offset points", xytext=(0,15), ha='center', fontweight='bold')
    axes[1, 0].set_xlabel('Training Time (seconds)')
    axes[1, 0].set_ylabel('Test Accuracy (%)')
    axes[1, 0].set_title('🚀 Efficiency Analysis\n(Color = Model Size)', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[1, 0], label='Parameters (M)')
    
    # 5. Training curves
    axes[1, 1].set_title('Validation Accuracy Curves', fontsize=14, fontweight='bold')
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for i, (name, results) in enumerate(all_results.items()):
        axes[1, 1].plot(results['val_accuracies'], label=name, color=colors[i], linewidth=2, marker='o', markersize=3)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Validation Accuracy (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. Confusion matrix for best model
    best_model_name = max(all_results.keys(), key=lambda x: all_results[x]['test_accuracy'])
    best_cm = all_results[best_model_name]['confusion_matrix']
    
    im = axes[1, 2].imshow(best_cm, interpolation='nearest', cmap='Blues')
    axes[1, 2].set_title(f'Best Model Confusion Matrix\n{best_model_name}', fontsize=14, fontweight='bold')
    
    # Add colorbar
    plt.colorbar(im, ax=axes[1, 2])
    
    # Add text annotations
    thresh = best_cm.max() / 2.
    for i in range(best_cm.shape[0]):
        for j in range(best_cm.shape[1]):
            axes[1, 2].text(j, i, format(best_cm[i, j], 'd'),
                           ha="center", va="center", fontweight='bold',
                           color="white" if best_cm[i, j] > thresh else "black")
    
    axes[1, 2].set_xlabel('Predicted Label')
    axes[1, 2].set_ylabel('True Label')
    
    plt.tight_layout()
    plt.savefig('./model_review/model_output/FTIR/reporting/model_comparison_comprehensive.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_comparison_summary(all_results):
    """Create a summary table of all results"""
    
    summary_data = []
    for model_name, results in all_results.items():
        summary_data.append({
            'Model': model_name,
            'Test Accuracy (%)': f"{results['test_accuracy']:.2f}",
            'Training Time (min)': f"{results['total_training_time']/60:.1f}",
            'Parameters (M)': f"{results['total_params']/1e6:.2f}",
            'Best Val Acc (%)': f"{results['best_val_accuracy']:.2f}",
            'Avg Epoch Time (s)': f"{results['avg_epoch_time']:.1f}",
            'Test Time (s)': f"{results['test_time']:.3f}",
            'Model Path': results['complete_model_path']
        })
    
    # Sort by test accuracy
    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values('Test Accuracy (%)', ascending=False)
    
    print("\n" + "="*80)
    print("🏆 FINAL MODEL COMPARISON SUMMARY")
    print("="*80)
    print(summary_df.to_string(index=False))
    print("="*80)
    
    # Save to CSV
    summary_df.to_csv('./model_review/model_output/FTIR/reportingmodel_comparison_summary_March_2025.csv', index=False)
    print(f"\nSummary saved to: ./model_review/model_output/FTIR/reporting/model_comparison_summary_March_2025.csv")
    
    return summary_df

def main():
    """Main execution function"""
    
    # Define all models to compare
    models_to_compare = {
        'SpectralCNN': SpectralCNN(num_classes),
        'StandardCNN': StandardCNN(num_classes, sequence_length),
        'InceptionCNN': InceptionCNN(num_classes, sequence_length),
        'SpectralLSTM': SpectralLSTM(num_classes),
        'SpectralTransformer': SpectralTransformer(num_classes, sequence_length)
    }
    
    print(f"\nStarting comparison of {len(models_to_compare)} models...")
    print(f"Dataset size: {len(train_dataset)} training, {len(val_dataset)} validation, {len(test_dataset)} test samples")
    
    # Store all results
    all_results = {}
    
    # Train and evaluate each model
    for model_name, model in models_to_compare.items():
        try:
            print(f"\n{'#'*80}")
            print(f"STARTING TRAINING: {model_name}")
            print(f"{'#'*80}")
            
            results = train_and_evaluate_model(
                model=model,
                model_name=model_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                num_epochs=8,
                lr=0.001
            )
            
            all_results[model_name] = results
            
        except Exception as e:
            print(f"ERROR training {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Generate comprehensive comparison
    if all_results:
        print(f"\n{'='*80}")
        print(f"{'='*80}")
        
        # Create comparison plots
        plot_model_comparison(all_results)
        
        # Create summary table
        summary_df = create_comparison_summary(all_results)
        
        # Find best model
        best_model = max(all_results.keys(), key=lambda x: all_results[x]['test_accuracy'])
        best_accuracy = all_results[best_model]['test_accuracy']
        
        print(f"BEST PERFORMING MODEL: {best_model}")
        print(f"Best Test Accuracy: {best_accuracy:.2f}%")
        print(f"⏱Training Time: {all_results[best_model]['total_training_time']:.1f} seconds")
        print(f"Parameters: {all_results[best_model]['total_params']:,}")
        print(f"Best Model Path: {all_results[best_model]['complete_model_path']}")
        
        # Performance insights
        accuracies = [results['test_accuracy'] for results in all_results.values()]
        times = [results['total_training_time'] for results in all_results.values()]
        
        print(f"   • Accuracy range: {min(accuracies):.1f}% - {max(accuracies):.1f}%")
        print(f"   • Training time range: {min(times):.1f}s - {max(times):.1f}s")
        print(f"   • Performance spread: {max(accuracies) - min(accuracies):.1f} percentage points")
        
        print(f"\n Analysis complete! All models saved for future use.")
        
        print(f"\nTO LOAD MODELS IN FUTURE:")
        print(f"   # Load complete model:")
        print(f"   model = torch.load('{all_results[best_model]['complete_model_path']}')")
        print(f"   # OR load weights only:")
        print(f"   model = {best_model}(num_classes)")
        print(f"   model.load_state_dict(torch.load('{all_results[best_model]['model_save_path']}'))")
        
    else:
        print("No models were successfully trained!")

# Run the comparison
if __name__ == "__main__":
    main()