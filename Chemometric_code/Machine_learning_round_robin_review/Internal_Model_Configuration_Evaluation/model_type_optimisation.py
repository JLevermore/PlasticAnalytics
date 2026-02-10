"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script functions as a comprehensive benchmarking framework for the comparative evaluation of diverse deep learning architectures—including Standard, Residual, and Inception-based CNNs, alongside Bi-LSTMs and Transformers—applied to spectral data classification. It orchestrates multi-run training cycles to generate robust statistical metrics, performance visualisations, and efficiency analyses to identify the optimal neural network strategy for FTIR and Raman spectroscopy datasets.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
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

print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")

# LSTM with attention
class Attention(nn.Module):
    """ Simple Additive Attention mechanism """
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention_layer = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_outputs):
        attention_weights = self.attention_layer(lstm_outputs)
        attention_weights = torch.tanh(attention_weights)
        attention_weights = F.softmax(attention_weights, dim=0)
        weighted_outputs = lstm_outputs * attention_weights
        context_vector = torch.sum(weighted_outputs, dim=0)
        return context_vector, attention_weights

class SpectralLSTM(nn.Module):
    def __init__(self, num_classes, input_dim=1, hidden_dim=128, lstm_layers=2, dropout=0.3):
        super(SpectralLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers
        self.num_directions = 2

        lstm_input_dim = input_dim
        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
            batch_first=False
        )
        self.attention = Attention(hidden_dim * self.num_directions)
        self.fc = nn.Linear(hidden_dim * self.num_directions, num_classes)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x):
        x = x.squeeze(1)
        x = x.unsqueeze(2)
        x = x.permute(1, 0, 2)
        lstm_outputs, (hn, cn) = self.lstm(x)
        context_vector, attention_weights = self.attention(lstm_outputs)
        context_vector = self.dropout_layer(context_vector)
        output = self.fc(context_vector)
        return output


# Inception inspired convolutional network
class InceptionModule(nn.Module):
    """
    Basic Inception-like module for 1D data.
    Uses parallel convolutions with different kernel sizes.
    """
    def __init__(self, in_channels, out_1x1, red_3x3, out_3x3, red_5x5, out_5x5, out_pool):
        """
        Args:
            in_channels: Number of input channels.
            out_1x1: Output channels for the 1x1 convolution branch.
            red_3x3: Reduction channels before the 3x3 convolution.
            out_3x3: Output channels for the 3x3 convolution branch.
            red_5x5: Reduction channels before the 5x5 convolution.
            out_5x5: Output channels for the 5x5 convolution branch.
            out_pool: Output channels after the max pooling branch.
        """
        super(InceptionModule, self).__init__()

        # 1x1 conv branch
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, out_1x1, kernel_size=1, stride=1),
            nn.BatchNorm1d(out_1x1),
            nn.ReLU(inplace=True)
        )

        # 1x1 conv -> 3x3 conv branch
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, red_3x3, kernel_size=1, stride=1),
            nn.BatchNorm1d(red_3x3),
            nn.ReLU(inplace=True),
            nn.Conv1d(red_3x3, out_3x3, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(out_3x3),
            nn.ReLU(inplace=True)
        )

        # 1x1 conv -> 5x5 conv branch
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, red_5x5, kernel_size=1, stride=1),
            nn.BatchNorm1d(red_5x5),
            nn.ReLU(inplace=True),
            nn.Conv1d(red_5x5, out_5x5, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(out_5x5),
            nn.ReLU(inplace=True)
        )

        # MaxPool -> 1x1 conv branch
        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_pool, kernel_size=1, stride=1),
            nn.BatchNorm1d(out_pool),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Pass input through each branch
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out4 = self.branch4(x)
        # Concatenate outputs along the channel dimension (dim=1)
        outputs = torch.cat([out1, out2, out3, out4], dim=1)
        return outputs

class InceptionCNN(nn.Module):
    """
    Inception-inspired CNN for spectral data classification.
    """
    def __init__(self, num_classes, sequence_length):
        """
        Args:
            num_classes (int): Number of output classes.
            sequence_length (int): The length of the input spectral sequence.
        """
        super(InceptionCNN, self).__init__()
        self.sequence_length = sequence_length

        # Initial convolutional layers (Stem)
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3), # Reduce length L/2
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1) # Reduce length L/4
        )
        current_channels = 32

        # Inception Modules
        # TODO: Adjust the channel counts based on performance/memory
        self.inception1 = InceptionModule(current_channels, out_1x1=32, red_3x3=24, out_3x3=32, red_5x5=8, out_5x5=16, out_pool=16)
        # Output channels = 32 + 32 + 16 + 16 = 96
        current_channels = 96

        self.inception2 = InceptionModule(current_channels, out_1x1=64, red_3x3=48, out_3x3=64, red_5x5=16, out_5x5=32, out_pool=32)
        # Output channels = 64 + 64 + 32 + 32 = 192
        current_channels = 192

        # Global Average Pooling
        # Adapts to any input length, outputs (batch_size, channels, 1)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        # Classifier
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(current_channels, num_classes)


    def forward(self, x):
        # x shape: (batch_size, 1, sequence_length)
        x = self.stem(x)
        x = self.inception1(x)
        x = self.inception2(x)
        # x = self.pool(x) # Uncomment if adding pooling layer
        x = self.avgpool(x) # Shape: (batch_size, num_output_channels, 1)
        x = torch.flatten(x, 1) # Shape: (batch_size, num_output_channels)
        x = self.dropout(x)
        x = self.fc(x) # Shape: (batch_size, num_classes)
        return x
    
# residual convolutional network
class ResidualModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ResidualModule, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        residual = x

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += residual
        out = F.relu(out)
        return out

class SpectralCNN(nn.Module):
    def __init__(self, num_classes):
        super(SpectralCNN, self).__init__()

        # Initial convolutional layer
        self.conv1 = nn.Conv1d(1,32, kernel_size=3, stride=1, padding=1)

        # Residual layers
        self.residual_layers = nn.ModuleList([
            ResidualModule(32, 32, kernel_size=3, stride=1, padding=1),
            ResidualModule(32, 32, kernel_size=5, stride=1, padding=2),
            ResidualModule(32, 32, kernel_size=7, stride=1, padding=3),
            ResidualModule(32, 32, kernel_size=9, stride=1, padding=4),
            ResidualModule(32, 32, kernel_size=3, stride=1, padding=1),
            ResidualModule(32, 32, kernel_size=5, stride=1, padding=2),
            ResidualModule(32, 32, kernel_size=7, stride=1, padding=3),
            ResidualModule(32, 32, kernel_size=9, stride=1, padding=4),
            ResidualModule(32, 32, kernel_size=3, stride=1, padding=1)
        ])

        # Max pooling layer
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # Fully connected layers
        self.fc1 = nn.Linear(64 * (1000 // 4), 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))

        # Applying residual layers
        for layer in self.residual_layers:
            x = layer(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Instantiate the model
num_classes = 19  # Adjust based on the number of chemical assignments
model = SpectralCNN(num_classes)

# Define your loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# standard cnn
class StandardCNN(nn.Module):
    """
    A standard 5-layer 1D CNN with increasing filter sizes for spectral data.
    """
    def __init__(self, num_classes, sequence_length):
        """
        Args:
            num_classes (int): The number of output classes.
            sequence_length (int): The length of the input spectral sequence.
        """
        super(StandardCNN, self).__init__()
        self.sequence_length = sequence_length

        # Layer 1
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/2

        # Layer 2
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/4

        # Layer 3
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/8

        # Layer 4
        self.conv4 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/16

        # Layer 5
        self.conv5 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.relu5 = nn.ReLU()
        self.pool5 = nn.MaxPool1d(kernel_size=2, stride=2) # Length becomes L/32

        # To calculate the flattened size after the final pooling layer
        # The formula is: num_filters * (sequence_length // (2**num_pooling_layers))
        flattened_size = 256 * (self.sequence_length // 32)
        if flattened_size == 0:
             raise ValueError(f"Sequence length {self.sequence_length} is too short for 5 pooling layers.")


        # Fully connected layers
        self.fc1 = nn.Linear(flattened_size, 512)
        self.relu6 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        # x shape: (batch_size, 1, sequence_length)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))
        x = self.pool4(self.relu4(self.conv4(x)))
        x = self.pool5(self.relu5(self.conv5(x)))

        # Flatten the output for the fully connected layer
        x = x.view(x.size(0), -1) # Shape: (batch_size, flattened_size)

        x = self.dropout(self.relu6(self.fc1(x)))
        x = self.fc2(x) # Shape: (batch_size, num_classes)
        return x
    
# transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class SpectralTransformer(nn.Module):
    def __init__(self, num_classes, sequence_length, d_model=64, nhead=4, num_encoder_layers=3, dim_feedforward=256, dropout=0.1):
        super(SpectralTransformer, self).__init__()
        self.d_model = d_model
        self.input_embedding = nn.Conv1d(1, d_model, kernel_size=3, padding=1)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=sequence_length)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_encoder_layers
        )
        self.output_layer = nn.Linear(d_model, num_classes)

    def forward(self, x):
        x = self.input_embedding(x)
        x = x.permute(2, 0, 1)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=0)
        output = self.output_layer(x)
        return output
    
# Test CUDA
a = np.random.randn(5)
b = torch.from_numpy(a)
b = b.to('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Test tensor on device: {b.device}")

from google.colab import drive
import os
if not os.path.exists("/content/drive"):
    print("Mounting Google Drive...")
    drive.mount('/content/drive')
else:
    print("Google Drive already mounted.")

# Load your dataset
print("Loading dataset...")
file_path = '/content/drive/MyDrive/RamanDatabase/balanced_raman_dataset.txt'
# Load the dataset
print(f"Loading dataset from {file_path}...")
try:
    df = pd.read_csv(file_path, sep=',', header=0)
    print(f"Successfully loaded dataset with {len(df)} rows and {len(df.columns)} columns.")
    print(df.head(5))
except Exception as e:
    # Try with tab delimiter if comma fails
    print(f"Error with comma delimiter: {str(e)}")
    print("Trying with tab delimiter...")
    df = pd.read_csv(file_path, sep='\t', header=0)
    print(f"Successfully loaded dataset with tab delimiter.")

# Prepare data
X = df.iloc[:, 2:].values  # Feature matrix
y = df['Label'].values  # Labels
sequence_length = X.shape[1]  # Should be your spectral length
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
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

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

    # Use zero_division=0 to prevent errors if a class is not predicted
    class_report_dict = classification_report(test_labels, test_predictions, output_dict=True, zero_division=0)

    # Extract macro-averaged metrics (as percentages)
    macro_avg = class_report_dict.get('macro avg', {})
    test_precision = macro_avg.get('precision', 0.0) * 100
    test_recall = macro_avg.get('recall', 0.0) * 100
    test_f1 = macro_avg.get('f1-score', 0.0) * 100

    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print(f"Test Precision (Macro): {test_precision:.2f}%")
    print(f"Test Recall (Macro): {test_recall:.2f}%")
    print(f"Test F1-Score (Macro): {test_f1:.2f}%")

    # Model statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model_save_path = f'/content/drive/MyDrive/RamanDatabase/model_type_review/{model_name.lower()}_trained_model_weights_June_2025.pth'
    torch.save(model.state_dict(), model_save_path)
    print(f"Model weights saved to: {model_save_path}")

    complete_model_path = f'/content/drive/MyDrive/RamanDatabase/model_type_review/{model_name.lower()}_complete_model_June_2025.pth'
    torch.save(model, complete_model_path)
    print(f"Complete model saved to: {complete_model_path}")

    # Save predictions for analysis
    predictions_df = pd.DataFrame({
        'Predictions': test_predictions,
        'True Labels': test_labels
    })
    pred_save_path = f'/content/drive/MyDrive/RamanDatabase/model_type_review/{model_name.lower()}_predictions_and_labels_June_2025.txt'
    predictions_df.to_csv(pred_save_path, sep='\t', index=False)
    print(f"Predictions saved to: {pred_save_path}")

    # Results summary
    results = {
        'model_name': model_name,
        'test_accuracy': test_accuracy,
        'test_precision': test_precision, 
        'test_recall': test_recall,       
        'test_f1': test_f1,               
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
        'classification_report': class_report_dict, # Use the calculated dict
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
        print(f"Error loading model: {e}")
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
    axes[1, 0].set_title('Efficiency Analysis\n(Color = Model Size)', fontsize=14, fontweight='bold')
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
    plt.savefig('/content/drive/MyDrive/RamanDatabase/model_type_review/reporting/model_comparison_comprehensive.png', dpi=300, bbox_inches='tight')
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
    print("FINAL MODEL COMPARISON SUMMARY")
    print("="*80)
    print(summary_df.to_string(index=False))
    print("="*80)

    # Save to CSV
    summary_df.to_csv('/content/drive/MyDrive/RamanDatabase/model_type_review/reporting/model_comparison_summary_March_2025.csv', index=False)
    print(f"Summary saved to: /content/drive/MyDrive/RamanDatabase/model_type_review/reporting/model_comparison_summary_March_2025.csv")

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

    print(f"Starting comparison of {len(models_to_compare)} models...")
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
            print(f" ERROR training {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # Generate comprehensive comparison
    if all_results:
        print(f"\n{'='*80}")
        print("GENERATING COMPARISON ANALYSIS")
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
        print(f"Training Time: {all_results[best_model]['total_training_time']:.1f} seconds")
        print(f"Parameters: {all_results[best_model]['total_params']:,}")
        print(f"Best Model Path: {all_results[best_model]['complete_model_path']}")

        # Performance insights
        accuracies = [results['test_accuracy'] for results in all_results.values()]
        times = [results['total_training_time'] for results in all_results.values()]

        print(f" 	• Accuracy range: {min(accuracies):.1f}% - {max(accuracies):.1f}%")
        print(f" 	• Training time range: {min(times):.1f}s - {max(times):.1f}s")
        print(f" 	• Performance spread: {max(accuracies) - min(accuracies):.1f} percentage points")

        print(f"\nAnalysis complete! All models saved for future use.")
        # Show how to load models in the future
        print(f" 	# Load complete model:")
        print(f" 	model = torch.load('{all_results[best_model]['complete_model_path']}')")
        print(f" 	# OR load weights only:")
        print(f" 	model = {best_model}(num_classes)")
        print(f" 	model.load_state_dict(torch.load('{all_results[best_model]['model_save_path']}'))")

    else:
        print("❌ No models were successfully trained!")

import time

# Dictionary to store results from multiple runs
compiled_results = {
    'SpectralCNN': {
        'test_accuracy': [],
        'test_precision': [],
        'test_recall': [],   
        'test_f1': [],        
        'training_time': [],
        'parameters': [],
        'best_val_accuracy': []
    },
    'StandardCNN': {
        'test_accuracy': [],
        'test_precision': [],
        'test_recall': [],   
        'test_f1': [],        
        'training_time': [],
        'parameters': [],
        'best_val_accuracy': []
    },
    'InceptionCNN': {
        'test_accuracy': [],
        'test_precision': [], 
        'test_recall': [],    
        'test_f1': [],       
        'training_time': [],
        'parameters': [],
        'best_val_accuracy': []
    },
    'SpectralLSTM': {
        'test_accuracy': [],
        'test_precision': [], 
        'test_recall': [],    
        'test_f1': [],       
        'training_time': [],
        'parameters': [],
        'best_val_accuracy': []
    },
    'SpectralTransformer': {
        'test_accuracy': [],
        'test_precision': [], 
        'test_recall': [],   
        'test_f1': [],        
        'training_time': [],
        'parameters': [],
        'best_val_accuracy': []
    }
}

# Run main() three times
for run in range(1, 4):
    print(f"\n\n{'='*80}")
    print(f"STARTING RUN {run}/3")
    print(f"{'='*80}\n")

    # Run the main function
    all_results = {}

    # Define all models to compare
    models_to_compare = {
        'SpectralCNN': SpectralCNN(num_classes),
        'StandardCNN': StandardCNN(num_classes, sequence_length),
        'InceptionCNN': InceptionCNN(num_classes, sequence_length),
        'SpectralLSTM': SpectralLSTM(num_classes),
        'SpectralTransformer': SpectralTransformer(num_classes, sequence_length)
    }

    # Train and evaluate each model
    for model_name, model in models_to_compare.items():
        try:
            print(f"\nTraining {model_name} - Run {run}/3...")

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

            # Store results for this run
            compiled_results[model_name]['test_accuracy'].append(results['test_accuracy'])
            compiled_results[model_name]['test_precision'].append(results['test_precision']) 
            compiled_results[model_name]['test_recall'].append(results['test_recall'])       
            compiled_results[model_name]['test_f1'].append(results['test_f1'])               
            compiled_results[model_name]['training_time'].append(results['total_training_time'])
            compiled_results[model_name]['parameters'].append(results['total_params']/1e6)  # Convert to millions
            compiled_results[model_name]['best_val_accuracy'].append(results['best_val_accuracy'])

            all_results[model_name] = results

        except Exception as e:
            print(f"  ERROR training {model_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # Save all_results for this run
    run_save_path = f'/content/drive/MyDrive/RamanDatabase/model_type_review/run{run}_results.pth'
    torch.save(all_results, run_save_path)
    print(f"\nResults for Run {run}/3 saved to {run_save_path}")

    # Wait a bit between runs to ensure system state changes
    if run < 3:
        print(f"Waiting 5 seconds before starting next run...")
        time.sleep(5)

# Save the compiled results for plotting
import pickle
with open('/content/drive/MyDrive/RamanDatabase/model_type_review/compiled_results.pkl', 'wb') as f:
    pickle.dump(compiled_results, f)

print("\nAll runs completed!")

# Cell 2: Create the publication-style plot using the compiled results
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.linewidth': 1.2,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})
# Calculate statistics
def calculate_stats(data_dict):
    stats = {}
    for model, metrics in data_dict.items():
        stats[model] = {}
        for metric, values in metrics.items():
            stats[model][metric] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'values': values
            }
    return stats

stats = calculate_stats(compiled_results)

model_display_names = {
    'StandardCNN': 'Standard CNN',
    'SpectralCNN': 'Deep Residual\nSpectral CNN',
    'SpectralLSTM': 'LSTM',
    'SpectralTransformer': 'Transformer',
    'InceptionCNN': 'Inception CNN'
}

# Create publication-quality figure
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

models = list(stats.keys())
n_models = len(models)

# BWR colormap - create beautiful colors
colors = plt.cm.RdYlBu_r(np.linspace(0.15, 0.85, n_models))

# 1. Test Accuracy with Error Bars (Top Left)
ax1 = axes[0, 0]
test_acc_means = [stats[model]['test_accuracy']['mean'] for model in models]
test_acc_stds = [stats[model]['test_accuracy']['std'] for model in models]

x_pos = np.arange(len(models))
bars1 = ax1.bar(x_pos, test_acc_means, yerr=test_acc_stds,
                alpha=0.8, color=colors, edgecolor='black', linewidth=1.2,
                error_kw={'elinewidth': 2, 'ecolor': 'black', 'capsize': 8, 'capthick': 2})

ax1.set_title('Test Accuracy Comparison', fontweight='bold', pad=20)
ax1.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels([model_display_names[model] for model in models], rotation=45, ha='right')
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim(0, 105)

# Add value labels on bars
for i, (bar, mean, std) in enumerate(zip(bars1, test_acc_means, test_acc_stds)):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + std + 1,
             f'{mean:.2f}±{std:.2f}%', ha='center', va='bottom',
             fontweight='bold', fontsize=10)

# 2. Training Time with Error Bars (Top Right)
ax2 = axes[0, 1]
train_time_means = [stats[model]['training_time']['mean']/60 for model in models]  # Convert to minutes
train_time_stds = [stats[model]['training_time']['std']/60 for model in models]

bars2 = ax2.bar(x_pos, train_time_means, yerr=train_time_stds,
                alpha=0.8, color=colors, edgecolor='black', linewidth=1.2,
                error_kw={'elinewidth': 2, 'ecolor': 'black', 'capsize': 8, 'capthick': 2})

ax2.set_title('Training Time Comparison', fontweight='bold', pad=20)
ax2.set_ylabel('Training Time (minutes)', fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels([model_display_names[model] for model in models], rotation=45, ha='right')
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, (bar, mean, std) in enumerate(zip(bars2, train_time_means, train_time_stds)):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + std + 0.5,
             f'{mean:.1f}±{std:.1f}', ha='center', va='bottom',
             fontweight='bold', fontsize=10)

# 3. Model Parameters (Bottom Left)
ax3 = axes[1, 0]
param_means = [stats[model]['parameters']['mean'] for model in models]

bars3 = ax3.bar(x_pos, param_means, alpha=0.8,
                color=colors, edgecolor='black', linewidth=1.2)

ax3.set_title('Model Size Comparison', fontweight='bold', pad=20)
ax3.set_ylabel('Parameters (Millions)', fontweight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels([model_display_names[model] for model in models], rotation=45, ha='right')
ax3.grid(True, alpha=0.3, axis='y')
ax3.set_yscale('log')  # Log scale for better visualization

# Add value labels on bars
for i, (bar, param) in enumerate(zip(bars3, param_means)):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height * 1.1,
             f'{param:.2f}M', ha='center', va='bottom',
             fontweight='bold', fontsize=10)

# 4. Best Validation Accuracy with Error Bars
ax4 = axes[1, 1]
val_acc_means = [stats[model]['best_val_accuracy']['mean'] for model in models]
val_acc_stds = [stats[model]['best_val_accuracy']['std'] for model in models]

bars4 = ax4.bar(x_pos, val_acc_means, yerr=val_acc_stds,
                alpha=0.8, color=colors, edgecolor='black', linewidth=1.2,
                error_kw={'elinewidth': 2, 'ecolor': 'black', 'capsize': 8, 'capthick': 2})

ax4.set_title('Best Validation Accuracy', fontweight='bold', pad=20)
ax4.set_ylabel('Validation Accuracy (%)', fontweight='bold')
ax4.set_xticks(x_pos)
ax4.set_xticklabels([model_display_names[model] for model in models], rotation=45, ha='right')
ax4.grid(True, alpha=0.3, axis='y')
ax4.set_ylim(0, 105)

# Add value labels on bars
for i, (bar, mean, std) in enumerate(zip(bars4, val_acc_means, val_acc_stds)):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + std + 1,
             f'{mean:.1f}±{std:.1f}%', ha='center', va='bottom',
             fontweight='bold', fontsize=10)

# Add methodology info
fig.text(0.02, 0.02,
         'Hyperparameters: 8 epochs, lr=0.001, batch_size=32, Adam optimizer\n'
         'Error bars represent standard deviation across 3 independent runs\n'
         'Note: SpectralLSTM Run 2 appears to be an outlier (6.97% accuracy)',
         fontsize=9, style='italic', ha='left')

plt.tight_layout()
plt.subplots_adjust(top=0.92, bottom=0.20)

# Save the figure
plt.savefig('/content/drive/MyDrive/RamanDatabase/model_type_review/model_comparison_publication.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('/content/drive/MyDrive/RamanDatabase/model_type_review/model_comparison_publication.pdf', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')

plt.show()

# Create a summary statistics table
print("\n" + "="*80)
print("STATISTICAL SUMMARY OF MODEL PERFORMANCE")
print("="*80)

summary_df = pd.DataFrame({
    'Model': models,
    'Test Accuracy (%)': [f"{stats[m]['test_accuracy']['mean']:.2f} ± {stats[m]['test_accuracy']['std']:.2f}" for m in models],
    'Training Time (min)': [f"{stats[m]['training_time']['mean']/60:.1f} ± {stats[m]['training_time']['std']/60:.1f}" for m in models],
    'Parameters (M)': [f"{stats[m]['parameters']['mean']:.3f}" for m in models],
    'Best Val Acc (%)': [f"{stats[m]['best_val_accuracy']['mean']:.2f} ± {stats[m]['best_val_accuracy']['std']:.2f}" for m in models]
})

# Sort by test accuracy
summary_df['sort_key'] = [stats[m]['test_accuracy']['mean'] for m in models]
summary_df = summary_df.sort_values('sort_key', ascending=False).drop('sort_key', axis=1)

print(summary_df.to_string(index=False))
print("="*80)

# Save summary to CSV
summary_df.to_csv('/content/drive/MyDrive/RamanDatabase/model_type_review/model_performance_summary.csv', index=False)
print(f"\nSummary saved to 'model_performance_summary.csv'")
print(f"Figures saved as 'model_comparison_publication.png' and 'model_comparison_publication.pdf'")

# Statistical insights
best_model = max(models, key=lambda x: stats[x]['test_accuracy']['mean'])
fastest_model = min(models, key=lambda x: stats[x]['training_time']['mean'])
smallest_model = min(models, key=lambda x: stats[x]['parameters']['mean'])

print(f"🏆 Best Accuracy: {best_model} ({stats[best_model]['test_accuracy']['mean']:.2f}%)")
print(f"⚡ Fastest Training: {fastest_model} ({stats[fastest_model]['training_time']['mean']:.1f}s)")
print(f"🔬 Smallest Model: {smallest_model} ({stats[smallest_model]['parameters']['mean']:.3f}M parameters)")

# Note about SpectralLSTM outlier
lstm_vals = stats['SpectralLSTM']['test_accuracy']['values']
print(f"\n NOTE: SpectralLSTM shows high variance (std={stats['SpectralLSTM']['test_accuracy']['std']:.1f}%)")
print(f"   Run values: {lstm_vals[0]:.1f}%, {lstm_vals[1]:.1f}%, {lstm_vals[2]:.1f}%")
print(f"   Run 2 appears to be a failed training run - consider investigation")

# Cell 7: Calculate and display comprehensive metrics table
from sklearn.metrics import precision_recall_fscore_support
import pandas as pd
import numpy as np

print("\n" + "="*80)
print("MODEL PERFORMANCE")
print("="*80)
try:
    # Creating a metrics dataframe
    comprehensive_metrics = []

    # Sort models by mean test accuracy
    sorted_models = sorted(models, key=lambda m: stats[m]['test_accuracy']['mean'], reverse=True)

    for model_name in sorted_models:
        comprehensive_metrics.append({
            'Model': model_display_names[model_name].replace('\n', ' '), # Clean up display name
            'Accuracy (%)': f"{stats[model_name]['test_accuracy']['mean']:.2f} ± {stats[model_name]['test_accuracy']['std']:.2f}",
            'Val Accuracy (%)': f"{stats[model_name]['best_val_accuracy']['mean']:.2f} ± {stats[model_name]['best_val_accuracy']['std']:.2f}",
            'Precision (%)': f"{stats[model_name]['test_precision']['mean']:.2f} ± {stats[model_name]['test_precision']['std']:.2f}",
            'Recall (%)': f"{stats[model_name]['test_recall']['mean']:.2f} ± {stats[model_name]['test_recall']['std']:.2f}",
            'F1-Score (%)': f"{stats[model_name]['test_f1']['mean']:.2f} ± {stats[model_name]['test_f1']['std']:.2f}",
            'Parameters (M)': f"{stats[model_name]['parameters']['mean']:.3f}"
        })

    # Create and display the DataFrame
    metrics_df = pd.DataFrame(comprehensive_metrics)
    print(metrics_df.to_string(index=False))
    print("="*80)

    # Save the metrics to CSV
    metrics_save_path = '/content/drive/MyDrive/RamanDatabase/model_type_review/reporting/comprehensive_performance_metrics.csv'
    metrics_df.to_csv(metrics_save_path, index=False)
    print(f"\n Comprehensive metrics saved to: {metrics_save_path}")

    # Create a summary of key findings
    best_accuracy_model = max(models, key=lambda x: stats[x]['test_accuracy']['mean'])
    # Find best F1-score, handling potential NaNs from failed runs
    best_f1_model = max(models, key=lambda x: np.nan_to_num(stats[x]['test_f1']['mean']))

    print(f"Best Accuracy: {model_display_names[best_accuracy_model].replace('\n', ' ')} ({stats[best_accuracy_model]['test_accuracy']['mean']:.2f}%)")
    print(f"Best F1-Score: {model_display_names[best_f1_model].replace('\n', ' ')} ({stats[best_f1_model]['test_f1']['mean']:.2f}%)")
    print(f"Most Balanced (Precision/Recall): {model_display_names[best_f1_model].replace('\n', ' ')} (P: {stats[best_f1_model]['test_precision']['mean']:.2f}%, R: {stats[best_f1_model]['test_recall']['mean']:.2f}%)")

except NameError as e:
    print(f"   ERROR: Could not create metrics table. Did you run Cell 6 first?")
    print(f"   (Required variables: 'stats', 'models', 'model_display_names')")
    print(f"   Error details: {e}")
except KeyError as e:
    print(f"   ERROR: A required metric (like 'test_precision') is missing.")
    print(f"   Did you update Cell 4 and Cell 5 to collect these metrics and re-run Cell 5 & 6?")
    print(f"   Error details: Missing key {e}")