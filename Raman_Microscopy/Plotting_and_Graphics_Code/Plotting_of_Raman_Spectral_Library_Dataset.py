"""
Author: Dr. Joseph M Levermore
Date: 10.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script functions as a comprehensive data exploration and visualisation tool for spectral datasets (ATR-FTIR/Raman). It loads a consolidated spectral library, computes descriptive statistics (mean, standard deviation) for each polymer class, and generates high-resolution summary plots . The script visualises class distributions and overlays variance bands on average spectra to assess intra-class homogeneity, facilitating the rapid quality assessment of large-scale spectral databases before model training.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilise this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from collections import Counter

# File paths
file_path = '{user_directory}/atr_ftir_microplastic_augmented_balanced_plastic_spectral_dataset.txt'
output_path = '{user_directory}/updatedRamanPlasticsReferenceDataset_updated.txt'
plots_dir = '{user_directory}/plots/plot_output'
average_plots_dir = os.path.join(plots_dir, 'average_spectra')

# Create plots directories if they don't exist
os.makedirs(plots_dir, exist_ok=True)
os.makedirs(average_plots_dir, exist_ok=True)

# Load the dataset
print(f"Loading dataset from {file_path}...")
try:
    df = pd.read_csv(file_path, sep=',', header=0)
    print(f"Successfully loaded dataset with {len(df)} rows and {len(df.columns)} columns.")
except Exception as e:
    # Try with tab delimiter if comma fails
    print(f"Error with comma delimiter: {str(e)}")
    print("Trying with tab delimiter...")
    df = pd.read_csv(file_path, sep='\t', header=0)
    print(f"Successfully loaded dataset with tab delimiter.")

# Identify the label column
if 'label' in df.columns:
    label_col = 'label'
elif 'Label' in df.columns:
    label_col = 'Label'
else:
    potential_cols = [col for col in df.columns if 'label' in col.lower()]
    if potential_cols:
        label_col = potential_cols[0]
    else:
        # Assume it's the second column
        label_col = df.columns[1]
    print(f"Using {label_col} as the label column")

# Count samples per class
class_counts = df[label_col].value_counts().sort_index()
print("\nClass distribution:")
print(class_counts)

non_feature_cols = df.columns[:2].tolist()
feature_cols = [col for col in df.columns if col not in non_feature_cols]

print(f"\nNon-feature columns: {non_feature_cols}")
print(f"Found {len(feature_cols)} feature columns")

# Plot class distribution
plt.figure(figsize=(14, 6))
class_counts.plot(kind='bar', color='lightgreen')
plt.title('Class Distribution')
plt.xlabel('Class Label')
plt.ylabel('Number of Samples')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'class_distribution.png'))
plt.show()

# Try to convert feature column names to numeric values for plotting
try:
    x_values = [float(col) for col in feature_cols]
except ValueError:
    # If we can't convert to float, just use the column indices
    x_values = list(range(len(feature_cols)))

# Get all unique class IDs from the dataset
unique_classes = sorted(df[label_col].unique())

# Determine how many subplots we need (let's do a grid)
n_cols = 4  # 4 columns
n_rows = (len(unique_classes) + n_cols - 1) // n_cols  # Ceiling division for rows

# Create one large figure for all subplots
plt.figure(figsize=(n_cols * 5, n_rows * 4))
plt.suptitle('Average Spectra by Class with Standard Deviation', fontsize=16)

# Loop through each unique class ID and create its subplot
for idx, class_id in enumerate(unique_classes):
    # Calculate the subplot position
    subplot_idx = idx + 1
    
    # Get all spectra for this label
    label_df = df[df[label_col] == class_id]
    
    # Extract just the spectra columns
    spectra_data = label_df[feature_cols].values
    
    # Calculate average and standard deviation
    average_spectrum = np.mean(spectra_data, axis=0)
    std_deviation = np.std(spectra_data, axis=0)
    
    # Calculate upper and lower bounds
    upper_bound = average_spectrum + std_deviation
    lower_bound = average_spectrum - std_deviation
    
    # Add subplot
    plt.subplot(n_rows, n_cols, subplot_idx)
    
    # Plot average with standard deviation
    plt.plot(x_values, average_spectrum, color='red', 
            label=f'Class {class_id} (n={len(label_df)})')
    plt.plot(x_values, upper_bound, color='#EEEEEE', linestyle='-')
    plt.plot(x_values, lower_bound, color='#EEEEEE', linestyle='-')
    plt.fill_between(x_values, lower_bound, upper_bound, 
                    alpha=0.5, color='#dddddd')
    
    plt.title(f'Class {class_id}')
    plt.legend(loc='upper right', fontsize='small')
    
    # Only add x and y labels for the bottom and left plots
    if subplot_idx > (n_rows - 1) * n_cols:  # Bottom row
        plt.xlabel('Raman shifts' if all(isinstance(x, float) for x in x_values) else 'Feature Index')
    if (subplot_idx - 1) % n_cols == 0:  # Left column
        plt.ylabel('Intensity')
        
    # Add a grid
    plt.grid(True, alpha=0.3)
    
    # Also save individual plot for this class
    plt.figure(figsize=(10, 8))
    plt.plot(x_values, average_spectrum, color='red', 
            label=f'Class {class_id} (n={len(label_df)})')
    plt.plot(x_values, upper_bound, color='#EEEEEE', linestyle='-')
    plt.plot(x_values, lower_bound, color='#EEEEEE', linestyle='-')
    plt.fill_between(x_values, lower_bound, upper_bound, 
                    alpha=0.5, color='#dddddd')
    
    plt.title(f'Average Spectrum for Class {class_id}')
    plt.legend()
    plt.xlabel('Wavenumber' if all(isinstance(x, float) for x in x_values) else 'Feature Index')
    plt.ylabel('Intensity')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(average_plots_dir, f'class_{class_id}_avg_spectrum.png'), dpi=300, bbox_inches='tight')
    plt.show()
    plt.figure(1)

# Adjust layout for the main figure
plt.tight_layout(rect=[0, 0, 1, 0.97])  # Make room for suptitle
plt.savefig(os.path.join(plots_dir, 'all_classes_avg_spectra.png'), 
           dpi=300, bbox_inches='tight')
plt.show()

# Create a combined subplot with classes arranged in order
# This creates a more compact visualization
plt.figure(figsize=(20, 15))
plt.suptitle('Average Spectra by Class with Standard Deviation', fontsize=18)

# Determine the number of classes to show per row and total number of rows
classes_per_row = 4
total_rows = (len(unique_classes) + classes_per_row - 1) // classes_per_row

# Loop through each unique class ID
for idx, class_id in enumerate(unique_classes):
    # Calculate row and column index
    row_idx = idx // classes_per_row
    col_idx = idx % classes_per_row
    
    # Calculate the subplot index (1-based)
    subplot_idx = row_idx * classes_per_row + col_idx + 1
    
    # Create subplot
    plt.subplot(total_rows, classes_per_row, subplot_idx)
    
    # Get data for this class
    label_df = df[df[label_col] == class_id]
    
    # Extract spectra data
    spectra_data = label_df[feature_cols].values
    
    # Calculate statistics
    average_spectrum = np.mean(spectra_data, axis=0)
    std_deviation = np.std(spectra_data, axis=0)
    upper_bound = average_spectrum + std_deviation
    lower_bound = average_spectrum - std_deviation
    
    # Plot the data
    plt.plot(x_values, average_spectrum, color='red', 
            label=f'Class {class_id} (n={len(label_df)})')
    plt.fill_between(x_values, lower_bound, upper_bound, 
                    alpha=0.5, color='#dddddd')
    
    # Normalize y-axis to 0-1 range for consistency across plots
    ymin, ymax = plt.ylim()
    data_range = ymax - ymin
    if data_range > 0:  # Avoid division by zero
        plt.ylim(0, 1)
    
    plt.title(f'Class {class_id}')
    plt.legend(loc='upper right', fontsize='x-small')
    
    # Only show x-axis label on bottom row
    if row_idx == total_rows - 1:
        plt.xlabel('Raman Shifts')
    
    # Only show y-axis label on leftmost column
    if col_idx == 0:
        plt.ylabel('Intensity')
    
    plt.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout(rect=[0, 0, 1, 0.97])  
plt.savefig(os.path.join(plots_dir, 'all_classes_compact_visualization.png'), 
           dpi=300, bbox_inches='tight')
plt.show()

# Calculate and print summary statistics for each class
print("\nSummary Statistics by Class:")
print("-" * 50)

for class_id in unique_classes:
    # Get data for this class
    label_df = df[df[label_col] == class_id]
    
    # Extract spectra data
    spectra_data = label_df[feature_cols].values
    
    # Calculate statistics
    samples = len(label_df)
    avg_intensity = np.mean(spectra_data)
    std_dev_intensity = np.std(spectra_data)
    min_intensity = np.min(spectra_data)
    max_intensity = np.max(spectra_data)
    
    # Printing statistics
    print(f"Class {class_id}:")
    print(f"  Samples: {samples}")
    print(f"  Average Intensity: {avg_intensity:.4f}")
    print(f"  Standard Deviation: {std_dev_intensity:.4f}")
    print(f"  Min Intensity: {min_intensity:.4f}")
    print(f"  Max Intensity: {max_intensity:.4f}")
    print("-" * 50)

print("\nProcessing complete!")