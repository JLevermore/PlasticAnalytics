"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a rigorous data augmentation and balancing workflow for FTIR spectral datasets to address class imbalance. It employs a hybrid strategy, utilising random undersampling for majority classes and the Synthetic Minority Over-sampling Technique (SMOTE) for minority classes to generate realistic synthetic spectra . The pipeline includes comprehensive validation steps, generating comparative visualisations of spectral variability and mean profiles to ensure the physical plausibility of the synthetic data prior to machine learning model training.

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
from sklearn.utils import resample
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from collections import Counter
import os
from google.colab import files

# Create plots directory
plots_dir = '/content/drive/MyDrive/FTIRDatabase/balance_plots'
os.makedirs(plots_dir, exist_ok=True)

# Upload dataset
file_path = '/content/drive/MyDrive/FTIRDatabase/balanced_ATR_dataset_reindexed.txt'

# Target sample count per class
TARGET_SAMPLES = 4500

# Maximum samples to take from any class
MAX_SAMPLES_FROM_CLASS = 5000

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


# Identify the label column
if 'reindexed_label' in df.columns:
    label_col = 'reindexed_label'
elif 'Label' in df.columns:
    label_col = 'Label'
else:
    # Try to find a column with 'label' in the name
    potential_cols = [col for col in df.columns if 'label' in col.lower()]
    if potential_cols:
        label_col = potential_cols[0]
    else:
        # Assume it's the second column
        label_col = df.columns[1]
    print(f"Using {label_col} as the label column")

# Ensure labels are integers for SMOTE
print("Converting labels to integers...")
df[label_col] = df[label_col].astype(int)

# Count samples per class
class_counts = df[label_col].value_counts().sort_index()
print("\nOriginal class distribution:")
print(class_counts)

# Identify the feature columns (assuming all columns except the first two are features)
non_feature_cols = ['reindexed_label', 'sample_name', 'corr-assignment', 'correlation', 'Label']
feature_cols = df.columns[4:-1]
print(f"\nNon-feature columns: {non_feature_cols}")
print(f"Found {len(feature_cols)} feature columns")
print(f"First few feature columns: {feature_cols[:5]}")

# First, we need to undersample very large classes
undersampled_df = pd.DataFrame(columns=df.columns)

print("\nUndersampling very large classes first...")
for class_label in class_counts.index:
    class_df = df[df[label_col] == class_label]
    original_count = len(class_df)

    if original_count > MAX_SAMPLES_FROM_CLASS:
        # Undersample
        class_df = resample(
            class_df,
            replace=False,
            n_samples=MAX_SAMPLES_FROM_CLASS,
            random_state=42
        )
        print(f"Class {class_label}: {original_count} → {len(class_df)} samples (undersampled)")

    undersampled_df = pd.concat([undersampled_df, class_df])

# Extract features and labels for SMOTE
X = undersampled_df[feature_cols].values
y = undersampled_df[label_col].values

# Get current class distribution after undersampling
print("\nClass distribution after undersampling large classes:")
counter = Counter(y)
for class_label, count in sorted(counter.items()):
    print(f"Class {class_label}: {count} samples")

# Determine sampling strategy for SMOTE
sampling_strategy = {}
for class_label, count in counter.items():
    if count < 6:  # Too few samples for SMOTE
        sampling_strategy[class_label] = count  
    elif count < TARGET_SAMPLES:
        sampling_strategy[class_label] = TARGET_SAMPLES
    else:
        sampling_strategy[class_label] = count  

# Apply SMOTE to create synthetic samples
print("\nApplying SMOTE to generate synthetic samples...")
try:
    # Double-check that y contains only integer labels
    if not np.issubdtype(y.dtype, np.integer):
        print("Converting labels to integers for SMOTE...")
        y = y.astype(int)

    # Apply SMOTE with the calculated strategy
    smote = SMOTE(sampling_strategy=sampling_strategy,
                  random_state=42,
                  k_neighbors=min(5, min(counter.values())-1))
    X_resampled, y_resampled = smote.fit_resample(X, y)

    # Convert back to dataframe
    resampled_df = pd.DataFrame(X_resampled, columns=feature_cols)
    resampled_df[label_col] = y_resampled

    # Add back the non-feature columns (like file_name)
    if len(non_feature_cols) > 1:
        first_col = non_feature_cols[0]
        resampled_df[first_col] = "synthetic_sample"

        # Copy values for original samples
        original_indices = resampled_df.index < len(undersampled_df)
        resampled_df.loc[original_indices, first_col] = undersampled_df[first_col].values

    # Create final balanced dataframe
    balanced_df = resampled_df

    # Track final class counts
    final_class_counts = dict(Counter(y_resampled))
    print("SMOTE successfully applied!")

except Exception as e:
    print(f"SMOTE failed with error: {str(e)}")
    print("Falling back to standard oversampling method...")

    # Fallback to traditional oversampling if SMOTE fails
    balanced_df = pd.DataFrame(columns=undersampled_df.columns)
    final_class_counts = {}

    for class_label in counter.keys():
        class_df = undersampled_df[undersampled_df[label_col] == class_label]
        original_count = len(class_df)

        if original_count < TARGET_SAMPLES:
            class_df = resample(
                class_df,
                replace=True,
                n_samples=TARGET_SAMPLES,
                random_state=42
            )
            print(f"Class {class_label}: {original_count} → {len(class_df)} samples (oversampled)")
        else:
            print(f"Class {class_label}: {original_count} samples (unchanged)")

        balanced_df = pd.concat([balanced_df, class_df])
        final_class_counts[class_label] = len(class_df)

# Print results of balancing
print("\nFinal class distribution after balancing:")
for class_label in sorted(final_class_counts.keys()):
    original = class_counts.get(class_label, 0)
    final = final_class_counts.get(class_label, 0)
    print(f"Class {class_label}: {original} → {final} samples")

# Shuffle the balanced dataset
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Create a flag column to identify synthetic samples
is_synthetic = balanced_df.index >= len(undersampled_df)
balanced_df['is_synthetic'] = is_synthetic

# Create a dictionary mapping class numbers to class names
class_name_mapping = {
    0: 'PA (Polyamide)',
    1: 'PE (Polyethylene)',
    2: 'PET (Polyethylene terephthalate)',
    3: 'PP (Polypropylene)',
    4: 'PS (Polystyrene)',
    5: 'PVC (Polyvinyl chloride)',
    6: 'PBT (Polybutylene terephthalate)',
    7: 'PCL (Polychloroprene)',
    8: 'PBA (Polybutadiene acrylonitrile)',
    9: 'SA (Styrene acrylonitrile)',
    10: 'PC (Polycarbonate)',
    11: 'PLA (Polylactic acid)',
    12: 'PMMA (Polymethyl methacrylate)',
    13: 'EP (Ethylene propylene)',
    14: 'PU (Polyurethane)',
}

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# Select two classes for visualization
# Pick classes that had to be oversampled significantly
oversampling_ratios = {}
for c in class_counts.index:
    original = class_counts.get(c, 0)
    final = final_class_counts.get(c, 0)
    if original > 0 and original < TARGET_SAMPLES:
        oversampling_ratios[c] = final / original

# Get the top 2 most oversampled classes
if len(oversampling_ratios) >= 2:
    visualization_classes = sorted(oversampling_ratios.items(), key=lambda x: x[1], reverse=True)[:2]
    visualization_classes = [c[0] for c in visualization_classes]
else:
    # If not enough oversampled classes, just pick the first two classes
    visualization_classes = [4,6]

visualization_classes = [0,1]
print(f"\nVisualizing classes: {visualization_classes}")
for c in visualization_classes:
    class_name = class_name_mapping.get(c, f"Class {c}")
    print(f"  - {c}: {class_name}")

# Try to convert feature column names to numeric values for plotting
try:
    x_values = [float(col) for col in feature_cols]
    x_label = 'Raman shifts (cm⁻¹)'
except:
    # If feature columns can't be converted to numeric, use column indices
    x_values = list(range(len(feature_cols)))
    x_label = 'Feature Index'

# Color scheme for better visibility
original_color = '#1f77b4'  # blue
synthetic_color = '#d62728'  # red
mean_color = '#2ca02c'      # green

# Create visualizations for the selected classes side by side
fig, axes = plt.subplots(1, 2, figsize=(20, 10))

for idx, class_label in enumerate(visualization_classes):
    # Get the class name for the title
    class_name = class_name_mapping.get(class_label, f"Class {class_label}")

    # Get original samples for this class
    original_samples = df[df[label_col] == class_label]
    original_count = len(original_samples)

    # Get synthetic samples for this class
    synthetic_samples = balanced_df[(balanced_df[label_col] == class_label) &
                                   (balanced_df['is_synthetic'])]

    # Sample up to 10 original and 10 synthetic samples for clarity
    original_to_plot = original_samples.sample(min(25, original_count))
    synthetic_to_plot = synthetic_samples.sample(min(25, len(synthetic_samples)))

    # Plot on the appropriate subplot
    ax = axes[idx]

    # Plot original samples
    for i, (_, sample) in enumerate(original_to_plot.iterrows()):
        ax.plot(x_values, sample[feature_cols].values, '-',
                color=original_color, alpha=0.7, linewidth=1,
                label='Original' if i == 0 else None)

    # Plot synthetic samples
    for i, (_, sample) in enumerate(synthetic_to_plot.iterrows()):
        ax.plot(x_values, sample[feature_cols].values, '--',
                color=synthetic_color, alpha=0.7, linewidth=1,
                label='Synthetic' if i == 0 else None)

    ax.set_title(f'{class_name}', fontweight='bold')
    ax.set_xlabel(x_label, fontweight='bold')
    ax.set_ylabel('Intensity', fontweight='bold')
    ax.set_xlim(4000, 400)

    # Create a more prominent legend with a border
    legend = ax.legend(loc='upper right', frameon=True, framealpha=0.95)
    legend.get_frame().set_linewidth(1.0)

    # Add a grid but make it subtle
    ax.grid(True, alpha=0.3, linestyle='--')

plt.suptitle('Original vs Synthetic Data Comparison', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'original_vs_synthetic_comparison.png'), dpi=300)
plt.show()

# Update the other visualization plots to also include class names
fig, axes = plt.subplots(2, 2, figsize=(20, 16))

for idx, class_label in enumerate(visualization_classes):
    # Get the class name for the title
    class_name = class_name_mapping.get(class_label, f"Class {class_label}")

    # Get all original samples for this class
    original_samples = df[df[label_col] == class_label]

    # Get all synthetic samples for this class
    synthetic_samples = balanced_df[(balanced_df[label_col] == class_label) &
                                  (balanced_df['is_synthetic'])]

    # 1. Plot all original samples overlaid
    ax1 = axes[0, idx]
    for _, sample in original_samples.iterrows():
        ax1.plot(x_values, sample[feature_cols].values, '-',
                color=original_color, alpha=0.1, linewidth=0.5)

    # Add mean of original samples
    original_mean = original_samples[feature_cols].mean()
    ax1.plot(x_values, original_mean.values, '-',
            color=mean_color, linewidth=2.5, label='Mean')

    ax1.set_title(f'{class_name}: Original Samples (n={len(original_samples)})', fontweight='bold')
    ax1.set_xlabel(x_label, fontweight='bold')
    ax1.set_ylabel('Intensity', fontweight='bold')

    # Create a more prominent legend with a border
    legend1 = ax1.legend(loc='upper right', frameon=True, framealpha=0.95)
    legend1.get_frame().set_linewidth(1.0)

    ax1.grid(True, alpha=0.3, linestyle='--')

    # 2. Plot all synthetic samples overlaid
    ax2 = axes[1, idx]
    for _, sample in synthetic_samples.iterrows():
        ax2.plot(x_values, sample[feature_cols].values, '-',
                color=synthetic_color, alpha=0.1, linewidth=0.5)

    # Add mean of synthetic samples
    synthetic_mean = synthetic_samples[feature_cols].mean()
    ax2.plot(x_values, synthetic_mean.values, '-',
            color=mean_color, linewidth=2.5, label='Mean')

    ax2.set_title(f'{class_name}: Synthetic Samples (n={len(synthetic_samples)})', fontweight='bold')
    ax2.set_xlabel(x_label, fontweight='bold')
    ax2.set_ylabel('Intensity', fontweight='bold')

    # Create a more prominent legend with a border
    legend2 = ax2.legend(loc='upper right', frameon=True, framealpha=0.95)
    legend2.get_frame().set_linewidth(1.0)

    ax2.grid(True, alpha=0.3, linestyle='--')

plt.suptitle('Diversity of Original vs Synthetic Samples', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'synthetic_diversity_comparison.png'))
plt.show()

# Update the variability analysis plot to also include class names
fig, axes = plt.subplots(1, 2, figsize=(20, 10))

for idx, class_label in enumerate(visualization_classes):
    # Get the class name for the title
    class_name = class_name_mapping.get(class_label, f"Class {class_label}")

    # Get data for this class
    original_samples = df[df[label_col] == class_label][feature_cols]
    synthetic_samples = balanced_df[(balanced_df[label_col] == class_label) &
                                  (balanced_df['is_synthetic'])][feature_cols]

    # Calculate standard deviation for each feature
    original_std = original_samples.std()
    synthetic_std = synthetic_samples.std()

    # Plot standard deviations
    ax = axes[idx]
    ax.plot(x_values, original_std.values, '-',
           color=original_color, linewidth=2.5, label='Original Std Dev')
    ax.plot(x_values, synthetic_std.values, '--',
           color=synthetic_color, linewidth=2.5, label='Synthetic Std Dev')

    ax.set_title(f'{class_name}: Variability Comparison', fontweight='bold')
    ax.set_xlabel(x_label, fontweight='bold')
    ax.set_ylabel('Standard Deviation', fontweight='bold')

    # Create a more prominent legend with a border
    legend = ax.legend(loc='upper right', frameon=True, framealpha=0.95, fontsize=12)
    legend.get_frame().set_linewidth(1.0)

    ax.grid(True, alpha=0.3, linestyle='--')

    # Add text showing sample counts
    ax.text(0.05, 0.95,
            f"Original samples: {len(original_samples)}\nSynthetic samples: {len(synthetic_samples)}",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.7))

plt.suptitle('Variability Analysis: Original vs Synthetic Data', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'variability_comparison.png'))
plt.show()


# Additional visualization to show the diversity of synthetic samples
fig, axes = plt.subplots(2, 2, figsize=(20, 16))

for idx, class_label in enumerate(visualization_classes):
    # Get all original samples for this class
    original_samples = df[df[label_col] == class_label]

    # Get all synthetic samples for this class
    synthetic_samples = balanced_df[(balanced_df[label_col] == class_label) &
                                  (balanced_df['is_synthetic'])]

    # 1. Plot all original samples overlaid
    ax1 = axes[0, idx]
    for _, sample in original_samples.iterrows():
        ax1.plot(x_values, sample[feature_cols].values, 'b-',
                alpha=0.1, linewidth=0.5)

    # Add mean of original samples
    original_mean = original_samples[feature_cols].mean()
    ax1.plot(x_values, original_mean.values, 'k-',
            linewidth=2, label='Mean')

    ax1.set_title(f'Class {class_label}: All {len(original_samples)} Original Samples')
    ax1.set_xlabel(x_label)
    ax1.set_ylabel('Intensity')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Plot all synthetic samples overlaid
    ax2 = axes[1, idx]
    for _, sample in synthetic_samples.iterrows():
        ax2.plot(x_values, sample[feature_cols].values, 'r-',
                alpha=0.1, linewidth=0.5)

    # Add mean of synthetic samples
    synthetic_mean = synthetic_samples[feature_cols].mean()
    ax2.plot(x_values, synthetic_mean.values, 'k-',
            linewidth=2, label='Mean')

    ax2.set_title(f'Class {class_label}: All {len(synthetic_samples)} Synthetic Samples')
    ax2.set_xlabel(x_label)
    ax2.set_ylabel('Intensity')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

plt.suptitle('Diversity of Original vs Synthetic Samples', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'synthetic_diversity_comparison.png'))
plt.show()

# Optional: Calculate and plot variability metrics
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

for idx, class_label in enumerate(visualization_classes):
    # Get data for this class
    original_samples = df[df[label_col] == class_label][feature_cols]
    synthetic_samples = balanced_df[(balanced_df[label_col] == class_label) &
                                  (balanced_df['is_synthetic'])][feature_cols]

    # Calculate standard deviation for each feature
    original_std = original_samples.std()
    synthetic_std = synthetic_samples.std()

    # Plot standard deviations
    ax = axes[idx]
    ax.plot(x_values, original_std.values, 'b-',
           linewidth=2, label='Original Std Dev')
    ax.plot(x_values, synthetic_std.values, 'r--',
           linewidth=2, label='Synthetic Std Dev')

    ax.set_title(f'Class {class_label}: Variability Comparison')
    ax.set_xlabel(x_label)
    ax.set_ylabel('Standard Deviation')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle('Variability Analysis: Original vs Synthetic Data', fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'variability_comparison.png'))
plt.show()

print("\nBalancing and visualization complete!")
print(f"Plots saved to {plots_dir}")

# Download the plots (for Google Colab)
for filename in os.listdir(plots_dir):
    files.download(os.path.join(plots_dir, filename))

# Choose which two polymer classes to visualize
visualization_classes = [0, 1]  # PET and PS

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# Create a figure with two subplots (one for each polymer class)
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# Define colors
original_color = '#4C78A8'
synthetic_color = '#F58518'
mean_original_color = '#00205B'
mean_synthetic_color = '#A65300'

for idx, class_label in enumerate(visualization_classes):
    # Get the class name for the title
    class_name = class_name_mapping.get(class_label, f"Class {class_label}")

    # Get original and synthetic samples for this class
    original_samples = df[df[label_col] == class_label]
    synthetic_samples = balanced_df[(balanced_df[label_col] == class_label) &
                                   (balanced_df['is_synthetic'])]

    # Plot on the appropriate subplot
    ax = axes[idx]

    # Plot all original samples
    for _, sample in original_samples.iterrows():
        ax.plot(x_values, sample[feature_cols].values, '-',
                color=original_color, alpha=0.05, linewidth=0.5)

    # Plot all synthetic samples
    for _, sample in synthetic_samples.iterrows():
        ax.plot(x_values, sample[feature_cols].values, '-',
                color=synthetic_color, alpha=0.05, linewidth=0.5)

    # Calculate and plot mean spectra (highlighted)
    original_mean = original_samples[feature_cols].mean()
    synthetic_mean = synthetic_samples[feature_cols].mean()

    # Set plot properties
    ax.set_title(f'{class_name}', fontweight='bold')
    ax.set_xlabel(x_label, fontweight='bold')
    ax.set_ylabel('Intensity', fontweight='bold')
    ax.set_xlim(4000, 400)

    # Add legend with custom background
    legend = ax.legend(loc='upper right', frameon=True, framealpha=0.95)
    legend.get_frame().set_linewidth(1.0)

    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')

# Add overall title
plt.suptitle('Spectral Diversity in Expanded Dataset with Mean Profiles', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'final_dataset_diversity.png'), dpi=300)
plt.show()

# Add a second visualization to illustrate the variability within each group
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

for idx, class_label in enumerate(visualization_classes):
    # Get the class name for the title
    class_name = class_name_mapping.get(class_label, f"Class {class_label}")

    # Get original and synthetic samples for this class
    original_samples = df[df[label_col] == class_label]
    synthetic_samples = balanced_df[(balanced_df[label_col] == class_label) &
                                   (balanced_df['is_synthetic'])]

    # Calculate mean and standard deviation
    original_mean = original_samples[feature_cols].mean()
    original_std = original_samples[feature_cols].std()
    synthetic_mean = synthetic_samples[feature_cols].mean()
    synthetic_std = synthetic_samples[feature_cols].std()

    # Plot on the appropriate subplot
    ax = axes[idx]

    # Plot mean +/- standard deviation for original data
    ax.plot(x_values, original_mean.values, '-',
            color=mean_original_color, linewidth=2, label='Original Mean')
    ax.fill_between(x_values,
                    original_mean.values - original_std.values,
                    original_mean.values + original_std.values,
                    color=original_color, alpha=0.2, label='Original ±σ')

    # Plot mean +/- standard deviation for synthetic data
    ax.plot(x_values, synthetic_mean.values, '-',
            color=mean_synthetic_color, linewidth=2, label='Synthetic Mean')
    ax.fill_between(x_values,
                    synthetic_mean.values - synthetic_std.values,
                    synthetic_mean.values + synthetic_std.values,
                    color=synthetic_color, alpha=0.2, label='Synthetic ±σ')

    # Set plot properties
    ax.set_title(f'{class_name}', fontweight='bold')
    ax.set_xlabel(x_label, fontweight='bold')
    ax.set_ylabel('Intensity', fontweight='bold')
    ax.set_xlim(4000, 400)

    # Add legend with custom background
    legend = ax.legend(loc='upper right', frameon=True, framealpha=0.95)
    legend.get_frame().set_linewidth(1.0)

    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')

    # Add sample counts
    ax.text(0.05, 0.95, f"Original: {len(original_samples)}\nSynthetic: {len(synthetic_samples)}",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.7))

# Add overall title
plt.suptitle('Variability of Original and Synthetic Spectra', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'spectral_variability.png'), dpi=300)
plt.show()