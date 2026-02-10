"""
Author: Dr. Joseph M Levermore
Date: 10.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a rigorous data augmentation and balancing workflow for spectral datasets (ATR-FTIR/Raman) to address class imbalance. It employs a hybrid strategy, utilising random undersampling for majority classes and the Synthetic Minority Over-sampling Technique (SMOTE) for minority classes to generate realistic synthetic spectra . The pipeline includes comprehensive validation steps, generating comparative visualisations of spectral variability and mean profiles to ensure the physical plausibility of the synthetic data prior to machine learning model training.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilise this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import pandas as pd
import numpy as np
from sklearn.utils import resample
import matplotlib.pyplot as plt
import os
from imblearn.over_sampling import SMOTE
from collections import Counter

# File paths - Raman
# file_path = 'Data/Raman/PlasticAnalyticsRamanDatabase/updatedRamanPlasticsReferenceDataset_updated.txt'

file_path = '{user_directory}/dataset-pruning/output-data/master_dataset_correlated_and_filtered.csv'
output_path = '{user_directory}/FTIR/PlasticAnalyticsRamanDatabase/balanced_ATR_dataset.txt'
plots_dir = 'FTIR_code/plots/balance_plots_new'

# Create plots directory if it doesn't exist
os.makedirs(plots_dir, exist_ok=True)

# Target sample count per class
TARGET_SAMPLES = 4000

# Maximum samples to take from any class (to avoid having too many duplicated samples)
MAX_SAMPLES_FROM_CLASS = 4500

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
if 'label' in df.columns:
    label_col = 'label'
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

# Plot original distribution
plt.figure(figsize=(14, 6))
class_counts.plot(kind='bar', color='skyblue')
plt.title('Original Class Distribution')
plt.xlabel('Class Label')
plt.ylabel('Number of Samples')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'original_distribution.png'))
plt.close()

# Identify the feature columns
non_feature_cols = df.columns[:2].tolist()
feature_cols = [col for col in df.columns if col not in non_feature_cols]

print(f"\nNon-feature columns: {non_feature_cols}")
print(f"Found {len(feature_cols)} feature columns")

# undersampling large classes 
undersampled_df = pd.DataFrame(columns=df.columns)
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
    if count < 6:  
        sampling_strategy[class_label] = count 
    elif count < TARGET_SAMPLES:
        sampling_strategy[class_label] = TARGET_SAMPLES
    else:
        sampling_strategy[class_label] = count 

# Apply SMOTE to create synthetic samples
print("\nApplying SMOTE to generate synthetic samples...")
try:
    if not np.issubdtype(y.dtype, np.integer):
        print("Converting labels to integers for SMOTE...")
        y = y.astype(int)
    
    smote = SMOTE(sampling_strategy=sampling_strategy, 
                  random_state=42,
                  k_neighbors=min(5, min(counter.values())-1))  
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    # Convert back to dataframe
    resampled_df = pd.DataFrame(X_resampled, columns=feature_cols)
    resampled_df[label_col] = y_resampled
    
    if len(non_feature_cols) > 1:  
        first_col = non_feature_cols[0] 
        resampled_df[first_col] = "synthetic_sample"
        
        # Copy values for original samples
        original_indices = resampled_df.index < len(undersampled_df)
        resampled_df.loc[original_indices, first_col] = undersampled_df[first_col].values
    
    # Create final balanced dataframe
    balanced_df = resampled_df
    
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
            # Oversample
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

# Plot balanced distribution
plt.figure(figsize=(14, 6))
pd.Series(final_class_counts).sort_index().plot(kind='bar', color='lightgreen')
plt.title('Balanced Class Distribution')
plt.xlabel('Class Label')
plt.ylabel('Number of Samples')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'balanced_distribution.png'))
plt.close()

# Compare before and after
comparison_data = pd.DataFrame({
    'Original': class_counts,
    'Balanced': pd.Series(final_class_counts)
}).fillna(0)

plt.figure(figsize=(15, 7))
comparison_data.plot(kind='bar', width=0.8)
plt.title('Class Distribution Comparison')
plt.xlabel('Class Label')
plt.ylabel('Number of Samples')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['Original', 'Balanced'])
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'distribution_comparison.png'))
plt.close()

# Save the balanced dataset
print(f"\nSaving balanced dataset to {output_path}...")
balanced_df.to_csv(output_path, sep=',', index=False)

# Calculate some statistics
original_total = len(df)
balanced_total = len(balanced_df)
print(f"\nDataset size: {original_total} → {balanced_total} samples")
print(f"Number of classes: {len(class_counts)}")

print("\nBalancing complete! Dataset saved.")
print(f"Visualization plots saved to {plots_dir}")

if len(feature_cols) > 0:
    try:
        x_values = [float(col) for col in feature_cols]
        
        # Find the most oversampled class
        oversampling_ratios = {}
        for c in class_counts.index:
            original = class_counts.get(c, 0)
            final = final_class_counts.get(c, 0)
            if original > 0 and original < TARGET_SAMPLES:
                oversampling_ratios[c] = final / original
                
        max_oversample_class = max(oversampling_ratios.items(), key=lambda x: x[1])[0]
        
        plt.figure(figsize=(12, 8))
        
        # Original samples
        original_samples = df[df[label_col] == max_oversample_class].sample(min(5, class_counts[max_oversample_class]))
        for i, (_, sample) in enumerate(original_samples.iterrows()):
            plt.plot(x_values, sample[feature_cols].values, 'b-', alpha=0.5, linewidth=1, label='Original' if i == 0 else None)
            
        # Balanced samples (only synthetic ones)
        balanced_indices = balanced_df[balanced_df[label_col] == max_oversample_class].index[class_counts[max_oversample_class]:]
        if len(balanced_indices) > 0:
            synthetic_samples = balanced_df.loc[balanced_indices].sample(min(5, len(balanced_indices)))
            for i, (_, sample) in enumerate(synthetic_samples.iterrows()):
                plt.plot(x_values, sample[feature_cols].values, 'r--', alpha=0.5, linewidth=1, label='Synthetic' if i == 0 else None)
        
        plt.title(f'Sample Spectra Comparison for Class {max_oversample_class} (most oversampled class)')
        plt.xlabel('Wavenumber')
        plt.ylabel('Intensity')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(plots_dir, f'spectra_comparison_class_{max_oversample_class}.png'))
        plt.close()
        
        random_class = np.random.choice(list(class_counts.index))
        plt.figure(figsize=(12, 8))
        
        # Original samples
        original_samples = df[df[label_col] == random_class].sample(min(5, class_counts[random_class]))
        for i, (_, sample) in enumerate(original_samples.iterrows()):
            plt.plot(x_values, sample[feature_cols].values, 'g-', alpha=0.5, linewidth=1, label='Original' if i == 0 else None)
            
        # Balanced samples
        balanced_samples = balanced_df[balanced_df[label_col] == random_class].sample(5)
        for i, (_, sample) in enumerate(balanced_samples.iterrows()):
            plt.plot(x_values, sample[feature_cols].values, 'm--', alpha=0.5, linewidth=1, label='Balanced' if i == 0 else None)
        
        plt.title(f'Sample Spectra Comparison for Class {random_class} (randomly selected)')
        plt.xlabel('Wavenumber')
        plt.ylabel('Intensity')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(plots_dir, f'spectra_comparison_class_{random_class}.png'))
        plt.close()
        
    except Exception as e:
        print(f"Could not generate spectra comparison plot: {str(e)}") 