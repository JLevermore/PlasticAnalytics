"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script facilitates the rigorous curation of FTIR spectral datasets by calculating Pearson correlation coefficients between individual sample spectra and a reference library to determine the most accurate chemical assignments. It subsequently generates a filtered "master" dataset by retaining only those samples that surpass a specified correlation threshold, thereby ensuring high data quality for subsequent analytical tasks.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from tqdm import tqdm # Assuming tqdm is imported
# --- 1. Setup ---
data_path = 'Data/FTIR/databasedata/ATR/reviewed_data/atr_dataset_reviewed_dataset_restructured/atr_ftir_microplastic_augmented_balanced_plastic_spectral_dataset.txt'
library_path = 'Data/FTIR/databasedata/ATR/reviewed_data/atr_dataset_reviewed_dataset_restructured/fourier-transform-infrared-spectroscopy-plasticSpectra-ATR-plastic-library.txt'
output_path = 'FITR_code/dataset-pruning/output-data/master_dataset_correlated_and_filtered.csv'
correlation_threshold = 0.78

# --- 2. Load and Prepare Data ---
print("Loading datasets...")
data_df = pd.read_csv(data_path, sep=',')
data_meta = data_df.iloc[:, :2]
data_spectra = data_df.iloc[:, 2:]

library_df = pd.read_csv(library_path, sep='\t', index_col=0)
library_df_T = library_df.T

print(f"Data shape: {data_df.shape}")
print(f"Transposed library shape: {library_df_T.shape}")
print(f"Cleaned library polymer names: {list(library_df_T.index)}")


# --- 3. Memory-Efficient Correlation Calculation ---
print("\n Calculating correlations iteratively to save memory...")

results = []
for i in tqdm(range(len(data_spectra)), desc="Correlating Spectra"):
    sample_spectrum = data_spectra.iloc[i]
    
    # Convert sample_spectrum Series to NumPy array for direct numerical correlation
    sample_spectrum_np = sample_spectrum.values
    
    # Initialize lists to store correlations for the current sample
    current_correlations = []
    library_names = []

    # Iterate through each row (spectrum) in the transposed library DataFrame
    for j in range(library_df_T.shape[0]):
        library_name = library_df_T.index[j] # Retrieving the name of the library spectrum
        library_spectrum_np = library_df_T.iloc[j].values # Get the NumPy array for the library spectrum

        # --- PRE-CHECKS FOR CORRELATION VALIDITY ---
        # 1. Check for all-NaN arrays: If either spectrum is entirely NaN, correlation is NaN
        if np.isnan(sample_spectrum_np).all() or np.isnan(library_spectrum_np).all():
            current_correlations.append(np.nan)
            library_names.append(library_name)
            continue # Skip to next library spectrum

        # 2. Check for constant arrays (after removing NaNs for std calculation):
        # Pearson correlation requires variability. If std dev is 0, correlation is undefined (NaN).
        # Here I filter out NaNs before calculating std to ensure we're looking at valid data points.
        sample_valid = sample_spectrum_np[~np.isnan(sample_spectrum_np)]
        library_valid = library_spectrum_np[~np.isnan(library_spectrum_np)]
        
        if len(sample_valid) < 2 or len(library_valid) < 2: # Need at least 2 points to calculate std
            current_correlations.append(np.nan)
            library_names.append(library_name)
            continue
            
        if np.std(sample_valid) == 0 or np.std(library_valid) == 0:
            current_correlations.append(np.nan)
            library_names.append(library_name)
            continue # Skip to next library spectrum

        # 3. Perform Pearson correlation
        try:
            # The pearsonr handles NaNs by removing them before calculation, but requires alignment by position.
            # Aligned arrays are provided directly here.
            correlation, _ = pearsonr(sample_spectrum_np, library_spectrum_np)
            current_correlations.append(correlation)
        except ValueError:
            # This can happen if, after NaN removal by pearsonr internally,
            # there are too few data points left or other numerical issues.
            current_correlations.append(np.nan)
        
        library_names.append(library_name)

    # Convert the list of correlations to a Pandas Series with library names as index
    corr_series = pd.Series(current_correlations, index=library_names)

    # --- Find the best correlation for the current sample ---
    if corr_series.notna().any(): 
        best_correlation = corr_series.max()
        best_match_name = corr_series.idxmax()
    else:
        # If all correlations are NaN for this sample spectrum, assign placeholder
        best_correlation = float('nan')
        best_match_name = 'no_valid_correlation'

    results.append({
        'corr-assignment': best_match_name,
        'correlation': best_correlation
    })

results_df = pd.DataFrame(results)


# --- 4. Filter and Save ---
print("\nFiltering and saving results...", results_df)

full_results_df = pd.concat([data_df, results_df], axis=1)

# Drop rows where correlation is NaN before comparing to the threshold
master_dataset = full_results_df.dropna(subset=['correlation'])

master_dataset = master_dataset[master_dataset['correlation'] > correlation_threshold].copy()

print(f"Found {len(master_dataset)} spectra with correlation > {correlation_threshold}.")

spectral_cols = data_spectra.columns.tolist()
new_order = ['Label', 'sample_name', 'corr-assignment', 'correlation'] + spectral_cols
final_output = master_dataset[new_order]

final_output.to_csv(output_path, index=False)

print(f"Filtered master dataset saved to '{output_path}'")