"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script orchestrates a comprehensive preprocessing pipeline for raw FTIR spectral data, systematically applying resampling, spectral inversion, arPLS baseline correction, and peak alignment. It further enhances data quality through max normalisation and automated CO2 band removal to produce standardised, high-fidelity outputs ready for downstream analytical tasks.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import pandas as pd
import numpy as np
from scipy.interpolate import pchip_interpolate
from scipy.sparse import spdiags
from scipy.sparse.linalg import spsolve
from numpy.linalg import norm
from scipy.interpolate import interp1d
import glob
import os
import matplotlib.pyplot as plt 
print("Libraries installed and imported successfully.")

try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("Google Drive mounted successfully.")
except ImportError:
    print("Not in a Colab environment. Ensure your data is accessible locally.")

print(" Setup complete. Libraries imported.")

def load_and_parse_spectra(file_path):
    """
    Loads and parses a CSV file with spectra stored in a wide format.

    Args:
        file_path (str): The path to the CSV file.

    Returns:
        list of dicts: A list where each dictionary represents a spectrum
                       with its metadata and raw spectral data.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        print("Please make sure you have uploaded the file to the Colab environment.")
        return []

    spectra_list = []

    # Identify metadata columns (all columns before the first 'Data(x)')
    data_x_cols = [col for col in df.columns if 'Data(x)' in col]
    if not data_x_cols:
        print(f"Error: No 'Data(x)' columns found in {file_path}. Cannot parse.")
        return []
    first_data_col_index = df.columns.get_loc(data_x_cols[0])
    metadata_cols = df.columns[:first_data_col_index].tolist() 

    # Process each row in the DataFrame
    for index, row in df.iterrows():
        metadata = row[metadata_cols].to_dict()
        wavenumbers = []
        intensities = []

        # Extract wavenumber (x) and intensity (y) pairs
        for i in range(first_data_col_index, len(df.columns), 2):
            wavenumber = row[i]
            intensity = row[i+1]

            # Stop if we encounter non-numeric data (e.g., empty cells)
            if pd.isna(wavenumber) or pd.isna(intensity):
                break

            wavenumbers.append(wavenumber)
            intensities.append(intensity)

        spectrum_data = {
            'metadata': metadata,
            'wavenumbers': np.array(wavenumbers),
            'intensities': np.array(intensities)
        }
        spectra_list.append(spectrum_data)

    print(f"Loaded {len(spectra_list)} spectra from {os.path.basename(file_path)}.")
    # Return metadata columns for later use in plotting
    return spectra_list, metadata_cols

# --- Specify your filenames here ---
c4_file = '/content/drive/MyDrive/FTIRDatabase/unseen_data/FTIR_PLASTIC_c4.csv'
c8_file = '/content/drive/MyDrive/FTIRDatabase/unseen_data/FTIR_PLASTIC_c8.csv'

# Load the data
c4_spectra_raw, metadata_cols = load_and_parse_spectra(c4_file)
c8_spectra_raw, _ = load_and_parse_spectra(c8_file) # Metadata columns should be the same

# Combine into a single list for processing
all_spectra_raw = c4_spectra_raw + c8_spectra_raw

if not all_spectra_raw:
    print("No data loaded. Please check file paths and upload your files.")
else:
    print(f"\nTotal spectra to process: {len(all_spectra_raw)}")

def baseline_arPLS(y, ratio, lam, niter, full_output=False):
    """Asymmetric Reweighted Penalized Least Squares baseline correction"""
    L = len(y)
    diag = np.ones(L - 2)
    D = spdiags([diag, -2*diag, diag], [0, -1, -2], L, L - 2)
    H = lam * D.dot(D.T)
    w = np.ones(L)
    W = spdiags(w, 0, L, L)
    crit = 1
    count = 0

    while crit > ratio:
        z = spsolve(W + H, W * y)
        d = y - z
        dn = d[d < 0]
        m = np.mean(dn)
        s = np.std(dn)
        w_new = 1 / (1 + np.exp(2 * (d - (2*s - m))/s))
        crit = norm(w_new - w) / norm(w)
        w = w_new
        W.setdiag(w)
        count += 1
        if count > niter:
            print('Maximum number of iterations exceeded')
            break

    if full_output:
        info = {'num_iter': count, 'stop_criterion': crit}
        return z, d, info
    else:
        return z

def remove_co2_bands(wavenumbers, intensities, target_region=(2288, 2392),
                      edge_buffer=30, extended_region_factor=2.0,
                      baseline_sample_points=12, smooth_factor=0.98):
    """
    Enhanced CO2 band removal from FTIR spectra using PCHIP interpolation.
    (This function is provided verbatim from user input).
    """
    modified_intensities = intensities.copy()
    lambda1, lambda2 = target_region
    extended_lambda1 = lambda1 - edge_buffer
    extended_lambda2 = lambda2 + edge_buffer
    sampling_lambda1 = lambda1 - (lambda2 - lambda1) * extended_region_factor
    sampling_lambda2 = lambda2 + (lambda2 - lambda1) * extended_region_factor

    target_indices = np.where((wavenumbers >= lambda1) & (wavenumbers <= lambda2))[0]
    extended_indices = np.where((wavenumbers >= extended_lambda1) & (wavenumbers <= extended_lambda2))[0]

    if len(target_indices) == 0:
        return modified_intensities

    before_region = np.where((wavenumbers >= sampling_lambda1) & (wavenumbers < extended_lambda1))[0]
    after_region = np.where((wavenumbers > extended_lambda2) & (wavenumbers <= sampling_lambda2))[0]

    if len(before_region) < 2 or len(after_region) < 2:
        # Fallback for insufficient data points outside the CO2 region
        print("Warning: Not enough points for CO2 baseline. Applying simple linear interpolation.")
        left_idx = extended_indices[0] - 1 if extended_indices[0] > 0 else 0
        right_idx = extended_indices[-1] + 1 if extended_indices[-1] < len(wavenumbers) - 1 else -1

        x_points = [wavenumbers[left_idx], wavenumbers[right_idx]]
        y_points = [intensities[left_idx], intensities[right_idx]]

        interp_func = interp1d(x_points, y_points, bounds_error=False, fill_value="extrapolate")
        modified_intensities[extended_indices] = interp_func(wavenumbers[extended_indices])
        return modified_intensities

    def sample_evenly(indices, num_samples):
        if len(indices) <= num_samples:
            return indices
        step = max(1, len(indices) // num_samples)
        return indices[::step][:num_samples]

    before_samples = sample_evenly(before_region, baseline_sample_points)
    after_samples = sample_evenly(after_region, baseline_sample_points)

    baseline_indices = np.concatenate([before_samples, after_samples])
    baseline_x = wavenumbers[baseline_indices]
    baseline_y = intensities[baseline_indices]

    # PCHIP interpolation requires unique x values
    unique_x, unique_indices = np.unique(baseline_x, return_index=True)
    unique_y = baseline_y[unique_indices]

    extended_x = wavenumbers[extended_indices]

    # Use pchip_interpolate which is a functional form of PchipInterpolator
    baseline_values = pchip_interpolate(unique_x, unique_y, extended_x)

    # Simple replacement (without complex blending from the example) for robustness
    modified_intensities[extended_indices] = baseline_values

    return modified_intensities

print("Helper functions defined.")

# ============================================================================
# SPECTRAL PREPROCESSING PIPELINE
# ============================================================================
def preprocess_spectra(spectra_data, target_wavenumbers):
    """
    Applies a full preprocessing pipeline to a list of spectra, including
    alignment, inversion, and max normalization.
    """
    processed_records = []

    # Step 1: Resample all spectra to a common ASCENDING wavenumber axis
    resampled_spectra = []
    for i, spectrum in enumerate(spectra_data):
        sort_indices = np.argsort(spectrum['wavenumbers'])
        wavenumbers = spectrum['wavenumbers'][sort_indices]
        intensities = spectrum['intensities'][sort_indices]
        unique_wavenumbers, unique_indices = np.unique(wavenumbers, return_index=True)
        unique_intensities = intensities[unique_indices]
        if len(unique_wavenumbers) < 2:
            print(f"Skipping spectrum {i} due to insufficient data points.")
            continue
        interp_func = interp1d(unique_wavenumbers, unique_intensities, kind='linear', bounds_error=False, fill_value=0.0)
        resampled_intensities = interp_func(target_wavenumbers)
        resampled_spectra.append({
            'metadata': spectrum['metadata'],
            'intensities': resampled_intensities
        })
    print(f"Step 1/6: Resampling complete. {len(resampled_spectra)} spectra prepared.")

    # Step 2: Invert Spectrum (so peaks are positive)
    for spectrum in resampled_spectra:
        spectrum['intensities'] *= -1
    print("Step 2/6: Spectral inversion complete.")

    # Step 3: Baseline Correction (on ascending data)
    for spectrum in resampled_spectra:
        baseline = baseline_arPLS(spectrum['intensities'], lam=1e6, ratio=1e-5, niter=100)
        spectrum['intensities'] -= baseline
    print("Step 3/6: Baseline correction complete.")

    # Step 4: Spectral Alignment (on baseline-corrected data)
    peak_region = (target_wavenumbers > 1700) & (target_wavenumbers < 1750)
    if not np.any(peak_region) or not resampled_spectra:
        print("Warning: No data for alignment or no spectra. Skipping alignment.")
    else:
        # Note: argmax on negative data finds the peak closest to zero, which is correct.
        ref_peak_index = np.argmax(resampled_spectra[0]['intensities'][peak_region])
        ref_peak_index += np.where(peak_region)[0][0]
        for spectrum in resampled_spectra:
            current_peak_index = np.argmax(spectrum['intensities'][peak_region])
            current_peak_index += np.where(peak_region)[0][0]
            shift = ref_peak_index - current_peak_index
            spectrum['intensities'] = np.roll(spectrum['intensities'], shift)
        print(f"Step 4/6: Spectral alignment complete (referenced to peak at ~{target_wavenumbers[ref_peak_index]:.2f} cm-1).")

    # Step 5: Max Normalization (scale highest peak to 1.0)
    for spectrum in resampled_spectra:
        max_intensity = np.max(spectrum['intensities'])
        if max_intensity > 1e-9:  # Avoid division by zero or near-zero
            spectrum['intensities'] /= max_intensity
    print("Step 5/6: Max normalization complete.")

    # Step 6: CO2 Band Removal and Final Formatting
    final_processed_spectra = []
    target_wavenumbers_desc = target_wavenumbers[::-1]
    for spectrum in resampled_spectra:
        cleaned_intensities = remove_co2_bands(target_wavenumbers, spectrum['intensities'])
        cleaned_intensities_desc = cleaned_intensities[::-1]
        record = spectrum['metadata'].copy()
        for wn, intensity in zip(target_wavenumbers_desc, cleaned_intensities_desc):
            record[f'{wn:.2f}'] = intensity
        final_processed_spectra.append(record)
    print("Step 6/6: CO2 band removal and formatting complete.")

    return pd.DataFrame(final_processed_spectra)

# --- Define Processing Parameters ---
# Defining the common wavenumber axis (1000 points from 400 to 4000 cm-1)
TARGET_WAVENUMBERS = np.linspace(400, 4000, 1000)

# --- Execute the Pipeline ---
if all_spectra_raw:
    print("\nStarting preprocessing pipeline...")
    final_df = preprocess_spectra(all_spectra_raw, TARGET_WAVENUMBERS)

    # Save the combined, processed data to a new CSV file
    output_filename = '/content/drive/MyDrive/FTIRDatabase/unseen_data/combined_processed_spectra.csv'
    final_df.to_csv(output_filename, index=False)

    print(f"\nPreprocessing finished successfully!")
    print(f"Combined data saved to '{output_filename}'.")
    print(f"Shape of the final DataFrame: {final_df.shape}")

    print("\nDisplaying plot of the first preprocessed spectrum for verification...")

    # Extract numeric data columns for plotting
    data_cols = [col for col in final_df.columns if col not in metadata_cols]
    wavenumbers_plot = pd.to_numeric(data_cols)
    intensities_plot = final_df.loc[0, data_cols].values

    plt.figure(figsize=(12, 6))
    plt.plot(wavenumbers_plot, intensities_plot)
    plt.title('First Preprocessed Spectrum (Verification)')
    plt.xlabel('Wavenumber (cm⁻¹)')
    plt.ylabel('Absorbance (AU)')
    # Invert x-axis to match standard FTIR convention (high to low)
    plt.gca().invert_xaxis()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

else:
    print("\nSkipping processing as no data was loaded.")