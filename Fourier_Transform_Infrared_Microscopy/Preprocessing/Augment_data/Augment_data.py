"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a robust data augmentation pipeline for FTIR spectroscopic data, utilising the Asymmetric Reweighted Penalised Least Squares (arPLS) algorithm for advanced baseline correction. It systematically generates synthetic spectral variations through the injection of signal noise and complex baseline distortions, significantly expanding datasets to enhance the training and generalisation capabilities of machine learning models.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter
import glob

def baseline_arPLS(y, ratio=1e-4, lam=1e5, niter=50):
    """
    Asymmetric Reweighted Penalized Least Squares baseline correction.
    
    Parameters:
    y (numpy.ndarray): The spectral data (intensity values)
    ratio (float): Baseline threshold for asymmetric weighting
    lam (float): Smoothness parameter
    niter (int): Number of iterations
    
    Returns:
    numpy.ndarray: The estimated baseline
    """
    from scipy.sparse import diags, eye
    from scipy.sparse.linalg import spsolve
    import warnings
    
    # Check for invalid values
    if np.any(np.isnan(y)) or np.any(np.isinf(y)):
        warnings.warn("Input contains NaN or Inf values. Replacing with zeros.")
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Ensure input is double precision float (required by SuperLU)
    y = np.asarray(y, dtype=np.float64)
    L = len(y)
    
    # Create difference matrix using scipy.sparse.diags which is more efficient
    D = eye(L, format='csc') - diags([1], [1], shape=(L, L), format='csc')
    D = D[:-1]  # Remove last row
    D = lam * D.T.dot(D)
    
    # Initialize weights
    w = np.ones(L)
    
    try:
        for i in range(niter):
            # Create diagonal weight matrix using diags
            W = diags(w, 0, shape=(L, L), format='csc')
            
            # Ensure the system is well-conditioned
            Z = W + D
            
            # Solve the system with error handling
            try:
                weighted_y = w * y
                z = spsolve(Z, weighted_y)
                
                # Check for invalid solutions
                if np.any(np.isnan(z)) or np.any(np.isinf(z)):
                    warnings.warn("Invalid solution detected. Using fallback method.")
                    # Fallback: use a regularization approach
                    from scipy.sparse.linalg import lsqr
                    z = lsqr(Z, weighted_y)[0]
            except Exception as e:
                warnings.warn(f"spsolve failed: {str(e)}. Using fallback method.")
                # Fallback to a direct least squares solution
                from scipy.sparse.linalg import lsqr
                z = lsqr(Z, weighted_y)[0]
            
            # Calculate new weights
            d = y - z
            neg_d = d[d < 0]
            
            if len(neg_d) > 0:
                m = np.mean(neg_d)
                s = np.std(neg_d)
                if s == 0:  # Avoid division by zero
                    s = 1e-10
                w_new = 1 / (1 + np.exp(2 * (d - (2*s - m))/s))
            else:
                # If no negative differences, keep the weights unchanged
                w_new = w
            
            # Check convergence
            norm_diff = np.linalg.norm(w_new - w)
            if norm_diff == 0:  # Avoid division by zero
                break
                
            if norm_diff / np.linalg.norm(w) < ratio:
                break
            
            w = w_new
    
    except Exception as e:
        warnings.warn(f"Baseline correction failed: {str(e)}. Returning zeros.")
        return np.zeros_like(y)
    
    return z

def add_signal_noise(intensity, noise_level):
    """
    Add random signal noise to the intensity values.

    Parameters:
    - intensity: Original intensity values (numpy array)
    - noise_level: Level of noise to be added (0.0-1.0)

    Returns:
    - Noisy intensity values
    """
    # Scale the noise according to the range of the intensity
    intensity_range = np.max(intensity) - np.min(intensity)
    noise_amplitude = intensity_range * noise_level * 0.1
    
    # Generate random noise
    noise = np.random.normal(0, noise_amplitude, intensity.shape)
    
    # Add the noise to the intensity values
    return intensity + noise

def add_baseline_noise(intensity, baseline_type, noise_level):
    """
    Add baseline distortion to the intensity values.

    Parameters:
    - intensity: Original intensity values (numpy array)
    - baseline_type: Type of baseline noise ('linear', 'exponential', 'quadratic', 'sigmoidal', 'gaussian')
    - noise_level: Level of noise to be added (0.0-1.0)

    Returns:
    - Intensity values with baseline distortion
    """
    length = len(intensity)
    x = np.arange(length)
    
    # Scale the baseline amplitude according to the intensity range
    intensity_range = np.max(intensity) - np.min(intensity)
    amplitude = intensity_range * noise_level
    
    if baseline_type == 'linear':
        # Linear slope with random direction
        slope = np.random.choice([-1, 1]) * amplitude / length
        baseline = slope * x
        
    elif baseline_type == 'exponential':
        # Exponential decay or growth
        rate = np.random.uniform(1, 5) / length
        direction = np.random.choice([-1, 1])
        if direction > 0:
            # Growth from left to right
            baseline = amplitude * (np.exp(rate * x) - 1) / (np.exp(rate * length) - 1)
        else:
            # Decay from left to right
            baseline = amplitude * (np.exp(rate * (length - x)) - 1) / (np.exp(rate * length) - 1)
            
    elif baseline_type == 'quadratic':
        # Quadratic curve (parabola)
        a = np.random.choice([-1, 1]) * amplitude / (length**2)
        center = np.random.uniform(0, length)
        baseline = a * (x - center)**2
        
    elif baseline_type == 'sigmoidal':
        # Sigmoidal curve (S-shaped)
        midpoint = np.random.uniform(0.3, 0.7) * length
        steepness = np.random.uniform(0.01, 0.05) 
        direction = np.random.choice([-1, 1])
        baseline = direction * amplitude / (1 + np.exp(-(x - midpoint) * steepness))
        
    elif baseline_type == 'gaussian':
        # Gaussian bump
        center = np.random.uniform(0.3, 0.7) * length
        width = length / np.random.uniform(5, 10)
        baseline = amplitude * np.exp(-((x - center) / width)**2)
        
    else:
        raise ValueError(f"Unknown baseline type: {baseline_type}")
    
    # Add the baseline to the intensity values
    return intensity + baseline

def normalize_spectrum(intensity):
    """
    Normalize intensity values to have a maximum of 1.0.
    
    Parameters:
    - intensity: Intensity values (numpy array)
    
    Returns:
    - Normalized intensity values
    """
    max_value = np.max(intensity)
    if max_value > 0:
        return intensity / max_value
    return intensity

def apply_baseline_correction(intensity, lam=1e5, ratio=1e-4, niter=50):
    """
    Apply baseline correction to intensity values.
    
    Parameters:
    - intensity: Intensity values (numpy array)
    - lam: Smoothness parameter for baseline correction
    - ratio: Convergence threshold
    - niter: Maximum number of iterations
    
    Returns:
    - Baseline-corrected intensity values
    """
    import warnings
    
    # Check for valid input
    if len(intensity) == 0:
        warnings.warn("Empty intensity array provided")
        return np.array([])
    
    # Check for numerical issues
    if np.all(intensity == 0):
        warnings.warn("All intensity values are zero")
        return np.zeros_like(intensity)
    
    # Handle potential numerical issues
    if np.any(np.isnan(intensity)) or np.any(np.isinf(intensity)):
        warnings.warn("Input contains NaN or Inf values. Replacing with zeros.")
        intensity = np.nan_to_num(intensity, nan=0.0, posinf=0.0, neginf=0.0)
    
    try:
        # Estimate the baseline
        baseline = baseline_arPLS(intensity, ratio=ratio, lam=lam, niter=niter)
        
        # Subtract the baseline from the original intensity
        corrected = intensity - baseline
        
        # Final sanity check
        if np.any(np.isnan(corrected)) or np.any(np.isinf(corrected)):
            warnings.warn("Corrected spectrum contains invalid values. Using fallback method.")
            # Simple fallback: remove the linear trend
            x = np.arange(len(intensity))
            coeffs = np.polyfit(x, intensity, 1)
            linear_baseline = np.polyval(coeffs, x)
            corrected = intensity - linear_baseline
    except Exception as e:
        warnings.warn(f"Baseline correction failed: {str(e)}. Using fallback method.")
        # Simple fallback: remove the linear trend
        x = np.arange(len(intensity))
        coeffs = np.polyfit(x, intensity, 1)
        linear_baseline = np.polyval(coeffs, x)
        corrected = intensity - linear_baseline
    
    return corrected

def smooth_spectrum(intensity, window_size=7, polyorder=2):
    """
    Apply Savitzky-Golay filter to smooth the intensity values.
    
    Parameters:
    - intensity: Intensity values (numpy array)
    - window_size: Window size for the filter (must be odd)
    - polyorder: Polynomial order for the filter
    
    Returns:
    - Smoothed intensity values
    """
    # Ensure window_size is odd
    if window_size % 2 == 0:
        window_size += 1
    
    # Apply the Savitzky-Golay filter
    smoothed = savgol_filter(intensity, window_size, polyorder)
    
    return smoothed

def augment_spectrum(intensity, num_augmentations=50, 
                     noise_levels=None, baseline_types=None, 
                     apply_correction=True, apply_smoothing=True):
    """
    Generate multiple augmented versions of a spectrum.
    
    Parameters:
    - intensity: Original intensity values (numpy array)
    - num_augmentations: Number of augmented spectra to generate
    - noise_levels: List of noise levels to use (if None, random levels will be chosen)
    - baseline_types: List of baseline types to use (if None, all types will be used)
    - apply_correction: Whether to apply baseline correction to augmented spectra
    - apply_smoothing: Whether to apply smoothing to augmented spectra
    
    Returns:
    - List of augmented intensity arrays
    """
    if noise_levels is None:
        noise_levels = np.linspace(0.05, 0.5, 10)
    
    if baseline_types is None:
        baseline_types = ['linear', 'exponential', 'quadratic', 'sigmoidal', 'gaussian']
    
    augmented_spectra = []
    
    for i in range(num_augmentations):
        # Copy the original intensity values
        augmented = intensity.copy()
        
        # Randomly select noise level and baseline type
        noise_level = np.random.choice(noise_levels)
        baseline_type = np.random.choice(baseline_types)
        
        # Add signal noise
        augmented = add_signal_noise(augmented, noise_level)
        
        # Add baseline distortion
        augmented = add_baseline_noise(augmented, baseline_type, noise_level)
        
        # Apply baseline correction if requested
        if apply_correction:
            # Adjust the parameters based on the baseline type for better results
            if baseline_type == 'exponential':
                lam = 1e6  # Higher lambda for exponential baselines
            elif baseline_type == 'quadratic':
                lam = 5e5  # Medium lambda for quadratic baselines
            else:
                lam = 1e5  # Default lambda
            
            augmented = apply_baseline_correction(augmented, lam=lam)
        
        # Apply smoothing if requested
        if apply_smoothing:
            window_size = np.random.choice([5, 7, 9, 11])  
            augmented = smooth_spectrum(augmented, window_size=window_size)
        
        # Normalize the spectrum
        augmented = normalize_spectrum(augmented)
        
        # Add to the list of augmented spectra
        augmented_spectra.append(augmented)
    
    return augmented_spectra

def plot_augmented_spectra(original_intensity, augmented_spectra, wavenumbers=None, title="Augmented Spectra", 
                         output_path=None, max_to_plot=10):
    """
    Plot the original spectrum and a subset of augmented spectra.
    
    Parameters:
    - original_intensity: Original intensity values (numpy array)
    - augmented_spectra: List of augmented intensity arrays
    - wavenumbers: Wavenumber values for x-axis (if None, indices will be used)
    - title: Title for the plot
    - output_path: Path to save the plot (if None, the plot will be displayed)
    - max_to_plot: Maximum number of augmented spectra to plot
    """
    plt.figure(figsize=(12, 6))
    
    # Create x-axis values if not provided
    if wavenumbers is None:
        wavenumbers = np.arange(len(original_intensity))
    
    # Normalize the original intensity for consistent plotting
    original_norm = normalize_spectrum(original_intensity)
    
    # Plot the original spectrum
    plt.plot(wavenumbers, original_norm, 'k-', linewidth=2, label='Original')
    
    # Plot a subset of augmented spectra
    plot_count = min(max_to_plot, len(augmented_spectra))
    for i in range(plot_count):
        plt.plot(wavenumbers, augmented_spectra[i], alpha=0.3)
    
    # Set plot properties
    plt.xlabel('Wavenumber (cm⁻¹)')
    plt.ylabel('Normalized Intensity')
    plt.title(title)
    
    # Invert the x-axis for conventional FTIR display
    if wavenumbers[0] > wavenumbers[-1]:
        # Already in descending order
        pass
    else:
        # Need to invert
        plt.gca().invert_xaxis()
    
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save or display the plot
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def augment_ftir_data(input_file, output_folder, num_augmentations=50, plot_results=True):
    """
    Process FTIR data from an input file, create augmented versions, and save the results.
    
    Parameters:
    - input_file: Path to the input file (expected to be tab-delimited with headers)
    - output_folder: Path to the folder where results will be saved
    - num_augmentations: Number of augmented spectra to generate per input spectrum
    - plot_results: Whether to generate plots of the augmented spectra
    
    Returns:
    - Path to the output file
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Create a plots folder if plotting is enabled
    if plot_results:
        plots_folder = os.path.join(output_folder, "plots")
        os.makedirs(plots_folder, exist_ok=True)
    
    # Load the input data
    print(f"Loading data from {input_file}...")
    
    try:
        # Try to read with different delimiters
        try:
            df = pd.read_csv(input_file, delimiter=',')
        except:
            try:
                df = pd.read_csv(input_file, delimiter=',')
            except:
                # Try to auto-detect the delimiter
                with open(input_file, 'r') as f:
                    first_line = f.readline().strip()
                    
                if ',' in first_line:
                    delimiter = ','
                elif '\t' in first_line:
                    delimiter = '\t'
                elif ';' in first_line:
                    delimiter = ';'
                else:
                    delimiter = None  
                
                df = pd.read_csv(input_file, delimiter=delimiter)
    except Exception as e:
        print(f"Error reading input file: {str(e)}")
        return None
    
    # Get non-wavelength columns (typically sample_id and class_id)
    non_wavelength_cols = df.columns[:2].tolist()
    print(f"Using columns as non-wavelength data: {non_wavelength_cols}")
    
    # Get wavelength columns
    wavelength_cols = df.columns[2:].tolist()
    print(wavelength_cols)
    if len(wavelength_cols) == 0:
        print("Error: No wavelength columns found in the input file.")
        return None
    
    print(f"Found {len(wavelength_cols)} wavelength columns")
    
    try:
        wavenumbers = np.array([float(col) for col in wavelength_cols])
    except ValueError:
        print("Warning: Could not convert column names to wavenumbers. Using column indices instead.")
        wavenumbers = np.arange(len(wavelength_cols))
    
    # Create a new dataframe for the augmented data
    # First two columns from the original data, followed by wavelength columns
    augmented_df = pd.DataFrame(columns=df.columns)
    
    # Process each row in the input file
    total_rows = len(df)
    print(f"Processing {total_rows} spectra...")
    
    for i, row in df.iterrows():
        if i % 10 == 0 or i == total_rows - 1: 
            print(f"Processing spectrum {i+1}/{total_rows}...")
        
        # Get sample information
        sample_info = row[non_wavelength_cols].tolist()
        
        # Get intensity values and convert to numeric
        try:
            intensity = row[wavelength_cols].to_numpy().astype(float)
            
            # Check for invalid values
            if np.any(np.isnan(intensity)) or np.any(np.isinf(intensity)):
                print(f"Warning: Spectrum {i+1} contains NaN or Inf values. Replacing with zeros.")
                intensity = np.nan_to_num(intensity, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Skip if all zeros
            if np.all(intensity == 0):
                print(f"Warning: Spectrum {i+1} is all zeros. Skipping.")
                continue
                
            # Generate augmented spectra
            augmented_spectra = augment_spectrum(
                intensity, 
                num_augmentations=num_augmentations,
                apply_correction=True,
                apply_smoothing=True
            )
            
            # Create a plot if requested
            if plot_results and (i % 10 == 0 or i == total_rows - 1): 
                plot_name = f"spectrum_{i+1}_augmented.png"
                plot_path = os.path.join(plots_folder, plot_name)
                
                plot_augmented_spectra(
                    intensity,
                    augmented_spectra,
                    wavenumbers=wavenumbers,
                    title=f"Spectrum {sample_info[0]} - Original and Augmented",
                    output_path=plot_path
                )
            
            # Add the augmented spectra to the output dataframe
            for j, augmented in enumerate(augmented_spectra):
                # Ensure no NaN or Inf values in the final result
                if np.any(np.isnan(augmented)) or np.any(np.isinf(augmented)):
                    augmented = np.nan_to_num(augmented, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Create a row with sample info and augmented intensity values
                row_data = sample_info + augmented.tolist()
                
                # Add to the dataframe
                augmented_df.loc[len(augmented_df)] = row_data
                
        except Exception as e:
            print(f"Error processing spectrum {i+1}: {str(e)}")
            continue
    
    # Save the augmented data to an output file
    file_base = os.path.splitext(os.path.basename(input_file))[0]
    output_file = os.path.join(output_folder, f"augmented_{file_base}.txt")
    augmented_df.to_csv(output_file, sep='\t', index=False)
    
    print(f"Augmentation complete. Results saved to {output_file}")
    print(f"Generated {len(augmented_df)} augmented spectra from {total_rows} original spectra.")
    
    return output_file

def augment_ftir_files_in_directory(input_dir, output_dir, pattern="*.txt", num_augmentations=50, plot_results=True):
    """
    Process all FTIR data files in a directory, create augmented versions, and save the results.
    
    Parameters:
    - input_dir: Path to the directory containing input files
    - output_dir: Path to the directory where results will be saved
    - pattern: File pattern to match input files
    - num_augmentations: Number of augmented spectra to generate per input spectrum
    - plot_results: Whether to generate plots of the augmented spectra
    
    Returns:
    - List of paths to the output files
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all matching files in the input directory
    file_paths = glob.glob(os.path.join(input_dir, pattern))
    
    if not file_paths:
        print(f"No files matching '{pattern}' found in {input_dir}")
        return []
    
    print(f"Found {len(file_paths)} files to process.")
    
    output_files = []
    
    # Process each file
    for file_path in file_paths:
        file_name = os.path.basename(file_path)
        file_base = os.path.splitext(file_name)[0]
        
        # Create a subdirectory for this file's results
        file_output_dir = os.path.join(output_dir, file_base)
        
        print(f"\nProcessing file: {file_name}")
        
        # Augment the data in this file
        output_file = augment_ftir_data(
            file_path,
            file_output_dir,
            num_augmentations=num_augmentations,
            plot_results=plot_results
        )
        
        if output_file:
            output_files.append(output_file)
    
    print(f"\nAll files processed. Results saved to {output_dir}")
    
    return output_files

if __name__ == "__main__":
    input_dir = "Data/FTIR/databasedata/ATR/reviewed_data"
    output_dir = "Data/FTIR/databasedata/ATR/reviewed_data"
    augment_ftir_files_in_directory(
        input_dir,
        output_dir,
        pattern="*.csv",
        num_augmentations=50,
        plot_results=True
    )