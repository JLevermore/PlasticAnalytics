"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a robust algorithm for removing atmospheric carbon dioxide interference from FTIR spectra utilising Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) interpolation with adaptive edge smoothing to preserve baseline integrity. It features a comprehensive evaluation framework that simulates CO2 contamination on spectral data to quantify removal efficiency via Root Mean Square Deviation (RMSD) metrics and generates detailed performance visualisations.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.interpolate import PchipInterpolator
import pandas as pd
import os

def remove_co2_bands(wavenumbers, intensities, target_region=(2288, 2392), 
                     edge_buffer=30, extended_region_factor=2.0,
                     baseline_sample_points=12, smooth_factor=0.98):
    """
    Enhanced CO2 band removal from FTIR spectra using PCHIP interpolation with monotonicity preservation
    and adaptive edge handling.
    
    Parameters:
    -----------
    wavenumbers : numpy.ndarray
        The wavenumber array (x-axis) in cm^-1
    intensities : numpy.ndarray
        The intensity array (y-axis) of the FTIR spectrum
    target_region : tuple
        The wavenumber region (λ₁, λ₂) to remove CO2 bands from, default is (2288, 2392) cm^-1
    edge_buffer : int
        Buffer region around target region edges to ensure smooth transitions, in wavenumber units
    extended_region_factor : float
        Factor to extend baseline sampling region beyond the target region
    baseline_sample_points : int
        Number of points to sample outside the target region for baseline reconstruction
    smooth_factor : float
        Smoothing factor for the transitions (0-1, higher means more smoothing)
        
    Returns:
    --------
    numpy.ndarray
        The modified intensity array with CO2 bands removed
    """
    # Create a copy of the intensities to avoid modifying the original data
    modified_intensities = intensities.copy()
    
    # Step 1: Identify the core target region and extended sampling region
    lambda1, lambda2 = target_region
    
    # Define broader region for analysis (includes buffer zones)
    extended_lambda1 = lambda1 - edge_buffer
    extended_lambda2 = lambda2 + edge_buffer
    
    # Define even broader region for sampling baseline points
    sampling_lambda1 = lambda1 - (lambda2 - lambda1) * extended_region_factor
    sampling_lambda2 = lambda2 + (lambda2 - lambda1) * extended_region_factor
    
    # Get indices for all regions
    target_indices = np.where((wavenumbers >= lambda1) & (wavenumbers <= lambda2))[0]
    extended_indices = np.where((wavenumbers >= extended_lambda1) & (wavenumbers <= extended_lambda2))[0]
    
    if len(target_indices) == 0:
        print("Target region not found in the wavenumber range.")
        return modified_intensities
    
    # Step 2: Identify stable baseline points outside the target region
    # Find indices before the extended region
    before_region = np.where((wavenumbers >= sampling_lambda1) & (wavenumbers < extended_lambda1))[0]
    # Find indices after the extended region
    after_region = np.where((wavenumbers > extended_lambda2) & (wavenumbers <= sampling_lambda2))[0]
    
    if len(before_region) == 0 or len(after_region) == 0:
        print("Not enough points outside the target region for baseline modeling.")
        return modified_intensities
    
    # Sample evenly spaced points from before and after regions
    def sample_evenly(indices, num_samples):
        if len(indices) <= num_samples:
            return indices
        step = max(1, len(indices) // num_samples)
        return indices[::step][:num_samples]
    
    before_samples = sample_evenly(before_region, baseline_sample_points)
    after_samples = sample_evenly(after_region, baseline_sample_points)
    
    # Combine sample points for baseline fitting
    baseline_indices = np.concatenate([before_samples, after_samples])
    baseline_x = wavenumbers[baseline_indices]
    baseline_y = intensities[baseline_indices]
    
    # Step 3: Use PCHIP interpolation for monotonicity-preserving smooth curve
    try:
        # PCHIP = Piecewise Cubic Hermite Interpolating Polynomial
        # Preserves monotonicity and does not introduce oscillations
        pchip = PchipInterpolator(baseline_x, baseline_y)
        
        # Generate smooth baseline across the extended region
        extended_x = wavenumbers[extended_indices]
        baseline_values = pchip(extended_x)
        
        # Step 4: Create smooth transition between original and corrected spectra
        # Create weight arrays for blending at edges
        weights = np.ones(len(extended_indices))
        
        # Define transition regions
        left_edge_indices = np.where((extended_x >= extended_lambda1) & (extended_x < lambda1))[0]
        right_edge_indices = np.where((extended_x > lambda2) & (extended_x <= extended_lambda2))[0]
        
        # Create smooth sigmoid transitions at edges
        if len(left_edge_indices) > 0:
            x_left = np.linspace(0, 1, len(left_edge_indices))
            weights[left_edge_indices] = 1 - 1 / (1 + np.exp(-10 * (x_left - 0.5)))
            
        # Modify the sigmoid creation for the right edge to be more gradual
        if len(right_edge_indices) > 0:
            x_right = np.linspace(0, 1, len(right_edge_indices))
            # Use a more gradual sigmoid (adjust the -10 parameter to -8)
            weights[right_edge_indices] = 1 / (1 + np.exp(-8 * (x_right - 0.5)))
            
            # Apply extra smoothing to the right transition region
            # This addresses the small bump at ~2400 cm⁻¹
            if len(right_edge_indices) > 7:
                right_transition_values = blended_values[right_edge_indices]
                extra_smooth = signal.savgol_filter(right_transition_values, 
                                                  min(11, len(right_edge_indices) - (len(right_edge_indices) % 2 - 1)),
                                                  2)
                # Apply stronger smoothing specifically at the right boundary
                blended_values[right_edge_indices] = 0.9 * extra_smooth + 0.1 * right_transition_values
            
        # Apply adaptive smoothing to ensure continuous derivatives at boundaries
        smoothed_weights = signal.savgol_filter(
            weights, 
            min(15, len(weights) - (len(weights) % 2 - 1)), 
            3
        )
        
        # Apply weights to blend between original and baseline-corrected values
        original_values = intensities[extended_indices]
        blended_values = (smoothed_weights * baseline_values + 
                         (1 - smoothed_weights) * original_values)
        
        # Further smooth the entire corrected region
        if len(blended_values) > 15:  # Ensure enough points for smoothing
            window_length = min(15, len(blended_values) - (len(blended_values) % 2 - 1))
            if window_length > 3 and window_length % 2 == 1:  # Must be odd and > polynomial order
                final_values = signal.savgol_filter(blended_values, window_length, 3)
                
                # Apply an adaptive alpha blend to preserve some natural variation
                alpha = np.ones(len(blended_values)) * smooth_factor
                final_values = alpha * final_values + (1 - alpha) * blended_values
                
                # Update the modified intensities with the final values
                modified_intensities[extended_indices] = final_values
            else:
                modified_intensities[extended_indices] = blended_values
        else:
            modified_intensities[extended_indices] = blended_values
            
    except Exception as e:
        print(f"Advanced baseline reconstruction failed: {e}")
        print("Falling back to simple linear interpolation")
        
        # Simple fallback: linear interpolation between average values
        left_avg = np.mean(intensities[before_samples[-3:]])
        right_avg = np.mean(intensities[after_samples[:3]])
        
        # Get reference points for interpolation
        left_x = wavenumbers[before_samples[-1]]
        right_x = wavenumbers[after_samples[0]]
        
        # Linear interpolation across the target region
        for i in extended_indices:
            t = (wavenumbers[i] - left_x) / (right_x - left_x)
            modified_intensities[i] = left_avg * (1 - t) + right_avg * t
    
    return modified_intensities

def add_realistic_co2_interference(wavenumbers, intensities, co2_intensity_factor=0.2):
    """
    Add realistic CO2 interference to FTIR spectra at boundary positions.
    For inverted spectra (where absorption appears as negative peaks), 
    CO2 bands are added as positive signals.
    
    Parameters:
    -----------
    wavenumbers : numpy.ndarray
        The wavenumber array (x-axis) in cm^-1
    intensities : numpy.ndarray
        The intensity array (y-axis) of the FTIR spectrum (inverted, 0-1 normalized)
    co2_intensity_factor : float
        Intensity factor for CO2 peaks (should be small for normalized spectra, e.g., 0.01-0.1)
    """
    contaminated = intensities.copy()
    
    # CO2 absorption bands at the boundaries - for inverted spectra, these appear as positive additions
    co2_bands = [
        (2288, 1.0, 10),  # Left boundary CO2 peak (center, relative_intensity, width)
        (2392, 0.8, 12),  # Right boundary CO2 peak
    ]
    
    base_intensity = co2_intensity_factor
    
    co2_info = {
        'bands': [],
        'total_region': (2288, 2392),
        'intensity_factor': co2_intensity_factor,
        'base_intensity': base_intensity
    }
    
    print(f"  Adding CO2 bands to inverted, normalized spectrum (0-1 range)")
    print(f"  CO2 base intensity factor: {co2_intensity_factor}")
    
    # Add each CO2 band
    for center, rel_intensity, width in co2_bands:
        if center >= wavenumbers.min() and center <= wavenumbers.max():
            # For inverted spectra, CO2 absorption appears as positive signal addition
            amplitude = base_intensity * rel_intensity
            sigma = width / 2.355  # Convert FWHM to sigma
            
            # Generate Gaussian CO2 absorption band (positive for inverted spectra)
            co2_band = amplitude * np.exp(-(wavenumbers - center)**2 / (2 * sigma**2))
            
            # Add to spectrum (positive addition represents absorption in inverted spectra)
            contaminated += co2_band
            
            # Ensure we stay within 0-1 bounds after addition
            contaminated = np.clip(contaminated, 0.0, 1.0)
            
            band_info = {
                'center': center,
                'amplitude': amplitude,
                'width': width,
                'relative_intensity': rel_intensity
            }
            co2_info['bands'].append(band_info)
            
            print(f"    Added CO2 band at {center} cm⁻¹: amplitude={amplitude:.4f}, FWHM={width} cm⁻¹")
    
    return contaminated, co2_info

def load_real_ftir_spectrum(filename):
    """Load the real FTIR spectrum from the provided file."""
    # Possible file paths
    possible_paths = [
        filename,
        os.path.join("data", filename),
        os.path.join("Spectral_Code/co2-removal/data/", filename),
        os.path.join("Spectral_Code/co2-removal/spectrum_data/", filename)
    ]
    
    # Try to find the file
    file_path = None
    for path in possible_paths:
        if os.path.exists(path):
            file_path = path
            break
    
    if file_path is None:
        print(f"Could not find {filename} in any of these locations:")
        for path in possible_paths:
            print(f"   - {path}")
        print("\nTrying to create a representative spectrum instead...")
        return create_pet_like_spectrum()
    
    try:
        # Method 1: Try pandas with header detection
        try:
            # First, try to read with header=0 (first row as header)
            data = pd.read_csv(file_path, sep=None, engine='python', header=0)
            
            # Check if we have numeric columns (the header row contains strings)
            if data.shape[1] >= 2:
                # Get the column names to see if they look like data
                col1_name = data.columns[0]
                col2_name = data.columns[1]
                
                # If column names are numeric-like strings, treat them as data
                try:
                    float(col1_name)
                    float(col2_name)
                    # Column names are actually data, so re-read without header
                    data = pd.read_csv(file_path, sep=None, engine='python', header=None)
                    wavenumbers = pd.to_numeric(data.iloc[:, 0], errors='coerce')
                    intensities = pd.to_numeric(data.iloc[:, 1], errors='coerce')
                except:
                    # Real header row, use the data rows
                    wavenumbers = pd.to_numeric(data.iloc[:, 0], errors='coerce')
                    intensities = pd.to_numeric(data.iloc[:, 1], errors='coerce')
                
                # Remove any NaN values
                valid_mask = ~(np.isnan(wavenumbers) | np.isnan(intensities))
                wavenumbers = wavenumbers[valid_mask].values
                intensities = intensities[valid_mask].values
                
                if len(wavenumbers) < 100:
                    raise ValueError("Not enough valid numeric data points")
            else:
                raise ValueError("Not enough columns")
                
        except Exception as e1:
            print(f"  Pandas method failed: {e1}")
            # Method 2: Try numpy loadtxt with skiprows=1
            try:
                data = np.loadtxt(file_path, skiprows=1, dtype=float)
                if data.ndim == 2 and data.shape[1] >= 2:
                    wavenumbers = data[:, 0]
                    intensities = data[:, 1]
                else:
                    raise ValueError("Invalid data format")
            except Exception as e2:
                print(f"  Numpy skiprows=1 failed: {e2}")
                # Method 3: Try manual parsing
                try:
                    with open(file_path, 'r') as f:
                        lines = f.readlines()
                    
                    # Find the first line that looks like numeric data
                    data_lines = []
                    for line in lines:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            parts = line.replace(',', '\t').split()
                            if len(parts) >= 2:
                                try:
                                    float(parts[0])
                                    float(parts[1])
                                    data_lines.append([float(parts[0]), float(parts[1])])
                                except:
                                    continue
                    
                    if len(data_lines) < 100:
                        raise ValueError("Not enough valid data lines found")
                    
                    data_array = np.array(data_lines)
                    wavenumbers = data_array[:, 0]
                    intensities = data_array[:, 1]
                    
                except Exception as e3:
                    print(f"  Manual parsing failed: {e3}")
                    raise e3
        
        # Basic validation
        if len(wavenumbers) < 100 or len(intensities) < 100:
            raise ValueError("Not enough data points")
        
        # Remove any remaining invalid values
        valid_mask = np.isfinite(wavenumbers) & np.isfinite(intensities)
        wavenumbers = wavenumbers[valid_mask]
        intensities = intensities[valid_mask]
        
        # Sort by wavenumber (in case data is not sorted)
        sort_indices = np.argsort(wavenumbers)
        wavenumbers = wavenumbers[sort_indices]
        intensities = intensities[sort_indices]
        
        print(f"✓ Successfully loaded {filename}")
        print(f"  File path: {file_path}")
        print(f"  Data points: {len(wavenumbers)}")
        print(f"  Wavenumber range: {wavenumbers.min():.1f} - {wavenumbers.max():.1f} cm⁻¹")
        print(f"  Intensity range: {intensities.min():.4f} - {intensities.max():.4f}")
        
        # Check if CO2 region is present
        co2_mask = (wavenumbers >= 2200) & (wavenumbers <= 2500)
        if np.any(co2_mask):
            print(f"CO2 region (2200-2500 cm⁻¹) present with {np.sum(co2_mask)} points")
        else:
            print(f"CO2 region (2200-2500 cm⁻¹) not fully covered")
        
        return wavenumbers, intensities
        
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        print("Creating a representative PET spectrum instead...")
        return create_pet_like_spectrum()

def create_pet_like_spectrum():
    """Create a spectrum representative of PET (Polyethylene terephthalate) if the real file can't be loaded."""
    print("🔬 Creating representative PET FTIR spectrum...")
    
    # Create wavenumber range typical for FTIR
    wavenumbers = np.linspace(400, 4000, 3600)
    
    # Create baseline
    baseline = 0.1 + 0.05 * np.exp(-(wavenumbers - 2000)**2 / 1000000)
    
    # Add characteristic PET peaks
    pet_peaks = [
        # Aromatic C-H stretches
        (3080, 0.15, 25),
        (3060, 0.12, 20),
        
        # Aliphatic C-H stretches  
        (2970, 0.25, 30),
        (2920, 0.30, 35),
        
        # C=O stretch (ester)
        (1720, 0.80, 15),
        
        # Aromatic C=C stretches
        (1610, 0.35, 20),
        (1580, 0.25, 18),
        (1510, 0.40, 22),
        
        # CH2 bending
        (1460, 0.30, 25),
        (1410, 0.20, 20),
        
        # Ester C-O stretches
        (1280, 0.45, 30),
        (1250, 0.60, 25),
        (1120, 0.50, 35),
        (1100, 0.40, 30),
        
        # Aromatic C-H bending
        (1020, 0.35, 25),
        (870, 0.25, 20),
        (850, 0.30, 18),
        
        # Aromatic substitution pattern
        (725, 0.45, 30),
        (700, 0.40, 25),
    ]
    
    spectrum = baseline.copy()
    
    # Add peaks
    for pos, intensity, width in pet_peaks:
        sigma = width / 2.355
        peak = intensity * np.exp(-(wavenumbers - pos)**2 / (2 * sigma**2))
        spectrum += peak
    
    # Add some realistic noise
    noise = np.random.normal(0, 0.01, len(wavenumbers))
    spectrum += noise
    
    # Ensure positive values
    spectrum = np.maximum(spectrum, 0.001)
    
    print(f"  Generated PET-like spectrum: {len(wavenumbers)} points")
    print(f"  Wavenumber range: {wavenumbers.min():.1f} - {wavenumbers.max():.1f} cm⁻¹")
    
    return wavenumbers, spectrum

def save_spectrum_to_txt(wavenumbers, intensities, filename, header_comment=""):
    """Save spectrum data to a .txt file with proper formatting."""
    # Create output directory if it doesn't exist
    output_dir = "Spectral_Code/co2-removal/spectrum_data/"
    os.makedirs(output_dir, exist_ok=True)
    
    filepath = os.path.join(output_dir, filename)
    
    # Create header
    header = f"# {header_comment}\n" if header_comment else ""
    header += "# Wavenumber (cm-1)\tIntensity\n"
    
    # Save data
    with open(filepath, 'w') as f:
        f.write(header)
        for wn, intensity in zip(wavenumbers, intensities):
            f.write(f"{wn:.3f}\t{intensity:.6f}\n")
    
    print(f"✓ Saved: {filepath}")
    return filepath

def load_spectrum_from_txt(filepath):
    """Load spectrum data from a .txt file."""
    try:
        # Read the file, skipping comment lines
        data = np.loadtxt(filepath, skiprows=2)  # Skip header lines
        wavenumbers = data[:, 0]
        intensities = data[:, 1]
        print(f"Loaded: {filepath}")
        return wavenumbers, intensities
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None, None

def create_comparison_plot(wavenumbers, original, contaminated, cleaned, co2_info, material_name="PET"):
    """Create a comprehensive comparison plot showing all three spectra."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
    
    # Main spectrum comparison
    ax1.plot(wavenumbers, original, 'k-', label=f'Original {material_name} Spectrum', linewidth=2.5, alpha=0.8)
    ax1.plot(wavenumbers, contaminated, 'r-', label='With Synthetic CO2 Bands', linewidth=2, alpha=0.7)
    ax1.plot(wavenumbers, cleaned, 'b-', label='After CO2 Removal', linewidth=2, alpha=0.8)
    
    # Mark CO2 region and peaks
    co2_region = co2_info['total_region']
    ax1.axvspan(co2_region[0], co2_region[1], color='orange', alpha=0.2, label='CO2 Target Region')
    
    for i, band in enumerate(co2_info['bands']):
        boundary = "Left" if band['center'] == 2288 else "Right"
        ax1.axvline(x=band['center'], color='red', linestyle='--', alpha=0.8, linewidth=2,
                    label=f'CO2 Peak at {band["center"]} cm⁻¹ ({boundary} Boundary)' if i < 2 else "")
    
    ax1.set_xlabel('Wavenumber (cm⁻¹)', fontsize=12)
    ax1.set_ylabel('Intensity', fontsize=12)
    ax1.set_title(f'CO2 Band Removal Demonstration - {material_name} FTIR Spectrum', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Set reasonable axis limits for better visualization
    if np.any((wavenumbers >= 400) & (wavenumbers <= 4000)):
        co2_region_mask = (wavenumbers >= 400) & (wavenumbers <= 4000)
        ax1.set_xlim(400, 4000)
        y_min = np.min([original[co2_region_mask], contaminated[co2_region_mask], cleaned[co2_region_mask]])
        y_max = np.max([original[co2_region_mask], contaminated[co2_region_mask], cleaned[co2_region_mask]])
        y_range = y_max - y_min
        ax1.set_ylim(y_min - 0.1*y_range, y_max + 0.1*y_range)
    
    # Difference plot
    contamination = contaminated - original
    removed_signal = contaminated - cleaned
    residual = cleaned - original
    
    ax2.plot(wavenumbers, contamination, 'r-', label='Added CO2 Signal', linewidth=2.5, alpha=0.8)
    ax2.plot(wavenumbers, removed_signal, 'g-', label='Removed Signal', linewidth=2.5, alpha=0.8)
    ax2.plot(wavenumbers, residual, 'purple', label='Residual (Cleaned - Original)', linewidth=2, alpha=0.7)
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.5, linewidth=1)
    ax2.axvspan(co2_region[0], co2_region[1], color='orange', alpha=0.2)
    
    for band in co2_info['bands']:
        ax2.axvline(x=band['center'], color='red', linestyle=':', alpha=0.6, linewidth=1.5)
    
    ax2.set_xlabel('Wavenumber (cm⁻¹)', fontsize=12)
    ax2.set_ylabel('Intensity Difference', fontsize=12)
    ax2.set_title('Difference Spectra - CO2 Addition and Removal Analysis', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Focus on CO2 region for difference plot too
    if np.any((wavenumbers >= 400) & (wavenumbers <= 4000)):
        ax2.set_xlim(400, 4000)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs('co2_removal_plots', exist_ok=True)
    plot_filename = f'co2_removal_plots/{material_name}_co2_removal_demonstration.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print(f"Plot saved here: {plot_filename}")

def process_real_spectrum(co2_factor=0.2):
    """Process the real PET FTIR spectrum through the complete CO2 removal workflow."""
    # Step 1: Load real FTIR spectrum
    print("Step 1: Loading real PET FTIR spectrum...")
    original_filename = "Fourier Transform Infrared Spectroscopy-Polyethylene terephthalate-ATR-0xfJ35KW.txt"
    wavenumbers, original_intensities = load_real_ftir_spectrum(original_filename)
    
    # Check if spectrum appears inverted (absorption bands as negative peaks)
    spectrum_range = np.max(original_intensities) - np.min(original_intensities)
    if np.min(original_intensities) < 0:
        print(f"  ✓ Detected inverted spectrum (absorption bands as negative peaks)")
        print(f"  Intensity range: {np.min(original_intensities):.4f} to {np.max(original_intensities):.4f}")
    else:
        print(f"  ✓ Spectrum appears normalized (0-1 range)")
        print(f"  Intensity range: {np.min(original_intensities):.4f} to {np.max(original_intensities):.4f}")
    
    # Save original spectrum in our format
    print("\nStep 2: Saving original spectrum in standardized format...")
    save_spectrum_to_txt(wavenumbers, original_intensities, "PET_original_spectrum.txt", 
                        "Original PET FTIR spectrum (inverted, normalized)")
    
    # Step 3: Add synthetic CO2 interference
    print(f"\nStep 3: Adding synthetic CO2 interference (factor: {co2_factor})...") # Note: For inverted spectra, CO2 absorption appears as positive signal addition    
    contaminated_intensities, co2_info = add_realistic_co2_interference(
        wavenumbers, original_intensities, co2_intensity_factor=co2_factor)
    
    print(f"  Added synthetic CO2 bands at: {[band['center'] for band in co2_info['bands']]} cm⁻¹")
    for band in co2_info['bands']:
        boundary = "Left" if band['center'] == 2288 else "Right"
        print(f"    {boundary} boundary ({band['center']} cm⁻¹): amplitude={band['amplitude']:.4f}, FWHM={band['width']} cm⁻¹")
    
    # Save contaminated spectrum
    save_spectrum_to_txt(wavenumbers, contaminated_intensities, "PET_with_synthetic_co2.txt", 
                        f"PET spectrum with synthetic CO2 interference (factor: {co2_factor})")
    
    # Step 4: Remove CO2 bands
    print("\nStep 4: Removing synthetic CO2 bands using PCHIP interpolation...")
    cleaned_intensities = remove_co2_bands(wavenumbers, contaminated_intensities)
    
    # Save cleaned spectrum
    save_spectrum_to_txt(wavenumbers, cleaned_intensities, "PET_co2_removed.txt", 
                        "PET spectrum after synthetic CO2 band removal")
    
    # Step 5: Analysis and metrics
    print("\nStep 5: Calculating removal performance metrics...")
    
    # Overall metrics
    contamination = contaminated_intensities - original_intensities
    residual = cleaned_intensities - original_intensities
    
    contamination_rms = np.sqrt(np.mean(contamination**2))
    residual_rms = np.sqrt(np.mean(residual**2))
    
    if contamination_rms > 1e-10:
        removal_efficiency = max(0, (1 - residual_rms / contamination_rms) * 100)
    else:
        removal_efficiency = 0
    
    # CO2 region specific analysis
    co2_region_mask = (wavenumbers >= 2288) & (wavenumbers <= 2392)
    if np.any(co2_region_mask):
        co2_contamination_rms = np.sqrt(np.mean(contamination[co2_region_mask]**2))
        co2_residual_rms = np.sqrt(np.mean(residual[co2_region_mask]**2))
        
        if co2_contamination_rms > 1e-10:
            co2_removal_efficiency = max(0, (1 - co2_residual_rms / co2_contamination_rms) * 100)
        else:
            co2_removal_efficiency = 0
    else:
        co2_removal_efficiency = 0
    
    # Peak-specific analysis for inverted spectra
    peak_removals = []
    for band in co2_info['bands']:
        center = band['center']
        width = band['width']
        
        # Find peak region
        peak_mask = (wavenumbers >= center - width/2) & (wavenumbers <= center + width/2)
        if np.any(peak_mask):
            # For inverted spectra, contamination is positive, we want to remove it
            peak_contamination = np.max(contamination[peak_mask])  # Maximum positive contamination
            peak_residual = np.max(np.abs(residual[peak_mask]))    # Maximum absolute residual
            
            if peak_contamination > 1e-10:
                peak_removal_percent = max(0, (1 - peak_residual / peak_contamination) * 100)
            else:
                peak_removal_percent = 0
            
            peak_removals.append({
                'center': center,
                'removal_percent': peak_removal_percent,
                'peak_contamination': peak_contamination,
                'peak_residual': peak_residual
            })
    
    # Print results
    print(f"\n{'='*60}")
    print("REMOVAL PERFORMANCE ANALYSIS")
    print(f"{'='*60}")
    print(f"Overall removal efficiency: {removal_efficiency:.1f}%")
    print(f"CO2 region removal efficiency: {co2_removal_efficiency:.1f}%")
    print(f"RMS contamination: {contamination_rms:.6f}")
    print(f"RMS residual: {residual_rms:.6f}")
    print(f"Improvement factor: {contamination_rms/max(residual_rms, 1e-10):.2f}x")
    
    print(f"\nIndividual synthetic CO2 peak removal:")
    for peak in peak_removals:
        boundary = "Left" if peak['center'] == 2288 else "Right"
        print(f"  {boundary} boundary ({peak['center']:.0f} cm⁻¹): {peak['removal_percent']:.1f}% removed")
        print(f"    Peak contamination: {peak['peak_contamination']:.6f}")
        print(f"    Peak residual: {peak['peak_residual']:.6f}")
    
    # Step 6: Create visualization
    print(f"\nStep 6: Creating comparison visualization...")
    create_comparison_plot(wavenumbers, original_intensities, contaminated_intensities, 
                          cleaned_intensities, co2_info, "PET")
    
    # Performance assessment    
    if removal_efficiency > 85:
        performance = "EXCELLENT"
    elif removal_efficiency > 70:
        performance = "GOOD"
    elif removal_efficiency > 50:
        performance = "ACCEPTABLE"
    else:
        performance = "NEEDS IMPROVEMENT"
    
    print(f"Overall Performance: {performance} ({removal_efficiency:.1f}%)")
    
    avg_peak_removal = np.mean([p['removal_percent'] for p in peak_removals])
    if avg_peak_removal > 80:
        peak_performance = "EXCELLENT"
    elif avg_peak_removal > 65:
        peak_performance = "GOOD"
    elif avg_peak_removal > 45:
        peak_performance = "ACCEPTABLE"
    else:
        peak_performance = "NEEDS IMPROVEMENT"
    
    print(f"Boundary Peak Removal: {peak_performance} ({avg_peak_removal:.1f}%)")
    
    # Return results
    return {
        'wavenumbers': wavenumbers,
        'intensities': {
            'original': original_intensities,
            'contaminated': contaminated_intensities,
            'cleaned': cleaned_intensities
        },
        'co2_info': co2_info,
        'metrics': {
            'removal_efficiency': removal_efficiency,
            'co2_removal_efficiency': co2_removal_efficiency,
            'contamination_rms': contamination_rms,
            'residual_rms': residual_rms,
            'peak_removals': peak_removals
        }
    }

def main():
    """Main function to demonstrate CO2 removal on real PET spectrum."""
    print("SYNTHETIC CO2 BAND ADDITION AND REMOVAL")
    print("Real PET FTIR Spectrum Demonstration")
    
    np.random.seed(42)
    
    # Process the real spectrum with appropriate CO2 factor for normalised spectrum
    co2_factor = 0.2  
    result = process_real_spectrum(co2_factor)
    
    # Create summary
    print(f"\n{'='*80}")
    print("PROCESSING COMPLETE - SUMMARY")
    print(f"{'='*80}")
  
    metrics = result['metrics']
    print(f"\nPerformance Summary:")
    print(f"  Overall CO2 removal efficiency: {metrics['removal_efficiency']:.1f}%")
    print(f"  CO2 region removal efficiency: {metrics['co2_removal_efficiency']:.1f}%")
    print(f"  RMS improvement factor: {metrics['contamination_rms']/max(metrics['residual_rms'], 1e-10):.2f}x")
    
    peak_removals = [p['removal_percent'] for p in metrics['peak_removals']]
    avg_peak_removal = np.mean(peak_removals)
    print(f"  Average boundary peak removal: {avg_peak_removal:.1f}%")
    
    # Final assessment
    if metrics['removal_efficiency'] > 80 and avg_peak_removal > 75:
        print("\n Perfect! The algorithm successfully removes synthetic CO2 bands!")
    elif metrics['removal_efficiency'] > 60 and avg_peak_removal > 60:
        print("\n Ok Classification! The algorithm shows solid CO2 removal performance!")
    elif metrics['removal_efficiency'] > 40:
        print("\n ACCEPTABLE!")
        print("   • Consider adjusting parameters for better performance")
    else:
        print("In need of IMPROVEMENT! Algorithm requires optimization!")
        print("   • Check parameters and method implementation")
    
    print(f"\n{'='*80}")
    print("DEMONSTRATION COMPLETE!")
    print(f"{'='*80}")
    
    return result

def demo_file_loading():
    """Demonstrate loading and using the saved .txt files."""
    print(f"\n{'='*60}")
    print("DEMONSTRATION: LOADING SAVED TXT FILES")
    print(f"{'='*60}")
    
    # Attempt to load the spectrum files
    spectrum_dir = "Spectral_Code/co2-removal/spectrum_data"
    if os.path.exists(spectrum_dir):
        print("Loading saved PET spectra from .txt files...")
        
        # Load original spectrum
        original_file = os.path.join(spectrum_dir, "PET_original_spectrum.txt")
        if os.path.exists(original_file):
            wavenumbers, original = load_spectrum_from_txt(original_file)
            
            if wavenumbers is not None:
                print(f"✓ Loaded original PET spectrum: {len(wavenumbers)} data points")
                print(f"  Wavenumber range: {wavenumbers.min():.1f} - {wavenumbers.max():.1f} cm⁻¹")
                print(f"  Intensity range: {original.min():.4f} - {original.max():.4f}")
                
                # Load contaminated spectrum
                contaminated_file = os.path.join(spectrum_dir, "PET_with_synthetic_co2.txt")
                if os.path.exists(contaminated_file):
                    _, contaminated = load_spectrum_from_txt(contaminated_file)
                    
                    # Load cleaned spectrum
                    cleaned_file = os.path.join(spectrum_dir, "PET_co2_removed.txt")
                    if os.path.exists(cleaned_file):
                        _, cleaned = load_spectrum_from_txt(cleaned_file)
                        
                        # Quick analysis in CO2 region
                        co2_mask = (wavenumbers >= 2280) & (wavenumbers <= 2400)
                        if np.any(co2_mask):
                            contamination = contaminated[co2_mask] - original[co2_mask]
                            residual = cleaned[co2_mask] - original[co2_mask]
                            print('contamination', contamination)
                            max_contamination = np.max(np.abs(contamination))
                            max_residual = np.max(np.abs(residual))
                            
                            print(f"\nQuick CO2 region analysis (2280-2400 cm⁻¹):")
                            print(f"  Maximum CO2 contamination: {max_contamination:.6f}")
                            print(f"  Maximum residual after removal: {max_residual:.6f}")
                            if max_contamination > 1e-10:
                                reduction = (1 - max_residual/max_contamination) * 100
                                print(f"  Contamination reduction: {reduction:.1f}%")
                            
                            # Check specific boundary positions
                            for boundary_pos in [2288, 2392]:
                                boundary_idx = np.argmin(np.abs(wavenumbers - boundary_pos))
                                if boundary_idx < len(wavenumbers):
                                    orig_val = original[boundary_idx]
                                    cont_val = contaminated[boundary_idx]
                                    clean_val = cleaned[boundary_idx]
                                    
                                    added = cont_val - orig_val
                                    removed = cont_val - clean_val
                                    
                                    if added > 1e-10:
                                        boundary_removal = (removed / added) * 100
                                        print(f"  Boundary {boundary_pos} cm⁻¹ removal: {boundary_removal:.1f}%")
                        
                        print(f"\nSuccessful file loading and analysis!")
                        
                    else:
                        print(f"Cleaned spectrum file not found: {cleaned_file}")
                else:
                    print(f"Contaminated spectrum file not found: {contaminated_file}")
            else:
                print(f"Failed to load original spectrum data")
        else:
            print(f"Original spectrum file not found: {original_file}")
            print("Run main() first to generate the demonstration files.")
    else:
        print(f"No spectrum_data directory found.")
        print("Run main() first to generate files.")

def create_detailed_analysis_plot(result):
    """Create an additional detailed analysis plot showing method effectiveness."""
    
    wavenumbers = result['wavenumbers']
    original = result['intensities']['original']
    contaminated = result['intensities']['contaminated']
    cleaned = result['intensities']['cleaned']
    co2_info = result['co2_info']
    
    # Focus on CO2 region for detailed analysis
    co2_mask = (wavenumbers >= 2200) & (wavenumbers <= 2500)
    wn_co2 = wavenumbers[co2_mask]
    orig_co2 = original[co2_mask]
    cont_co2 = contaminated[co2_mask]
    clean_co2 = cleaned[co2_mask]
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: CO2 region overview
    ax1.plot(wn_co2, orig_co2, 'k-', label='Original', linewidth=2.5)
    ax1.plot(wn_co2, cont_co2, 'r-', label='With CO2', linewidth=2)
    ax1.plot(wn_co2, clean_co2, 'b-', label='Cleaned', linewidth=2)
    
    for band in co2_info['bands']:
        ax1.axvline(x=band['center'], color='red', linestyle='--', alpha=0.7)
        ax1.text(band['center'], ax1.get_ylim()[1]*0.9, f"{band['center']}", 
                rotation=90, ha='right', va='top', fontsize=10)
    
    ax1.set_xlabel('Wavenumber (cm⁻¹)')
    ax1.set_ylabel('Intensity')
    ax1.set_title('CO2 Region Detail (2200-2500 cm⁻¹)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Left boundary zoom (2288 cm⁻¹)
    left_mask = (wavenumbers >= 2268) & (wavenumbers <= 2308)
    if np.any(left_mask):
        wn_left = wavenumbers[left_mask]
        ax2.plot(wn_left, original[left_mask], 'k-', label='Original', linewidth=3)
        ax2.plot(wn_left, contaminated[left_mask], 'r-', label='With CO2', linewidth=2.5)
        ax2.plot(wn_left, cleaned[left_mask], 'b-', label='Cleaned', linewidth=2.5)
        ax2.axvline(x=2288, color='red', linestyle='--', alpha=0.8, linewidth=2)
        ax2.set_xlabel('Wavenumber (cm⁻¹)')
        ax2.set_ylabel('Intensity')
        ax2.set_title('Left Boundary Detail (2288 cm⁻¹)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # Plot 3: Right boundary zoom (2392 cm⁻¹)
    right_mask = (wavenumbers >= 2372) & (wavenumbers <= 2412)
    if np.any(right_mask):
        wn_right = wavenumbers[right_mask]
        ax3.plot(wn_right, original[right_mask], 'k-', label='Original', linewidth=3)
        ax3.plot(wn_right, contaminated[right_mask], 'r-', label='With CO2', linewidth=2.5)
        ax3.plot(wn_right, cleaned[right_mask], 'b-', label='Cleaned', linewidth=2.5)
        ax3.axvline(x=2392, color='red', linestyle='--', alpha=0.8, linewidth=2)
        ax3.set_xlabel('Wavenumber (cm⁻¹)')
        ax3.set_ylabel('Intensity')
        ax3.set_title('Right Boundary Detail (2392 cm⁻¹)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # Plot 4: Removal efficiency across CO2 region
    contamination = cont_co2 - orig_co2
    residual = clean_co2 - orig_co2
    
    # Calculate local removal efficiency
    local_efficiency = np.zeros_like(contamination)
    for i in range(len(contamination)):
        if abs(contamination[i]) > 1e-10:
            local_efficiency[i] = max(0, (1 - abs(residual[i]) / abs(contamination[i])) * 100)
    
    ax4.plot(wn_co2, local_efficiency, 'g-', linewidth=2.5, label='Local Removal Efficiency')
    ax4.axhline(y=80, color='orange', linestyle=':', alpha=0.7, label='80% Target')
    
    for band in co2_info['bands']:
        ax4.axvline(x=band['center'], color='red', linestyle='--', alpha=0.7)
    
    ax4.set_xlabel('Wavenumber (cm⁻¹)')
    ax4.set_ylabel('Removal Efficiency (%)')
    ax4.set_title('Local CO2 Removal Efficiency')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 105)
    
    plt.tight_layout()
    
    # Save detailed analysis plot
    detailed_plot_filename = 'Spectral_Code/co2-removal/co2_removal_plots/PET_detailed_analysis_1.png'
    plt.savefig(detailed_plot_filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print(f"Analysis plot saved: {detailed_plot_filename}")

if __name__ == "__main__":
    result = main()
    
    print(f"\nCreating detailed analysis plots...")
    create_detailed_analysis_plot(result)
    
    demo_file_loading()
    
    print(f"\n{'='*80}")
    print("CO2 EVALUATION COMPLETE!")
    print(f"{'='*80}")