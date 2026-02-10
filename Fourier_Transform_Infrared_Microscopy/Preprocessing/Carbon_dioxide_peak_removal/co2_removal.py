"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements an enhanced algorithm for removing atmospheric carbon dioxide (CO2) interference from FTIR spectra using Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) interpolation. It features adaptive edge handling and signal smoothing techniques to accurately reconstruct the spectral baseline while preserving monotonicity, and includes a demonstration module that generates simulated spectral data to visualise and validate the correction process.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator

def remove_co2_bands(wavenumbers, intensities, target_region=(2288, 2392), 
                     edge_buffer=20, extended_region_factor=1.5,
                     baseline_sample_points=8, smooth_factor=0.95):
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
            # Using a gradual sigmoid (adjust the -10 parameter to -8)
            weights[right_edge_indices] = 1 / (1 + np.exp(-8 * (x_right - 0.5)))
            
            # Apply extra smoothing to the right transition region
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
            min(15, len(weights) - (len(weights) % 2 - 1)), # window length must be odd and <= array length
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


# Example usage
def example():
    """
    Example demonstrating how to use the improved CO2 band removal function with simulated FTIR data.
    """
    # Create simulated FTIR data with CO2 interference
    wavenumbers = np.linspace(2000, 2600, 1000)  
    
    # Create baseline with a slight curve
    baseline = 0.1 + 0.05 * np.sin(wavenumbers / 200)
    
    # Add some realistic peaks near the CO2 region
    peaks = (0.5 * np.exp(-0.1 * (wavenumbers - 2100) ** 2) + 
             0.3 * np.exp(-0.5 * (wavenumbers - 2250) ** 2) +
             0.7 * np.exp(-0.2 * (wavenumbers - 2500) ** 2))
    
    # Add CO2 interference (in the 2288-2392 region)
    co2_mask = (wavenumbers >= 2288) & (wavenumbers <= 2392)
    co2_interference = 1.2 * np.exp(-0.5 * ((wavenumbers - 2340) / 20) ** 2)
    
    # Combine to create the final spectrum
    intensities = baseline + peaks + co2_interference
    
    # Apply the optimized CO2 band removal algorithm
    corrected_intensities = remove_co2_bands(
        wavenumbers, 
        intensities,
        target_region=(2288, 2392),
        edge_buffer=30,              
        extended_region_factor=2.0,  
        baseline_sample_points=12,    
        smooth_factor=0.98            
    )
    
    # A conservative approach with less smoothing for comparison
    corrected_conservative = remove_co2_bands(
        wavenumbers, 
        intensities,
        target_region=(2288, 2392),
        edge_buffer=20,
        extended_region_factor=1.5,
        baseline_sample_points=8,
        smooth_factor=0.8
    )
    
    return wavenumbers, intensities, corrected_intensities, corrected_conservative


if __name__ == "__main__":
    wavenumbers, original, corrected, corrected_conservative = example()
    
    try:
        import matplotlib.pyplot as plt
        
        # Full spectrum view
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Full spectrum overview
        plt.subplot(2, 2, 1)
        plt.plot(wavenumbers, original, 'b-', label='Original Spectrum')
        plt.plot(wavenumbers, corrected, 'r-', label='Corrected Spectrum')
        plt.axvspan(2288, 2392, color='gray', alpha=0.3, label='CO2 Region')
        plt.xlabel('Wavenumber (cm^-1)')
        plt.ylabel('Intensity')
        plt.title('Full FTIR Spectrum')
        plt.legend()
        plt.grid(True)
        
        # Plot 2: Zoomed view of CO2 region
        plt.subplot(2, 2, 2)
        # Only plot the region around CO2 bands (±150 cm^-1)
        mask = (wavenumbers >= 2200) & (wavenumbers <= 2500)
        plt.plot(wavenumbers[mask], original[mask], 'b-', label='Original')
        plt.plot(wavenumbers[mask], corrected[mask], 'r-', label='Corrected')
        plt.axvspan(2288, 2392, color='gray', alpha=0.3, label='CO2 Region')
        plt.xlabel('Wavenumber (cm^-1)')
        plt.ylabel('Intensity')
        plt.title('CO2 Band Region (Zoomed)')
        plt.legend()
        plt.grid(True)
        
        # Plot 3: Edge detail - left transition
        plt.subplot(2, 2, 3)
        # Create very zoomed view of the left edge of the CO2 region
        left_edge_mask = (wavenumbers >= 2240) & (wavenumbers <= 2340)
        plt.plot(wavenumbers[left_edge_mask], original[left_edge_mask], 'b-', label='Original')
        plt.plot(wavenumbers[left_edge_mask], corrected[left_edge_mask], 'r-', label='Corrected')
        plt.axvspan(2288, 2340, color='gray', alpha=0.3, label='CO2 Region (Left Edge)')
        plt.xlabel('Wavenumber (cm^-1)')
        plt.ylabel('Intensity')
        plt.title('Left Edge Transition Detail')
        plt.legend()
        plt.grid(True)
        
        # Plot 4: Edge detail - right transition
        plt.subplot(2, 2, 4)
        # Create very zoomed view of the right edge of the CO2 region
        right_edge_mask = (wavenumbers >= 2340) & (wavenumbers <= 2440)
        plt.plot(wavenumbers[right_edge_mask], original[right_edge_mask], 'b-', label='Original')
        plt.plot(wavenumbers[right_edge_mask], corrected[right_edge_mask], 'r-', label='Corrected')
        plt.axvspan(2340, 2392, color='gray', alpha=0.3, label='CO2 Region (Right Edge)')
        plt.xlabel('Wavenumber (cm^-1)')
        plt.ylabel('Intensity')
        plt.title('Right Edge Transition Detail')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('co2_removal_detail.png')
        plt.show()
        
        # Compare smoothing approaches
        plt.figure(figsize=(15, 6))
        
        # Plot 1: Comparison of smoothing methods
        plt.subplot(1, 2, 1)
        plt.plot(wavenumbers[mask], original[mask], 'b-', label='Original')
        plt.plot(wavenumbers[mask], corrected[mask], 'r-', label='Strong Smoothing')
        plt.plot(wavenumbers[mask], corrected_conservative[mask], 'g-', label='Moderate Smoothing')
        plt.axvspan(2288, 2392, color='gray', alpha=0.3, label='CO2 Region')
        plt.xlabel('Wavenumber (cm^-1)')
        plt.ylabel('Intensity')
        plt.title('Comparison of Smoothing Approaches')
        plt.legend()
        plt.grid(True)
        
        # Plot 2: Difference plot (removed signal)
        plt.subplot(1, 2, 2)
        plt.plot(wavenumbers[mask], original[mask] - corrected[mask], 'r-', label='Removed Signal')
        plt.axvspan(2288, 2392, color='gray', alpha=0.3, label='CO2 Region')
        plt.xlabel('Wavenumber (cm^-1)')
        plt.ylabel('Difference (Original - Corrected)')
        plt.title('Signal Removed by CO2 Band Correction')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('co2_removal_comparison.png')
        plt.show()
        
        # Evaluate how natural the curve looks
        plt.figure(figsize=(10, 6))
        plt.plot(wavenumbers[mask], corrected[mask], 'r-', linewidth=2, label='Corrected Spectrum')

        # Create a new natural baseline curve for comparison (without using variables from example())
        # This simulates what a spectrum without CO2 peaks would look like
        simulated_baseline = 0.1 + 0.05 * np.sin(wavenumbers[mask] / 200)
        simulated_peaks = (0.5 * np.exp(-0.1 * (wavenumbers[mask] - 2100) ** 2) + 
                          0.3 * np.exp(-0.5 * (wavenumbers[mask] - 2250) ** 2) +
                          0.7 * np.exp(-0.2 * (wavenumbers[mask] - 2500) ** 2))
        natural_baseline = simulated_baseline + simulated_peaks  # baseline + regular peaks without CO2

        plt.plot(wavenumbers[mask], natural_baseline, 'g--', linewidth=1.5, label='Natural Curve')
        
        plt.axvspan(2288, 2392, color='gray', alpha=0.2, label='CO2 Region')
        plt.xlabel('Wavenumber (cm^-1)')
        plt.ylabel('Intensity')
        plt.title('Smoothness Assessment - Comparison with Natural Curve')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        print("Matplotlib not installed. Cannot display the plot.")
        
    # Print comparison of values at key points
    print("\nOriginal vs. Corrected intensity values at key wavenumbers:")
    print("Wavenumber | Original | Corrected | Difference")
    for wn in [2250, 2270, 2288, 2340, 2392, 2410, 2430]:
        idx = np.argmin(np.abs(wavenumbers - wn))
        diff = original[idx] - corrected[idx]
        print(f"{wavenumbers[idx]:.1f} cm^-1 | {original[idx]:.4f} | {corrected[idx]:.4f} | {diff:.4f}")
    
    # Calculate smoothness metrics
    from scipy.ndimage import gaussian_filter1d
    
    # Function to calculate curvature - higher values indicate less smoothness
    def calculate_smoothness(y_values):
        # First derivative approximation
        dy = np.gradient(y_values)
        # Second derivative approximation (curvature)
        d2y = np.gradient(dy)
        # Mean absolute curvature - lower is smoother
        return np.mean(np.abs(d2y))
    
    # Get data in CO2 region
    co2_mask = (wavenumbers >= 2288) & (wavenumbers <= 2392)
    
    # Calculate smoothness metrics
    original_smoothness = calculate_smoothness(original[co2_mask])
    corrected_smoothness = calculate_smoothness(corrected[co2_mask])
    conservative_smoothness = calculate_smoothness(corrected_conservative[co2_mask])
    
    print(f"Original spectrum: {original_smoothness:.8f}")
    print(f"Corrected (strong smoothing): {corrected_smoothness:.8f}")
    print(f"Corrected (moderate smoothing): {conservative_smoothness:.8f}")
    print(f"Improvement ratio: {original_smoothness/corrected_smoothness:.2f}x smoother")