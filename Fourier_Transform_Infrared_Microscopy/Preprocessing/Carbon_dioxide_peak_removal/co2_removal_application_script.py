"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a CO2BandRemover class designed to eliminate atmospheric carbon dioxide interference from FTIR spectral data using Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) interpolation. It employs adaptive edge handling and signal smoothing techniques to accurately reconstruct the spectral baseline while preserving monotonicity and ensuring seamless transitions across the corrected region.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator
from typing import Tuple, Dict, Optional
import warnings

warnings.filterwarnings('ignore')

class CO2BandRemover:
    """
    A class to detect and remove CO2 bands from FTIR spectral data using PCHIP interpolation
    with monotonicity preservation and adaptive edge handling.
    """

    def __init__(self):
        """Initialize the CO2BandRemover."""
        pass

    def remove_co2_bands(self, wavenumbers: np.ndarray, intensities: np.ndarray, 
                        target_region: Tuple[float, float] = (2288, 2392),
                        edge_buffer: float = 30, 
                        extended_region_factor: float = 2.0,
                        baseline_sample_points: int = 12, 
                        smooth_factor: float = 0.98) -> np.ndarray:
        """
        Enhanced CO2 band removal from FTIR spectra using PCHIP interpolation with 
        monotonicity preservation and adaptive edge handling.
        
        Parameters:
        -----------
        wavenumbers : numpy.ndarray
            The wavenumber array (x-axis) in cm^-1
        intensities : numpy.ndarray
            The intensity array (y-axis) of the FTIR spectrum
        target_region : tuple
            The wavenumber region (λ₁, λ₂) to remove CO2 bands from, default is (2288, 2392) cm^-1
        edge_buffer : float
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
            #print("⚠️  Target CO2 region not found in the wavenumber range.")
            return modified_intensities
        
        # Step 2: Identify stable baseline points outside the target region
        before_region = np.where((wavenumbers >= sampling_lambda1) & (wavenumbers < extended_lambda1))[0]
        after_region = np.where((wavenumbers > extended_lambda2) & (wavenumbers <= sampling_lambda2))[0]
        
        if len(before_region) == 0 or len(after_region) == 0:
            #print("⚠️  Not enough points outside the target region for baseline modeling.")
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
            
            if len(right_edge_indices) > 0:
                x_right = np.linspace(0, 1, len(right_edge_indices))
                weights[right_edge_indices] = 1 / (1 + np.exp(-8 * (x_right - 0.5)))
            
            # Apply adaptive smoothing to ensure continuous derivatives at boundaries
            if len(weights) > 15:
                smoothed_weights = signal.savgol_filter(
                    weights, 
                    min(15, len(weights) - (len(weights) % 2 - 1)),
                    3
                )
            else:
                smoothed_weights = weights
            
            # Apply weights to blend between original and baseline-corrected values
            original_values = intensities[extended_indices]
            blended_values = (smoothed_weights * baseline_values + 
                             (1 - smoothed_weights) * original_values)
            
            # Further smooth the entire corrected region
            if len(blended_values) > 15:
                window_length = min(15, len(blended_values) - (len(blended_values) % 2 - 1))
                if window_length > 3 and window_length % 2 == 1:
                    final_values = signal.savgol_filter(blended_values, window_length, 3)
                    
                    # Apply an adaptive alpha blend to preserve some natural variation
                    alpha = np.ones(len(blended_values)) * smooth_factor
                    final_values = alpha * final_values + (1 - alpha) * blended_values
                    
                    # Extra smoothing for right transition to address bump at ~2400 cm⁻¹
                    if len(right_edge_indices) > 7:
                        right_transition_idx = extended_indices[right_edge_indices]
                        right_in_final = np.isin(extended_indices, right_transition_idx)
                        if np.sum(right_in_final) > 7:
                            right_vals = final_values[right_in_final]
                            extra_smooth = signal.savgol_filter(
                                right_vals, 
                                min(11, len(right_vals) - (len(right_vals) % 2 - 1)),
                                2
                            )
                            final_values[right_in_final] = 0.9 * extra_smooth + 0.1 * right_vals
                    
                    modified_intensities[extended_indices] = final_values
                else:
                    modified_intensities[extended_indices] = blended_values
            else:
                modified_intensities[extended_indices] = blended_values
                
        except Exception as e:
            # print(f"⚠️  Advanced baseline reconstruction failed: {e}")
            # print("Falling back to simple linear interpolation")
            
            # Simple fallback: linear interpolation between average values
            left_avg = np.mean(intensities[before_samples[-3:]])
            right_avg = np.mean(intensities[after_samples[:3]])
            
            left_x = wavenumbers[before_samples[-1]]
            right_x = wavenumbers[after_samples[0]]
            
            for i in extended_indices:
                t = (wavenumbers[i] - left_x) / (right_x - left_x)
                modified_intensities[i] = left_avg * (1 - t) + right_avg * t
        
        return modified_intensities

    def clean(self, wavelengths: np.ndarray, intensities: np.ndarray,
              target_region: Tuple[float, float] = (2288, 2392),
              edge_buffer: float = 30,
              extended_region_factor: float = 2.0,
              baseline_sample_points: int = 12,
              smooth_factor: float = 0.98,
              verbose: bool = False) -> Tuple[np.ndarray, Dict]:
        """
        Main interface for CO2 band removal from FTIR spectra.
        
        Args:
            wavelengths: Array of wavenumber values (cm^-1)
            intensities: Array of intensity values
            target_region: Tuple specifying CO2 band region (default: 2288-2392 cm^-1)
            edge_buffer: Buffer size around target region (cm^-1)
            extended_region_factor: Factor for baseline sampling region extension
            baseline_sample_points: Number of baseline points to sample
            smooth_factor: Smoothing factor (0-1, higher = more smoothing)
            verbose: If True, print processing information
            
        Returns:
            Tuple containing:
                - cleaned_intensities: The corrected intensity array
                - results: Dictionary with processing statistics
        """
        if verbose:
            print()
            #print(f"🔍 Starting CO2 Band Removal")
            #print(f"   Target region: {target_region[0]}-{target_region[1]} cm⁻¹")
            #print(f"   Edge buffer: {edge_buffer} cm⁻¹")
        
        # Perform CO2 removal
        cleaned_intensities = self.remove_co2_bands(
            wavelengths, intensities,
            target_region=target_region,
            edge_buffer=edge_buffer,
            extended_region_factor=extended_region_factor,
            baseline_sample_points=baseline_sample_points,
            smooth_factor=smooth_factor
        )
        
        # Calculate some basic statistics
        co2_mask = (wavelengths >= target_region[0]) & (wavelengths <= target_region[1])
        
        if np.any(co2_mask):
            original_co2 = intensities[co2_mask]
            cleaned_co2 = cleaned_intensities[co2_mask]
            difference = np.abs(cleaned_co2 - original_co2)
            
            max_correction = np.max(difference)
            mean_correction = np.mean(difference)
            
            if verbose:
                #print(f"   Maximum correction: {max_correction:.6f}")
                #print(f"   Mean correction: {mean_correction:.6f}")
                print(f"CO2 band removal complete")
        else:
            max_correction = 0.0
            mean_correction = 0.0
            if verbose:
                print(f"Target CO2 region not found in spectrum")
        
        results = {
            'target_region': target_region,
            'edge_buffer': edge_buffer,
            'max_correction': max_correction,
            'mean_correction': mean_correction,
            'points_corrected': np.sum(co2_mask)
        }
        
        return cleaned_intensities, results
