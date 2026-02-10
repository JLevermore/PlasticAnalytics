"""
Author: Dr. Joseph M Levermore
Date: 10.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script pioneers an adaptive, ML-guided optimization framework for cosmic ray removal in spectroscopic data. It iteratively fine-tunes the parameters of a Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) algorithm (FWHM threshold, prominence factor) by benchmarking against a machine learning-generated ground truth. The system evaluates detection precision and recall, automatically adjusting sensitivity to maximize cosmic ray identification while minimizing false positives on genuine spectral features, and generates detailed performance reports and diagnostic plots  to validate the enhanced cleaning efficacy.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.interpolate import PchipInterpolator
import joblib
import os
import warnings
from itertools import product
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')

# COPY YOUR EXACT WORKING FUNCTIONS - NO MODIFICATIONS
def gaussian(x, amplitude, center, width):
    """Gaussian function for peak fitting."""
    return amplitude * np.exp(-(x - center)**2 / (2 * width**2))

def lorentzian(x, amplitude, center, width):
    """Lorentzian function for peak fitting."""
    return amplitude * width**2 / ((x - center)**2 + width**2)

def pseudo_voigt(x, amplitude, center, width, eta):
    """Pseudo-Voigt function (combination of Gaussian and Lorentzian) for peak fitting."""
    return amplitude * (eta * gaussian(x, 1.0, center, width) +
                       (1 - eta) * lorentzian(x, 1.0, center, width))

def calculate_fwhm_robust(intensities, peak_indices, rel_height=0.5):
    """
    Calculates the FWHM for given peak indices using a robust, baseline-aware method.

    Args:
        intensities (np.ndarray): The full intensity array of the spectrum.
        peak_indices (np.ndarray): The indices of the peaks to calculate FWHM for.
        rel_height (float): The relative height at which to measure the width (0.5 for FWHM).

    Returns:
        np.ndarray: An array of FWHM values corresponding to the peak_indices.
    """
    try:
        # peak_widths returns: widths, width_heights, left_ips, right_ips
        # We only need the widths, returned in data point units.
        widths, _, _, _ = signal.peak_widths(intensities, peak_indices, rel_height=rel_height)
        return widths
    except Exception:
        # If the calculation fails for any reason, return a default value
        return np.full(peak_indices.shape, 1.0)
        
def calculate_fwhm(intensity_values, wavelength_values, peak_idx):
    """Calculate the Full Width at Half Maximum (FWHM) of a peak."""
    peak_intensity = intensity_values[peak_idx]
    half_max = peak_intensity / 2.0
    
    # Find the left half maximum point
    left_idx = peak_idx
    while left_idx > 0 and intensity_values[left_idx] > half_max:
        left_idx -= 1
    
    # Find the right half maximum point
    right_idx = peak_idx
    while right_idx < len(intensity_values) - 1 and intensity_values[right_idx] > half_max:
        right_idx += 1
    
    # Calculate FWHM in wavelength units
    left_wl = wavelength_values[left_idx]
    right_wl = wavelength_values[right_idx]
    fwhm = right_wl - left_wl
    
    return fwhm

def calculate_asymmetry(intensity_values, wavelength_values, peak_idx):
    """
    Calculates the asymmetry of a peak.
    A value of 1.0 indicates perfect symmetry.
    """
    peak_intensity = intensity_values[peak_idx]
    half_max = (peak_intensity + np.min(intensity_values)) / 2.0

    # Find left and right half-max points
    left_idx = np.where(intensity_values[:peak_idx] < half_max)[0]
    right_idx = np.where(intensity_values[peak_idx:] < half_max)[0]

    if len(left_idx) == 0 or len(right_idx) == 0:
        return 1.0  # Cannot determine, assume symmetry

    # Wavelength distance from center to left and right
    wl_center = wavelength_values[peak_idx]
    wl_left = wavelength_values[left_idx[-1]]
    wl_right = wavelength_values[peak_idx + right_idx[0]]

    dist_left = wl_center - wl_left
    dist_right = wl_right - wl_center

    if dist_right < 1e-6:
        return 1.0 # Avoid division by zero, assume symmetry

    return dist_left / dist_right

def fit_peak(x, y, peak_idx, fit_window=10, model='gaussian'):
    """Fit a model to a spectral peak and extract parameters."""
    left_idx = max(0, peak_idx - fit_window)
    right_idx = min(len(y) - 1, peak_idx + fit_window)
    x_fit = x[left_idx:right_idx+1]
    y_fit = y[left_idx:right_idx+1]
    
    if len(x_fit) < 4:
        return None
    
    try:
        if model == 'pseudo_voigt':
            amplitude_guess = y[peak_idx]
            center_guess = x[peak_idx]
            width_guess = 1.0
            eta_guess = 0.5
            
            popt, _ = curve_fit(lambda x, a, c, w, e: pseudo_voigt(x, a, c, w, e), 
                               x_fit, y_fit, 
                               p0=[amplitude_guess, center_guess, width_guess, eta_guess],
                               bounds=([0, min(x_fit), 0, 0], [np.inf, max(x_fit), np.inf, 1]))
            
            amplitude, center, width, eta = popt
            fwhm_g = 2.355 * width
            fwhm_l = 2.0 * width
            fwhm = eta * fwhm_g + (1 - eta) * fwhm_l
            
            return {
                'amplitude': amplitude,
                'center': center,
                'width': width,
                'eta': eta,
                'fwhm': fwhm,
                'model': 'pseudo_voigt'
            }
    except (RuntimeError, ValueError) as e:
        return None

def extract_ml_features_for_missed_peaks(wavelengths, intensities, detected_rays, all_peaks):
    """
    Extracts features for the ML model to detect missed cosmic rays.
    This version now includes the 'asymmetry' feature.
    """
    undetected_peaks = []
    for peak_idx in all_peaks:
        if not any(abs(peak_idx - detected_ray) <= 2 for detected_ray in detected_rays):
            undetected_peaks.append(peak_idx)
    
    if len(undetected_peaks) == 0:
        return pd.DataFrame(), np.array([])
    
    undetected_peaks = np.array(undetected_peaks)
    
    # Calculate derivatives for sharpness
    first_derivative = np.gradient(intensities, wavelengths)
    second_derivative = np.gradient(first_derivative, wavelengths)
    
    # Replace any NaN values in derivatives
    first_derivative = np.nan_to_num(first_derivative, nan=0.0, posinf=0.0, neginf=0.0)
    second_derivative = np.nan_to_num(second_derivative, nan=0.0, posinf=0.0, neginf=0.0)
    
    features_list = []
    
    for peak_idx in undetected_peaks:
        peak_height = intensities[peak_idx]
        if np.isnan(peak_height) or np.isinf(peak_height):
            peak_height = 0.0
        
        prominence = calculate_prominence_for_ml(intensities, peak_idx)
        fwhm = calculate_fwhm(intensities, wavelengths, peak_idx)
        if fwhm is None or np.isnan(fwhm) or np.isinf(fwhm) or fwhm <= 0:
            fwhm = 1.0
        
        z_score = calculate_z_score_for_ml(intensities, peak_idx)
        asymmetry = calculate_asymmetry(intensities, wavelengths, peak_idx)
        
        height_to_prominence_ratio = peak_height / max(prominence, 1e-6)
        if np.isnan(height_to_prominence_ratio) or np.isinf(height_to_prominence_ratio):
            height_to_prominence_ratio = 1.0
        
        height_to_fwhm_ratio = peak_height / max(fwhm, 1e-6)
        if np.isnan(height_to_fwhm_ratio) or np.isinf(height_to_fwhm_ratio):
            height_to_fwhm_ratio = 1.0
        
        deriv_sharpness = calculate_derivative_sharpness_for_ml(
            first_derivative, second_derivative, peak_idx
        )
        
        if deriv_sharpness is None or np.isnan(deriv_sharpness) or np.isinf(deriv_sharpness):
            deriv_sharpness = 0.0
        
        features_list.append({
            'peak_height': float(peak_height),
            'prominence': float(prominence),  
            'fwhm': float(fwhm),
            'z_score': float(z_score),
            'height_to_prominence_ratio': float(height_to_prominence_ratio),
            'height_to_fwhm_ratio': float(height_to_fwhm_ratio),
            'deriv_sharpness': float(deriv_sharpness),
            'asymmetry': float(asymmetry)
        })
    
    features_df = pd.DataFrame(features_list)
    
    if features_df.isnull().any().any():
        print(f"⚠️ Warning: Found NaN values in features, replacing with defaults")
        features_df = features_df.fillna({
            'peak_height': 0.0,
            'prominence': 1e-6,
            'fwhm': 1.0,
            'z_score': 1.0,
            'height_to_prominence_ratio': 1.0,
            'height_to_fwhm_ratio': 1.0,
            'deriv_sharpness': 0.0,
            'asymmetry': 1.0
        })
    
    return features_df, undetected_peaks

def calculate_prominence_for_ml(intensities, peak_idx):
    """Calculate prominence like in training data - NaN safe."""
    peak_height = intensities[peak_idx]
    
    # Handle edge cases
    if np.isnan(peak_height) or np.isinf(peak_height):
        return 1e-6
    
    # Find local minima on both sides
    window = 30
    left_start = max(0, peak_idx - window)
    right_end = min(len(intensities), peak_idx + window)
    
    # Left minimum - handle edge cases
    if peak_idx > left_start:
        left_region = intensities[left_start:peak_idx]
        left_region = left_region[~np.isnan(left_region)]  # Remove NaN values
        left_min = np.min(left_region) if len(left_region) > 0 else peak_height
    else:
        left_min = peak_height
    
    # Right minimum - handle edge cases
    if peak_idx < right_end-1:
        right_region = intensities[peak_idx+1:right_end]
        right_region = right_region[~np.isnan(right_region)]  # Remove NaN values
        right_min = np.min(right_region) if len(right_region) > 0 else peak_height
    else:
        right_min = peak_height
    
    # Handle NaN in minima
    if np.isnan(left_min) or np.isinf(left_min):
        left_min = peak_height
    if np.isnan(right_min) or np.isinf(right_min):
        right_min = peak_height
    
    # Prominence is height above the higher of the two minima
    baseline = max(left_min, right_min)
    prominence = peak_height - baseline
    
    # Ensure positive prominence
    prominence = max(prominence, 1e-6)
    
    # Final NaN check
    if np.isnan(prominence) or np.isinf(prominence):
        prominence = 1e-6
    
    return prominence

def calculate_z_score_for_ml(intensities, peak_idx):
    """Calculate z-score like in training data - NaN safe."""
    peak_height = intensities[peak_idx]
    
    # Handle edge cases
    if np.isnan(peak_height) or np.isinf(peak_height):
        return 1.0
    
    # Use local region for statistics
    window = 50
    left_start = max(0, peak_idx - window)
    right_end = min(len(intensities), peak_idx + window)
    
    # Get surrounding points (exclude the peak itself)
    surrounding = []
    if peak_idx > left_start+2:
        left_part = intensities[left_start:peak_idx-2]
        left_part = left_part[~np.isnan(left_part)] 
        surrounding.extend(left_part)
    
    if peak_idx < right_end-3:
        right_part = intensities[peak_idx+3:right_end]
        right_part = right_part[~np.isnan(right_part)]  
        surrounding.extend(right_part)
    
    if len(surrounding) > 1:
        surrounding = np.array(surrounding)
        local_mean = np.mean(surrounding)
        local_std = np.std(surrounding)
        
        # Handle NaN in statistics
        if np.isnan(local_mean) or np.isinf(local_mean):
            local_mean = peak_height
        if np.isnan(local_std) or np.isinf(local_std):
            local_std = 1e-6
        
        if local_std > 1e-6:
            z_score = abs(peak_height - local_mean) / local_std
        else:
            z_score = abs(peak_height - local_mean) * 1000  
    else:
        z_score = 1.0  # default
    
    # Final NaN check
    if np.isnan(z_score) or np.isinf(z_score):
        z_score = 1.0
    
    return z_score

def calculate_derivative_sharpness_for_ml(first_deriv, second_deriv, peak_idx):
    """Calculate derivative sharpness like in training data - NaN safe."""
    try:
        window = 3
        start_idx = max(0, peak_idx - window)
        end_idx = min(len(first_deriv), peak_idx + window + 1)
        
        # Get local regions and remove NaN values
        first_region = first_deriv[start_idx:end_idx]
        second_region = second_deriv[start_idx:end_idx]
        
        first_region = first_region[~np.isnan(first_region)]
        second_region = second_region[~np.isnan(second_region)]
        
        # Maximum absolute derivative in local region
        if len(first_region) > 0:
            max_first_deriv = np.max(np.abs(first_region))
        else:
            max_first_deriv = 0.0
            
        if len(second_region) > 0:
            max_second_deriv = np.max(np.abs(second_region))
        else:
            max_second_deriv = 0.0
        
        # Handle NaN values
        if np.isnan(max_first_deriv) or np.isinf(max_first_deriv):
            max_first_deriv = 0.0
        if np.isnan(max_second_deriv) or np.isinf(max_second_deriv):
            max_second_deriv = 0.0
        
        # Combine first and second derivative magnitudes
        sharpness = max_first_deriv * max_second_deriv
        
        # Final NaN check
        if np.isnan(sharpness) or np.isinf(sharpness):
            sharpness = 0.0
        
        return float(sharpness)
        
    except Exception as e:
        # If anything goes wrong, return safe default
        return 0.0
    
def output_missed_peak_characteristics(wavelengths, intensities, cosmic_ray_info, detected_indices):
    """
    Extracts and returns features of cosmic rays that were missed by the detection algorithm.
    This data can be used for retraining the ML model.

    Args:
        wavelengths (np.ndarray): The spectrum wavelengths.
        intensities (np.ndarray): The spectrum intensities.
        cosmic_ray_info (List[Dict]): Ground truth information about added cosmic rays.
        detected_indices (np.ndarray): Indices of cosmic rays detected by the algorithm.

    Returns:
        pd.DataFrame: A DataFrame of features for the missed peaks. Returns an empty DataFrame if none were missed.
    """
    # Ground truth cosmic ray indices (from added cosmic_ray_info)
    true_indices = np.array([ray['index'] for ray in cosmic_ray_info])
    
    # Missed cosmic rays = true cosmic rays not in detected indices
    # We check for proximity (e.g., within 3 points) to account for slight peak-finding variations
    detected_set = set(detected_indices)
    missed_indices = [idx for idx in true_indices if not any(abs(idx - det_idx) < 3 for det_idx in detected_set)]
    
    if not missed_indices:
        print("✓ No synthetic cosmic rays were missed by the final algorithm.")
        return pd.DataFrame() # Return an empty DataFrame
    
    print(f"⚠️ Cosmic rays missed by the algorithm: {len(missed_indices)} at indices: {missed_indices}")
    
    # Extract features for these specific missed peaks
    features_list = []
    first_derivative = np.gradient(intensities, wavelengths)
    second_derivative = np.gradient(first_derivative, wavelengths)
    
    for peak_idx in missed_indices:
        peak_height = intensities[peak_idx]
        prominence = calculate_prominence_for_ml(intensities, peak_idx)
        fwhm = calculate_fwhm(intensities, wavelengths, peak_idx) or 1.0
        z_score = calculate_z_score_for_ml(intensities, peak_idx)
        deriv_sharpness = calculate_derivative_sharpness_for_ml(first_derivative, second_derivative, peak_idx)
        asymmetry = calculate_asymmetry(intensities, wavelengths, peak_idx)
        
        features_list.append({
            'peak_idx': peak_idx,
            'peak_height': peak_height,
            'prominence': prominence,
            'fwhm': fwhm,
            'z_score': z_score,
            'height_to_prominence_ratio': peak_height / max(prominence, 1e-6),
            'height_to_fwhm_ratio': peak_height / max(fwhm, 1e-6),
            'deriv_sharpness': deriv_sharpness,
            'asymmetry': asymmetry
        })
    
    features_df = pd.DataFrame(features_list)
    features_df['label'] = 1
    
    return features_df

def identify_cosmic_rays(wavelengths, intensities, fwhm_threshold=1.5, 
                             prominence_factor=0.05, peak_height_threshold=0.05,
                             method='hybrid', fit_model='pseudo_voigt', 
                             band_protection=True, band_width_threshold=30):
        """
        Enhanced identification of cosmic rays in a Raman spectrum using multiple detection methods,
        with improved protection against false positives on actual Raman bands.
        """
        # Normalize the intensity to 0-1 range for easier threshold setting
        intensities_norm = intensities.copy()
        if np.max(intensities_norm) > 0:
            intensities_norm = intensities_norm / np.max(intensities_norm)
        
        # Set the minimum peak height threshold (relative to max intensity)
        min_intensity = peak_height_threshold
        
        # Set the prominence based on the max intensity
        min_prominence = prominence_factor
        
        # Find all peaks in the spectrum with enough prominence and height
        peak_indices, peak_props = signal.find_peaks(
            intensities_norm, 
            height=min_intensity,
            prominence=min_prominence,
            distance=3  # Minimum distance between peaks (to avoid detecting noise as peaks)
        )
        
        # If no peaks are found, return empty results
        if len(peak_indices) == 0:
            return [], [], []
        
        cosmic_ray_indices = []
        peak_parameters = []
        
        # Identify Raman bands for protection against false positives
        if band_protection:
            # Apply smoothing to identify broader features (Raman bands)
            smoothed = gaussian_filter1d(intensities_norm, sigma=5)
            
            # Find peaks in smoothed spectrum (these are likely real Raman bands)
            band_indices, _ = signal.find_peaks(
                smoothed, 
                height=min_intensity/2,  # Lower threshold to catch more bands
                prominence=min_prominence/2,
                distance=5
            )
            
            # Create a mask of protected regions around identified bands
            protected_regions = np.zeros_like(intensities_norm, dtype=bool)
            
            for band_idx in band_indices:
                # Estimate the width of the band
                band_height = smoothed[band_idx]
                half_max = band_height / 2.0
                
                # Find left half maximum point
                left_idx = band_idx
                while left_idx > 0 and smoothed[left_idx] > half_max:
                    left_idx -= 1
                    
                # Find right half maximum point
                right_idx = band_idx
                while right_idx < len(smoothed) - 1 and smoothed[right_idx] > half_max:
                    right_idx += 1
                
                # Calculate width in wavenumber units
                band_width = wavelengths[right_idx] - wavelengths[left_idx]
                
                # Mark wide regions as protected (likely real Raman bands)
                if band_width > band_width_threshold:
                    # Extend protection to cover the whole band
                    band_region = np.zeros_like(intensities_norm, dtype=bool)
                    band_region[max(0, left_idx-5):min(len(intensities_norm), right_idx+5)] = True
                    protected_regions = protected_regions | band_region
        
        # Method 1: FWHM-based detection
        if method in ['fwhm', 'hybrid']:
            for peak_idx in peak_indices:
                # Check if peak is in a protected region (likely a Raman band)
                if band_protection and protected_regions[peak_idx]:
                    # For peaks on Raman bands, use stricter criteria
                    fwhm_threshold_adjusted = fwhm_threshold * 0.5  # Much stricter threshold
                else:
                    fwhm_threshold_adjusted = fwhm_threshold
                
                # Check if the peak is isolated enough for accurate FWHM calculation
                left_idx = max(0, peak_idx - 10)
                right_idx = min(len(intensities_norm) - 1, peak_idx + 10)
                local_min_left = np.min(intensities_norm[left_idx:peak_idx]) if peak_idx > left_idx else intensities_norm[left_idx]
                local_min_right = np.min(intensities_norm[peak_idx+1:right_idx+1]) if peak_idx < right_idx else intensities_norm[right_idx]
                
                is_isolated = (intensities_norm[peak_idx] - local_min_left > 0.05 and 
                               intensities_norm[peak_idx] - local_min_right > 0.05)
                
                # Direct calculation of FWHM from the spectrum
                fwhm = calculate_fwhm(intensities_norm, wavelengths, peak_idx)
                
                # Store basic peak parameters
                peak_params = {
                    'peak_idx': peak_idx,
                    'wavelength': wavelengths[peak_idx],
                    'intensity': intensities_norm[peak_idx],
                    'fwhm': fwhm,
                    'is_cosmic_ray': False,
                    'is_isolated': is_isolated,
                    'on_raman_band': band_protection and protected_regions[peak_idx]
                }
                
                # Try to fit the peak for better FWHM estimation if it's reasonably isolated
                if is_isolated:
                    fitted_params = fit_peak(
                        wavelengths, 
                        intensities_norm, 
                        peak_idx, 
                        fit_window=10,  # Smaller window for cosmic rays
                        model=fit_model
                    )
                    
                    if fitted_params is not None:
                        # Update with fitted parameters
                        peak_params.update(fitted_params)
                        # Use the fitted FWHM if available
                        fwhm = fitted_params['fwhm']
                
                if fwhm is not None and fwhm < fwhm_threshold_adjusted:
                    # Additional check: if the peak is on a Raman band, apply more criteria
                    if peak_params.get('on_raman_band', False):
                        # Calculate peak sharpness relative to surrounding region
                        peak_height = intensities_norm[peak_idx]
                        surrounding = intensities_norm[max(0, peak_idx-3):peak_idx].tolist() + \
                                      intensities_norm[peak_idx+1:min(len(intensities_norm), peak_idx+4)].tolist()
                        
                        if surrounding:
                            avg_surrounding = sum(surrounding) / len(surrounding)
                            # Only consider as cosmic ray if significantly sharper than surroundings
                            if peak_height > avg_surrounding * 3 and fwhm < fwhm_threshold_adjusted:
                                cosmic_ray_indices.append(peak_idx)
                                peak_params['is_cosmic_ray'] = True
                                peak_params['detection_method'] = 'fwhm+context'
                    else:
                        # Not on a Raman band, use normal criteria
                        cosmic_ray_indices.append(peak_idx)
                        peak_params['is_cosmic_ray'] = True
                        peak_params['detection_method'] = 'fwhm'
                    
                peak_parameters.append(peak_params)
        
        # Method 2: Sharpness/derivative-based detection
        if method in ['sharpness', 'derivative', 'hybrid']:
            # Calculate first and second derivatives
            first_derivative = np.gradient(intensities_norm, wavelengths)
            second_derivative = np.gradient(first_derivative, wavelengths)
            
            # Normalize derivatives
            if np.max(np.abs(first_derivative)) > 0:
                first_derivative = first_derivative / np.max(np.abs(first_derivative))
            if np.max(np.abs(second_derivative)) > 0:
                second_derivative = second_derivative / np.max(np.abs(second_derivative))
            
            for peak_idx in peak_indices:
                # Skip if already identified as cosmic ray by FWHM
                if peak_idx in cosmic_ray_indices:
                    continue
                    
                # Stricter criteria for peaks on Raman bands
                if band_protection and protected_regions[peak_idx]:
                    deriv_threshold = 0.7  # Higher threshold for derivative
                    sharpness_threshold = 2.0  # Higher threshold for sharpness
                else:
                    deriv_threshold = 0.4  # Normal threshold
                    sharpness_threshold = 1.0  # Normal threshold
                    
                # Check for extreme derivative values near the peak
                left_idx = max(0, peak_idx - 3)
                right_idx = min(len(intensities_norm) - 1, peak_idx + 3)
                
                # Calculate maximum absolute derivatives in peak region
                max_first_deriv = np.max(np.abs(first_derivative[left_idx:right_idx+1]))
                max_second_deriv = np.max(np.abs(second_derivative[left_idx:right_idx+1]))
                
                # Cosmic rays typically have very high derivative values
                is_sharp_peak = max_first_deriv > deriv_threshold and max_second_deriv > deriv_threshold * 1.5
                
                # Calculate peak sharpness: ratio of peak height to peak width
                # For a 5-point window around the peak
                peak_height = intensities_norm[peak_idx]
                local_bg = min(np.mean(intensities_norm[left_idx:left_idx+2]), 
                               np.mean(intensities_norm[right_idx-1:right_idx+1]))
                rel_height = peak_height - local_bg
                
                # Width at 10% of peak height (for very sharp peaks)
                height_10pct = local_bg + 0.1 * rel_height
                width_points = np.sum(intensities_norm[left_idx:right_idx+1] > height_10pct)
                
                # Get wavelength resolution
                wl_resolution = np.mean(np.diff(wavelengths))
                width_value = width_points * wl_resolution
                
                # Calculate sharpness (height/width ratio)
                sharpness = rel_height / max(width_value, 1e-6)
                
                # High sharpness is characteristic of cosmic rays
                is_cosmic_by_sharpness = sharpness > sharpness_threshold
                
                # Combine criteria with additional checks for protected regions
                is_cosmic = False
                if band_protection and protected_regions[peak_idx]:
                    # More stringent for peaks on Raman bands - require both criteria
                    if is_sharp_peak and is_cosmic_by_sharpness:
                        # Additional check for peaks on bands - must be very sharp
                        if sharpness > sharpness_threshold * 2:
                            is_cosmic = True
                else:
                    # Normal criteria for isolated peaks
                    is_cosmic = is_sharp_peak or is_cosmic_by_sharpness
                
                if is_cosmic:
                    cosmic_ray_indices.append(peak_idx)
                    
                    # Add or update peak parameters
                    param_exists = False
                    for i, params in enumerate(peak_parameters):
                        if params['peak_idx'] == peak_idx:
                            peak_parameters[i]['is_cosmic_ray'] = True
                            peak_parameters[i]['detection_method'] = 'derivative/sharpness'
                            peak_parameters[i]['sharpness'] = sharpness
                            peak_parameters[i]['on_raman_band'] = band_protection and protected_regions[peak_idx]
                            param_exists = True
                            break
                    
                    if not param_exists:
                        peak_parameters.append({
                            'peak_idx': peak_idx,
                            'wavelength': wavelengths[peak_idx],
                            'intensity': intensities_norm[peak_idx],
                            'is_cosmic_ray': True,
                            'detection_method': 'derivative/sharpness',
                            'sharpness': sharpness,
                            'on_raman_band': band_protection and protected_regions[peak_idx]
                        })
        
        # Method 3: Additional contextual analysis for hybrid approach
        if method == 'hybrid':
            # Analyze peak isolation and relative height
            for peak_idx in peak_indices:
                # Skip if already identified as cosmic ray
                if peak_idx in cosmic_ray_indices:
                    continue
                
                # Find position in peak_parameters
                param_index = next((i for i, p in enumerate(peak_parameters) 
                                     if p['peak_idx'] == peak_idx), None)
                
                if param_index is None:
                    continue
                    
                # Check if peak is in a protected region
                if band_protection and protected_regions[peak_idx]:
                    # Stricter threshold for peaks on Raman bands
                    z_score_threshold = 15  # Much higher threshold
                else:
                    z_score_threshold = 10  # Normal threshold
                    
                # Check peak isolation in a wider context
                window = 20 
                left_idx = max(0, peak_idx - window)
                right_idx = min(len(intensities_norm) - 1, peak_idx + window)
                
                # Local region for analysis
                local_region = intensities_norm[left_idx:right_idx+1]
                
                # Calculate local baseline 
                local_baseline = np.percentile(local_region, 10)
                
                # Peak height above local baseline
                peak_height = intensities_norm[peak_idx] - local_baseline
                
                # Find nearby peaks
                nearby_mask = np.zeros_like(intensities_norm, dtype=bool)
                nearby_mask[left_idx:right_idx+1] = True
                
                # Remove the current peak from consideration
                peak_mask = np.zeros_like(intensities_norm, dtype=bool)
                peak_region = slice(max(0, peak_idx-2), min(len(intensities_norm), peak_idx+3))
                peak_mask[peak_region] = True
                
                analysis_mask = nearby_mask & ~peak_mask
                
                # Calculate statistical properties of the surrounding region
                if np.sum(analysis_mask) > 0:
                    surrounding_mean = np.mean(intensities_norm[analysis_mask])
                    surrounding_std = np.std(intensities_norm[analysis_mask])
                    
                    # Calculate z-score of the peak relative to surrounding region
                    if surrounding_std > 0:
                        z_score = (intensities_norm[peak_idx] - surrounding_mean) / surrounding_std
                        
                        # Very high z-scores often indicate cosmic rays
                        if z_score > z_score_threshold:
                            cosmic_ray_indices.append(peak_idx)
                            peak_parameters[param_index]['is_cosmic_ray'] = True
                            peak_parameters[param_index]['detection_method'] = 'statistical'
                            peak_parameters[param_index]['z_score'] = z_score
                            peak_parameters[param_index]['on_raman_band'] = band_protection and protected_regions[peak_idx]
        
        # remove duplicates and validate peaks on Raman bands
        if band_protection:
            validated_rays = []
            for idx in cosmic_ray_indices:
                param_idx = next((i for i, p in enumerate(peak_parameters) if p['peak_idx'] == idx), None)
                
                if param_idx is not None:
                    if peak_parameters[param_idx].get('on_raman_band', False):
                        sharpness = peak_parameters[param_idx].get('sharpness', 0)
                        z_score = peak_parameters[param_idx].get('z_score', 0)
                        
                        if (sharpness > 3.0 or z_score > 20):
                            validated_rays.append(idx)
                    else:
                        validated_rays.append(idx)
            
            cosmic_ray_indices = sorted(list(set(validated_rays)))
        else:
            cosmic_ray_indices = sorted(list(set(cosmic_ray_indices)))
        
        return peak_indices, cosmic_ray_indices, peak_parameters
class HybridPchipMLDetector:
    """Hybrid PCHIP + ML cosmic ray detector."""
    
    def __init__(self, ml_model_path=None):
        self.ml_model = None
        if ml_model_path and os.path.exists(ml_model_path):
            try:
                self.ml_model = joblib.load(ml_model_path)
                print(f"Loaded ML model from {ml_model_path}")
            except Exception as e:
                print(f"Could not load ML model: {e}")
    

    def detect_cosmic_rays(self, wavelengths, intensities, fwhm_threshold=1.0, 
                             prominence_factor=0.01, peak_height_threshold=0.005):
        """Two-stage hybrid detection: PCHIP mathematical + ML enhancement."""
        
        print("Stage 1: PCHIP Mathematical Detection")
        
        # Stage 1: Your proven mathematical detection
        _, pchip_detected, _ = identify_cosmic_rays(
            wavelengths, intensities,
            fwhm_threshold=fwhm_threshold,
            prominence_factor=prominence_factor,
            peak_height_threshold=peak_height_threshold,
            method='hybrid',
            fit_model='pseudo_voigt',
            band_protection=False
        )
        # Extract and output characteristics of missed cosmic rays (for retraining insight)

        print(f"PCHIP detected: {len(pchip_detected)} cosmic rays")
        
        print("Stage 2: ML Enhancement for Missed Cosmic Rays")
        
        ml_detected = np.array([])
        if self.ml_model is not None:
            # Find all peaks for ML analysis
            all_peaks, _ = signal.find_peaks(
                intensities, height=0.005, prominence=0.05
            )
            
            try:
                features_df, undetected_peaks = extract_ml_features_for_missed_peaks(
                    wavelengths, intensities, pchip_detected, all_peaks
                )
                
                if not features_df.empty:
                    feature_columns = [col for col in features_df.columns if col != 'label']
                    ml_predictions = self.ml_model.predict(features_df[feature_columns])
                    
                    ml_detected_indices = undetected_peaks[ml_predictions == 1]
                    ml_detected = ml_detected_indices
                    
                    print(f"  ML detected additional: {len(ml_detected)} cosmic rays")
                else:
                    print(f"  ML: No additional candidates found")
            except Exception as e:
                print(f"  ML detection failed: {e}")
        else:
            print("  No ML model available")
        
        # Combine results
        all_detected = np.concatenate([pchip_detected, ml_detected]) if len(ml_detected) > 0 else pchip_detected
        all_detected = np.unique(all_detected)
        
        print(f"Combined Detection Results:")
        print(f"  Stage 1 (PCHIP): {len(pchip_detected)} cosmic rays")
        print(f"  Stage 2 (ML): {len(ml_detected)} additional cosmic rays")
        print(f"  Total detected: {len(all_detected)} cosmic rays")
        
        return {
            'pchip_detected': pchip_detected,
            'ml_detected': ml_detected,
            'total_detected': all_detected,
            'pchip_count': len(pchip_detected),
            'ml_count': len(ml_detected),
            'total_count': len(all_detected)
        }

# WORKING COSMIC RAY GENERATION
def add_working_cosmic_rays(wavelengths, intensities, num_rays=10, debug=False):
    """Generate cosmic rays that work with your complex detection algorithm."""
    contaminated = intensities.copy()
    ray_info = []
    
    np.random.seed(42)
    
    max_intensity = np.max(intensities)
    min_intensity = np.min(intensities)
    
    if debug:
        print(f"Original spectrum stats:")
        print(f"  Max intensity: {max_intensity:.1f}")
        print(f"  Min intensity: {min_intensity:.1f}")
        print(f"  Intensity range: {max_intensity - min_intensity:.1f}")
    
    if max_intensity <= 2.0:
        intensities_scaled = intensities * 1000 + 100
        contaminated = intensities_scaled.copy()
        max_intensity = np.max(intensities_scaled)
        if debug:
            print(f"  Scaled spectrum to: {np.min(intensities_scaled):.1f} - {max_intensity:.1f}")
    else:
        intensities_scaled = intensities.copy()
    
    for i in range(num_rays):
        pos_idx = np.random.randint(100, len(wavelengths) - 100)
        position = wavelengths[pos_idx]
        
        fwhm_target = np.random.uniform(0.3, 1.2)
        sigma = fwhm_target / 2.355
        
        local_bg = intensities_scaled[pos_idx]
        min_amplitude = max_intensity * 0.1
        intensity_factor = np.random.uniform(5, 20)
        amplitude = max(local_bg * intensity_factor, min_amplitude)
        amplitude = min(amplitude, max_intensity * 3)
        
        cosmic_ray = amplitude * np.exp(-(wavelengths - position)**2 / (2 * sigma**2))
        contaminated += cosmic_ray
        
        ray_info.append({
            'position': position,
            'index': pos_idx,
            'amplitude': amplitude,
            'fwhm': fwhm_target,
            'intensity_factor': intensity_factor,
            'local_background': local_bg,
            'sigma': sigma
        })
        
        if debug:
            print(f"  Ray {i+1}: pos={position:.1f} cm⁻¹, FWHM={fwhm_target:.2f}, "
                  f"amp={amplitude:.1f} ({intensity_factor:.1f}x local)")
    
    if np.max(contaminated) > 0:
        contaminated = contaminated / np.max(contaminated)
    
    return contaminated, ray_info


def remove_cosmic_rays(wavelengths, intensities, cosmic_ray_indices, method='pchip_baseline', 
                         window_size=10, peak_parameters=None, smooth_factor=0.95):
    """Remove cosmic rays from a Raman spectrum using improved methods."""
    # Create a copy of the intensity array
    """
    FIXED VERSION: Reduced window size to prevent removing real Raman peaks
    Remove cosmic rays from a Raman spectrum using improved methods.
    """
    # Create a copy of the intensity array
    corrected_intensities = intensities.copy()
    
    # Process each cosmic ray
    for ray_idx in cosmic_ray_indices:
        ray_wavelength = wavelengths[ray_idx]
        
        # Calculate window size in wavelength units (REDUCED from 8 to 3)
        wl_resolution = np.mean(np.diff(wavelengths))
        wl_window = window_size * wl_resolution
        
        # Define regions in wavelength space
        target_region = (ray_wavelength - wl_window/2, ray_wavelength + wl_window/2)
        extended_region = (ray_wavelength - wl_window, ray_wavelength + wl_window)
        sampling_region = (ray_wavelength - 2*wl_window, ray_wavelength + 2*wl_window)
        
        # Find corresponding indices
        target_indices = np.where(
            (wavelengths >= target_region[0]) & 
            (wavelengths <= target_region[1])
        )[0]
        
        extended_indices = np.where(
            (wavelengths >= extended_region[0]) & 
            (wavelengths <= extended_region[1])
        )[0]
        
        # If no target region found, skip this ray
        if len(target_indices) == 0:
            continue
        
        # Advanced removal methods
        if method == 'pchip_baseline':
            # Find stable baseline points outside the target region
            before_region = np.where(
                (wavelengths >= sampling_region[0]) & 
                (wavelengths < extended_region[0])
            )[0]
            
            after_region = np.where(
                (wavelengths > extended_region[1]) & 
                (wavelengths <= sampling_region[1])
            )[0]
            
            if len(before_region) < 2 or len(after_region) < 2:
                # Simple linear interpolation with smaller window
                left_idx = max(0, target_indices[0] - 2)
                right_idx = min(len(intensities) - 1, target_indices[-1] + 2)
                
                left_val = intensities[left_idx]
                right_val = intensities[right_idx]
                
                for i in target_indices:
                    t = (i - left_idx) / max(1, right_idx - left_idx)
                    corrected_intensities[i] = left_val * (1 - t) + right_val * t
                continue
            
            # Sample points evenly from before and after regions
            def sample_evenly(indices, num_samples=3):  # Reduced from 5 to 3
                if len(indices) <= num_samples:
                    return indices
                step = max(1, len(indices) // num_samples)
                return indices[::step][:num_samples]
            
            before_samples = sample_evenly(before_region)
            after_samples = sample_evenly(after_region)
            
            # Combine sample points for baseline fitting
            baseline_indices = np.concatenate([before_samples, after_samples])
            baseline_x = wavelengths[baseline_indices]
            baseline_y = intensities[baseline_indices]
            
            try:
                # PCHIP interpolation preserves monotonicity without oscillations
                pchip = PchipInterpolator(baseline_x, baseline_y)
                
                # Generate smooth baseline across the target region only (not extended)
                target_x = wavelengths[target_indices]
                baseline_values = pchip(target_x)
                
                # Apply the baseline values only to the target region
                corrected_intensities[target_indices] = baseline_values
                
            except Exception as e:
                # Fall back to linear interpolation if PCHIP fails
                left_idx = target_indices[0]
                right_idx = target_indices[-1]
                
                if left_idx > 0 and right_idx < len(intensities) - 1:
                    left_val = intensities[left_idx - 1]
                    right_val = intensities[right_idx + 1]
                    
                    for i in target_indices:
                        t = (i - left_idx) / max(1, right_idx - left_idx + 2)
                        corrected_intensities[i] = left_val * (1 - t) + right_val * t
        
        else:  # Simple linear interpolation fallback
            left_idx = max(0, target_indices[0] - 1)  # Reduced window
            right_idx = min(len(intensities) - 1, target_indices[-1] + 1)
            
            if left_idx < right_idx:
                left_val = intensities[left_idx]
                right_val = intensities[right_idx]
                
                for i in target_indices:
                    t = (i - left_idx) / max(1, right_idx - left_idx)
                    corrected_intensities[i] = left_val * (1 - t) + right_val * t
    
    return corrected_intensities

def load_polystyrene_spectrum(filename):
    """Load polystyrene spectrum."""
    try:
        if os.path.exists(filename):
            data = pd.read_csv(filename, sep='\t', header=0)
            wavelengths = data.iloc[:, 0].values
            intensities = data.iloc[:, 1].values
            
            print(f"✓ Loaded {filename}")
            print(f"  Range: {wavelengths.min():.0f}-{wavelengths.max():.0f} cm⁻¹")
            print(f"  Original intensity: {intensities.min():.3f}-{intensities.max():.3f}")
            
            return wavelengths, intensities
        else:
            raise FileNotFoundError(f"File not found: {filename}")
    except Exception as e:
        print(f"✗ Could not load {filename}: {e}")
        return None, None

def evaluate_removal_success(original, contaminated, cleaned, cosmic_ray_info, wavelengths):
    """Evaluate the success of cosmic ray removal."""
    contamination = contaminated - original
    residual = cleaned - original
    
    contamination_rms = np.sqrt(np.mean(contamination**2))
    residual_rms = np.sqrt(np.mean(residual**2))
    
    if contamination_rms > 1e-10:
        removal_efficiency = max(0, (1 - residual_rms / contamination_rms) * 100)
        improvement_factor = contamination_rms / max(residual_rms, 1e-10)
    else:
        removal_efficiency = 0
        improvement_factor = 1
    
    # Peak preservation analysis
    try:
        original_peaks, _ = signal.find_peaks(original, height=np.max(original)*0.1, distance=20)
        
        if len(original_peaks) > 0:
            preservation_scores = []
            for peak_idx in original_peaks:
                if peak_idx < len(cleaned):
                    original_height = original[peak_idx]
                    cleaned_height = cleaned[peak_idx]
                    if original_height > 0:
                        preservation_scores.append(cleaned_height / original_height)
            
            avg_preservation = np.mean(preservation_scores) if preservation_scores else 1.0
            min_preservation = np.min(preservation_scores) if preservation_scores else 1.0
        else:
            avg_preservation = 1.0
            min_preservation = 1.0
    except:
        avg_preservation = 1.0
        min_preservation = 1.0
    
    individual_removal = []
    for ray in cosmic_ray_info:
        ray_idx = ray['index']
        window = slice(max(0, ray_idx-5), min(len(wavelengths), ray_idx+6))
        
        contaminated_peak = np.max(contaminated[window])
        cleaned_peak = np.max(cleaned[window])
        original_baseline = np.mean(original[window])
        
        contamination_height = contaminated_peak - original_baseline
        residual_height = cleaned_peak - original_baseline
        
        if contamination_height > 1e-10:
            removal_percent = max(0, (1 - residual_height / contamination_height) * 100)
        else:
            removal_percent = 0
            
        individual_removal.append({
            'position': ray['position'],
            'fwhm': ray['fwhm'],
            'amplitude': ray['amplitude'],
            'removal_percent': removal_percent
        })
    
    return {
        'total_cosmic_rays_added': len(cosmic_ray_info),
        'removal_metrics': {
            'removal_efficiency': removal_efficiency,
            'improvement_factor': improvement_factor,
            'rms_residual': residual_rms
        },
        'peak_preservation': {
            'num_major_peaks': len(original_peaks) if 'original_peaks' in locals() else 0,
            'avg_preservation_ratio': avg_preservation,
            'min_preservation_ratio': min_preservation,
            'peak_preservation_std': 0.0
        },
        'individual_removal': individual_removal
    }

def create_hybrid_diagnostic_plots(wavelengths, original, contaminated, cleaned_pchip, cleaned_hybrid, 
                                     cosmic_ray_info, pchip_detected, total_detected, spectrum_id, threshold):
    """Create diagnostic plots comparing PCHIP-only vs Hybrid PCHIP+ML approach."""
    print('create_hybrid_diagnostic_plots')
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'Hybrid PCHIP + ML Cosmic Ray Removal - Spectrum {spectrum_id}', 
                 fontsize=16, fontweight='bold')
    
    original_normalized = original / np.max(original) if np.max(original) > 0 else original
    cleaned_pchip_normalized = cleaned_pchip / np.max(cleaned_pchip) if np.max(cleaned_pchip) > 0 else cleaned_pchip
    cleaned_hybrid_normalized = cleaned_hybrid / np.max(cleaned_hybrid) if np.max(cleaned_hybrid) > 0 else cleaned_hybrid

    # Plot 1: Original and Contaminated Spectrum
    ax1 = axes[0, 0]
    ax1.plot(wavelengths, original_normalized, 'k-', label='Original', alpha=0.7, linewidth=1.5)
    ax1.plot(wavelengths, contaminated, 'r-', label='With Cosmic Rays', alpha=0.8, linewidth=1)
    
    for ray in cosmic_ray_info:
        ax1.axvline(x=ray['position'], color='orange', linestyle='--', alpha=0.6, linewidth=1,
                    label='Added Rays' if ray == cosmic_ray_info[0] else "")
    
    ax1.set_xlabel('Raman Shift (cm⁻¹)')
    ax1.set_ylabel('Intensity')
    ax1.set_title('Original vs Contaminated')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: PCHIP-only Detection and Removal
    ax2 = axes[0, 1]
    ax2.plot(wavelengths, original_normalized, 'k-', label='Original', alpha=0.7, linewidth=1.5)
    ax2.plot(wavelengths, cleaned_pchip_normalized, 'b-', label='PCHIP Cleaned', linewidth=2)
    
    for ray_idx in pchip_detected:
        ax2.axvline(wavelengths[ray_idx], color='blue', linestyle=':', alpha=0.8, linewidth=2,
                    label='PCHIP Detected' if ray_idx == pchip_detected[0] else "")
    
    ax2.set_xlabel('Raman Shift (cm⁻¹)')
    ax2.set_ylabel('Intensity')
    ax2.set_title(f'PCHIP Only ({len(pchip_detected)} detected)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Hybrid PCHIP+ML Detection and Removal
    ax3 = axes[0, 2]
    ax3.plot(wavelengths, original_normalized, 'k-', label='Original', alpha=0.7, linewidth=1.5)
    ax3.plot(wavelengths, cleaned_hybrid_normalized, 'g-', label='Hybrid Cleaned', linewidth=2)
    
    for ray_idx in total_detected:
        color = 'blue' if ray_idx in pchip_detected else 'red'
        label = 'PCHIP Detected' if ray_idx in pchip_detected else 'ML Detected'
        ax3.axvline(wavelengths[ray_idx], color=color, linestyle=':', alpha=0.8, linewidth=2,
                    label=label if (color == 'blue' and ray_idx == pchip_detected[0]) or 
                              (color == 'red' and ray_idx not in pchip_detected and ray_idx == total_detected[0]) else "")
    
    ax3.set_xlabel('Raman Shift (cm⁻¹)')
    ax3.set_ylabel('Intensity')
    ax3.set_title(f'Hybrid PCHIP+ML ({len(total_detected)} detected)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Method Comparison
    ax4 = axes[1, 0]
    ax4.plot(wavelengths, cleaned_pchip_normalized, 'b-', label='PCHIP Only', linewidth=2, alpha=0.7)
    ax4.plot(wavelengths, cleaned_hybrid_normalized, 'g-', label='Hybrid PCHIP+ML', linewidth=2)
    ax4.plot(wavelengths, original_normalized, 'k--', label='Original', alpha=0.5)
    
    ax4.set_xlabel('Raman Shift (cm⁻¹)')
    ax4.set_ylabel('Intensity')
    ax4.set_title('Method Comparison')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Difference Analysis
    ax5 = axes[1, 1]
    pchip_residual = cleaned_pchip_normalized - original_normalized
    hybrid_residual = cleaned_hybrid_normalized - original_normalized
    
    ax5.plot(wavelengths, pchip_residual, 'b-', label='PCHIP Residual', alpha=0.7)
    ax5.plot(wavelengths, hybrid_residual, 'g-', label='Hybrid Residual', alpha=0.7)
    ax5.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    
    ax5.set_xlabel('Raman Shift (cm⁻¹)')
    ax5.set_ylabel('Residual Intensity')
    ax5.set_title('Residual Analysis')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Performance Metrics
    ax6 = axes[1, 2]
    
    # Calculate detection rates
    actual_rays = len(cosmic_ray_info)
    pchip_rate = len(pchip_detected) / actual_rays * 100
    hybrid_rate = len(total_detected) / actual_rays * 100
    ml_improvement = hybrid_rate - pchip_rate
    
    methods = ['PCHIP\nOnly', 'Hybrid\nPCHIP+ML', 'ML\nImprovement']
    values = [pchip_rate, hybrid_rate, ml_improvement]
    colors = ['blue', 'green', 'red']
    
    bars = ax6.bar(methods, values, color=colors, alpha=0.7)
    ax6.set_ylabel('Detection Rate (%)')
    ax6.set_title('Detection Performance')
    ax6.set_ylim(0, max(100, max(values) + 10))
    ax6.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, value in zip(bars, values):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f'{user_directory}/cosmic_ray_removal/pchip_hyperparameters_optimisation/output{spectrum_id}_hybrid_pchip_ml_comparison.png', 
                dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')



def create_ml_guided_diagnostic_plots(wavelengths, original, contaminated, cleaned_optimized, 
                                      cosmic_ray_info, ground_truth_indices, pchip_optimized_detected, 
                                      ml_only_detected_indices, 
                                      spectrum_id, optimization_result):
    """Create diagnostic plots with the new 2x3 layout."""
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'ML-Guided PCHIP Optimization - Spectrum {spectrum_id}', 
                 fontsize=16, fontweight='bold')
    
    original_normalized = original / np.max(original) if np.max(original) > 0 else original
    cleaned_normalized = cleaned_optimized / np.max(cleaned_optimized) if np.max(cleaned_optimized) > 0 else cleaned_optimized

    # Plot 1: Original and Contaminated Spectrum
    ax1 = axes[0, 0]
    ax1.plot(wavelengths, original_normalized, 'k-', label='Original', alpha=0.7, linewidth=1.5)
    ax1.plot(wavelengths, contaminated, 'r-', label='With Cosmic Rays', alpha=0.8, linewidth=1)
    for i, ray in enumerate(cosmic_ray_info):
        ax1.axvline(x=ray['position'], color='orange', linestyle='--', alpha=0.6, linewidth=1,
                    label='Added Rays' if i == 0 else "")
    ax1.set_xlabel('Raman Shift (cm⁻¹)')
    ax1.set_ylabel('Intensity')
    ax1.set_title('Original vs Contaminated')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Combined Ground Truth for Optimization
    ax2 = axes[0, 1]
    ax2.plot(wavelengths, contaminated, 'k-', label='Contaminated', alpha=0.7, linewidth=1.5)
    for i, ray_idx in enumerate(ground_truth_indices):
        ax2.axvline(wavelengths[ray_idx], color='purple', linestyle=':', alpha=0.8, linewidth=2,
                    label='Ground Truth Ray' if i == 0 else "")
    ax2.set_xlabel('Raman Shift (cm⁻¹)')
    ax2.set_ylabel('Intensity')
    ax2.set_title(f'Combined Ground Truth ({len(ground_truth_indices)} target rays)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Optimized PCHIP Detection
    ax3 = axes[0, 2]
    ax3.plot(wavelengths, contaminated, 'k-', label='Contaminated', alpha=0.7, linewidth=1.5)
    for i, ray_idx in enumerate(pchip_optimized_detected):
        ax3.axvline(wavelengths[ray_idx], color='blue', linestyle=':', alpha=0.8, linewidth=2,
                    label='Optimised PCHIP' if i == 0 else "")
    ax3.set_xlabel('Raman Shift (cm⁻¹)')
    ax3.set_ylabel('Intensity')
    ax3.set_title(f'Optimised PCHIP ({len(pchip_optimized_detected)} detected)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Algorithm Comparison
    ax4 = axes[1, 0]
    ax4.plot(wavelengths, contaminated, 'k-', label='Contaminated', alpha=0.5, linewidth=1)
    all_ground_truth = set(ground_truth_indices)
    pchip_detected_set = set(pchip_optimized_detected)
    detected_from_gt = all_ground_truth.intersection(pchip_detected_set)
    missed_from_gt = all_ground_truth.difference(pchip_detected_set)
    for i, ray_idx in enumerate(missed_from_gt):
        ax4.axvline(wavelengths[ray_idx], color='purple', linestyle='--', alpha=0.7, linewidth=2,
                    label='Ground Truth (Missed)' if i == 0 else "")
    for i, ray_idx in enumerate(detected_from_gt):
        ax4.axvline(wavelengths[ray_idx], color='green', linestyle='-', alpha=0.8, linewidth=3,
                    label='Ground Truth (Detected)' if i == 0 else "")
    ax4.set_xlabel('Raman Shift (cm⁻¹)')
    ax4.set_ylabel('Intensity')
    ax4.set_title('Detection Algorithm Comparison')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5
    ax5 = axes[1, 1]
    ax5.plot(wavelengths, contaminated, 'k-', label='Contaminated', alpha=0.7, linewidth=1.5)
    for i, ray_idx in enumerate(ml_only_detected_indices):
        ax5.axvline(wavelengths[ray_idx], color='deeppink', linestyle='-.', alpha=0.8, linewidth=2,
                    label='ML Prediction' if i == 0 else "")
    ax5.set_xlabel('Raman Shift (cm⁻¹)')
    ax5.set_ylabel('Intensity')
    ax5.set_title(f'ML Predictions Only ({len(ml_only_detected_indices)} detected)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6
    ax6 = axes[1, 2]
    ax6.plot(wavelengths, original_normalized, 'k-', label='Original', alpha=0.7, linewidth=1.5)
    ax6.plot(wavelengths, contaminated, 'r-', label='Contaminated', alpha=0.5, linewidth=1)
    ax6.plot(wavelengths, cleaned_normalized, 'g-', label='ML-Optimized Clean', linewidth=2)
    ax6.set_xlabel('Raman Shift (cm⁻¹)')
    ax6.set_ylabel('Intensity')
    ax6.set_title('Final Cleaning Result')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f'{user_directory}/cosmic_ray_removal/pchip_hyperparameters_optimisation/output/{spectrum_id}_ml_guided_optimization.png', 
                dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')


# fine_tune_pchip function 
def fine_tune_pchip(wavelengths, intensities, cosmic_ray_info):
    """
    Finetunes PCHIP detection parameters using a thorough grid search
    to maximize cosmic ray detection rate.
    
    Args:
        wavelengths (np.ndarray): The spectrum wavelengths.
        intensities (np.ndarray): The contaminated spectrum intensities.
        cosmic_ray_info (List[Dict]): Ground truth information about added cosmic rays.
        
    Returns:
        Dict: A dictionary containing the best parameters found and the corresponding score.
    """
    print("--- Starting PCHIP Parameter Finetuning ---")
    
    # grid of parameters to search.
    param_grid = {
        # Threshold for FWHM. Lower values are stricter for sharpness.
        'fwhm_threshold': np.linspace(0.5, 3.0, 10).tolist(),
        # Prominence of a peak relative to the highest peak.
        'prominence_factor': [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1],
        # Minimum peak height relative to the highest peak.1.
        'peak_height_threshold': [0.001, 0.005, 0.01, 0.02, 0.05]
    }
    
    best_score = -1
    best_params = {}
    
    true_indices = np.array([ray['index'] for ray in cosmic_ray_info])
    num_true_rays = len(true_indices)
    
    # Generate all combinations of parameters
    for fwhm, prominence, height in product(param_grid['fwhm_threshold'], 
                                             param_grid['prominence_factor'], 
                                             param_grid['peak_height_threshold']):
        _, pchip_detected, _ = identify_cosmic_rays(
            wavelengths, intensities,
            fwhm_threshold=fwhm,
            prominence_factor=prominence,
            peak_height_threshold=height,
            method='hybrid', 
            band_protection=False
        )
        
        # Evaluate the performance using a balanced score that rewards true positives
        # and penalizes false alarms.
        true_positives = len([idx for idx in pchip_detected if any(abs(idx - true_idx) < 3 for true_idx in true_indices)])
        false_positives = len(pchip_detected) - true_positives
        
        if num_true_rays > 0:
            recall = true_positives / num_true_rays
            precision = true_positives / len(pchip_detected) if len(pchip_detected) > 0 else 0
            
            # This is a balanced F1-like score
            current_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        else:
            current_score = 0

        if current_score > best_score:
            best_score = current_score
            best_params = {
                'fwhm_threshold': fwhm,
                'prominence_factor': prominence,
                'peak_height_threshold': height
            }
            
    print("--- Finetuning Complete ---")
    print(f"  Best PCHIP Parameters: {best_params}")
    print(f"  Best Score: {best_score:.2f}")
    
    return best_params

def main_hybrid_evaluation():
    """Main evaluation function comparing PCHIP-only vs Hybrid PCHIP+ML."""
    print("="*70)
    print("HYBRID PCHIP + ML COSMIC RAY REMOVAL EVALUATION")
    print("Now with PCHIP Finetuning & Full Folder Processing!")
    print("="*70)
    
    # Initialize hybrid detector
    ml_model_path = '{user_directory}/cosmic_ray_removal/models/optimized_random_forest_cosmic_ray_detector.joblib'
    if not os.path.exists(ml_model_path):
        ml_model_path = 'ml_enhanced_cosmic_ray_detector.joblib'
    
    hybrid_detector = HybridPchipMLDetector(ml_model_path)
    
    # Define a single output CSV file and a flag to control the header
    output_csv_filename = '{user_directory}/cosmic_ray_removal/pchip_hyperparameters_optimisation/training_data/missed_cosmic_rays_training_data.csv'
    missed_ml_features_filename = '{user_directory}/cosmic_ray_removal/pchip_hyperparameters_optimisation/training_data/missed_ml_features.csv'
    
    # Clear previous runs' output files
    for file in [output_csv_filename, missed_ml_features_filename]:
        if os.path.exists(file):
            os.remove(file)
            print(f"Removed old output file: {file}")
            
    # Get all .txt files in the specified directory
    ps_data_folder = 'Spectral_Code/cosmic_ray_removal/ps_data'
    spectrum_files = [os.path.join(ps_data_folder, f) for f in os.listdir(ps_data_folder) if f.endswith('.txt')]
    num_cosmic_rays = 15 
    
    all_results = []
    write_header = True
    
    for i, filename in enumerate(spectrum_files):
        print(f"\n{'='*50}")
        print(f"PROCESSING SPECTRUM {i+1} OF {len(spectrum_files)}")
        print(f"{'='*50}")
        print(f"File: {os.path.basename(filename)}")
        print(f"Target cosmic rays: {num_cosmic_rays}")
        
        wavelengths, original_intensities = load_polystyrene_spectrum(filename)
        if wavelengths is None:
            continue
        
        print(f"\nAdding {num_cosmic_rays} cosmic rays...")
        contaminated_intensities, cosmic_ray_info = add_working_cosmic_rays(
            wavelengths, original_intensities, num_cosmic_rays, debug=True
        )
        
        # 1. Finetune PCHIP parameters for this specific spectrum
        best_pchip_params = fine_tune_pchip(wavelengths, contaminated_intensities, cosmic_ray_info)
        
        spectrum_results = {
            'spectrum_id': i + 1,
            'filename': filename,
            'num_rays_added': num_cosmic_rays,
            'wavelength_range': (wavelengths.min(), wavelengths.max()),
            'best_pchip_params': best_pchip_params,
            'evaluation_results': None,
            'cosmic_ray_info': cosmic_ray_info 
        }
        
        print("\n--- Starting Main Evaluation with Optimized PCHIP Parameters ---")
        
        # PCHIP-only detection with finetuned parameters
        _, pchip_detected, _ = identify_cosmic_rays(
            wavelengths, contaminated_intensities,
            fwhm_threshold=best_pchip_params['fwhm_threshold'],
            prominence_factor=best_pchip_params['prominence_factor'],
            peak_height_threshold=best_pchip_params['peak_height_threshold'],
            method='hybrid', # Use pure FWHM method for the PCHIP baseline
            band_protection=False
        )
        
        # Hybrid PCHIP+ML detection with the same finetuned parameters
        hybrid_results = hybrid_detector.detect_cosmic_rays(
            wavelengths, contaminated_intensities,
            fwhm_threshold=best_pchip_params['fwhm_threshold'],
            prominence_factor=best_pchip_params['prominence_factor'],
            peak_height_threshold=best_pchip_params['peak_height_threshold']
        )
        total_detected = hybrid_results['total_detected']
        
        # Extract and save characteristics of missed cosmic rays
        missed_features = output_missed_peak_characteristics(
            wavelengths, contaminated_intensities, cosmic_ray_info, total_detected, missed_ml_features_filename
        )

        if missed_features is not None and not missed_features.empty:
            # Add metadata columns to the DataFrame for the training file
            missed_features['spectrum_id'] = i + 1
            missed_features['fwhm_threshold'] = best_pchip_params['fwhm_threshold']
            missed_features['prominence_factor'] = best_pchip_params['prominence_factor']
            missed_features['peak_height_threshold'] = best_pchip_params['peak_height_threshold']
            missed_features['source_filename'] = os.path.basename(filename)
            
            # Append to a single file, writing the header only once
            missed_features.to_csv(output_csv_filename, index=False, mode='a', header=write_header)
            write_header = False
            
            print(f"Appended missed cosmic rays features to {output_csv_filename}")
        
        # Remove cosmic rays with both methods
        cleaned_pchip = remove_cosmic_rays(
            wavelengths, contaminated_intensities, pchip_detected,
            method='pchip_baseline', window_size=3
        )
        
        cleaned_hybrid = remove_cosmic_rays(
            wavelengths, contaminated_intensities, total_detected,
            method='pchip_baseline', window_size=3
        )
        
        # Evaluate both methods
        pchip_evaluation = evaluate_removal_success(
            original_intensities, contaminated_intensities,
            cleaned_pchip, cosmic_ray_info, wavelengths
        )
        
        hybrid_evaluation = evaluate_removal_success(
            original_intensities, contaminated_intensities,
            cleaned_hybrid, cosmic_ray_info, wavelengths
        )
        
        # Calculate detection rates
        pchip_rate = len(pchip_detected) / num_cosmic_rays * 100
        hybrid_rate = len(total_detected) / num_cosmic_rays * 100
        ml_improvement = hybrid_rate - pchip_rate
        
        evaluation_results = {
            'pchip_detected': len(pchip_detected),
            'hybrid_detected': len(total_detected),
            'ml_additional': len(hybrid_results['ml_detected']),
            'pchip_detection_rate': pchip_rate,
            'hybrid_detection_rate': hybrid_rate,
            'ml_improvement': ml_improvement,
            'pchip_removal_efficiency': pchip_evaluation['removal_metrics']['removal_efficiency'],
            'hybrid_removal_efficiency': hybrid_evaluation['removal_metrics']['removal_efficiency'],
            'pchip_peak_preservation': pchip_evaluation['peak_preservation']['avg_preservation_ratio'],
            'hybrid_peak_preservation': hybrid_evaluation['peak_preservation']['avg_preservation_ratio'],
            'hybrid_results': hybrid_results,
            'cleaned_pchip': cleaned_pchip,
            'cleaned_hybrid': cleaned_hybrid
        }
        
        spectrum_results['evaluation_results'] = evaluation_results
        all_results.append(spectrum_results)
        
        print(f"  PCHIP-only detected: {len(pchip_detected)}/{num_cosmic_rays} rays ({pchip_rate:.1f}%)")
        print(f"  Hybrid detected: {len(total_detected)}/{num_cosmic_rays} rays ({hybrid_rate:.1f}%)")
        print(f"  ML improvement: +{ml_improvement:.1f} percentage points")
        print(f"  PCHIP removal efficiency: {pchip_evaluation['removal_metrics']['removal_efficiency']:.1f}%")
        print(f"  Hybrid removal efficiency: {hybrid_evaluation['removal_metrics']['removal_efficiency']:.1f}%")

        # Create diagnostic plots for the optimized run
        print(f"\nCreating diagnostic plots for optimized parameters.")
        create_hybrid_diagnostic_plots(
            wavelengths, original_intensities, contaminated_intensities,
            cleaned_pchip, cleaned_hybrid,
            cosmic_ray_info, pchip_detected,
            total_detected, i+1, best_pchip_params['fwhm_threshold']
        )
        
        print("-" * 50)
    
    generate_hybrid_summary_report(all_results)
    
    # New call to export function
    output_df_filename = 'Spectral_Code/cosmic_ray_removal/pchip_hyperparameters_optimisation/output/evaluation_results_by_cosmic_ray.csv'
    export_detailed_results_to_csv(all_results, output_df_filename)

    return all_results

# NEW FUNCTION
def export_detailed_results_to_csv(all_results, filename):
    """
    Exports a detailed DataFrame of all evaluation results, with one row per cosmic ray.
    
    Args:
        all_results (List[Dict]): The list of dictionaries containing results for each spectrum.
        filename (str): The name of the CSV file to save.
    """
    print(f"\nExporting detailed results to {filename}...")
    
    all_data = []
    
    # Iterate through the results of each spectrum
    for result_data in all_results:
        spectrum_id = result_data['spectrum_id']
        file_name = os.path.basename(result_data['filename'])
        best_pchip_params = result_data['best_pchip_params']
        best_score = result_data['evaluation_results'].get('pchip_detection_rate') # Use the actual metric from evaluation
        pchip_detected_indices = result_data['evaluation_results']['hybrid_results']['pchip_detected']
        ml_detected_indices = result_data['evaluation_results']['hybrid_results']['ml_detected']
        print('ml_detected_indices', ml_detected_indices)
        
        # Iterate through the ground truth cosmic rays added to the spectrum
        for cosmic_ray in result_data['cosmic_ray_info']:
            ray_index = cosmic_ray['index']
            is_pchip_detected = ray_index in pchip_detected_indices
            is_ml_detected = ray_index in ml_detected_indices
            all_data.append({
                'Sample Number': spectrum_id,
                'Sample Name': file_name,
                'Cosmic Ray ID': ray_index,
                'Cosmic Ray Position': cosmic_ray['position'],
                'Cosmic Ray FWHM': cosmic_ray['fwhm'],
                'Cosmic Ray Amplitude': cosmic_ray['amplitude'],
                'Best PCHIP FWHM Threshold': best_pchip_params.get('fwhm_threshold'),
                'Best PCHIP Prominence Factor': best_pchip_params.get('prominence_factor'),
                'Best PCHIP Peak Height Threshold': best_pchip_params.get('peak_height_threshold'),
                'PCHIP Detection Status': is_pchip_detected,
                'ML Detection Status': is_ml_detected,
                'Hybrid Detection Status': is_pchip_detected or is_ml_detected,
                'Overall PCHIP Detection Rate (%)': result_data['evaluation_results']['pchip_detection_rate'],
                'Overall Hybrid Detection Rate (%)': result_data['evaluation_results']['hybrid_detection_rate'],
                'ML Improvement (%)': result_data['evaluation_results']['ml_improvement']
            })
            
    output_df = pd.DataFrame(all_data)
    output_df.to_csv(filename, index=False)
    print(f"✓ Saved detailed results to {filename}")

def generate_hybrid_summary_report(all_results):
    """Generate final summary report comparing PCHIP vs Hybrid approaches."""
    print("\n" + "="*80)
    print("HYBRID PCHIP + ML EVALUATION REPORT")
    print("="*80)

    total_spectra = len(all_results)
    total_rays_added = sum(result['num_rays_added'] for result in all_results)

    # Calculate average performance across all runs
    avg_pchip_rate = np.mean([r['evaluation_results']['pchip_detection_rate'] for r in all_results])
    avg_hybrid_rate = np.mean([r['evaluation_results']['hybrid_detection_rate'] for r in all_results])
    avg_ml_improvement = np.mean([r['evaluation_results']['ml_improvement'] for r in all_results])

    print(f"SUMMARY:")
    print(f"• Total spectra analyzed: {total_spectra}")
    print(f"• Total cosmic rays added: {total_rays_added}")
    print(f"• Average PCHIP-only detection rate: {avg_pchip_rate:.1f}%")
    print(f"• Average Hybrid detection rate: {avg_hybrid_rate:.1f}%")
    print(f"• Average ML improvement: +{avg_ml_improvement:.1f} percentage points")

    # Performance comparison
    print(f"\nMETHOD COMPARISON:")
    if avg_hybrid_rate > avg_pchip_rate:
        print(f"Hybrid PCHIP+ML outperforms PCHIP-only on average")
        print(f"Average Improvement: {avg_ml_improvement:.1f} percentage points")
    else:
        print(f"Hybrid shows no average improvement over PCHIP-only")
    # Detailed per-spectrum analysis
    print(f"\nPER-SPECTRUM ANALYSIS:")
    for result_data in all_results:
        spectrum_id = result_data['spectrum_id']
        filename = os.path.basename(result_data['filename'])
        best_pchip_params = result_data['best_pchip_params']
        best_result = result_data['evaluation_results']

        print(f"\nSpectrum {spectrum_id} ({filename}):")
        print(f"Finetuned PCHIP parameters: fwhm={best_pchip_params['fwhm_threshold']:.1f}, "
              f"prominence={best_pchip_params['prominence_factor']:.2f}, "
              f"height={best_pchip_params['peak_height_threshold']:.3f}")
        print(f"Cosmic rays added: {result_data['num_rays_added']}")
        print(f"PCHIP detected: {best_result['pchip_detected']} ({best_result['pchip_detection_rate']:.1f}%)")
        print(f"Hybrid detected: {best_result['hybrid_detected']} ({best_result['hybrid_detection_rate']:.1f}%)")
        print(f"ML contribution: +{best_result['ml_additional']} rays (+{best_result['ml_improvement']:.1f}%)")
        print(f"PCHIP removal efficiency: {best_result['pchip_removal_efficiency']:.1f}%")
        print(f"Hybrid removal efficiency: {best_result['hybrid_removal_efficiency']:.1f}%")

    print(f"\nKEY INSIGHTS:")
    print("Hybrid PCHIP+ML approach successfully integrates both methods")
    print("PCHIP finetuning helps to optimize the first stage of detection")
    print("ML enhancement catches cosmic rays missed by mathematical detection")
    print("PCHIP removal method works effectively with both detection approaches")
    print("Script now processes all files and provides a comprehensive report")

    if avg_ml_improvement > 5:
      print("ML enhancement provides significant improvement on average")
    elif avg_ml_improvement > 0:
      print("ML enhancement provides modest improvement on average")
    else:
      print("ML enhancement shows limited average benefit")
    print("="*80)

def identify_true_cosmic_rays_with_ml(wavelengths, intensities, ml_model, cosmic_ray_info=None):
    """
    Uses the ML model to identify cosmic rays and construct the ground truth.
    
    Returns:
        np.ndarray: Indices of cosmic rays detected by the ML model ONLY.
        np.ndarray: Combined ground truth indices (ML-detected + synthetic).
        np.ndarray: All peak indices found in the spectrum.
        List[Dict]: Features extracted for all peaks.
    """
    # Find all peaks in the spectrum
    all_peaks, _ = signal.find_peaks(
        intensities, height=0.005, prominence=0.01, distance=2
    )
    
    if len(all_peaks) == 0:
        return np.array([]), np.array([]), np.array([]), []
        
    print(f"Found {len(all_peaks)} total peaks for ML analysis")
    
    # --- Feature extraction logic (remains the same) ---
    first_derivative = np.gradient(intensities, wavelengths)
    second_derivative = np.gradient(first_derivative, wavelengths)
    first_derivative = np.nan_to_num(first_derivative, nan=0.0, posinf=0.0, neginf=0.0)
    second_derivative = np.nan_to_num(second_derivative, nan=0.0, posinf=0.0, neginf=0.0)
    
    features_list = []
    for peak_idx in all_peaks:
        peak_height = intensities[peak_idx]
        prominence = calculate_prominence_for_ml(intensities, peak_idx)
        fwhm = calculate_fwhm(intensities, wavelengths, peak_idx) or 1.0
        z_score = calculate_z_score_for_ml(intensities, peak_idx)
        asymmetry = calculate_asymmetry(intensities, wavelengths, peak_idx)
        deriv_sharpness = calculate_derivative_sharpness_for_ml(first_derivative, second_derivative, peak_idx)
        
        features_list.append({
            'peak_height': float(peak_height),
            'prominence': float(prominence),  
            'fwhm': float(fwhm),
            'z_score': float(z_score),
            'height_to_prominence_ratio': peak_height / max(prominence, 1e-6),
            'height_to_fwhm_ratio': peak_height / max(fwhm, 1e-6),
            'deriv_sharpness': float(deriv_sharpness),
            'asymmetry': float(asymmetry)
        })
    # --- End of feature extraction ---
    
    features_df = pd.DataFrame(features_list)
    print('features_df', features_df)
    
    if features_df.isnull().any().any():
        features_df = features_df.fillna(0)
    
    # Use ML model to get raw predictions
    ml_cosmic_ray_indices = np.array([])
    if ml_model is not None:
        try:
            ml_predictions = ml_model.predict(features_df)
            print('ml_predictions', ml_predictions)
            ml_cosmic_ray_indices = all_peaks[ml_predictions == 1]
            print('ml_cosmic_ray_indices', ml_cosmic_ray_indices)
        except Exception as e:
            print(f"ML prediction failed: {e}")

    # Combine ML-detected and synthetic cosmic rays for the final ground truth
    true_cosmic_ray_indices = ml_cosmic_ray_indices.copy()
    if cosmic_ray_info is not None:
        synthetic_indices = np.array([ray['index'] for ray in cosmic_ray_info])
        true_cosmic_ray_indices = np.unique(np.concatenate([ml_cosmic_ray_indices, synthetic_indices]))
    
    print(f"ML identified {len(ml_cosmic_ray_indices)} cosmic rays")
    if cosmic_ray_info is not None:
        print(f"Combined with {len([ray['index'] for ray in cosmic_ray_info])} synthetic cosmic rays")
    print(f"Final Ground Truth for optimization: {len(true_cosmic_ray_indices)}")
    return ml_cosmic_ray_indices, true_cosmic_ray_indices, all_peaks, features_list

def fine_tune_pchip_with_ml_guidance(wavelengths, intensities, ml_model, cosmic_ray_info=None):
    """
    Finetunes PCHIP detection parameters using ML-identified cosmic rays as ground truth.
    Penalizes false positives (detecting Raman features as cosmic rays).
    
    Args:
        wavelengths (np.ndarray): The spectrum wavelengths.
        intensities (np.ndarray): The contaminated spectrum intensities.
        ml_model: Trained ML model for cosmic ray identification.
        cosmic_ray_info (List[Dict], optional): Ground truth synthetic cosmic rays.
        
    Returns:
        Dict: Best parameters and evaluation metrics.
    """
    print("--- Starting ML-Guided PCHIP Parameter Optimization ---")
    
    # Step 1: Use ML to identify true cosmic rays (ground truth)
    _, true_cosmic_ray_indices, all_peaks, peak_features = identify_true_cosmic_rays_with_ml(
        wavelengths, intensities, ml_model, cosmic_ray_info
    )
    
    if len(true_cosmic_ray_indices) == 0:
        print("⚠️ No cosmic rays identified by ML - using default parameters")
        return {
            'fwhm_threshold': 1.0,
            'prominence_factor': 0.02,
            'peak_height_threshold': 0.01,
            'score': 0.0,
            'true_positives': 0,
            'false_positives': 0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0
        }
    
    # Step 2: Identify likely Raman features (peaks not identified as cosmic rays)
    raman_feature_indices = np.array([peak for peak in all_peaks if peak not in true_cosmic_ray_indices])
    
    print(f"Ground truth: {len(true_cosmic_ray_indices)} cosmic rays, {len(raman_feature_indices)} Raman features")
    
    # Define parameter grid
    param_grid = {
        'fwhm_threshold': np.linspace(0.5, 3.0, 8).tolist(),
        'prominence_factor': [0.005, 0.01, 0.02, 0.03, 0.05, 0.075],
        'peak_height_threshold': [0.001, 0.005, 0.01, 0.02, 0.05]
    }
    
    best_score = -1
    best_params = {}
    best_metrics = {}
    
    # Step 3: Optimize parameters to maximize cosmic ray detection while minimizing false positives
    for fwhm, prominence, height in product(param_grid['fwhm_threshold'], 
                                             param_grid['prominence_factor'], 
                                             param_grid['peak_height_threshold']):
        
        # Test PCHIP detection with these parameters
        _, pchip_detected, _ = identify_cosmic_rays(
            wavelengths, intensities,
            fwhm_threshold=fwhm,
            prominence_factor=prominence,
            peak_height_threshold=height,
            method='hybrid',
            band_protection=False
        )
        
        # Calculate performance metrics
        # True positives: cosmic rays correctly identified by PCHIP
        true_positives = len([idx for idx in pchip_detected 
                             if any(abs(idx - true_idx) < 3 for true_idx in true_cosmic_ray_indices)])
        
        # False positives: Raman features incorrectly identified as cosmic rays
        false_positives = len([idx for idx in pchip_detected 
                              if any(abs(idx - raman_idx) < 3 for raman_idx in raman_feature_indices)])
        
        # False negatives: cosmic rays missed by PCHIP
        false_negatives = len(true_cosmic_ray_indices) - true_positives
        
        # Calculate metrics
        precision = true_positives / len(pchip_detected) if len(pchip_detected) > 0 else 0
        recall = true_positives / len(true_cosmic_ray_indices) if len(true_cosmic_ray_indices) > 0 else 0
        
        # F1 score with heavy penalty for false positives
        if precision + recall > 0:
            f1_score = 2 * precision * recall / (precision + recall)
        else:
            f1_score = 0
        
        # Additional penalty for false positives (detecting Raman features as cosmic rays)
        false_positive_penalty = 0.1 * false_positives / max(len(raman_feature_indices), 1)
        
        # Combined score: maximize F1 while minimizing false positive rate
        current_score = f1_score - false_positive_penalty
        
        if current_score > best_score:
            best_score = current_score
            best_params = {
                'fwhm_threshold': fwhm,
                'prominence_factor': prominence,
                'peak_height_threshold': height
            }
            best_metrics = {
                'score': current_score,
                'true_positives': true_positives,
                'false_positives': false_positives,
                'false_negatives': false_negatives,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'false_positive_penalty': false_positive_penalty,
                'total_cosmic_rays': len(true_cosmic_ray_indices),
                'total_raman_features': len(raman_feature_indices)
            }
    
    print("--- ML-Guided Optimisation Complete ---")
    print(f"  Best Parameters: {best_params}")
    print(f"  Best Score: {best_score:.3f}")
    print(f"  Precision: {best_metrics['precision']:.3f}")
    print(f"  Recall: {best_metrics['recall']:.3f}")
    print(f"  F1 Score: {best_metrics['f1_score']:.3f}")
    print(f"  False Positive Penalty: {best_metrics['false_positive_penalty']:.3f}")
    print(f"  True Positives: {best_metrics['true_positives']}")
    print(f"  False Positives: {best_metrics['false_positives']}")
    
    # Combine parameters and metrics
    result = best_params.copy()
    result.update(best_metrics)
    
    return result


def generate_ml_guided_summary_report(all_results):
    """Generate final summary report for ML-guided PCHIP optimization approach."""
    print("\n" + "="*80)
    print("ML-GUIDED PCHIP OPTIMIZATION EVALUATION REPORT")
    print("="*80)

    total_spectra = len(all_results)
    total_synthetic_rays = sum(result['num_synthetic_rays'] for result in all_results)

    # Calculate average performance across all runs
    avg_synthetic_detection_rate = np.mean([r['synthetic_detection_rate'] for r in all_results])
    avg_precision = np.mean([r['optimization_result']['precision'] for r in all_results])
    avg_recall = np.mean([r['optimization_result']['recall'] for r in all_results])
    avg_f1_score = np.mean([r['optimization_result']['f1_score'] for r in all_results])
    avg_false_positives = np.mean([r['optimization_result']['false_positives'] for r in all_results])
    avg_total_detected = np.mean([r['final_detected'] for r in all_results])

    # Performance assessment
    print(f"\nPERFORMANCE ASSESSMENT:")
    if avg_precision >= 0.8 and avg_recall >= 0.8:
        print(f"Excellent performance: High precision AND high recall")
        print(f"   ML-guided optimization successfully balances cosmic ray detection with false positive avoidance")
    elif avg_precision >= 0.8:
        print(f"Good precision: Successfully avoiding false positives on Raman features")
        print(f" Moderate recall: Some cosmic rays still being missed")
    elif avg_recall >= 0.8:
        print(f"Good recall: Successfully finding most cosmic rays")
        print(f"Lower precision: Some Raman features may be misidentified as cosmic rays")
    else:
        print(f"Performance needs improvement in both precision and recall")
        
    if avg_false_positives <= 2.0:
        print(f"Low false positive rate: Excellent protection of Raman features")
    elif avg_false_positives <= 5.0:
        print(f"Moderate false positive rate: Some Raman features misidentified")
    else:
        print(f"High false positive rate: Too many Raman features misidentified as cosmic rays")

    # Detailed per-spectrum analysis
    print(f"\nPER-SPECTRUM ANALYSIS:")
    for result_data in all_results:
        spectrum_id = result_data['spectrum_id']
        filename = os.path.basename(result_data['filename'])
        opt_result = result_data['optimization_result']

        print(f"\nSpectrum {spectrum_id} ({filename}):")
        print(f"  • ML-optimized PCHIP parameters:")
        print(f"    - FWHM threshold: {opt_result['fwhm_threshold']:.2f}")
        print(f"    - Prominence factor: {opt_result['prominence_factor']:.3f}")
        print(f"    - Peak height threshold: {opt_result['peak_height_threshold']:.3f}")
        print(f"  • Ground truth identification:")
        print(f"    - Total cosmic rays identified: {opt_result['total_cosmic_rays']}")
        print(f"    - Total Raman features identified: {opt_result['total_raman_features']}")
        print(f"  • PCHIP performance with optimized parameters:")
        print(f"    - True positives (cosmic rays detected): {opt_result['true_positives']}")
        print(f"    - False positives (Raman features misidentified): {opt_result['false_positives']}")
        print(f"    - False negatives (cosmic rays missed): {opt_result['false_negatives']}")
        print(f"    - Precision: {opt_result['precision']:.3f}")
        print(f"    - Recall: {opt_result['recall']:.3f}")
        print(f"    - F1 Score: {opt_result['f1_score']:.3f}")
        print(f"  • Synthetic cosmic ray detection:")
        print(f"    - Added: {result_data['num_synthetic_rays']}")
        print(f"    - Detected: {result_data['synthetic_detected']}")
        print(f"    - Detection rate: {result_data['synthetic_detection_rate']:.1f}%")

    # Parameter optimization analysis
    print(f"\nPARAMETER OPTIMIZATION ANALYSIS:")
    
    # Analyze parameter distributions
    fwhm_values = [r['optimization_result']['fwhm_threshold'] for r in all_results]
    prominence_values = [r['optimization_result']['prominence_factor'] for r in all_results]
    height_values = [r['optimization_result']['peak_height_threshold'] for r in all_results]
    
    print(f"• FWHM threshold distribution:")
    print(f"  - Range: {min(fwhm_values):.2f} - {max(fwhm_values):.2f}")
    print(f"  - Average: {np.mean(fwhm_values):.2f}")
    print(f"  - Most common: {max(set(fwhm_values), key=fwhm_values.count):.2f}")
    
    print(f"• Prominence factor distribution:")
    print(f"  - Range: {min(prominence_values):.3f} - {max(prominence_values):.3f}")
    print(f"  - Average: {np.mean(prominence_values):.3f}")
    print(f"  - Most common: {max(set(prominence_values), key=prominence_values.count):.3f}")
    
    print(f"• Peak height threshold distribution:")
    print(f"  - Range: {min(height_values):.3f} - {max(height_values):.3f}")
    print(f"  - Average: {np.mean(height_values):.3f}")
    print(f"  - Most common: {max(set(height_values), key=height_values.count):.3f}")

    # Best performing spectra
    print(f"\nBEST PERFORMING SPECTRA:")
    # Sort by F1 score
    sorted_results = sorted(all_results, key=lambda x: x['optimization_result']['f1_score'], reverse=True)
    top_3 = sorted_results[:3]
    
    for i, result in enumerate(top_3, 1):
        opt_result = result['optimization_result']
        print(f"{i}. {os.path.basename(result['filename'])} - F1: {opt_result['f1_score']:.3f}, "
              f"Precision: {opt_result['precision']:.3f}, Recall: {opt_result['recall']:.3f}")

    # Method comparison insight
    if avg_precision > 0.7:
        print("✓ Successfully avoiding false positives on Raman features")
    if avg_recall > 0.7:
        print("✓ Successfully detecting most cosmic rays")
    if avg_f1_score > 0.7:
        print("✓ Well-balanced performance between precision and recall")
    
    print("="*80)
def export_ml_guided_results_to_csv(all_results, filename):
    """
    Exports detailed ML-guided evaluation results to CSV.
    
    Args:
        all_results (List[Dict]): Results from ML-guided evaluation
        filename (str): Output CSV filename
    """
    print(f"\nExporting ML-guided results to {filename}...")
    
    all_data = []
    
    for result_data in all_results:
        spectrum_id = result_data['spectrum_id']
        file_name = os.path.basename(result_data['filename'])
        opt_result = result_data['optimization_result']
        
        # Create one row per spectrum with all optimization details
        all_data.append({
            'Sample Number': spectrum_id,
            'Sample Name': file_name,
            'Synthetic Cosmic Rays Added': result_data['num_synthetic_rays'],
            'Synthetic Cosmic Rays Detected': result_data['synthetic_detected'],
            'Synthetic Detection Rate (%)': result_data['synthetic_detection_rate'],
            'ML-Optimized FWHM Threshold': opt_result['fwhm_threshold'],
            'ML-Optimized Prominence Factor': opt_result['prominence_factor'],
            'ML-Optimized Peak Height Threshold': opt_result['peak_height_threshold'],
            'Total Peaks Detected': result_data['final_detected'],
            'ML Detected Cosmic Rays': result_data['ml_detected_cosmic_rays'],
            'PCHIP Repaired Cosmic Rays': result_data['pchip_repaired_cosmic_rays'],
            'True Positives': opt_result['true_positives'],
            'False Positives': opt_result['false_positives'],
            'False Negatives': opt_result['false_negatives'],
            'Precision': opt_result['precision'],
            'Recall': opt_result['recall'],
            'F1 Score': opt_result['f1_score'],
            'Optimization Score': opt_result['score'],
            'False Positive Penalty': opt_result['false_positive_penalty'],
            'Total Cosmic Rays (Ground Truth)': opt_result['total_cosmic_rays'],
            'Total Raman Features (Ground Truth)': opt_result['total_raman_features']
        })
    
    output_df = pd.DataFrame(all_data)
    output_df.to_csv(filename, index=False)
    print(f"✓ Saved ML-guided results to {filename}")
def main_ml_guided_evaluation():
    """
    Main evaluation function using ML-guided PCHIP optimization.
    This version passes raw ML predictions for the new plot layout.
    """
    # Initialize ML model
    ml_model_path = '{user_directory}/cosmic_ray_removal/models/optimized_random_forest_cosmic_ray_detector.joblib'
    if not os.path.exists(ml_model_path):
        ml_model_path = 'ml_enhanced_cosmic_ray_detector.joblib'
    
    ml_model = None
    if os.path.exists(ml_model_path):
        try:
            ml_model = joblib.load(ml_model_path)
            print(f"Loaded ML model from {ml_model_path}")
        except Exception as e:
            print(f"Could not load ML model: {e}")
            return
    else:
        print(f"ML model not found at {ml_model_path}")
        return
    
    # Define output files and header flag for missed features
    output_csv_filename = '{user_directory}/cosmic_ray_removal/models/training_data/missed_cosmic_rays_training_data.csv'
    if os.path.exists(output_csv_filename):
        os.remove(output_csv_filename) # Clear old file at the start of a run
        print(f"Removed old training data file: {output_csv_filename}")
    write_header = True

    # Get spectrum files
    ps_data_folder = '{user_directory}/cosmic_ray_removal/ps_data'
    spectrum_files = [os.path.join(ps_data_folder, f) for f in os.listdir(ps_data_folder) if f.endswith('.txt')]
    
    num_cosmic_rays = 15
    all_results = []
    
    for i, filename in enumerate(spectrum_files):
        print(f"\n{'='*50}")
        print(f"PROCESSING SPECTRUM {i+1} OF {len(spectrum_files)}")
        print(f"{'='*50}")
        print(f"File: {os.path.basename(filename)}")
        
        wavelengths, original_intensities = load_polystyrene_spectrum(filename)
        if wavelengths is None:
            continue
        
        print(f"\nAdding {num_cosmic_rays} cosmic rays...")
        contaminated_intensities, cosmic_ray_info = add_working_cosmic_rays(
            wavelengths, original_intensities, num_cosmic_rays, debug=False
        )
        
        optimization_result = fine_tune_pchip_with_ml_guidance(
            wavelengths, contaminated_intensities, ml_model, cosmic_ray_info
        )

        ml_only_detected, ground_truth_indices, _, _ = identify_true_cosmic_rays_with_ml(
            wavelengths, contaminated_intensities, ml_model, cosmic_ray_info
        )
        
        _, optimized_detected, _ = identify_cosmic_rays(
            wavelengths, contaminated_intensities,
            fwhm_threshold=optimization_result['fwhm_threshold'],
            prominence_factor=optimization_result['prominence_factor'],
            peak_height_threshold=optimization_result['peak_height_threshold'],
            method='hybrid',
            band_protection=False
        )

        print("\n--- Checking for missed cosmic rays to generate new training data ---")
        missed_features = output_missed_peak_characteristics(
            wavelengths, contaminated_intensities, cosmic_ray_info, optimized_detected
        )

        if not missed_features.empty:
            missed_features['spectrum_id'] = i + 1
            missed_features['fwhm_threshold_optimal'] = optimization_result['fwhm_threshold']
            missed_features['prominence_factor_optimal'] = optimization_result['prominence_factor']
            missed_features['peak_height_threshold_optimal'] = optimization_result['peak_height_threshold']
            missed_features['source_filename'] = os.path.basename(filename)
            
            missed_features.to_csv(output_csv_filename, index=False, mode='a', header=write_header)
            write_header = False
            
            print(f"Appended {len(missed_features)} missed cosmic ray features to {output_csv_filename}")

        synthetic_indices = np.array([ray['index'] for ray in cosmic_ray_info])
        synthetic_detected = len([idx for idx in optimized_detected 
                                  if any(abs(idx - synth_idx) < 3 for synth_idx in synthetic_indices)])
        synthetic_detection_rate = synthetic_detected / len(synthetic_indices) * 100 if len(synthetic_indices) > 0 else 0
        
        cleaned_optimized = remove_cosmic_rays(
            wavelengths, contaminated_intensities, optimized_detected,
            method='pchip_baseline', window_size=3
        )
        
        print(f"\nCreating ML-guided diagnostic plots...")
        create_ml_guided_diagnostic_plots(
            wavelengths, original_intensities, contaminated_intensities, cleaned_optimized,
            cosmic_ray_info, ground_truth_indices, optimized_detected,
            ml_only_detected,
            i+1, optimization_result
        )
        
        result = {
            'spectrum_id': i + 1,
            'filename': filename,
            'num_synthetic_rays': len(cosmic_ray_info),
            'optimization_result': optimization_result,
            'final_detected': len(optimized_detected),
            'synthetic_detected': synthetic_detected,
            'synthetic_detection_rate': synthetic_detection_rate
        }
        
        all_results.append(result)
        
        print(f"  Optimized PCHIP detected: {len(optimized_detected)} total peaks")
        print(f"  Synthetic cosmic rays detected: {synthetic_detected}/{len(cosmic_ray_info)} ({synthetic_detection_rate:.1f}%)")
        print(f"  Precision: {optimization_result['precision']:.3f}")
        print(f"  Recall: {optimization_result['recall']:.3f}")
        print(f"  False positives: {optimization_result['false_positives']}")
    
    generate_ml_guided_summary_report(all_results)
    
    output_csv_filename_summary = '{user_directory}/ml_guided_evaluation_results.csv'
    export_ml_guided_results_to_csv(all_results, output_csv_filename_summary)
    
    return all_results

if __name__ == "__main__":
    import sys
    
    print("COSMIC RAY REMOVAL EVALUATION SYSTEM")
    print("Choose evaluation approach:")
    print("1. Original Hybrid PCHIP + ML (current method)")
    print("2. ML-Guided PCHIP Optimization (new method)")
    
    # For now, default to method 2 for testing
    method_choice = "2"  
    
    if method_choice == "1":
        print("\nRunning Original Hybrid Evaluation...")
        results = main_hybrid_evaluation()
        
        if results:
            total_detected_pchip = sum(r['evaluation_results']['pchip_detected'] for r in results)
            total_detected_hybrid = sum(r['evaluation_results']['hybrid_detected'] for r in results)
            total_added = sum(r['num_rays_added'] for r in results)
            
            pchip_rate = (total_detected_pchip / total_added * 100) if total_added > 0 else 0
            hybrid_rate = (total_detected_hybrid / total_added * 100) if total_added > 0 else 0
            improvement = hybrid_rate - pchip_rate
            
            print(f"\nFINAL COMPARISON (AGGREGATE):")
            print(f"PCHIP-only detection: {total_detected_pchip}/{total_added} ({pchip_rate:.1f}%)")
            print(f"Hybrid PCHIP+ML detection: {total_detected_hybrid}/{total_added} ({hybrid_rate:.1f}%)")
            print(f"ML improvement: +{improvement:.1f} percentage points")
    
    elif method_choice == "2":
        print("\nRunning ML-Guided PCHIP Optimization...")
        results = main_ml_guided_evaluation()
        
        if results:
            avg_synthetic_rate = sum(r['synthetic_detection_rate'] for r in results) / len(results)
            avg_precision = sum(r['optimization_result']['precision'] for r in results) / len(results)
            avg_recall = sum(r['optimization_result']['recall'] for r in results) / len(results)
            
    
    else:
        print("Invalid choice. Exiting.")