"""
Author: Dr. Joseph M Levermore
Date: 10.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script constitutes the production-grade inference engine for cosmic ray removal, encapsulating the `CosmicRayRemover` class. It executes the fully validated hybrid detection pipeline, combining signal processing heuristics (FWHM, prominence, band protection) with the pre-trained machine learning model to identify high-energy artifacts with high precision. For signal restoration, the script implements a Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) reconstruction method , which repairs affected spectral regions while preserving monotonicity and preventing the artifactual "ringing" often introduced by standard cubic splines.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilise this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import numpy as np
import pandas as pd
import joblib
import os
import warnings
from scipy import signal
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from typing import List, Dict, Tuple, Optional

# Suppress common warnings for cleaner output
warnings.filterwarnings('ignore')

class CosmicRayRemover:
    """
    A class to detect and remove cosmic rays from spectral data using the full,
    validated hybrid mathematical and machine learning approach with Pchip replacement.
    This version implements the complete multi-method detection strategy.
    """
    def __init__(self, ml_model_path: Optional[str] = None):
        """Initializes the CosmicRayRemover with a trained machine learning model."""
        self.ml_model = self._load_model(ml_model_path) if ml_model_path else None
        if ml_model_path and not self.ml_model:
            print("ML model could not be loaded. CosmicRayRemover will fall back to mathematical detection only.")

    def _load_model(self, model_path: str) -> Optional[object]:
        """Loads a machine learning model from a .joblib file."""
        if not os.path.exists(model_path):
            print(f"Warning: ML model file not found at '{model_path}'.")
            return None
        try:
            model = joblib.load(model_path)
            return model
        except Exception as e:
            print(f"Error loading ML model: {e}.")
            return None

    def _gaussian(self, x, amplitude, center, width):
        """Gaussian function for peak fitting."""
        return amplitude * np.exp(-(x - center)**2 / (2 * width**2))

    def _lorentzian(self, x, amplitude, center, width):
        """Lorentzian function for peak fitting."""
        return amplitude * width**2 / ((x - center)**2 + width**2)

    def _pseudo_voigt(self, x, amplitude, center, width, eta):
        """Pseudo-Voigt function (combination of Gaussian and Lorentzian) for peak fitting."""
        return amplitude * (eta * self._gaussian(x, 1.0, center, width) + 
                           (1 - eta) * self._lorentzian(x, 1.0, center, width))

    def _calculate_fwhm(self, intensity_values, wavelength_values, peak_idx):
        """Calculate the Full Width at Half Maximum (FWHM) of a peak."""
        peak_intensity = intensity_values[peak_idx]
        half_max = peak_intensity / 2.0
        left_idx = peak_idx
        while left_idx > 0 and intensity_values[left_idx] > half_max:
            left_idx -= 1
        right_idx = peak_idx
        while right_idx < len(intensity_values) - 1 and intensity_values[right_idx] > half_max:
            right_idx += 1
        return wavelength_values[right_idx] - wavelength_values[left_idx]

    def _fit_peak(self, x, y, peak_idx, fit_window=10, model='pseudo_voigt'):
        """Fit a model to a spectral peak and extract parameters."""
        left_idx = max(0, peak_idx - fit_window)
        right_idx = min(len(y) - 1, peak_idx + fit_window)
        x_fit, y_fit = x[left_idx:right_idx+1], y[left_idx:right_idx+1]
        
        if len(x_fit) < 4: 
            return None
        
        try:
            popt, _ = curve_fit(
                lambda x_lambda, a, c, w, e: self._pseudo_voigt(x_lambda, a, c, w, e), 
                x_fit, y_fit, 
                p0=[y[peak_idx], x[peak_idx], 1.0, 0.5],
                bounds=([0, min(x_fit), 0, 0], [np.inf, max(x_fit), np.inf, 1])
            )
            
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
                'model': model
            }
        except (RuntimeError, ValueError):
            return None

    def _calculate_asymmetry(self, intensity_values, wavelength_values, peak_idx):
        """Calculates the asymmetry of a peak. A value of 1.0 indicates perfect symmetry."""
        peak_intensity = intensity_values[peak_idx]
        half_max = (peak_intensity + np.min(intensity_values)) / 2.0
        left_idx = np.where(intensity_values[:peak_idx] < half_max)[0]
        right_idx = np.where(intensity_values[peak_idx:] < half_max)[0]
        
        if len(left_idx) == 0 or len(right_idx) == 0: 
            return 1.0
        
        wl_center = wavelength_values[peak_idx]
        dist_left = wl_center - wavelength_values[left_idx[-1]]
        dist_right = wavelength_values[peak_idx + right_idx[0]] - wl_center
        return dist_left / dist_right if dist_right > 1e-6 else 1.0

    def _calculate_prominence_for_ml(self, intensities, peak_idx):
        """Calculate prominence like in training data - NaN safe."""
        peak_height = intensities[peak_idx]
        if np.isnan(peak_height) or np.isinf(peak_height): 
            return 1e-6
        
        window = 30
        left_start = max(0, peak_idx - window)
        right_end = min(len(intensities), peak_idx + window)
        
        # Left minimum
        if peak_idx > left_start:
            left_region = intensities[left_start:peak_idx]
            left_region = left_region[~np.isnan(left_region)]
            left_min = np.min(left_region) if len(left_region) > 0 else peak_height
        else:
            left_min = peak_height
        
        # Right minimum
        if peak_idx < right_end - 1:
            right_region = intensities[peak_idx+1:right_end]
            right_region = right_region[~np.isnan(right_region)]
            right_min = np.min(right_region) if len(right_region) > 0 else peak_height
        else:
            right_min = peak_height
        
        if not np.isfinite(left_min): 
            left_min = peak_height
        if not np.isfinite(right_min): 
            right_min = peak_height
        
        baseline = max(left_min, right_min)
        prominence = max(peak_height - baseline, 1e-6)
        return prominence if np.isfinite(prominence) else 1e-6

    def _calculate_z_score_for_ml(self, intensities, peak_idx):
        """Calculate z-score like in training data - NaN safe."""
        peak_height = intensities[peak_idx]
        if not np.isfinite(peak_height): 
            return 1.0
        
        window = 50
        left_start = max(0, peak_idx - window)
        right_end = min(len(intensities), peak_idx + window)
        
        surrounding = []
        if peak_idx > left_start + 2:
            left_part = intensities[left_start:peak_idx-2]
            left_part = left_part[~np.isnan(left_part)]
            surrounding.extend(left_part)
        
        if peak_idx < right_end - 3:
            right_part = intensities[peak_idx+3:right_end]
            right_part = right_part[~np.isnan(right_part)]
            surrounding.extend(right_part)
        
        if len(surrounding) > 1:
            surrounding = np.array(surrounding)
            local_mean = np.mean(surrounding)
            local_std = np.std(surrounding)
            
            if not np.isfinite(local_mean): 
                local_mean = peak_height
            if not np.isfinite(local_std) or local_std < 1e-6:
                z_score = abs(peak_height - local_mean) * 1000
            else:
                z_score = abs(peak_height - local_mean) / local_std
        else:
            z_score = 1.0
        
        return z_score if np.isfinite(z_score) else 1.0

    def _calculate_derivative_sharpness_for_ml(self, first_deriv, second_deriv, peak_idx):
        """Calculate derivative sharpness like in training data - NaN safe."""
        try:
            window = 3
            start_idx = max(0, peak_idx - window)
            end_idx = min(len(first_deriv), peak_idx + window + 1)
            
            first_region = first_deriv[start_idx:end_idx]
            second_region = second_deriv[start_idx:end_idx]
            
            first_region = first_region[~np.isnan(first_region)]
            second_region = second_region[~np.isnan(second_region)]
            
            max_first_deriv = np.max(np.abs(first_region)) if len(first_region) > 0 else 0.0
            max_second_deriv = np.max(np.abs(second_region)) if len(second_region) > 0 else 0.0
            
            if not np.isfinite(max_first_deriv): 
                max_first_deriv = 0.0
            if not np.isfinite(max_second_deriv): 
                max_second_deriv = 0.0
            
            sharpness = max_first_deriv * max_second_deriv
            return float(sharpness) if np.isfinite(sharpness) else 0.0
        except Exception:
            return 0.0

    def _identify_cosmic_rays(self, wavelengths, intensities, fwhm_threshold=1.5,
                              prominence_factor=0.05, peak_height_threshold=0.05,
                              method='hybrid', fit_model='pseudo_voigt',
                              band_protection=True, band_width_threshold=30):
        """
        Enhanced identification of cosmic rays using multiple detection methods.
        Includes slightly relaxed initial peak finding for better sensitivity.
        """
        # Normalise intensity
        intensities_norm = intensities.copy()
        max_intensity_val = np.max(intensities_norm)
        if max_intensity_val > 0:
            intensities_norm = intensities_norm / max_intensity_val
        else:
             # Handle zero-intensity spectrum
             return np.array([], dtype=int), np.array([], dtype=int), []

        # User-defined thresholds
        min_intensity_user = peak_height_threshold
        min_prominence_user = prominence_factor

        find_peaks_height_thresh = min_intensity_user * 0.7
        find_peaks_prominence_thresh = min_prominence_user * 0.7


        peak_indices, peak_props = signal.find_peaks(
            intensities_norm,
            height=find_peaks_height_thresh,      
            prominence=find_peaks_prominence_thresh, 
            distance=3                             
        )

        if len(peak_indices) == 0:
            return np.array([], dtype=int), peak_indices, []

        cosmic_ray_indices = []
        peak_parameters = []

        protected_regions = np.zeros_like(intensities_norm, dtype=bool)
        if band_protection:
            smoothed = gaussian_filter1d(intensities_norm, sigma=5) 
            band_indices, _ = signal.find_peaks(
                smoothed,
                height=min_intensity_user / 2, 
                prominence=min_prominence_user / 2, 
                distance=5
            )
            for band_idx in band_indices:
                band_height = smoothed[band_idx]
                half_max = band_height / 2.0
                left_idx = band_idx
                while left_idx > 0 and smoothed[left_idx] > half_max: left_idx -= 1
                right_idx = band_idx
                while right_idx < len(smoothed) - 1 and smoothed[right_idx] > half_max: right_idx += 1
                band_width = wavelengths[right_idx] - wavelengths[left_idx]
                if band_width > band_width_threshold:
                    band_region = np.zeros_like(intensities_norm, dtype=bool)
                    margin = 5
                    start = max(0, left_idx - margin)
                    end = min(len(intensities_norm), right_idx + margin + 1)
                    band_region[start:end] = True
                    protected_regions = protected_regions | band_region

        # Method 1: FWHM-based detection
        if method in ['fwhm', 'hybrid']:
            for peak_idx in peak_indices:
                if intensities_norm[peak_idx] < min_intensity_user:
                    continue 
                actual_prominence, _, _ = signal.peak_prominences(intensities, [peak_idx])
                if len(actual_prominence) == 0 or (actual_prominence[0] / max_intensity_val) < min_prominence_user:
                     continue 

                if band_protection and protected_regions[peak_idx]:
                    fwhm_threshold_adjusted = fwhm_threshold * 0.5 
                else:
                    fwhm_threshold_adjusted = fwhm_threshold 

                left_idx_iso = max(0, peak_idx - 10)
                right_idx_iso = min(len(intensities_norm) - 1, peak_idx + 10)
                local_min_left = np.min(intensities_norm[left_idx_iso:peak_idx]) if peak_idx > left_idx_iso else intensities_norm[left_idx_iso]
                local_min_right = np.min(intensities_norm[peak_idx+1:right_idx_iso+1]) if peak_idx < right_idx_iso else intensities_norm[right_idx_iso]
                is_isolated = (intensities_norm[peak_idx] - local_min_left > 0.05 and
                               intensities_norm[peak_idx] - local_min_right > 0.05)

                fwhm = self._calculate_fwhm(intensities_norm, wavelengths, peak_idx) 

                peak_params = { 
                     'peak_idx': peak_idx, 'wavelength': wavelengths[peak_idx],
                     'intensity': intensities_norm[peak_idx], 'fwhm': fwhm,
                     'is_cosmic_ray': False, 'is_isolated': is_isolated,
                     'on_raman_band': band_protection and protected_regions[peak_idx]
                 }

                if is_isolated:
                    fitted_params = self._fit_peak(wavelengths, intensities_norm, peak_idx, fit_window=10, model=fit_model)
                    if fitted_params is not None:
                        peak_params.update(fitted_params)
                        fwhm = fitted_params['fwhm'] 

                if fwhm is not None and fwhm < fwhm_threshold_adjusted:
                    is_cr = False
                    detection_note = 'fwhm'
                    if peak_params.get('on_raman_band', False):
                        peak_height_context = intensities_norm[peak_idx]
                        surrounding_indices = list(range(max(0, peak_idx-3), peak_idx)) + list(range(peak_idx+1, min(len(intensities_norm), peak_idx+4)))
                        if surrounding_indices:
                             avg_surrounding = np.mean(intensities_norm[surrounding_indices])
                             if peak_height_context > avg_surrounding * 3:
                                 is_cr = True
                                 detection_note = 'fwhm+context'
                    else:
                        is_cr = True

                    if is_cr:
                        if peak_idx not in cosmic_ray_indices:
                            cosmic_ray_indices.append(peak_idx)
                        peak_params['is_cosmic_ray'] = True
                        peak_params['detection_method'] = detection_note

                if not any(p['peak_idx'] == peak_idx for p in peak_parameters):
                     peak_parameters.append(peak_params)


        # Method 2: Sharpness/derivative-based detection
        if method in ['sharpness', 'derivative', 'hybrid']:
            first_derivative = np.gradient(intensities_norm, wavelengths)
            second_derivative = np.gradient(first_derivative, wavelengths)
            max_abs_first = np.max(np.abs(first_derivative))
            max_abs_second = np.max(np.abs(second_derivative))
            if max_abs_first > 0: first_derivative /= max_abs_first
            if max_abs_second > 0: second_derivative /= max_abs_second

            for peak_idx in peak_indices:
                if peak_idx in cosmic_ray_indices: continue 
                if intensities_norm[peak_idx] < min_intensity_user: continue
                actual_prominence, _, _ = signal.peak_prominences(intensities, [peak_idx])
                if len(actual_prominence) == 0 or (actual_prominence[0] / max_intensity_val) < min_prominence_user: continue

                # Apply stricter derivative/sharpness threshold if in protected region
                if band_protection and protected_regions[peak_idx]:
                    deriv_threshold = 0.7 # Stricter
                    sharpness_threshold = 2.0 # Stricter
                else:
                    deriv_threshold = 0.4 # Normal
                    sharpness_threshold = 1.0 # Normal
                left_idx_deriv = max(0, peak_idx - 3)
                right_idx_deriv = min(len(intensities_norm) - 1, peak_idx + 3)

                max_first_deriv = np.max(np.abs(first_derivative[left_idx_deriv:right_idx_deriv+1]))
                max_second_deriv = np.max(np.abs(second_derivative[left_idx_deriv:right_idx_deriv+1]))
                is_sharp_deriv = max_first_deriv > deriv_threshold and max_second_deriv > deriv_threshold * 1.5

                # Sharpness calculation
                peak_height_sharp = intensities_norm[peak_idx]
                local_bg_sharp = min(np.mean(intensities_norm[left_idx_deriv:left_idx_deriv+2]),
                                     np.mean(intensities_norm[right_idx_deriv-1:right_idx_deriv+1])) if (right_idx_deriv > left_idx_deriv + 2) else intensities_norm[peak_idx] # Safer bg calc
                rel_height_sharp = peak_height_sharp - local_bg_sharp
                height_10pct = local_bg_sharp + 0.1 * rel_height_sharp
                width_points = np.sum(intensities_norm[left_idx_deriv:right_idx_deriv+1] > height_10pct)
                wl_resolution = np.mean(np.diff(wavelengths))
                width_value = width_points * wl_resolution
                sharpness = rel_height_sharp / max(width_value, 1e-6)
                is_cosmic_by_sharpness = sharpness > sharpness_threshold

                is_cosmic = False
                detection_note = 'derivative/sharpness'
                if band_protection and protected_regions[peak_idx]:
                    if is_sharp_deriv and is_cosmic_by_sharpness and sharpness > sharpness_threshold * 1.5: 
                         is_cosmic = True
                else:
                    is_cosmic = is_sharp_deriv or is_cosmic_by_sharpness

                if is_cosmic:
                    if peak_idx not in cosmic_ray_indices:
                        cosmic_ray_indices.append(peak_idx)

                    param_updated = False
                    for i, params in enumerate(peak_parameters):
                        if params['peak_idx'] == peak_idx:
                            peak_parameters[i]['is_cosmic_ray'] = True
                            peak_parameters[i]['detection_method'] = detection_note
                            peak_parameters[i]['sharpness'] = sharpness
                            peak_parameters[i]['on_raman_band'] = band_protection and protected_regions[peak_idx]
                            param_updated = True
                            break
                    if not param_updated:
                         peak_parameters.append({
                             'peak_idx': peak_idx, 'wavelength': wavelengths[peak_idx],
                             'intensity': intensities_norm[peak_idx], 'is_cosmic_ray': True,
                             'detection_method': detection_note, 'sharpness': sharpness,
                             'on_raman_band': band_protection and protected_regions[peak_idx]
                         })

        # Method 3: Statistical z-score for hybrid
        if method == 'hybrid':
            for peak_idx in peak_indices:
                if peak_idx in cosmic_ray_indices: continue
                if intensities_norm[peak_idx] < min_intensity_user: continue
                actual_prominence, _, _ = signal.peak_prominences(intensities, [peak_idx])
                if len(actual_prominence) == 0 or (actual_prominence[0] / max_intensity_val) < min_prominence_user: continue

                # Stricter z-score threshold if in protected region
                if band_protection and protected_regions[peak_idx]:
                    z_score_threshold = 15 # Stricter
                else:
                    z_score_threshold = 10 # Normal

                window_stat = 20
                left_idx_stat = max(0, peak_idx - window_stat)
                right_idx_stat = min(len(intensities_norm) - 1, peak_idx + window_stat)

                # Define mask excluding peak vicinity
                nearby_mask_stat = np.zeros_like(intensities_norm, dtype=bool)
                nearby_mask_stat[left_idx_stat:right_idx_stat+1] = True
                peak_mask_stat = np.zeros_like(intensities_norm, dtype=bool)
                peak_region_stat = slice(max(0, peak_idx-2), min(len(intensities_norm), peak_idx+3))
                peak_mask_stat[peak_region_stat] = True
                analysis_mask_stat = nearby_mask_stat & ~peak_mask_stat

                z_score = 0 # Default z-score
                if np.sum(analysis_mask_stat) > 1: # Need at least 2 points for std dev
                    surrounding_intensities = intensities_norm[analysis_mask_stat]
                    surrounding_mean = np.mean(surrounding_intensities)
                    surrounding_std = np.std(surrounding_intensities)

                    if surrounding_std > 1e-9: # Avoid division by zero
                        z_score = (intensities_norm[peak_idx] - surrounding_mean) / surrounding_std

                is_cosmic = z_score > z_score_threshold

                if is_cosmic:
                    if peak_idx not in cosmic_ray_indices:
                        cosmic_ray_indices.append(peak_idx)

                    param_updated = False
                    for i, params in enumerate(peak_parameters):
                        if params['peak_idx'] == peak_idx:
                            peak_parameters[i]['is_cosmic_ray'] = True
                            peak_parameters[i]['detection_method'] = 'statistical'
                            peak_parameters[i]['z_score'] = z_score
                            peak_parameters[i]['on_raman_band'] = band_protection and protected_regions[peak_idx]
                            param_updated = True
                            break
                    if not param_updated:
                         peak_parameters.append({
                             'peak_idx': peak_idx, 'wavelength': wavelengths[peak_idx],
                             'intensity': intensities_norm[peak_idx], 'is_cosmic_ray': True,
                             'detection_method': 'statistical', 'z_score': z_score,
                             'on_raman_band': band_protection and protected_regions[peak_idx]
                         })

        # Final validation for peaks on Raman bands
        if band_protection:
            validated_rays = []
            for idx in cosmic_ray_indices:
                param_idx = next((i for i, p in enumerate(peak_parameters) if p['peak_idx'] == idx), None)
                if param_idx is not None:
                    if peak_parameters[param_idx].get('on_raman_band', False):
                        sharpness = peak_parameters[param_idx].get('sharpness', 0)
                        z_score_val = peak_parameters[param_idx].get('z_score', 0)
                        # Require very high sharpness OR very high z-score
                        if sharpness > 3.0 or z_score_val > 20:
                            validated_rays.append(idx)
                    else:
                        # Not on a band, keep it
                        validated_rays.append(idx)

            cosmic_ray_indices = sorted(list(set(validated_rays)))
        else:
            cosmic_ray_indices = sorted(list(set(cosmic_ray_indices)))

        return np.array(cosmic_ray_indices, dtype=int), peak_indices, peak_parameters

    def _extract_ml_features_for_missed_peaks(self, wavelengths, intensities, detected_rays, all_peaks):
        """Extracts ML features for peaks not caught by the mathematical method."""
        undetected_peaks = []
        for peak_idx in all_peaks:
             is_already_detected = False
             for detected_ray in detected_rays:
                 if abs(peak_idx - detected_ray) <= 2: 
                     is_already_detected = True
                     break
             if not is_already_detected:
                 undetected_peaks.append(peak_idx)
        
        if len(undetected_peaks) == 0:
                    return pd.DataFrame(), np.array([])


        undetected_peaks = np.array(undetected_peaks)
        
        first_derivative = np.gradient(intensities, wavelengths)
        second_derivative = np.gradient(first_derivative, wavelengths)
        
        first_derivative = np.nan_to_num(first_derivative, nan=0.0, posinf=0.0, neginf=0.0)
        second_derivative = np.nan_to_num(second_derivative, nan=0.0, posinf=0.0, neginf=0.0)
        
        features_list = []
        
        for peak_idx in undetected_peaks:
            peak_height = intensities[peak_idx]
            if np.isnan(peak_height) or np.isinf(peak_height):
                 peak_height = 0.0

            prominence = self._calculate_prominence_for_ml(intensities, peak_idx) # Uses original intensities
            fwhm = self._calculate_fwhm(intensities, wavelengths, peak_idx) # Uses original intensities
            if fwhm is None or np.isnan(fwhm) or np.isinf(fwhm) or fwhm <= 0:
                 fwhm = 1.0

            z_score = self._calculate_z_score_for_ml(intensities, peak_idx) # Uses original intensities
            asymmetry = self._calculate_asymmetry(intensities, wavelengths, peak_idx) # Uses original intensities

            height_to_prominence_ratio = peak_height / max(prominence, 1e-6)
            if np.isnan(height_to_prominence_ratio) or np.isinf(height_to_prominence_ratio):
                 height_to_prominence_ratio = 1.0

            height_to_fwhm_ratio = peak_height / max(fwhm, 1e-6)
            if np.isnan(height_to_fwhm_ratio) or np.isinf(height_to_fwhm_ratio):
                 height_to_fwhm_ratio = 1.0

            deriv_sharpness = self._calculate_derivative_sharpness_for_ml(
                 first_derivative, second_derivative, peak_idx # Derivatives based on original intensities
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
            features_df = features_df.fillna({
                 'peak_height': 0.0, 'prominence': 1e-6, 'fwhm': 1.0, 'z_score': 1.0,
                 'height_to_prominence_ratio': 1.0, 'height_to_fwhm_ratio': 1.0,
                 'deriv_sharpness': 0.0, 'asymmetry': 1.0
            })

        return features_df, undetected_peaks

    def _remove_cosmic_rays(self, wavelengths, intensities, cosmic_ray_indices, window_size=3):
         """Removes detected cosmic rays from spectrum using Pchip interpolation."""
         # Create a copy of the intensity array
         corrected_intensities = intensities.copy()

         if len(cosmic_ray_indices) == 0:
             return corrected_intensities

         # Process each cosmic ray index
         for ray_idx in cosmic_ray_indices:
             # Wavelength corresponding to the cosmic ray index
             ray_wavelength = wavelengths[ray_idx]

             diffs = np.diff(wavelengths)
             if len(diffs) > 0:
                 wl_resolution = np.mean(diffs)
             else:
                 wl_resolution = 1.0

             wl_window = window_size * wl_resolution

             # Define wavelength regions around the cosmic ray
             target_region = (ray_wavelength - wl_window/2, ray_wavelength + wl_window/2) # Region to be replaced
             extended_region = (ray_wavelength - wl_window, ray_wavelength + wl_window) # Region excluded from baseline points
             sampling_region = (ray_wavelength - 2*wl_window, ray_wavelength + 2*wl_window) # Region to sample baseline points from

             # Find indices corresponding to these wavelength regions
             target_indices = np.where(
                 (wavelengths >= target_region[0]) &
                 (wavelengths <= target_region[1])
             )[0]

             if len(target_indices) == 0:
                 continue

             # Find baseline points before the extended region
             before_region = np.where(
                 (wavelengths >= sampling_region[0]) &
                 (wavelengths < extended_region[0])
             )[0]

             # Find baseline points after the extended region
             after_region = np.where(
                 (wavelengths > extended_region[1]) &
                 (wavelengths <= sampling_region[1])
             )[0]

             # Fallback to linear interpolation if not enough baseline points are found
             if len(before_region) < 2 or len(after_region) < 2:
                 # Use points immediately adjacent to the target region
                 left_idx = max(0, target_indices[0] - 1) # Point just before target
                 right_idx = min(len(intensities) - 1, target_indices[-1] + 1) # Point just after target

                 # Ensure left and right indices are different
                 if left_idx >= right_idx:
                      left_idx = max(0, ray_idx - window_size)
                      right_idx = min(len(intensities) -1, ray_idx + window_size)
                      if left_idx >= right_idx: continue # Skip if still invalid


                 left_val = intensities[left_idx]
                 right_val = intensities[right_idx]

                 # Linear interpolation across the target indices
                 for i in target_indices:
                     # Calculate interpolation factor (0 at left_idx, 1 at right_idx)
                     t = (i - left_idx) / max(1, right_idx - left_idx)
                     corrected_intensities[i] = left_val * (1 - t) + right_val * t
                 continue # Move to the next ray_idx

             # Select a few points evenly from before and after regions for Pchip
             def sample_evenly(indices, num_samples=3):
                 if len(indices) <= num_samples:
                     return indices
                 # Ensure step is at least 1
                 step = max(1, len(indices) // num_samples)
                 # Take samples starting from the beginning
                 sampled_indices = indices[::step][:num_samples]
                 # Ensure the last point is included for better boundary conditions
                 if indices[-1] not in sampled_indices and len(sampled_indices) < len(indices):
                      sampled_indices = np.append(sampled_indices[:-1], indices[-1])
                 return sampled_indices

             before_samples = sample_evenly(before_region)
             after_samples = sample_evenly(after_region)

             # Combine baseline points
             baseline_indices = np.concatenate([before_samples, after_samples])
             baseline_x = wavelengths[baseline_indices]
             baseline_y = intensities[baseline_indices] 

             try:
                 # Perform Pchip interpolation
                 pchip = PchipInterpolator(baseline_x, baseline_y, extrapolate=False) 

                 # Wavelengths in the target region to be replaced
                 target_x = wavelengths[target_indices]

                 # Calculate interpolated baseline values
                 baseline_values = pchip(target_x)

                 # Handle potential NaNs from interpolation boundaries if extrapolate=False
                 valid_baseline_mask = ~np.isnan(baseline_values)
                 valid_target_indices = target_indices[valid_baseline_mask]
                 valid_baseline_values = baseline_values[valid_baseline_mask]

                 # Replace intensities in the target region with interpolated values
                 if len(valid_target_indices) > 0:
                      corrected_intensities[valid_target_indices] = valid_baseline_values

                 # Handle NaNs at boundaries with linear interpolation if needed
                 if not np.all(valid_baseline_mask):
                      nan_indices = target_indices[~valid_baseline_mask]
                      # Simple linear fill for boundary NaNs
                      first_valid_idx = valid_target_indices[0] if len(valid_target_indices) > 0 else (target_indices[0] - 1)
                      last_valid_idx = valid_target_indices[-1] if len(valid_target_indices) > 0 else (target_indices[-1] + 1)
                      left_fill_idx = max(0, first_valid_idx -1)
                      right_fill_idx = min(len(intensities)-1, last_valid_idx + 1)

                      left_fill_val = corrected_intensities[left_fill_idx]
                      right_fill_val = corrected_intensities[right_fill_idx]

                      for i in nan_indices:
                          if right_fill_idx > left_fill_idx:
                              t = (i - left_fill_idx) / (right_fill_idx - left_fill_idx)
                              corrected_intensities[i] = left_fill_val * (1-t) + right_fill_val * t
                          elif i < len(intensities)/2: # Fallback if boundary points are same
                               corrected_intensities[i] = left_fill_val
                          else:
                               corrected_intensities[i] = right_fill_val


             except ValueError as ve:
                 left_idx = max(0, target_indices[0] - 1)
                 right_idx = min(len(intensities) - 1, target_indices[-1] + 1)
                 if left_idx >= right_idx: continue

                 left_val = intensities[left_idx]
                 right_val = intensities[right_idx]
                 for i in target_indices:
                     t = (i - left_idx) / max(1, right_idx - left_idx)
                     corrected_intensities[i] = left_val * (1 - t) + right_val * t
             except Exception as e:
                 print(f"Error during interpolation for ray at index {ray_idx}: {e}. Skipping correction for this ray.")


         return corrected_intensities
    def clean(self, wavelengths: np.ndarray, intensities: np.ndarray,
              fwhm_threshold: float = 1.5,
              prominence_factor: float = 0.05,
              peak_height_threshold: float = 0.05,
              band_protection: bool = True,
              band_width_threshold: float = 30,
              method: str = 'hybrid',
              fit_model: str = 'pseudo_voigt',
              verbose: bool = False) -> Tuple[np.ndarray, Dict]:
        """
        Detects and removes cosmic rays from a given spectrum using the full validated pipeline.

        Args:
            wavelengths: Array of wavelength or Raman shift values.
            intensities: Array of intensity values.
            fwhm_threshold: FWHM threshold for the mathematical detection stage (cm⁻¹).
            prominence_factor: Minimum prominence for peak detection (relative to max intensity).
            peak_height_threshold: Minimum peak height (relative to max intensity).
            band_protection: Whether to use advanced logic to protect real Raman bands.
            band_width_threshold: Width threshold (cm⁻¹) to identify broad Raman bands.
            method: Detection method - 'fwhm', 'derivative', 'sharpness', or 'hybrid'.
            fit_model: Peak fitting model - 'pseudo_voigt', 'gaussian', or 'lorentzian'.
            verbose: If True, print detailed detection information.

        Returns:
            A tuple containing:
                - cleaned_intensities: The corrected intensity array
                - results: Dictionary with detection statistics and indices
        """
        if verbose:
            print()
        wavelengths = np.asarray(wavelengths)
        intensities = np.asarray(intensities)

        # Handle empty or invalid input
        if len(wavelengths) == 0 or len(intensities) == 0 or len(wavelengths) != len(intensities):
             return intensities, {'math_detected_indices': [], 'ml_detected_indices': [], 'total_detected_indices': [],
                                  'math_count': 0, 'ml_count': 0, 'total_count': 0, 'detection_method': method,
                                  'fwhm_threshold': fwhm_threshold, 'band_protection': band_protection, 'peak_parameters': []}


        peak_parameters = [] 
        protected_regions = np.zeros_like(intensities, dtype=bool) # Initialize protected regions mask


        # Stage 1: Full Mathematical Detection
        math_detected, all_peaks, peak_params_from_math = self._identify_cosmic_rays( # Renamed output
            wavelengths, intensities, # Use original intensities
            fwhm_threshold=fwhm_threshold,
            prominence_factor=prominence_factor,
            peak_height_threshold=peak_height_threshold,
            method=method,
            fit_model=fit_model,
            band_protection=band_protection,
            band_width_threshold=band_width_threshold
        )
        # Update the main peak_parameters list with results from the math stage
        peak_parameters.extend(peak_params_from_math)

        if band_protection:
            intensities_norm = intensities.copy()
            max_intensity_val = np.max(intensities_norm)
            if max_intensity_val > 0:
                intensities_norm = intensities_norm / max_intensity_val

            min_intensity_user = peak_height_threshold
            min_prominence_user = prominence_factor

            smoothed = gaussian_filter1d(intensities_norm, sigma=5) # Smoothing sigma
            
            band_indices, _ = signal.find_peaks(
                smoothed,
                height=0.001,
                prominence=0.01,
                distance=3
            )
            protected_regions.fill(False) # Reset before recalculating
            for band_idx in band_indices:
                band_height = smoothed[band_idx]
                half_max = band_height / 2.0
                left_idx = band_idx
                while left_idx > 0 and smoothed[left_idx] > half_max: left_idx -= 1
                right_idx = band_idx
                while right_idx < len(smoothed) - 1 and smoothed[right_idx] > half_max: right_idx += 1
                band_width = wavelengths[right_idx] - wavelengths[left_idx]
                if band_width > band_width_threshold:
                    band_region_mask = np.zeros_like(intensities_norm, dtype=bool)
                    margin = 5
                    start = max(0, left_idx - margin)
                    end = min(len(intensities_norm), right_idx + margin + 1)
                    band_region_mask[start:end] = True
                    protected_regions = protected_regions | band_region_mask # Use the initialized array


        if verbose:
            print()
            if peak_parameters: # Check the populated list
                 methods_count = {}
                 for param in peak_parameters: # Use the populated list
                     # Count only those flagged as CR by the math stage
                     if param.get('is_cosmic_ray', False) and param.get('detection_method') != 'ml':
                         method_name = param.get('detection_method', 'unknown')
                         methods_count[method_name] = methods_count.get(method_name, 0) + 1

                 if methods_count:
                     print()
                     # print("   Mathematical detection methods breakdown:")
                     for method_name, count in methods_count.items():
                         print(f"     - {method_name}: {count}")


        # Stage 2: ML Enhancement
        ml_detected = np.array([], dtype=int)
        ml_additional_count = 0 # Track only *new* rays found by ML
        if self.ml_model is not None and method == 'hybrid': # Only run ML if method is hybrid
            features_df, candidate_peaks = self._extract_ml_features_for_missed_peaks(
                wavelengths, intensities, math_detected, all_peaks 
            )

            if not features_df.empty:
                try:
                    # Ensure correct feature order before prediction
                    features_df_ordered = features_df 
                    expected_features = None
                    if hasattr(self.ml_model, 'feature_names_in_'):
                        expected_features = self.ml_model.feature_names_in_
                    elif hasattr(self.ml_model, 'n_features_in_') and self.ml_model.n_features_in_ == features_df.shape[1]:
                         pass # Assume order is correct
                    elif hasattr(self.ml_model, 'n_features_') and self.ml_model.n_features_ == features_df.shape[1]:
                         pass # Fallback for older scikit-learn
                    else:
                         expected_count = getattr(self.ml_model, 'n_features_in_', getattr(self.ml_model, 'n_features_', 'unknown'))
                         print(f"Warning: ML model expects {expected_count} features, but {features_df.shape[1]} were calculated. Skipping ML prediction.")
                         raise ValueError("Feature count mismatch")

                    if expected_features is not None:
                         missing_features = set(expected_features) - set(features_df.columns)
                         if missing_features:
                             print(f"Warning: ML model expects features not calculated: {missing_features}. Filling with 0.")
                         features_df_ordered = features_df.reindex(columns=expected_features, fill_value=0.0)


                    predictions = self.ml_model.predict(features_df_ordered)
                    ml_only_detected_indices = candidate_peaks[predictions == 1].astype(int)
                    ml_detected = ml_only_detected_indices
                    ml_additional_count = len(ml_detected)

                    if verbose:
                        print(f"   Stage 2 (ML Enhancement): {ml_additional_count} additional cosmic rays detected")

                    # Update peak_parameters list for ML-detected rays
                    for ml_idx in ml_detected:
                         param_updated = False
                         for i, p in enumerate(peak_parameters):
                             if p['peak_idx'] == ml_idx:
                                 if not p.get('is_cosmic_ray', False):
                                     peak_parameters[i]['is_cosmic_ray'] = True
                                     peak_parameters[i]['detection_method'] = 'ml'
                                 if 'on_raman_band' not in peak_parameters[i]:
                                      peak_parameters[i]['on_raman_band'] = band_protection and protected_regions[ml_idx] 
                                 param_updated = True
                                 break
                         # Add if the peak wasn't in the initial list from math stage
                         if not param_updated:
                              peak_height_norm = 0.0
                              max_intens = np.max(intensities)
                              if max_intens > 0:
                                   peak_height_norm = intensities[ml_idx] / max_intens

                              peak_parameters.append({
                                  'peak_idx': ml_idx, 'wavelength': wavelengths[ml_idx],
                                  'intensity': peak_height_norm,
                                  'is_cosmic_ray': True, 'detection_method': 'ml',
                                  'on_raman_band': band_protection and protected_regions[ml_idx]
                              })


                except Exception as e:
                    ml_additional_count = 0 
                    ml_detected = np.array([], dtype=int) 
                    if verbose:
                        print()
                    import traceback 
                    print(traceback.format_exc()) 
        else:
            if verbose:
                if method != 'hybrid':
                     print()
                elif self.ml_model is None:
                     print()

        # Combine detections safely
        math_detected_np = np.asarray(math_detected, dtype=int)
        ml_detected_np = np.asarray(ml_detected, dtype=int)
        total_detected = np.unique(np.concatenate([math_detected_np, ml_detected_np])).astype(int)


        if verbose:
            print(f"   Total unique detected indices: {len(total_detected)}")
        # Stage 3: Remove cosmic rays 
        cleaned_intensities = self._remove_cosmic_rays(
            wavelengths, intensities, total_detected, window_size=3 
        )

        if verbose:
            print(f"Cosmic ray removal complete")

        # Sort peak_params by index for easier review if needed
        peak_parameters.sort(key=lambda p: p['peak_idx'])

        # Final results dictionary
        results = {
            'math_detected_indices': math_detected_np.tolist(),
            'ml_detected_indices': ml_detected_np.tolist(), 
            'total_detected_indices': total_detected.tolist(), 
            'math_count': len(math_detected_np),
            'ml_count': ml_additional_count, 
            'total_count': len(total_detected),
            'detection_method': method,
            'fwhm_threshold': fwhm_threshold,
            'band_protection': band_protection,
            'peak_parameters': peak_parameters 
        }

        return cleaned_intensities, results

    def get_detection_summary(self, results: Dict) -> str:
         """
         Generate a human-readable summary of detection results.

         Args:
             results: The results dictionary returned by clean()

         Returns:
             A formatted string summary
         """
         summary = []
         summary.append("=" * 60)
         summary.append("COSMIC RAY DETECTION SUMMARY")
         summary.append("=" * 60)
         summary.append(f"Detection Method: {results.get('detection_method', 'N/A')}")
         summary.append(f"FWHM Threshold: {results.get('fwhm_threshold', 'N/A')} cm⁻¹")
         summary.append(f"Band Protection: {'Enabled' if results.get('band_protection', False) else 'Disabled'}")
         summary.append("")
         summary.append("Detection Results:")
         summary.append(f"  Mathematical Detection: {results['math_count']} cosmic rays")
         summary.append(f"  ML Enhancement: {results['ml_count']} additional cosmic rays")
         summary.append(f"  Total Detected: {results['total_count']} cosmic rays")
         summary.append("")

         if results['total_count'] > 0:
             summary.append("Detected at indices:")
             indices_str = ", ".join(map(str, results['total_detected_indices'][:20]))
             if results['total_count'] > 20:
                 indices_str += f"... ({results['total_count'] - 20} more)"
             summary.append(f"  {indices_str}")

         # Add breakdown by method if available in peak_parameters
         if 'peak_parameters' in results and results['peak_parameters']:
              method_counts = {}
              for p in results['peak_parameters']:
                  if p.get('is_cosmic_ray', False):
                      det_method = p.get('detection_method', 'unknown')
                      method_counts[det_method] = method_counts.get(det_method, 0) + 1
              if method_counts:
                  summary.append("\n  Breakdown by Detection Stage:")
                  for method, count in method_counts.items():
                       summary.append(f"    - {method}: {count}")


         summary.append("=" * 60)
         return "\n".join(summary)