"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script provides a comprehensive library of spectral preprocessing algorithms, including functions for advanced baseline correction (Polynomial, ModPoly, arPLS, DSW), signal normalization, and targeted artifact removal (CO2 bands, CaF2 peaks) using PCHIP interpolation. It is designed to be imported as a modular utility for cleaning and standardising spectroscopic data prior to analysis.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import numpy as np
from scipy.interpolate import interp1d, pchip_interpolate
from scipy.sparse import spdiags
from scipy.sparse.linalg import spsolve
from scipy.linalg import norm
from scipy.ndimage import uniform_filter1d
import warnings
from typing import List, Union, Callable, Tuple, Optional
import concurrent.futures 
import os 


# ============================================================================
# BASELINE CORRECTION FUNCTIONS
# ============================================================================
def baseline_linear(y: np.ndarray) -> np.ndarray:
    """Calculates a simple linear baseline by connecting the first and last points."""
    if len(y) < 2: return np.zeros_like(y)
    return np.linspace(y[0], y[-1], len(y))

def baseline_polynomial(y: np.ndarray, x: np.ndarray, poly_order: int = 3) -> np.ndarray:
    """Calculates a polynomial baseline by fitting a polynomial to the spectrum's minima."""
    if len(y) < poly_order + 1:
        warnings.warn("Not enough data points for polynomial fit. Using linear baseline.")
        return baseline_linear(y)
        
    baseline_points_mask = y < np.percentile(y, 20)
    
    if np.sum(baseline_points_mask) <= poly_order:
        x_baseline, y_baseline = x, y
    else:
        x_baseline, y_baseline = x[baseline_points_mask], y[baseline_points_mask]

    coeffs = np.polyfit(x_baseline, y_baseline, poly_order)
    return np.polyval(coeffs, x)

def baseline_modpoly(y: np.ndarray, x: np.ndarray, poly_order: int = 4, tol: float = 0.01, max_iter: int = 100) -> np.ndarray:
    """Computes the baseline using a modified polynomial fitting (ModPoly) algorithm."""
    if len(y) < poly_order + 1:
        warnings.warn("Not enough data points for ModPoly fit. Using linear baseline.")
        return baseline_linear(y)
        
    coeffs = np.polyfit(x, y, poly_order)
    baseline = np.polyval(coeffs, x)
    
    for _ in range(max_iter):
        diff = y - baseline
        baseline_points_mask = diff < 0
        if not np.any(baseline_points_mask): break
        new_coeffs = np.polyfit(x[baseline_points_mask], y[baseline_points_mask], poly_order)
        new_baseline = np.polyval(new_coeffs, x)
        if np.sum(np.abs(new_baseline - baseline)) / np.sum(np.abs(baseline)) < tol: break
        baseline = new_baseline
    return baseline

def baseline_dsw(y: np.ndarray, x: np.ndarray, small_window: int = 25, large_window_factor: int = 5, smoothing_length: int = 11) -> np.ndarray:
    """
    Computes a baseline using the Double Sliding-Window (DSW) method by Yang et al. (2023).
    This method is robust for noisy spectra with complex baselines, common in microplastic analysis.

    Args:
        y: The input intensity values.
        x: The input wavenumber/x-axis values.
        small_window: The size of the small window for capturing local baseline fluctuations.
        large_window_factor: Multiplier for the small window to get the large window size.
        smoothing_length: The length for smoothing the peak weights.

    Returns:
        The calculated Double Sliding-Window baseline.
    """
    if len(y) < small_window:
        warnings.warn("Input signal is too short for DSW. Returning linear baseline.")
        return baseline_linear(y)

    # Convert window sizes from cm-1 to number of points
    resolution = np.mean(np.diff(x))
    lws = int(small_window / resolution)
    lws = max(lws, 3) # Ensure window size is at least 3
    
    # 1. Calculate upper and lower envelope functions using local max/min
    upper_envelope = uniform_filter1d(y, size=lws, mode='reflect', origin=-(lws//2))
    lower_envelope = -uniform_filter1d(-y, size=lws, mode='reflect', origin=-(lws//2))
    
    # 2. Estimate noise range (dns) and noise std (sigma_ns)
    noise_range = upper_envelope - lower_envelope
    # Use histogram to find the most frequent noise range (mode)
    hist, bin_edges = np.histogram(noise_range, bins='auto', density=True)
    dns = bin_edges[np.argmax(hist)]
    
    # Empirical factors from Yang et al. paper (Eqs. 13-15)
    f_up = 0.812 * np.exp(-0.013 * small_window) + 0.54
    f_lw = 0.812 * np.exp(-0.013 * small_window) + 0.54
    f_sk = -0.0000002 * small_window**3 + 0.00009 * small_window**2 - 0.013 * small_window + 1.25
    
    sigma_ns = (f_up * 0.5 * dns - f_lw * 0.5 * dns) * f_sk / (2 * 1.96)
    
    # 3. Identify peak regions
    exaggeration_factor = 1.31 # Ratio between 99% and 95% CI
    peak_threshold = f_up * 0.5 * dns * exaggeration_factor
    is_peak = (y - (lower_envelope + 0.5 * dns)) > peak_threshold
    
    # 4. Calculate weighting factors for small and large windows
    smoothing_points = int(smoothing_length / resolution)
    if smoothing_points % 2 == 0: smoothing_points += 1 # Ensure odd
    
    weight_large_window = uniform_filter1d(is_peak.astype(float), size=smoothing_points)
    weight_small_window = 1 - weight_large_window
    
    # 5. Calculate bias-corrected baselines for small and large windows
    lwl = lws * large_window_factor
    baseline_small_window = -uniform_filter1d(-y, size=lws, mode='reflect', origin=-(lws//2))
    baseline_large_window = -uniform_filter1d(-y, size=lwl, mode='reflect', origin=-(lwl//2))

    bias_correction = f_lw * 0.5 * dns
    
    # 6. Combine the baselines using the calculated weights
    final_baseline = (
        weight_small_window * (baseline_small_window + bias_correction) +
        weight_large_window * (baseline_large_window + bias_correction)
    )
    
    return final_baseline

def baseline_arPLS(y: np.ndarray, ratio: float = 1e-5, lam: float = 1e6, niter: int = 100) -> np.ndarray:
    """
    Computes the baseline of a signal using Asymmetric Reweighted Penalized Least Squares.

    This algorithm iteratively fits a smoothed curve to the signal, giving lower
    weight to the parts of the signal that are above the curve (i.e., the peaks).

    Args:
        y: The input signal (1D numpy array).
        ratio: The convergence criterion. The loop stops when the relative change in weights is less than this value.
        lam: The smoothness parameter. A larger lambda results in a smoother baseline.
        niter: The maximum number of iterations.

    Returns:
        The calculated baseline (1D numpy array).
    """
    L = len(y)
    if L < 3:
        warnings.warn("Input signal is too short for baseline correction. Returning a zero baseline.")
        return np.zeros_like(y)
        
    diag = np.ones(L - 2)
    D = spdiags([diag, -2 * diag, diag], [0, -1, -2], L, L - 2)
    H = lam * D.dot(D.T)
    w = np.ones(L)
    W = spdiags(w, 0, L, L)
    crit = 1
    count = 0

    while crit > ratio:
        z = spsolve(W + H, W * y)
        d = y - z
        dn = d[d < 0]
        
        if len(dn) < 2:
            # Not enough negative deviations to calculate std, exit gracefully
            warnings.warn("Could not find a reliable baseline. Peaks might not be well-defined.")
            break
            
        m = np.mean(dn)
        s = np.std(dn)
        w_new = 1 / (1 + np.exp(2 * (d - (2 * s - m)) / s))
        
        # Check for NaN or infinity in weights
        if not np.all(np.isfinite(w_new)):
            warnings.warn("Non-finite weights encountered during baseline correction. Stopping iteration.")
            break

        crit = norm(w_new - w) / norm(w)
        w = w_new
        W.setdiag(w)
        count += 1
        if count > niter:
            warnings.warn(f'arPLS baseline correction exceeded maximum of {niter} iterations.')
            break
    
    return z

def correct_baseline(y: np.ndarray, x: np.ndarray, mode: str = 'None', **kwargs) -> np.ndarray:
    """Applies a selected baseline correction method to a spectrum."""
    if mode == 'None' or y is None:
        return y

    baseline = np.zeros_like(y)
    
    if mode == 'Linear':
        baseline = baseline_linear(y)
    elif mode == 'Polynomial':
        baseline = baseline_polynomial(y, x, **kwargs)
    elif mode == 'ModPoly':
        baseline = baseline_modpoly(y, x, **kwargs)
    elif mode == 'DSW': 
        baseline = baseline_dsw(y, x, **kwargs)
    elif mode == 'arPLS':
        baseline = baseline_arPLS(y, **kwargs)
    else:
        warnings.warn(f"Unknown baseline correction mode: '{mode}'.")
        return y
        
    return y - baseline

def find_stable_edge(x_data, y_data, edge='right', window_size=50, threshold=0.05, min_search_distance=100):
    """
    Find a stable baseline point near the edge, avoiding incomplete peaks.
    Returns the INDEX in the original array.
    
    Args:
        window_size: Larger window to ensure we're in true baseline
        threshold: Lower threshold for flatness detection  
        min_search_distance: Don't accept points too close to the actual edge
    """
    if len(y_data) < window_size * 2:
        return 0 if edge == 'left' else len(y_data) - 1
    
    if edge == 'right':
        # Work backwards from the right edge, but skip the very edge
        baseline_estimate = np.percentile(y_data, 5)  # Use lower percentile
        
        # Start searching further from the edge to avoid incomplete features
        start_idx = len(y_data) - min_search_distance
        if start_idx < window_size:
            start_idx = window_size
            
        for i in range(start_idx, window_size, -1):
            if i + window_size > len(y_data):
                continue
                
            window = y_data[i:i+window_size]
            window_std = np.std(window)
            window_mean = np.mean(window)
            
            # More lenient criteria for baseline detection
            is_flat = window_std < threshold
            is_near_baseline = abs(window_mean - baseline_estimate) < threshold * 2
            
            if is_flat and is_near_baseline:
                # print(f"Found stable right edge at index {i}, x={x_data[i]:.1f}, mean={window_mean:.3f}, std={window_std:.3f}")
                return i
                
        # Fallback: find the flattest region in the right half
        return find_flattest_region(x_data, y_data, side='right')
    
    else:  # left edge
        baseline_estimate = np.percentile(y_data, 5)
        
        # Start searching further from the left edge
        end_idx = min_search_distance
        if end_idx > len(y_data) - window_size:
            end_idx = len(y_data) - window_size
            
        for i in range(0, end_idx):
            window = y_data[i:i+window_size]
            window_std = np.std(window)
            window_mean = np.mean(window)
            
            is_flat = window_std < threshold
            is_near_baseline = abs(window_mean - baseline_estimate) < threshold * 2
            
            if is_flat and is_near_baseline:
                return i + window_size
                
        # Fallback: find the flattest region in the left half  
        return find_flattest_region(x_data, y_data, side='left')

def find_flattest_region(x_data, y_data, side='right', num_windows=10):
    """
    Fallback: Find the overall flattest region on the specified side.
    """
    window_size = min(50, len(y_data) // 10)
    min_std = float('inf')
    best_idx = 0 if side == 'left' else len(y_data) - 1
    
    if side == 'right':
        search_range = range(len(y_data) - window_size, max(0, len(y_data) // 2), -len(y_data) // num_windows)
    else:
        search_range = range(0, min(len(y_data) // 2, len(y_data) - window_size), len(y_data) // num_windows)
    
    for i in search_range:
        if i + window_size <= len(y_data):
            window_std = np.std(y_data[i:i+window_size])
            if window_std < min_std:
                min_std = window_std
                best_idx = i
    
    # print(f"Using flattest region fallback: {side} side at x={x_data[best_idx]:.1f}, std={min_std:.3f}")
    return best_idx

# ============================================================================
# PARALLEL BASELINE CORRECTION 
# ============================================================================
def _baseline_wrapper(args):
    """
    Internal wrapper to unpack arguments for parallel baseline correction.
    """
    y, x, mode, kwargs = args
    try:
        return correct_baseline(y, x, mode=mode, **kwargs)
    except Exception as e:
        warnings.warn(f"Baseline correction failed: {e}")
        return np.zeros_like(y)

def correct_baseline_batch_parallel(
    spectra_list: List[np.ndarray], 
    wavenumbers: np.ndarray, 
    mode: str, 
    max_workers: int = None,
    progress_callback: Optional[Callable[[float], None]] = None,
    **kwargs
) -> List[np.ndarray]:
    """
    Performs baseline correction on a list of spectra in parallel.
    
    Args:
        spectra_list: List of 1D arrays (spectra).
        wavenumbers: The x-axis.
        mode: Baseline method ('Polynomial', 'ModPoly', 'arPLS', etc.).
        max_workers: Number of threads.
        progress_callback: Function to update UI progress (0.0 to 1.0).
        **kwargs: Arguments for the specific baseline method (poly_order, lam, etc.).
    """
    if mode == 'None' or not spectra_list:
        return spectra_list

    # Determine optimal worker count
    if max_workers is None:
        max_workers = min(32, (os.cpu_count() or 1) + 4)

    num_spectra = len(spectra_list)
    
    tasks = [(spectrum, wavenumbers, mode, kwargs) for spectrum in spectra_list]

    results = [None] * num_spectra
    completed_count = 0

    # Execute in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Map future to original index to ensure order is preserved
        future_to_index = {executor.submit(_baseline_wrapper, task): i for i, task in enumerate(tasks)}
        
        for future in concurrent.futures.as_completed(future_to_index):
            index = future_to_index[future]
            results[index] = future.result()
            
            completed_count += 1
            if progress_callback:
                # Update every 1% or at least every 10 items to reduce UI overhead
                if num_spectra < 100 or completed_count % (num_spectra // 100) == 0:
                    progress_callback(completed_count / num_spectra)
    
    return results
# ============================================================================
# RESAMPLING CORRECTION 
# ============================================================================

def resample_spectrum(
    wavenumbers: np.ndarray, 
    intensities: np.ndarray, 
    target_wavenumbers: np.ndarray,
    extrapolate: bool = False,
    use_baseline_trend: bool = True,      
    baseline_sensitivity: float = 0.8,    
    edge_detection_threshold: float = 0.02 
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Resamples a spectrum to a new axis.
    
    CRITICAL: Baseline-aware processing ONLY affects extrapolated regions.
    Collected spectral data remains unchanged.
    """
    
    # 1. Sort Data
    sort_indices = np.argsort(wavenumbers)
    wavenumbers_sorted = wavenumbers[sort_indices]
    intensities_sorted = intensities[sort_indices]

    # 2. Remove duplicates
    unique_wavenumbers, unique_indices = np.unique(wavenumbers_sorted, return_index=True)
    unique_intensities = intensities_sorted[unique_indices]

    if len(unique_wavenumbers) < 2:
        warnings.warn("Skipping spectrum: insufficient unique data points.")
        return None, None 
    
    # 3. STANDARD INTERPOLATION for collected spectral range
    # This preserves the original intensity values in the measured range
    interp_func = interp1d(
        unique_wavenumbers, 
        unique_intensities, 
        kind='linear', 
        bounds_error=False, 
        fill_value=np.nan
    )
    resampled_intensities = interp_func(target_wavenumbers)
    
    # 4. BASELINE-AWARE EXTRAPOLATION (ONLY for gaps)
    if extrapolate:
        # Identify where we have gaps (NaN values from interpolation)
        valid_mask = ~np.isnan(resampled_intensities)
        gap_mask = np.isnan(resampled_intensities)
        
        # Only proceed if there are actual gaps to fill
        if np.any(gap_mask):
            # Use baseline trend for more accurate edge detection
            if use_baseline_trend:
                try:
                    # Estimate baseline trend from original data
                    baseline_trend = baseline_arPLS(
                        unique_intensities, 
                        lam=1e4,
                        ratio=1e-6,
                        niter=50
                    )
                    
                    # Find stable edges using baseline trend (more reliable)
                    left_stable_idx = find_stable_edge(
                        unique_wavenumbers, baseline_trend, 'left',
                        threshold=edge_detection_threshold,
                        min_search_distance=80
                    )
                    right_stable_idx = find_stable_edge(
                        unique_wavenumbers, baseline_trend, 'right',
                        threshold=edge_detection_threshold,
                        min_search_distance=80
                    )
                    
                    # Use baseline values for extrapolation reference
                    left_stable_x = unique_wavenumbers[left_stable_idx]
                    left_stable_y = baseline_trend[left_stable_idx]  # Baseline value
                    right_stable_x = unique_wavenumbers[right_stable_idx]
                    right_stable_y = baseline_trend[right_stable_idx]  # Baseline value
                    
                    baseline_level = np.mean([left_stable_y, right_stable_y])
                    
                except Exception as e:
                    warnings.warn(f"Baseline-aware extrapolation failed: {e}. Using standard extrapolation.")
                    # Fallback to standard edge detection
                    left_stable_idx = find_stable_edge(
                        unique_wavenumbers, unique_intensities, 'left',
                        threshold=edge_detection_threshold,
                        min_search_distance=80
                    )
                    right_stable_idx = find_stable_edge(
                        unique_wavenumbers, unique_intensities, 'right',
                        threshold=edge_detection_threshold,
                        min_search_distance=80
                    )
                    
                    left_stable_x = unique_wavenumbers[left_stable_idx]
                    left_stable_y = unique_intensities[left_stable_idx]
                    right_stable_x = unique_wavenumbers[right_stable_idx]
                    right_stable_y = unique_intensities[right_stable_idx]
                    baseline_level = np.mean([left_stable_y, right_stable_y])
            else:
                # Standard edge detection without baseline
                left_stable_idx = find_stable_edge(
                    unique_wavenumbers, unique_intensities, 'left',
                    threshold=edge_detection_threshold,
                    min_search_distance=80
                )
                right_stable_idx = find_stable_edge(
                    unique_wavenumbers, unique_intensities, 'right',
                    threshold=edge_detection_threshold,
                    min_search_distance=80
                )
                
                left_stable_x = unique_wavenumbers[left_stable_idx]
                left_stable_y = unique_intensities[left_stable_idx]
                right_stable_x = unique_wavenumbers[right_stable_idx]
                right_stable_y = unique_intensities[right_stable_idx]
                baseline_level = np.mean([left_stable_y, right_stable_y])
            
            
            # Handle Low-Wavenumber Gap (Left side) - ONLY EXTRAPOLATED REGIONS
            first_valid_idx = np.where(valid_mask)[0][0]
            if first_valid_idx > 0:
                nan_indices = np.arange(0, first_valid_idx)
                
                # Only fill the actual gaps (NaN values)
                gap_indices_left = nan_indices[gap_mask[nan_indices]]
                if len(gap_indices_left) > 0:
                    x_edge = left_stable_x
                    y_edge = left_stable_y
                    x_target = target_wavenumbers[0]
                    y_target = baseline_level
                    
                    # Create smooth transition for the gaps only
                    if y_edge < y_target: 
                        resampled_intensities[gap_indices_left] = y_edge
                    else:
                        f_fill = interp1d([x_target, x_edge], [y_target, y_edge], kind='linear')
                        resampled_intensities[gap_indices_left] = f_fill(target_wavenumbers[gap_indices_left])

            # Handle High-Wavenumber Gap (Right side) - ONLY EXTRAPOLATED REGIONS
            last_valid_idx = np.where(valid_mask)[0][-1]
            if last_valid_idx < len(resampled_intensities) - 1:
                nan_indices = np.arange(last_valid_idx + 1, len(resampled_intensities))
                
                # Only fill the actual gaps (NaN values)
                gap_indices_right = nan_indices[gap_mask[nan_indices]]
                if len(gap_indices_right) > 0:
                    x_edge = right_stable_x
                    y_edge = right_stable_y
                    x_target = target_wavenumbers[-1]
                    y_target = baseline_level
                    
                    if y_edge < y_target:
                        resampled_intensities[gap_indices_right] = y_edge
                    else:
                        f_fill = interp1d([x_edge, x_target], [y_edge, y_target], kind='linear')
                        resampled_intensities[gap_indices_right] = f_fill(target_wavenumbers[gap_indices_right])

    return target_wavenumbers, resampled_intensities

def _resample_wrapper(args):
    """
    Internal helper function to unpack arguments for the ThreadPoolExecutor.
    Necessary because map() passes a single argument.
    """
    wn, intens, target, extrapolate, use_base, sens, edge_thresh = args
    return resample_spectrum(
        wavenumbers=wn,
        intensities=intens,
        target_wavenumbers=target,
        extrapolate=extrapolate,
        use_baseline_trend=use_base,
        baseline_sensitivity=sens,
        edge_detection_threshold=edge_thresh
    )

def resample_batch_parallel(
    wavenumbers_list: Union[np.ndarray, List[np.ndarray]], 
    intensities_list: List[np.ndarray], 
    target_wavenumbers: np.ndarray,
    extrapolate: bool = False,
    use_baseline_trend: bool = True,
    baseline_sensitivity: float = 0.8,
    edge_detection_threshold: float = 0.02,
    max_workers: int = None,
    progress_callback: Optional[Callable[[float], None]] = None
) -> List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
    """
    Performs `resample_spectrum` on a list of spectra in parallel using multiple threads.
    
    Args:
        wavenumbers_list: A list of x-axes (one per spectrum) OR a single numpy array if all share the same x-axis.
        intensities_list: A list of y-axes (spectra).
        target_wavenumbers: The common target x-axis.
        max_workers: Number of threads to use. Defaults to CPU count + 4.
        progress_callback: Optional function to call with progress (0.0 to 1.0).
        
    Returns:
        A list of tuples (x, y) in the same order as the input.
    """
    # Determine optimal worker count (I/O bound tasks often benefit from more workers than CPUs)
    if max_workers is None:
        max_workers = min(32, (os.cpu_count() or 1) + 4)

    # Normalize inputs to ensure we have a list of arguments for every spectrum
    is_shared_x = isinstance(wavenumbers_list, np.ndarray)
    num_spectra = len(intensities_list)
    
    # Prepare arguments for every single task
    tasks = []
    for i in range(num_spectra):
        wn = wavenumbers_list if is_shared_x else wavenumbers_list[i]
        intens = intensities_list[i]
        tasks.append((wn, intens, target_wavenumbers, extrapolate, use_baseline_trend, baseline_sensitivity, edge_detection_threshold))

    results = [None] * num_spectra
    completed_count = 0

    # Execute in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        # We use a dict to map future -> original index to maintain order
        future_to_index = {executor.submit(_resample_wrapper, task): i for i, task in enumerate(tasks)}
        
        for future in concurrent.futures.as_completed(future_to_index):
            index = future_to_index[future]
            try:
                results[index] = future.result()
            except Exception as e:
                warnings.warn(f"Resampling failed for spectrum index {index}: {e}")
                results[index] = (None, None)
            
            # Update progress
            completed_count += 1
            if progress_callback:
                # Call callback every ~1% or 10 items to avoid UI flooding
                if completed_count % max(1, num_spectra // 100) == 0 or completed_count == num_spectra:
                    progress_callback(completed_count / num_spectra)

    return results

def align_spectrum(intensities: np.ndarray, target_wavenumbers: np.ndarray, reference_intensities: np.ndarray, 
                   peak_region: tuple = (1700, 1750)) -> np.ndarray:
    """
    Aligns a spectrum to a reference spectrum based on a characteristic peak.

    The alignment is performed by finding the maximum peak within a specified region
    for both the current and reference spectra, calculating the shift, and then
    rolling the intensity array.

    Args:
        intensities: The intensity values of the spectrum to be aligned.
        target_wavenumbers: The common wavenumber axis for all spectra.
        reference_intensities: The intensity values of the reference spectrum.
        peak_region: A tuple (min_wn, max_wn) defining the region to search for the alignment peak.

    Returns:
        The aligned (rolled) intensity array.
    """
    region_mask = (target_wavenumbers >= peak_region[0]) & (target_wavenumbers <= peak_region[1])
    
    if not np.any(region_mask) or len(intensities[region_mask]) == 0:
        warnings.warn(f"Alignment peak region {peak_region} contains no data points. Skipping alignment for this spectrum.")
        return intensities

    # Find the index of the peak within the specified region for both spectra
    # The `+ np.where(region_mask)[0][0]` converts the local index within the slice to a global index
    ref_peak_index = np.argmax(reference_intensities[region_mask]) + np.where(region_mask)[0][0]
    current_peak_index = np.argmax(intensities[region_mask]) + np.where(region_mask)[0][0]
    
    # Calculate the shift and roll the array
    shift = ref_peak_index - current_peak_index
    aligned_intensities = np.roll(intensities, shift)
    
    return aligned_intensities


def normalize_spectrum(data, mode='max'):
    """
    Normalize a spectral array using various methods.
    
    Args:
        data: 1D or 2D numpy array of spectral data
        mode: Normalization method
            - 'none': No normalization (returns data as-is)
            - 'max': Divide by maximum value
            - 'area': Divide by sum of absolute values
            - '01': Scale to interval [0, 1] (min-max scaling)
            - 'snv': Standard Normal Variate (mean=0, std=1)
    
    Returns:
        Normalized spectral array
    """
    if mode == 'none':
        return data
    
    if mode == 'snv':
        # Standard Normal Variate: (data - mean) / std
        if data.ndim == 1:
            mean = np.mean(data)
            std = np.std(data)
            if std < 1e-9:  # Avoid division by zero
                return data
            return (data - mean) / std
        else:
            # For 2D data, normalize each spectrum (row) independently
            means = np.mean(data, axis=1, keepdims=True)
            stds = np.std(data, axis=1, keepdims=True)
            stds = np.where(stds < 1e-9, 1, stds) 
            return (data - means) / stds
    
    if mode == 'max':
        max_val = np.amax(np.abs(data))
        if max_val < 1e-9:  # Avoid division by zero
            return data
        return data / max_val
    
    if mode == '01':
        # Min-max normalization to [0, 1]
        min_val = np.amin(data)
        data_shifted = data - min_val
        max_val = np.amax(data_shifted)
        if max_val < 1e-9:  # Avoid division by zero
            return data
        return data_shifted / max_val
    
    if mode == 'area':
        area = np.sum(np.abs(data))
        if area < 1e-9:  # Avoid division by zero
            return data
        return data / area
    
    raise ValueError(f"Unknown normalization mode: {mode}")

def remove_co2_bands(wavenumbers: np.ndarray, intensities: np.ndarray, target_region: tuple = (2288, 2392),
                      edge_buffer: int = 30, extended_region_factor: float = 2.0,
                      baseline_sample_points: int = 12) -> np.ndarray:
    """
    Removes the atmospheric CO2 absorption bands from an FTIR spectrum.

    This function identifies the CO2 region, samples the baseline on either side,
    and uses Piecewise Cubic Hermite Interpolating Polynomial (PCHIP) to replace
    the artifact region with a smooth baseline.

    Args:
        wavenumbers: The wavenumber axis of the spectrum.
        intensities: The intensity values.
        target_region: The core (min, max) wavenumber range of the CO2 artifact.
        edge_buffer: An additional buffer around the target region to ensure the entire artifact is removed.
        extended_region_factor: Multiplier to define how far out to sample for the baseline.
        baseline_sample_points: The number of points to sample on each side for baseline fitting.

    Returns:
        The intensity array with the CO2 artifact region replaced.
    """
    modified_intensities = intensities.copy()
    lambda1, lambda2 = target_region
    
    # Define the full region to be replaced, including the buffer
    extended_lambda1 = lambda1 - edge_buffer
    extended_lambda2 = lambda2 + edge_buffer
    
    # Define the wider regions from which to sample the baseline
    sampling_lambda1 = lambda1 - (lambda2 - lambda1) * extended_region_factor
    sampling_lambda2 = lambda2 + (lambda2 - lambda1) * extended_region_factor

    # Find array indices for each region
    extended_indices = np.where((wavenumbers >= extended_lambda1) & (wavenumbers <= extended_lambda2))[0]

    if len(extended_indices) == 0:
        return modified_intensities # CO2 region not in this spectrum's range

    before_region_indices = np.where((wavenumbers >= sampling_lambda1) & (wavenumbers < extended_lambda1))[0]
    after_region_indices = np.where((wavenumbers > extended_lambda2) & (wavenumbers <= sampling_lambda2))[0]

    if len(before_region_indices) < 2 or len(after_region_indices) < 2:
        warnings.warn("Not enough data points outside the CO2 region to perform PCHIP interpolation. Skipping CO2 removal.")
        return modified_intensities

    def sample_evenly(indices, num_samples):
        if len(indices) <= num_samples:
            return indices
        step = max(1, len(indices) // num_samples)
        return indices[::step][:num_samples]

    before_samples = sample_evenly(before_region_indices, baseline_sample_points)
    after_samples = sample_evenly(after_region_indices, baseline_sample_points)

    baseline_indices = np.concatenate([before_samples, after_samples])
    baseline_x = wavenumbers[baseline_indices]
    baseline_y = intensities[baseline_indices]

    # PCHIP interpolation requires unique x values
    unique_x, unique_indices = np.unique(baseline_x, return_index=True)
    unique_y = baseline_y[unique_indices]

    # Interpolate over the region to be replaced
    extended_x = wavenumbers[extended_indices]
    baseline_values = pchip_interpolate(unique_x, unique_y, extended_x)

    # Replace the artifact region with the interpolated baseline
    modified_intensities[extended_indices] = baseline_values

    return modified_intensities

def remove_caf2_peak(wavenumbers: np.ndarray, intensities: np.ndarray, 
                     target_region: tuple = (300, 340), # Covers the 321 cm-1 peak
                     edge_buffer: int = 5, 
                     extended_region_factor: float = 1.0,
                     baseline_sample_points: int = 10) -> np.ndarray:
    """
    Removes the Calcium Fluoride (CaF2) substrate peak (approx 321 cm-1) 
    using PCHIP interpolation.
    """
    modified_intensities = intensities.copy()
    lambda1, lambda2 = target_region
    
    # Define the full region to be replaced
    extended_lambda1 = lambda1 - edge_buffer
    extended_lambda2 = lambda2 + edge_buffer
    
    # Define sampling regions (narrower than CO2 as CaF2 is sharper)
    sampling_lambda1 = lambda1 - (lambda2 - lambda1) * extended_region_factor
    sampling_lambda2 = lambda2 + (lambda2 - lambda1) * extended_region_factor

    # Find array indices
    extended_indices = np.where((wavenumbers >= extended_lambda1) & (wavenumbers <= extended_lambda2))[0]

    if len(extended_indices) == 0:
        return modified_intensities

    before_region_indices = np.where((wavenumbers >= sampling_lambda1) & (wavenumbers < extended_lambda1))[0]
    after_region_indices = np.where((wavenumbers > extended_lambda2) & (wavenumbers <= sampling_lambda2))[0]

    if len(before_region_indices) < 2 or len(after_region_indices) < 2:
        return modified_intensities

    # Sample baseline points
    def sample_evenly(indices, num_samples):
        if len(indices) <= num_samples:
            return indices
        step = max(1, len(indices) // num_samples)
        return indices[::step][:num_samples]

    before_samples = sample_evenly(before_region_indices, baseline_sample_points)
    after_samples = sample_evenly(after_region_indices, baseline_sample_points)

    baseline_indices = np.concatenate([before_samples, after_samples])
    baseline_x = wavenumbers[baseline_indices]
    baseline_y = intensities[baseline_indices]

    # Interpolate
    unique_x, unique_indices = np.unique(baseline_x, return_index=True)
    unique_y = baseline_y[unique_indices]
    
    extended_x = wavenumbers[extended_indices]
    baseline_values = pchip_interpolate(unique_x, unique_y, extended_x)

    modified_intensities[extended_indices] = baseline_values

    return modified_intensities