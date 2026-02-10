"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script automates the processing of directory-organiSed FTIR polymer spectra by statistically classifying them into high-quality "consensus" and modified "variant" reference groups based on correlation thresholds. It subsequently generates a suite of analytical outputs, including average spectral files, divergence reports, diagnostic plots, and consolidated master libraries to aid in robust spectral library construction.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import os
import glob
import numpy as np
import warnings
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
from matplotlib.pyplot import get_cmap
import json
import csv
from scipy.signal import find_peaks, peak_widths
from datetime import datetime # <-- Import for timestamp

# Suppress warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
# --- --- --- --- --- CORE UTILITY FUNCTIONS --- --- --- --- ---
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
def load_spectrum(filepath: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Load a single two-column spectrum file.
    """
    try:
        data = np.loadtxt(filepath, skiprows=1, comments='#')
        if data.ndim == 1 or data.size == 0:
            print(f"            [Warning] Skipping {filepath}: File is empty.")
            return None, None
        if data.shape[1] >= 2:
            wavenumbers = data[:, 0]
            intensities = data[:, 1]
            if np.isnan(intensities).all() or np.isnan(wavenumbers).all():
                print(f"            [Error] Skipping {filepath}: File loaded as all 'NaN'.")
                return None, None
            return wavenumbers, intensities
        else:
            print(f"            [Warning] Skipping {filepath}: Not enough columns.")
            return None, None
    except Exception as e:
        print(f"            [Error] Could not parse {filepath}: {e}")
        return None, None

def save_spectrum_file(filepath: str, 
                       xData: np.ndarray, 
                       yData: np.ndarray, 
                       header: str = "Wavenumber\tIntensity"):
    """
    Saves a single spectrum (wavenumbers, intensities) to a 2-column text file.
    """
    try:
        data_to_save = np.vstack((xData, yData)).T
        # Use comments='' to ensure the header is written with the hash
        np.savetxt(filepath, 
                   data_to_save, 
                   delimiter='\t', 
                   header=header, 
                   comments='', 
                   fmt=['%.4f', '%.8f'])
    except Exception as e:
        print(f"      [Error] Failed to save spectrum file to {filepath}: {e}")

def calculate_group_statistics(spectra_group: List[Dict]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Calculate average spectrum and standard deviation for a group.
    """
    if not spectra_group:
        return None, None
    try:
        all_intensities = np.vstack([s['data'] for s in spectra_group])
        avg_spectrum = np.mean(all_intensities, axis=0)
        std_spectrum = np.std(all_intensities, axis=0)
        return avg_spectrum, std_spectrum
    except Exception as e:
        print(f"            [Error] calculating group stats: {e}")
        return None, None

def calculate_spectral_stats(wavenumbers: np.ndarray, 
                             intensities: np.ndarray) -> Dict[str, float]:
    """
    Calculates key quality metrics using robust MAD-based SNR.
    """
    stats = {"snr": np.nan, "max_intensity": np.nan,
             "mean_intensity": np.nan, "spectral_variance": np.nan}
    try:
        first_derivative = np.diff(intensities)
        if first_derivative.size == 0:
            raise ValueError("Not enough data points.")
            
        median_of_derivative = np.median(first_derivative)
        mad = np.median(np.abs(first_derivative - median_of_derivative))
        noise_std = mad * 1.4826
        signal_mean = np.mean(intensities)

        if noise_std > 0 and not np.isnan(noise_std):
            stats["snr"] = signal_mean / noise_std
        else:
            stats["snr"] = np.inf if signal_mean > 0 else 0.0

        if intensities.size > 0:
            stats["max_intensity"] = np.max(intensities)
            stats["mean_intensity"] = np.mean(intensities)
            stats["spectral_variance"] = np.var(intensities)
        return stats
    except Exception as e:
        print(f"     [Error] Could not calculate stats: {e}")
        return stats

# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
# --- --- --- --- --- CLUSTERING FUNCTIONS --- --- --- --- ---
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
def initial_quality_grouping(all_spectra: List[Dict], 
                             threshold: float) -> Tuple[List[Dict], List[Dict]]:
    """
    Create initial quality grouping based on pairwise correlations.
    """
    n_spectra = len(all_spectra)
    if n_spectra == 0:
        return [], []
    
    correlation_matrix = np.zeros((n_spectra, n_spectra))
    for i in range(n_spectra):
        for j in range(i, n_spectra):
            if i == j:
                correlation_matrix[i, j] = 1.0
            else:
                with np.errstate(invalid='ignore'):
                    corr = np.corrcoef(all_spectra[i]['data'], all_spectra[j]['data'])[0, 1]
                if np.isnan(corr):
                    corr = 0.0
                correlation_matrix[i, j] = corr
                correlation_matrix[j, i] = corr
    
    avg_correlations = np.nanmean(correlation_matrix, axis=1)
    high_quality_indices = np.where(avg_correlations > threshold)[0]
    low_quality_indices = np.where(avg_correlations <= threshold)[0]
    
    high_quality_spectra = [all_spectra[i] for i in high_quality_indices]
    low_quality_spectra = [all_spectra[i] for i in low_quality_indices]
    
    return high_quality_spectra, low_quality_spectra

def _find_elbow_point(thresholds: np.ndarray, counts: np.ndarray) -> float:
    """
    Finds the elbow of a curve using the point-of-maximum-distance.
    """
    # Normalize data
    norm_x = (thresholds - thresholds[0]) / (thresholds[-1] - thresholds[0])
    norm_y = (counts - counts[0]) / (counts[-1] - counts[0])
    
    p1 = np.array([norm_x[0], norm_y[0]])
    p2 = np.array([norm_x[-1], norm_y[-1]])
    
    distances = []
    for i in range(1, len(thresholds) - 1):
        p0 = np.array([norm_x[i], norm_y[i]])
        distance = np.abs(np.cross(p2 - p1, p1 - p0)) / np.linalg.norm(p2 - p1)
        distances.append(distance)
        
    if not distances:
        return thresholds[0]

    elbow_index = np.argmax(distances) + 1
    return thresholds[elbow_index]

def _run_threshold_sensitivity(all_spectra: List[Dict]) -> float:
    """
    Calculates the optimal correlation threshold using the elbow method.
    """
    n_spectra = len(all_spectra)
    if n_spectra < 3:
        return 0.99
        
    correlation_matrix = np.zeros((n_spectra, n_spectra))
    for i in range(n_spectra):
        for j in range(i, n_spectra):
            if i == j:
                correlation_matrix[i, j] = 1.0
            else:
                with np.errstate(invalid='ignore'):
                    corr = np.corrcoef(all_spectra[i]['data'], all_spectra[j]['data'])[0, 1]
                if np.isnan(corr):
                    corr = 0.0
                correlation_matrix[i, j] = corr
                correlation_matrix[j, i] = corr
    
    avg_correlations = np.nanmean(correlation_matrix, axis=1)
    
    thresholds_to_test = np.linspace(0.4, 0.95, 20)
    low_quality_counts = []
    
    for t in thresholds_to_test:
        count = np.sum(avg_correlations <= t)
        low_quality_counts.append(count)
        
    counts = np.array(low_quality_counts)

    try:
        optimal_threshold = _find_elbow_point(thresholds_to_test, counts)
        return optimal_threshold
    except Exception as e:
        print(f"            [Warning] Could not find elbow point: {e}. Defaulting to 0.77")
        return 0.77

# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
# --- --- --- --- --- DIVERGENCE ANALYSIS --- --- --- --- ---
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
def identify_divergent_peaks(consensus_avg: np.ndarray, 
                             variant_avg: np.ndarray, 
                             xData: np.ndarray,
                             threshold_factor: float = 2.0) -> List[Dict]:
    """
    Find wavenumbers where variant spectra show distinct features
    relative to consensus group.
    """
    
    # Calculate absolute difference
    difference_spectrum = np.abs(variant_avg - consensus_avg)
    
    # Use consensus std as baseline for "significant"
    consensus_noise = np.std(consensus_avg) * threshold_factor
    
    divergent_regions = np.where(difference_spectrum > consensus_noise)[0]
    
    if len(divergent_regions) == 0:
        return []
    
    # Find peaks in the difference spectrum
    peak_indices, properties = find_peaks(
        difference_spectrum, 
        prominence=consensus_noise * 0.5,
        distance=5
    )
    
    divergent_peaks = []
    for idx in peak_indices:
        divergent_peaks.append({
            'wavenumber': float(xData[idx]),
            'delta_intensity': float(difference_spectrum[idx]),
            'consensus_intensity': float(consensus_avg[idx]),
            'variant_intensity': float(variant_avg[idx]),
            'relative_change_pct': float((variant_avg[idx] - consensus_avg[idx]) / 
                                         (consensus_avg[idx] + 1e-10) * 100)
        })
    
    # Sort by magnitude of divergence
    divergent_peaks.sort(key=lambda x: x['delta_intensity'], reverse=True)
    
    return divergent_peaks

def calculate_spectral_divergence_metrics(consensus_avg: np.ndarray,
                                          variant_avg: np.ndarray) -> Dict[str, float]:
    """
    Calculate overall divergence metrics between consensus and variant groups.
    """
    metrics = {}
    
    # Root mean square deviation
    rmsd = np.sqrt(np.mean((consensus_avg - variant_avg) ** 2))
    metrics['rmsd'] = float(rmsd)
    
    # Mean absolute deviation
    mad = np.mean(np.abs(consensus_avg - variant_avg))
    metrics['mean_abs_deviation'] = float(mad)
    
    # Maximum deviation
    metrics['max_deviation'] = float(np.max(np.abs(consensus_avg - variant_avg)))
    
    # Correlation between the two spectra
    with np.errstate(invalid='ignore'):
        corr = np.corrcoef(consensus_avg, variant_avg)[0, 1]
    metrics['inter_group_correlation'] = float(corr if not np.isnan(corr) else 0.0)
    
    # Percentage of spectrum showing significant divergence (>10% relative change)
    rel_diff = np.abs((variant_avg - consensus_avg) / (consensus_avg + 1e-10))
    pct_divergent = np.sum(rel_diff > 0.1) / len(rel_diff) * 100
    metrics['pct_spectrum_divergent'] = float(pct_divergent)
    
    return metrics

def create_three_tier_reference_system(all_spectra: List[Dict], 
                                       xData: np.ndarray,
                                       polymer_name: str,
                                       optimal_threshold: float) -> Dict:
    """
    Creates a three-tier reference library for robust matching:
    1. Consensus Reference (high correlation group)
    2. Variant Reference (low correlation group) 
    3. Complete Reference (all spectra)
    
    Returns detailed statistics and rationale for each tier.
    """
    
    print(f"\n     [Reference System] Creating three-tier system for {polymer_name}...")
    
    references = {
        'polymer_name': polymer_name,
        'total_spectra': len(all_spectra),
        'optimal_threshold': optimal_threshold
    }
    
    # Split into groups
    consensus_group, variant_group = initial_quality_grouping(all_spectra, optimal_threshold)
    
    # --- Tier 1: Consensus (pristine polymer signature) ---
    if consensus_group:
        consensus_avg, consensus_std = calculate_group_statistics(consensus_group)
        consensus_stats = calculate_spectral_stats(xData, consensus_avg)
        
        # Calculate intra-group correlation
        intra_corr = []
        for i, spec1 in enumerate(consensus_group):
            for spec2 in consensus_group[i+1:]:
                corr = np.corrcoef(spec1['data'], spec2['data'])[0, 1]
                if not np.isnan(corr):
                    intra_corr.append(corr)
        
        references['consensus'] = {
            'n_spectra': len(consensus_group),
            'description': 'Consensus reference: Pristine polymer signature with high inter-spectral correlation',
            'avg_spectrum': consensus_avg,
            'std_spectrum': consensus_std,
            'snr': consensus_stats['snr'],
            'mean_intensity': consensus_stats['mean_intensity'],
            'spectral_variance': consensus_stats['spectral_variance'],
            'avg_intra_group_correlation': float(np.mean(intra_corr)) if intra_corr else 1.0,
            'std_intra_group_correlation': float(np.std(intra_corr)) if intra_corr else 0.0,
            'filenames': [s['filename'] for s in consensus_group]
        }
        print(f"            -> Consensus tier: n={len(consensus_group)}, "
              f"avg_corr={references['consensus']['avg_intra_group_correlation']:.4f}")
    else:
        references['consensus'] = None
        print(f"            -> Consensus tier: EMPTY")
    
    # --- Tier 2: Variant (real-world modifications) ---
    if variant_group:
        variant_avg, variant_std = calculate_group_statistics(variant_group)
        variant_stats = calculate_spectral_stats(xData, variant_avg)
        
        # Calculate intra-group correlation
        intra_corr = []
        for i, spec1 in enumerate(variant_group):
            for spec2 in variant_group[i+1:]:
                corr = np.corrcoef(spec1['data'], spec2['data'])[0, 1]
                if not np.isnan(corr):
                    intra_corr.append(corr)
        
        references['variant'] = {
            'n_spectra': len(variant_group),
            'description': 'Variant reference: Modified polymer signatures (additives, degradation, manufacturer variability)',
            'avg_spectrum': variant_avg,
            'std_spectrum': variant_std,
            'snr': variant_stats['snr'],
            'mean_intensity': variant_stats['mean_intensity'],
            'spectral_variance': variant_stats['spectral_variance'],
            'avg_intra_group_correlation': float(np.mean(intra_corr)) if intra_corr else 1.0,
            'std_intra_group_correlation': float(np.std(intra_corr)) if intra_corr else 0.0,
            'filenames': [s['filename'] for s in variant_group]
        }
        print(f"            -> Variant tier: n={len(variant_group)}, "
              f"avg_corr={references['variant']['avg_intra_group_correlation']:.4f}")
        
        # --- Divergence Analysis ---
        if consensus_group:
            divergent_peaks = identify_divergent_peaks(consensus_avg, variant_avg, xData)
            divergence_metrics = calculate_spectral_divergence_metrics(consensus_avg, variant_avg)
            
            references['divergence_analysis'] = {
                'divergent_peaks': divergent_peaks,
                'n_divergent_peaks': len(divergent_peaks),
                'metrics': divergence_metrics
            }
            
            print(f"            -> Divergence: {len(divergent_peaks)} peaks, "
                  f"RMSD={divergence_metrics['rmsd']:.4f}, "
                  f"inter_corr={divergence_metrics['inter_group_correlation']:.4f}")
        else:
            references['divergence_analysis'] = None
    else:
        references['variant'] = None
        references['divergence_analysis'] = None
        print(f"            -> Variant tier: EMPTY")
    
    # --- Tier 3: Complete (maximum coverage) ---
    complete_avg, complete_std = calculate_group_statistics(all_spectra)
    complete_stats = calculate_spectral_stats(xData, complete_avg)
    
    references['complete'] = {
        'n_spectra': len(all_spectra),
        'description': 'Complete reference: Full spectral envelope including all variations',
        'avg_spectrum': complete_avg,
        'std_spectrum': complete_std,
        'snr': complete_stats['snr'],
        'mean_intensity': complete_stats['mean_intensity'],
        'spectral_variance': complete_stats['spectral_variance']
    }
    print(f"Complete tier: n={len(all_spectra)}")
    
    # --- Classification Rationale ---
    rationale = _generate_classification_rationale(references)
    references['classification_rationale'] = rationale
    
    return references

def _generate_classification_rationale(references: Dict) -> str:
    """
    Generate human-readable rationale for why this polymer was classified
    into its particular tier structure.
    """
    rationale_parts = []
    
    n_total = references['total_spectra']
    threshold = references['optimal_threshold']
    
    rationale_parts.append(f"Total of {n_total} spectra analyzed with optimal correlation threshold of {threshold:.3f}.")
    
    if references['consensus'] and references['variant']:
        n_cons = references['consensus']['n_spectra']
        n_var = references['variant']['n_spectra']
        pct_cons = (n_cons / n_total) * 100
        pct_var = (n_var / n_total) * 100
        
        rationale_parts.append(
            f"Spectra split into consensus group (n={n_cons}, {pct_cons:.1f}%) with high inter-spectral "
            f"correlation (avg={references['consensus']['avg_intra_group_correlation']:.3f}) representing "
            f"pristine polymer signatures, and variant group (n={n_var}, {pct_var:.1f}%) with lower correlation "
            f"(avg={references['variant']['avg_intra_group_correlation']:.3f}) likely representing real-world "
            f"modifications."
        )
        
        if references['divergence_analysis']:
            n_peaks = references['divergence_analysis']['n_divergent_peaks']
            rmsd = references['divergence_analysis']['metrics']['rmsd']
            inter_corr = references['divergence_analysis']['metrics']['inter_group_correlation']
            
            rationale_parts.append(
                f"Divergence analysis identified {n_peaks} spectral regions with significant differences "
                f"between groups (RMSD={rmsd:.4f}, inter-group correlation={inter_corr:.3f}), suggesting "
                f"presence of additives, degradation products, or formulation variants in the variant group."
            )
            
    elif references['consensus'] and not references['variant']:
        rationale_parts.append(
            f"All {n_total} spectra show high inter-spectral correlation (>{threshold:.3f}), indicating "
            f"homogeneous sample set with minimal variation. No variant group identified - all spectra "
            f"represent pristine polymer signatures."
        )
        
    elif references['variant'] and not references['consensus']:
        rationale_parts.append(
            f"All {n_total} spectra show high inter-spectral variability, with no clear consensus group. "
            f"This suggests the reference library contains primarily modified or degraded samples, which "
            f"may be valuable for matching environmental microplastics."
        )
    
    return " ".join(rationale_parts)

def save_reference_classification_report(all_reference_systems: List[Dict], 
                                         output_dir: str):
    """
    Save comprehensive CSV report of all polymer reference classifications.
    """
    print("\n=== Saving Reference Classification Report ===")
    
    csv_path = os.path.join(output_dir, "polymer_reference_classification_report.csv")
    
    rows = []
    for ref_sys in all_reference_systems:
        polymer = ref_sys['polymer_name']
        
        # Basic info
        row = {
            'polymer_name': polymer,
            'total_spectra': ref_sys['total_spectra'],
            'optimal_threshold': f"{ref_sys['optimal_threshold']:.4f}",
            'classification_rationale': ref_sys['classification_rationale']
        }
        
        # Consensus tier
        if ref_sys['consensus']:
            cons = ref_sys['consensus']
            row.update({
                'consensus_n': cons['n_spectra'],
                'consensus_pct': f"{(cons['n_spectra']/ref_sys['total_spectra']*100):.1f}",
                'consensus_snr': f"{cons['snr']:.2f}",
                'consensus_avg_corr': f"{cons['avg_intra_group_correlation']:.4f}",
                'consensus_std_corr': f"{cons['std_intra_group_correlation']:.4f}",
                'consensus_mean_intensity': f"{cons['mean_intensity']:.4f}",
                'consensus_spectral_variance': f"{cons['spectral_variance']:.4f}"
            })
        else:
            row.update({
                'consensus_n': 0,
                'consensus_pct': '0.0',
                'consensus_snr': 'N/A',
                'consensus_avg_corr': 'N/A',
                'consensus_std_corr': 'N/A',
                'consensus_mean_intensity': 'N/A',
                'consensus_spectral_variance': 'N/A'
            })
        
        # Variant tier
        if ref_sys['variant']:
            var = ref_sys['variant']
            row.update({
                'variant_n': var['n_spectra'],
                'variant_pct': f"{(var['n_spectra']/ref_sys['total_spectra']*100):.1f}",
                'variant_snr': f"{var['snr']:.2f}",
                'variant_avg_corr': f"{var['avg_intra_group_correlation']:.4f}",
                'variant_std_corr': f"{var['std_intra_group_correlation']:.4f}",
                'variant_mean_intensity': f"{var['mean_intensity']:.4f}",
                'variant_spectral_variance': f"{var['spectral_variance']:.4f}"
            })
        else:
            row.update({
                'variant_n': 0,
                'variant_pct': '0.0',
                'variant_snr': 'N/A',
                'variant_avg_corr': 'N/A',
                'variant_std_corr': 'N/A',
                'variant_mean_intensity': 'N/A',
                'variant_spectral_variance': 'N/A'
            })
        
        # Divergence analysis
        if ref_sys['divergence_analysis']:
            div = ref_sys['divergence_analysis']
            row.update({
                'n_divergent_peaks': div['n_divergent_peaks'],
                'divergence_rmsd': f"{div['metrics']['rmsd']:.4f}",
                'divergence_mean_abs_dev': f"{div['metrics']['mean_abs_deviation']:.4f}",
                'divergence_max_dev': f"{div['metrics']['max_deviation']:.4f}",
                'inter_group_correlation': f"{div['metrics']['inter_group_correlation']:.4f}",
                'pct_spectrum_divergent': f"{div['metrics']['pct_spectrum_divergent']:.2f}"
            })
            
            # Top 3 divergent peaks
            top_peaks = div['divergent_peaks'][:3]
            for i, peak in enumerate(top_peaks, 1):
                row[f'divergent_peak{i}_wavenumber'] = f"{peak['wavenumber']:.1f}"
                row[f'divergent_peak{i}_delta'] = f"{peak['delta_intensity']:.4f}"
                row[f'divergent_peak{i}_rel_change_pct'] = f"{peak['relative_change_pct']:.1f}"
        else:
            row.update({
                'n_divergent_peaks': 0,
                'divergence_rmsd': 'N/A',
                'divergence_mean_abs_dev': 'N/A',
                'divergence_max_dev': 'N/A',
                'inter_group_correlation': 'N/A',
                'pct_spectrum_divergent': 'N/A'
            })
            for i in range(1, 4):
                row[f'divergent_peak{i}_wavenumber'] = 'N/A'
                row[f'divergent_peak{i}_delta'] = 'N/A'
                row[f'divergent_peak{i}_rel_change_pct'] = 'N/A'
        
        rows.append(row)
    
    # Create DataFrame and save
    df = pd.DataFrame(rows)
    
    # Define column order
    col_order = [
        'polymer_name', 'total_spectra', 'optimal_threshold',
        'consensus_n', 'consensus_pct', 'consensus_snr', 'consensus_avg_corr', 'consensus_std_corr',
        'consensus_mean_intensity', 'consensus_spectral_variance',
        'variant_n', 'variant_pct', 'variant_snr', 'variant_avg_corr', 'variant_std_corr',
        'variant_mean_intensity', 'variant_spectral_variance',
        'n_divergent_peaks', 'divergence_rmsd', 'divergence_mean_abs_dev', 'divergence_max_dev',
        'inter_group_correlation', 'pct_spectrum_divergent',
        'divergent_peak1_wavenumber', 'divergent_peak1_delta', 'divergent_peak1_rel_change_pct',
        'divergent_peak2_wavenumber', 'divergent_peak2_delta', 'divergent_peak2_rel_change_pct',
        'divergent_peak3_wavenumber', 'divergent_peak3_delta', 'divergent_peak3_rel_change_pct',
        'classification_rationale'
    ]
    
    # Ensure only columns that exist are used (handles case where no peaks are found)
    df_col_order = [col for col in col_order if col in df.columns]
    df = df[df_col_order]
    df.to_csv(csv_path, index=False)
    
    print(f"\n✓ Saved classification report to: {csv_path}")
    print(f"  Total polymer groups classified: {len(all_reference_systems)}")
    
    # Print summary statistics
    n_with_both = sum(1 for r in all_reference_systems if r['consensus'] and r['variant'])
    n_consensus_only = sum(1 for r in all_reference_systems if r['consensus'] and not r['variant'])
    n_variant_only = sum(1 for r in all_reference_systems if r['variant'] and not r['consensus'])
    
    print(f"\n  Classification Summary:")
    print(f"    - Groups with both tiers: {n_with_both}")
    print(f"    - Consensus only: {n_consensus_only}")
    print(f"    - Variant only: {n_variant_only}")

def save_divergent_peaks_detailed_report(all_reference_systems: List[Dict],
                                         output_dir: str):
    """
    Save detailed report of all divergent peaks across all polymers.
    """
    print("\n=== Saving Divergent Peaks Detailed Report ===")
    
    csv_path = os.path.join(output_dir, "divergent_peaks_detailed.csv")
    
    rows = []
    for ref_sys in all_reference_systems:
        if ref_sys['divergence_analysis'] and ref_sys['divergence_analysis']['divergent_peaks']:
            polymer = ref_sys['polymer_name']
            for peak in ref_sys['divergence_analysis']['divergent_peaks']:
                rows.append({
                    'polymer_name': polymer,
                    'wavenumber': f"{peak['wavenumber']:.2f}",
                    'delta_intensity': f"{peak['delta_intensity']:.4f}",
                    'consensus_intensity': f"{peak['consensus_intensity']:.4f}",
                    'variant_intensity': f"{peak['variant_intensity']:.4f}",
                    'relative_change_pct': f"{peak['relative_change_pct']:.2f}"
                })
    
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)
        print(f"✓ Saved {len(rows)} divergent peaks to: {csv_path}")
    else:
        print("  No divergent peaks found across all polymer groups.")

def plot_three_tier_comparison(ref_system: Dict, 
                             xData: np.ndarray,
                             output_dir: str):
    """
    Plot comparison of consensus, variant, and complete reference spectra.
    """
    polymer = ref_system['polymer_name']
    print(f"\n     [Plotting] Three-tier comparison for {polymer}...")
    
    plt.figure(figsize=(14, 8))
    
    # Plot complete (background)
    if ref_system['complete']:
        plt.plot(xData, ref_system['complete']['avg_spectrum'], 
                 label=f"Complete Reference (n={ref_system['complete']['n_spectra']})",
                 color='gray', linewidth=1.5, alpha=0.5, linestyle='--')
    
    # Plot consensus
    if ref_system['consensus']:
        plt.plot(xData, ref_system['consensus']['avg_spectrum'],
                 label=f"Consensus Reference (n={ref_system['consensus']['n_spectra']})",
                 color='blue', linewidth=2)
    
    # Plot variant
    if ref_system['variant']:
        plt.plot(xData, ref_system['variant']['avg_spectrum'],
                 label=f"Variant Reference (n={ref_system['variant']['n_spectra']})",
                 color='red', linewidth=1.5)
    
    plt.xlabel('Wavenumber (cm⁻¹)', fontsize=12)
    plt.ylabel('Normalized Intensity', fontsize=12)
    plt.title(f'Three-Tier Reference System: {polymer}', fontsize=16)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.gca().invert_xaxis()
    plt.xlim(max(xData), min(xData))
    
    filename = os.path.join(output_dir, f"three_tier_{polymer}.png")
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")

def plot_divergence_analysis(ref_system: Dict,
                             xData: np.ndarray,
                             output_dir: str):
    """
    Plot detailed divergence analysis between consensus and variant groups.
    """
    if not ref_system['divergence_analysis']:
        return
    
    polymer = ref_system['polymer_name']
    print(f"\n     [Plotting] Divergence analysis for {polymer}...")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    consensus_avg = ref_system['consensus']['avg_spectrum']
    variant_avg = ref_system['variant']['avg_spectrum']
    difference = variant_avg - consensus_avg
    
    # Top panel: Consensus vs Variant
    ax1.plot(xData, consensus_avg, label='Consensus Average', color='blue', linewidth=2)
    ax1.plot(xData, variant_avg, label='Variant Average', color='red', linewidth=2)
    ax1.set_ylabel('Normalized Intensity', fontsize=11)
    ax1.set_title(f'Spectral Divergence Analysis: {polymer}', fontsize=14)
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Bottom panel: Difference spectrum with peak annotations
    ax2.plot(xData, difference, label='Difference (Variant - Consensus)', 
             color='purple', linewidth=1.5)
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    # Annotate divergent peaks
    divergent_peaks = ref_system['divergence_analysis']['divergent_peaks']
    for i, peak in enumerate(divergent_peaks[:5]): 
        wn = peak['wavenumber']
        # Find corresponding y value
        idx = np.argmin(np.abs(xData - wn))
        y_val = difference[idx]
        
        ax2.annotate(f"{wn:.0f} cm⁻¹",
                     xy=(wn, y_val),
                     xytext=(wn, y_val + 0.05 * (np.max(difference) - np.min(difference))),
                     fontsize=8, ha='center',
                     arrowprops=dict(facecolor='black', shrink=0.05, width=0.5, headwidth=3))
    
    ax2.set_xlabel('Wavenumber (cm⁻¹)', fontsize=11)
    ax2.set_ylabel('Intensity Difference', fontsize=11)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    ax2.invert_xaxis()
    ax2.set_xlim(max(xData), min(xData))
    
    plt.tight_layout()
    filename = os.path.join(output_dir, f"divergence_{polymer}.png")
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")


def main():
    """
    Main function to classify polymer reference spectra into three-tier system
    with comprehensive statistical analysis and rationale generation.
    """
    
    # --- --- --- USER SETTINGS --- --- ---
    base_dir = "C:/Users/josep/Documents/plastic-analytics-website/Fourier Transform Infrared Spectroscopy"
    
    # Output directories
    classification_report_dir = os.path.join(base_dir, "reference_classification_analysis")
    classification_plots_dir = os.path.join(classification_report_dir, "plots")
    library_output_dir = os.path.join(base_dir, "plasticSpectra") 
    
    os.makedirs(classification_report_dir, exist_ok=True)
    os.makedirs(classification_plots_dir, exist_ok=True)
    os.makedirs(library_output_dir, exist_ok=True) 
    # --- --- --- --- --- --- --- --- --- ---
    
    if not os.path.exists(base_dir):
        print(f"[Error] Base directory not found: {base_dir}")
        return

    try:
        polymer_dirs = [
            d for d in os.listdir(base_dir) 
            if os.path.isdir(os.path.join(base_dir, d))
        ]
        # Exclude output directories
        polymer_dirs = [d for d in polymer_dirs if d not in 
                        ['spectral_plots', 'spectral_analysis_report', 
                         'reference_classification_analysis', 'plots',
                         'plasticSpectra']] 
    except Exception as e:
        print(f"[Error] Could not read directories in {base_dir}: {e}")
        return

    if not polymer_dirs:
        print(f"No polymer subdirectories found in {base_dir}.")
        return

    print(f"\n{'='*70}")
    print(f"FTIR POLYMER REFERENCE CLASSIFICATION SYSTEM")
    print(f"{'='*70}")
    print(f"Found {len(polymer_dirs)} polymer directories.")
    print(f"Reports directory: {classification_report_dir}")
    print(f"Library directory: {library_output_dir}\n") 
    
    all_reference_systems = []
    
    # --- Dictionaries to hold data for master libraries ---
    master_libraries = {"ATR": [], "Transmission": [], "Reflectance": []}
    master_wavenumbers = {"ATR": None, "Transmission": None, "Reflectance": None}
    
    # --- MAIN PROCESSING LOOP ---
    for polymer_name in polymer_dirs:
        polymer_dir_path = os.path.join(base_dir, polymer_name)
        
        # Process measurement type variants
        sub_dirs_to_process = [
            ("ATR", "ATR"), 
            ("Transmission", "Transmission"), 
            ("Transmi", "Transmission"),
            ("Reflectance", "Reflectance") 

        ]
        processed_labels_in_dir = set()

        for sub_dir_folder, sub_dir_label in sub_dirs_to_process:
            if sub_dir_label in processed_labels_in_dir:
                continue

            measurement_dir_path = os.path.join(polymer_dir_path, sub_dir_folder) 
            
            if os.path.isdir(measurement_dir_path): 
                processed_labels_in_dir.add(sub_dir_label)
                # Use the base polymer name for file naming
                polymer_base_name = polymer_name
                processing_name = f"{polymer_name}_{sub_dir_label}"
                
                print(f"\n{'─'*70}")
                print(f"Processing: {processing_name}")
                print(f"  (Source: {measurement_dir_path})")
                print(f"{'─'*70}")
                
                # Load spectra
                file_paths = glob.glob(os.path.join(measurement_dir_path, "*.txt"))
                
                # Filter out all average/quality files
                spectrum_files = [f for f in file_paths 
                                  if not os.path.basename(f).lower().startswith('average') and
                                     not os.path.basename(f).lower().startswith('high_') and
                                     not os.path.basename(f).lower().startswith('low_')]
                
                print(f"  Found {len(spectrum_files)} spectrum files.")
                
                if len(spectrum_files) < 2:
                    print(f"  [Skip] Insufficient spectra for classification.")
                    continue
                
                all_spectra = []
                xData = None
                for f_path in spectrum_files:
                    wavenumbers, intensities = load_spectrum(f_path)
                    if wavenumbers is not None:
                        all_spectra.append({
                            'filename': os.path.basename(f_path),
                            'data': intensities,
                            'xData': wavenumbers
                        })
                        if xData is None:
                            xData = wavenumbers
                
                if not all_spectra or xData is None:
                    print(f"  [Skip] No valid spectra loaded.")
                    continue
                
                print(f"  Loaded {len(all_spectra)} valid spectra.")
                
                # Determine optimal threshold
                if len(all_spectra) < 3:
                    optimal_threshold = 0.99
                    print(f"  Using default threshold: {optimal_threshold}")
                else:
                    optimal_threshold = _run_threshold_sensitivity(all_spectra)
                    print(f"  Optimal threshold: {optimal_threshold:.4f}")
                
                # Create three-tier reference system
                ref_system = create_three_tier_reference_system(
                    all_spectra, xData, processing_name, optimal_threshold
                )
                
                ref_system['xData'] = xData # Store for plotting
                all_reference_systems.append(ref_system)
                
                # Generate plots
                plot_three_tier_comparison(ref_system, xData, classification_plots_dir)
                
                if ref_system['divergence_analysis']:
                    plot_divergence_analysis(ref_system, xData, classification_plots_dir)
                
                print(f"  ✓ Classification complete for {processing_name}")
                
                # --- --- --- SAVE AVERAGE SPECTRA --- --- ---
                print(f"    [Saving] Saving average spectra for {processing_name}...")
                
                # Save Consensus / High Quality
                if ref_system['consensus']:
                    save_path = os.path.join(measurement_dir_path, "average_high_quality.txt") 
                    save_spectrum_file(save_path, xData, ref_system['consensus']['avg_spectrum'])
                    # Add to master library
                    name = f"{polymer_base_name}_high"
                    master_libraries[sub_dir_label].append((name, ref_system['consensus']['avg_spectrum']))
                    if master_wavenumbers[sub_dir_label] is None:
                        master_wavenumbers[sub_dir_label] = xData

                # Save Variant / Low Quality
                if ref_system['variant']:
                    save_path = os.path.join(measurement_dir_path, "average_low_quality.txt") 
                    save_spectrum_file(save_path, xData, ref_system['variant']['avg_spectrum'])
                    # Add to master library
                    name = f"{polymer_base_name}_low"
                    master_libraries[sub_dir_label].append((name, ref_system['variant']['avg_spectrum']))
                    if master_wavenumbers[sub_dir_label] is None:
                        master_wavenumbers[sub_dir_label] = xData
                
                # Save Complete / Average
                if ref_system['complete']:
                    save_path = os.path.join(measurement_dir_path, "averageSpectrum.txt") 
                    save_spectrum_file(save_path, xData, ref_system['complete']['avg_spectrum'])
                    # Add to master library
                    name = f"{polymer_base_name}_average"
                    master_libraries[sub_dir_label].append((name, ref_system['complete']['avg_spectrum']))
                    if master_wavenumbers[sub_dir_label] is None:
                        master_wavenumbers[sub_dir_label] = xData
                
                print(f"    ✓ Spectra saved to {measurement_dir_path}")

    
    # --- POST-PROCESSING REPORTING ---
    print(f"\n{'='*70}")
    print(f"GENERATING COMPREHENSIVE REPORTS")
    print(f"{'='*70}")
    
    if all_reference_systems:
        save_reference_classification_report(all_reference_systems, 
                                             classification_report_dir)
        save_divergent_peaks_detailed_report(all_reference_systems,
                                             classification_report_dir)
        
        # --- --- --- SAVE MASTER SPECTRAL LIBRARIES --- --- ---
        print(f"\n{'='*70}")
        print(f"GENERATING MASTER SPECTRAL LIBRARIES")
        print(f"{'='*70}")
        
        today_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        for measurement_type, spectra_list in master_libraries.items():
            if not spectra_list:
                print(f"  No spectra found for {measurement_type} library. Skipping.")
                continue
            
            wavenumbers = master_wavenumbers[measurement_type]
            if wavenumbers is None:
                print(f"  [Error] Wavenumbers not set for {measurement_type} library. Skipping.")
                continue
                
            output_path = os.path.join(library_output_dir, f"{measurement_type}_spectral_library.txt")
            print(f"  Saving {measurement_type} library ({len(spectra_list)} entries) to {output_path}...")
            
            try:
                # UPDATED: Write in column-wise format
                with open(output_path, 'w', newline='') as f:
                    # --- Write comments ---
                    f.write(f"# Master spectral library created on: {today_str}\n")
                    f.write(f"# Format: Column-wise spectra. First column is Wavenumber.\n")
                    
                    # --- Create header ---
                    header_cols = ["Wavenumber"]
                    for name, _ in spectra_list:
                        header_cols.append(name)
                    f.write("\t".join(header_cols) + "\n")
                    
                    # --- Prepare data columns ---
                    all_cols = [wavenumbers]
                    for name, intensities in spectra_list:
                         if len(intensities) != len(wavenumbers):
                             print(f"    [Warning] Skipping {name}: intensity length ({len(intensities)})"
                                   f" does not match wavenumber length ({len(wavenumbers)}).")
                             # Add a column of zeros as a placeholder
                             all_cols.append(np.zeros_like(wavenumbers)) 
                         else:
                             all_cols.append(intensities)
                    
                    # --- Transpose and save ---
                    # vstack stacks them as rows, .T transposes to columns
                    data_to_save = np.vstack(all_cols).T
                    
                    # Save row by row
                    for row in data_to_save:
                        f.write("\t".join(f"{val:.8f}" for val in row) + "\n")

                print(f"  ✓ Saved master spectral library: {output_path}")
            except Exception as e:
                print(f"  [Error] Failed to save master library {output_path}: {e}")
        
        # Summary statistics
        print(f"\n{'='*70}")
        print(f"SUMMARY STATISTICS")
        print(f"{'='*70}")
        
        total_spectra = sum(r['total_spectra'] for r in all_reference_systems)
        total_consensus = sum(r['consensus']['n_spectra'] for r in all_reference_systems 
                              if r['consensus'])
        total_variant = sum(r['variant']['n_spectra'] for r in all_reference_systems 
                            if r['variant'])
        
        print(f"  Total polymer groups classified: {len(all_reference_systems)}")
        print(f"  Total spectra processed: {total_spectra}")
        if total_spectra > 0:
            print(f"  Total in consensus groups: {total_consensus} ({total_consensus/total_spectra*100:.1f}%)")
            print(f"  Total in variant groups: {total_variant} ({total_variant/total_spectra*100:.1f}%)")
        
        avg_threshold = np.mean([r['optimal_threshold'] for r in all_reference_systems])
        print(f"  Average optimal threshold: {avg_threshold:.4f}")
        
        n_with_divergence = sum(1 for r in all_reference_systems 
                                if r['divergence_analysis'] is not None)
        print(f"  Groups with divergence analysis: {n_with_divergence}") 
        
        print(f"\n{'='*70}")
        print(f"CLASSIFICATION COMPLETE")
        print(f"{'='*70}")
        print(f"Reports saved to: {classification_report_dir}")
        print(f"Plots saved to: {classification_plots_dir}")
        print(f"Libraries saved to: {library_output_dir}") 
    else:
        print("\n[Error] No reference systems were created.")

if __name__ == "__main__":
    main()