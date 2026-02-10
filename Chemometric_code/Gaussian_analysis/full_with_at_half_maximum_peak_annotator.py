"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)
Description: This script automates the detection and characterization of spectral peaks by calculating Full Width at Half Maximum (FWHM) and cross-referencing features against a reference bond library to identify chemical signatures. It generates comprehensive analytical outputs for each compound, including high-resolution annotated plots, detailed CSV datasets, and text-based summary reports.
License & Usage: This project is licensed under the GNU General Public License v3.0 (GPLv3) and operates on an Open Core software development model.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
import os

def calculate_fwhm(x, y, peak_idx):
    """
    Calculate FWHM for a peak at given index.
    
    Parameters:
    - x: array of x values (wavenumbers)
    - y: array of y values (absorbance/intensity)
    - peak_idx: index of the peak maximum
    
    Returns:
    - fwhm: Full Width at Half Maximum
    - start: x value at left half maximum
    - end: x value at right half maximum
    """
    peak_height = y[peak_idx]
    half_max = peak_height / 2
    
    # Find left half-maximum point
    left_idx = peak_idx
    while left_idx > 0 and y[left_idx] > half_max:
        left_idx -= 1
    
    # Interpolate for precise left crossing
    if left_idx < peak_idx and left_idx >= 0:
        if y[left_idx] != y[left_idx + 1]:
            x_left = np.interp(half_max, [y[left_idx], y[left_idx + 1]], 
                              [x[left_idx], x[left_idx + 1]])
        else:
            x_left = x[left_idx]
    else:
        x_left = x[left_idx] if left_idx >= 0 else x[0]
    
    # Find right half-maximum point
    right_idx = peak_idx
    while right_idx < len(y) - 1 and y[right_idx] > half_max:
        right_idx += 1
    
    # Interpolate for precise right crossing
    if right_idx > peak_idx and right_idx < len(y):
        if y[right_idx - 1] != y[right_idx]:
            x_right = np.interp(half_max, [y[right_idx - 1], y[right_idx]], 
                               [x[right_idx - 1], x[right_idx]])
        else:
            x_right = x[right_idx]
    else:
        x_right = x[right_idx] if right_idx < len(y) else x[-1]
    
    fwhm = abs(x_right - x_left)
    
    return fwhm, x_left, x_right

def plot_compound_peaks(wavenumbers, spectrum, peaks, peak_info, compound_name, output_dir='plots'):
    """
    Create a detailed plot showing the spectrum with labeled peaks.
    
    Parameters:
    - wavenumbers: x-axis values
    - spectrum: y-axis values
    - peaks: indices of detected peaks
    - peak_info: list of dictionaries with peak information
    - compound_name: name of the compound
    - output_dir: directory to save plots
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create figure with good size
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot the spectrum
    ax.plot(wavenumbers, spectrum, 'b-', linewidth=1.5, label='Spectrum')
    
    # Plot each peak with annotations
    for i, (peak_idx, info) in enumerate(zip(peaks, peak_info)):
        peak_center = wavenumbers[peak_idx]
        peak_height = spectrum[peak_idx]
        fwhm = info['FWHM']
        peak_start = info['Peak Start']
        peak_end = info['Peak End']
        bond_type = info['Bond Type']
        
        # Mark peak center
        ax.plot(peak_center, peak_height, 'ro', markersize=8)
        
        # Draw FWHM line
        half_max = peak_height / 2
        ax.hlines(half_max, peak_start, peak_end, colors='green', 
                 linestyles='dashed', linewidth=2, alpha=0.7)
        
        # Mark FWHM boundaries
        ax.vlines([peak_start, peak_end], 0, half_max, colors='orange', 
                 linestyles='dotted', linewidth=1.5, alpha=0.7)
        
        # Add annotation with peak info
        label_text = f"{peak_center:.1f} cm⁻¹\nFWHM: {fwhm:.1f}"
        if bond_type != "Unknown":
            label_text += f"\n{bond_type}"
        
        # Alternate annotation positions to avoid overlap
        y_offset = peak_height * 0.15 if i % 2 == 0 else peak_height * 0.25
        ax.annotate(label_text, 
                   xy=(peak_center, peak_height),
                   xytext=(peak_center, peak_height + y_offset),
                   ha='center', fontsize=8,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', 
                                 color='red', lw=1.5))
    
    # Formatting
    ax.set_xlabel('Wavenumber (cm⁻¹)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Absorbance/Intensity', fontsize=12, fontweight='bold')
    ax.set_title(f'Peak Analysis: {compound_name}\n({len(peaks)} peaks detected)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.invert_xaxis()  # IR spectra convention
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='b', linewidth=1.5, label='Spectrum'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='r', 
               markersize=8, label='Peak Center'),
        Line2D([0], [0], color='green', linewidth=2, linestyle='--', label='FWHM'),
        Line2D([0], [0], color='orange', linewidth=1.5, linestyle=':', label='FWHM Boundaries')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    safe_filename = compound_name.replace('/', '_').replace(' ', '_').replace(',', '')
    output_path = os.path.join(output_dir, f'{safe_filename}_peaks.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Plot saved: {output_path}")

def analyze_peaks(df, reference_df, prominence_threshold=0.001, height_threshold=0.001, 
                 create_plots=True, plot_dir='plots'):
    """
    Analyze peaks for each compound in the spectral data.
    
    Parameters:
    - df: DataFrame with spectral data (first column = wavenumbers)
    - reference_df: DataFrame with reference peak centers
    - prominence_threshold: minimum prominence for peak detection
    - height_threshold: minimum height for peak detection
    - create_plots: whether to create visualization plots
    - plot_dir: directory to save plots
    
    Returns:
    - results_df: DataFrame with peak analysis results
    """
    results = []
    
    # Get wavenumber column
    wavenumbers = df.iloc[:, 0].values
    
    # Process each compound (skip first column which is wavenumbers)
    for col in df.columns[1:]:
        print(f"Processing: {col}")
        
        # Get spectral data for this compound
        spectrum = df[col].values
        
        # Find peaks automatically
        peaks, properties = find_peaks(spectrum, 
                                      prominence=prominence_threshold,
                                      height=height_threshold)
        
        if len(peaks) == 0:
            print(f"  No peaks found for {col}")
            continue
        
        print(f"  Found {len(peaks)} peaks")
        
        # Store peak info for plotting
        peak_info_list = []
        
        # For each detected peak, calculate properties
        for peak_idx in peaks:
            peak_center = wavenumbers[peak_idx]
            peak_intensity = spectrum[peak_idx]
            
            # Calculate FWHM and boundaries
            fwhm, peak_start, peak_end = calculate_fwhm(wavenumbers, spectrum, peak_idx)
            
            # Try to match with reference if available
            bond_type = "Unknown"
            if col in reference_df['Polymer Name'].values:
                ref_peaks = reference_df[reference_df['Polymer Name'] == col]['Peak Centre'].values
                # Find closest reference peak
                if len(ref_peaks) > 0:
                    closest_idx = np.argmin(np.abs(ref_peaks - peak_center))
                    if abs(ref_peaks[closest_idx] - peak_center) < 50:  # within 50 cm-1
                        bond_type = reference_df[reference_df['Polymer Name'] == col].iloc[closest_idx]['Bond Type']
            
            peak_info = {
                'Polymer Name': col,
                'Bond Type': bond_type,
                'Peak Start': round(peak_start, 2),
                'Peak Centre': round(peak_center, 2),
                'Peak End': round(peak_end, 2),
                'FWHM': round(fwhm, 2),
                'Peak Intensity': round(peak_intensity, 6)
            }
            
            results.append(peak_info)
            peak_info_list.append(peak_info)
        
        # Create plot for this compound
        if create_plots and len(peaks) > 0:
            plot_compound_peaks(wavenumbers, spectrum, peaks, peak_info_list, 
                              col, output_dir=plot_dir)
    
    results_df = pd.DataFrame(results)
    return results_df
# Main execution
if __name__ == "__main__":
    # Load reference data
    print("Loading reference data...")
    reference_df = pd.read_csv('gaussian_analysis/raman/raman_reference_library.csv', sep='\t')
    
    # Load spectral data
    print("Loading spectral data...")
    spectral_df = pd.read_csv('gaussian_analysis/raman/785_plastic_library.txt', sep='\t')
    
    # Analyze peaks and create plots
    print("\nAnalyzing peaks and creating plots...")
    results = analyze_peaks(spectral_df, reference_df, 
                           prominence_threshold=0.09, 
                           height_threshold=0.09,
                           create_plots=True,
                           plot_dir='gaussian_analysis/raman/plots')
    
    # Save results as CSV
    output_file = 'peak_analysis_results.csv'
    results.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")
    
    # Save annotated peaks to text file
    annotated_output = 'gaussian_analysis/raman/annotated_peaks.txt'
    os.makedirs(os.path.dirname(annotated_output), exist_ok=True)
    
    with open(annotated_output, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PEAK ANALYSIS RESULTS - ANNOTATED PEAKS\n")
        f.write("=" * 80 + "\n\n")
        
        # Group by polymer name
        for polymer in results['Polymer Name'].unique():
            polymer_results = results[results['Polymer Name'] == polymer]
            
            f.write(f"\n{'='*80}\n")
            f.write(f"Polymer: {polymer}\n")
            f.write(f"Total Peaks: {len(polymer_results)}\n")
            f.write(f"{'='*80}\n\n")
            
            f.write(f"{'Bond Type':<40} {'Peak Start':<12} {'Peak Centre':<12} {'Peak End':<12} {'FWHM':<10}\n")
            f.write("-" * 80 + "\n")
            
            for _, row in polymer_results.iterrows():
                f.write(f"{row['Bond Type']:<40} {row['Peak Start']:<12.2f} {row['Peak Centre']:<12.2f} {row['Peak End']:<12.2f} {row['FWHM']:<10.2f}\n")
            
            f.write("\n")
    
    print(f"Annotated peaks saved to: {annotated_output}")
    
    # Display summary
    print(f"\nSummary:")
    print(f"  Total peaks found: {len(results)}")
    print(f"  Compounds analyzed: {results['Polymer Name'].nunique()}")
    print(f"  Plots saved in: gaussian_analysis/raman/plots/")
    print("\nSample results:")
    print(results.head(10))
    
    # Optional: Print compound-specific summary
    print("\nPeaks per compound:")
    for polymer in results['Polymer Name'].unique():
        polymer_results = results[results['Polymer Name'] == polymer]
        print(f"  {polymer}: {len(polymer_results)} peaks")