"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script conducts a statistical meta-analysis of divergent spectral peaks identified in FTIR polymer reference data, calculating metrics such as Root Mean Square Deviation (RMSD) and divergence magnitude across specific wavenumber regions. It generates a factual, quantitative report summarising spectral variations between consensus and variant groups to characterize sample heterogeneity without inferring chemical causality.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import pandas as pd
import numpy as np
import os

"""
Analyses divergent peaks from the reference classification to provide
factual summary statistics without over-interpretation.
"""

# Load the divergent peaks data
base_dir = "C:/Users/josep/Documents/plastic-analytics-website/Fourier Transform Infrared Spectroscopy"
divergent_csv = os.path.join(base_dir, "reference_classification_analysis", "divergent_peaks_detailed.csv")
classification_csv = os.path.join(base_dir, "reference_classification_analysis", "polymer_reference_classification_report.csv")

print("="*70)
print("DIVERGENT PEAKS ANALYSIS")
print("="*70)

# Load data
df_peaks = pd.read_csv(divergent_csv)
df_class = pd.read_csv(classification_csv)

print(f"\nTotal divergent peaks identified: {len(df_peaks)}")
print(f"Across {df_peaks['polymer_name'].nunique()} polymer types")

# Calculate mean RMSD from classification report
df_class_divergent = df_class[df_class['divergence_rmsd'] != 'N/A'].copy()
df_class_divergent['divergence_rmsd'] = pd.to_numeric(df_class_divergent['divergence_rmsd'])
mean_rmsd = df_class_divergent['divergence_rmsd'].mean()

print(f"\nMean RMSD between consensus and variant groups: {mean_rmsd:.4f}")
print(f"(calculated from {len(df_class_divergent)} polymers with divergence analysis)")

# Wavenumber distribution
df_peaks['wavenumber'] = pd.to_numeric(df_peaks['wavenumber'])

print("\n" + "="*70)
print("WAVENUMBER DISTRIBUTION")
print("="*70)

# Define spectral regions
regions = {
    'Fingerprint (400-1500 cm⁻¹)': (400, 1500),
    'Functional groups (1500-2000 cm⁻¹)': (1500, 2000),
    'C-H stretch (2000-3000 cm⁻¹)': (2000, 3000),
    'O-H/N-H stretch (3000-4000 cm⁻¹)': (3000, 4000)
}

print("\nDivergent peaks by spectral region:")
for region_name, (low, high) in regions.items():
    count = ((df_peaks['wavenumber'] >= low) & (df_peaks['wavenumber'] < high)).sum()
    pct = (count / len(df_peaks)) * 100
    print(f"  {region_name}: {count} peaks ({pct:.1f}%)")

# Top 10 most common divergent wavenumbers (within ±10 cm⁻¹ bins)
print("\n" + "="*70)
print("MOST FREQUENT DIVERGENT WAVENUMBER REGIONS")
print("="*70)

# Bin wavenumbers into 20 cm⁻¹ bins
bin_width = 20
df_peaks['wavenumber_bin'] = (df_peaks['wavenumber'] // bin_width) * bin_width
bin_counts = df_peaks['wavenumber_bin'].value_counts().head(10)

print("\nTop 10 wavenumber regions (20 cm⁻¹ bins):")
for wn, count in bin_counts.items():
    polymers_in_bin = df_peaks[df_peaks['wavenumber_bin'] == wn]['polymer_name'].unique()
    print(f"  {wn:.0f}-{wn+bin_width:.0f} cm⁻¹: {count} peaks across {len(polymers_in_bin)} polymers")

# Statistics on delta intensity
print("\n" + "="*70)
print("DIVERGENCE MAGNITUDE STATISTICS")
print("="*70)

df_peaks['delta_intensity'] = pd.to_numeric(df_peaks['delta_intensity'])
df_peaks['relative_change_pct'] = pd.to_numeric(df_peaks['relative_change_pct'])

print(f"\nDelta intensity (absolute difference):")
print(f"  Mean: {df_peaks['delta_intensity'].mean():.4f}")
print(f"  Median: {df_peaks['delta_intensity'].median():.4f}")
print(f"  Range: {df_peaks['delta_intensity'].min():.4f} to {df_peaks['delta_intensity'].max():.4f}")

# Count peaks with large divergence
large_divergence = (df_peaks['delta_intensity'] > 0.5).sum()
print(f"\nPeaks with Δintensity > 0.5: {large_divergence} ({large_divergence/len(df_peaks)*100:.1f}%)")

# Per-polymer summary
print("\n" + "="*70)
print("DIVERGENT PEAKS PER POLYMER")
print("="*70)

polymer_peak_counts = df_peaks['polymer_name'].value_counts()
print(f"\nNumber of divergent peaks per polymer:")
print(f"  Mean: {polymer_peak_counts.mean():.1f}")
print(f"  Median: {polymer_peak_counts.median():.0f}")
print(f"  Range: {polymer_peak_counts.min()} to {polymer_peak_counts.max()}")

print("\nPolymers with most divergent peaks:")
for polymer, count in polymer_peak_counts.head(5).items():
    print(f"  {polymer}: {count} peaks")

# Generate factual summary sentence
print("\n" + "="*70)
print("SUGGESTED FACTUAL SUMMARY")
print("="*70)

summary = f"""
Divergence analysis identified {len(df_peaks)} spectral regions with significant 
intensity differences between consensus and variant groups across {df_peaks['polymer_name'].nunique()} 
polymers (mean RMSD = {mean_rmsd:.3f}). Divergent peaks were distributed across 
the fingerprint region ({regions['Fingerprint (400-1500 cm⁻¹)'][0]}-{regions['Fingerprint (400-1500 cm⁻¹)'][1]} cm⁻¹, 
{((df_peaks['wavenumber'] >= regions['Fingerprint (400-1500 cm⁻¹)'][0]) & (df_peaks['wavenumber'] < regions['Fingerprint (400-1500 cm⁻¹)'][1])).sum()/len(df_peaks)*100:.0f}% of peaks), 
functional group region ({regions['Functional groups (1500-2000 cm⁻¹)'][0]}-{regions['Functional groups (1500-2000 cm⁻¹)'][1]} cm⁻¹, 
{((df_peaks['wavenumber'] >= regions['Functional groups (1500-2000 cm⁻¹)'][0]) & (df_peaks['wavenumber'] < regions['Functional groups (1500-2000 cm⁻¹)'][1])).sum()/len(df_peaks)*100:.0f}% of peaks), 
and C-H/O-H stretching regions ({regions['C-H stretch (2000-3000 cm⁻¹)'][0]}-{regions['O-H/N-H stretch (3000-4000 cm⁻¹)'][1]} cm⁻¹, 
{((df_peaks['wavenumber'] >= regions['C-H stretch (2000-3000 cm⁻¹)'][0]) & (df_peaks['wavenumber'] < regions['O-H/N-H stretch (3000-4000 cm⁻¹)'][1])).sum()/len(df_peaks)*100:.0f}% of peaks).
"""

print(summary.strip())

print("\n" + "="*70)
print("NOTES")
print("="*70)
print("\nAnalysis complete.")