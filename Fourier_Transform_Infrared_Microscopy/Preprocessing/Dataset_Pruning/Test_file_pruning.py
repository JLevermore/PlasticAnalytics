"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script automates the classification and filtering of FTIR spectral files based on filename metadata and spectral correlation analysis. It categorises files as "In-Distribution" or "Out-of-Distribution" by matching polymer names against a predefined dictionary, calculates Pearson correlation coefficients against a reference library to assess spectral quality, and subsequently sorts files into "Remove" or "Future Use" directories based on a specified correlation threshold while generating detailed summary reports.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from tqdm import tqdm
import os
import glob
import shutil
import re

def get_in_distribution_classes():
    """
    Define the in-distribution polymer classes and their variants for matching.
    """
    in_dist_classes = {
        'Class_0': {
            'name': 'PA - polyamide',
            'keywords': ['polyamide', 'nylon', 'pa6', 'pa66', 'pa12']
        },
        'Class_1': {
            'name': 'PE - low or high polyethylene', 
            'keywords': ['polyethylene', 'ldpe', 'hdpe', 'lldpe', 'uhmwpe']
        },
        'Class_2': {
            'name': 'PET - polyethylene terephthalate',
            'keywords': ['polyethylene terephthalate', 'pet']
        },
        'Class_3': {
            'name': 'PP - polypropene',
            'keywords': ['polypropene', 'polypropylene', 'pp']
        },
        'Class_4': {
            'name': 'PS - polystyrene',
            'keywords': ['polystyrene', 'ps']
        },
        'Class_5': {
            'name': 'PVC - polyvinyl chloride',
            'keywords': ['polyvinyl chloride', 'pvc']
        },
        'Class_6': {
            'name': 'Polybutylene terephthalate - PBT',
            'keywords': ['polybutylene terephthalate', 'pbt']
        },
        'Class_7': {
            'name': 'polychloroprene',
            'keywords': ['polychloroprene', 'chloroprene', 'neoprene']
        },
        'Class_8': {
            'name': 'polybutadieneacrylonitrile',
            'keywords': ['polybutadieneacrylonitrile', 'polybutadiene acrylonitrile', 'butadiene acrylonitrile', 'nitrile rubber', 'nbr']
        },
        'Class_9': {
            'name': 'styrene acrylonitrile',
            'keywords': ['styrene acrylonitrile', 'san']
        },
        'Class_10': {
            'name': 'PC - polycarbonate',
            'keywords': ['polycarbonate', 'pc']
        },
        'Class_11': {
            'name': 'polylactic acid',
            'keywords': ['polylactic acid', 'pla', 'polylactide']
        },
        'Class_12': {
            'name': 'PMMA - Polymethyl methacrylate',
            'keywords': ['polymethyl methacrylate', 'pmma', 'methyl methacrylate', 'acrylic']
        },
        'Class_13': {
            'name': 'Ethylene propylene',
            'keywords': ['ethylene propylene', 'epr', 'epdm', 'ethylene-propylene']
        },
        'Class_14': {
            'name': 'PU - polyurethane',
            'keywords': ['polyurethane', 'pu', 'urethane']
        }
    }
    return in_dist_classes

def classify_filename(filename, in_dist_classes):
    """
    Determine if a filename contains in-distribution polymer names.
    Expected format: Instrument_PolymerName_ATR_RandomString
    Returns (is_in_distribution, matched_class, matched_keyword, extracted_polymer_name)
    """
    # Extract polymer name from filename
    # Format: "Fourier Transform Infrared Spectroscopy_PolymerName_ATR_RandomString"
    parts = filename.split('_')
    
    if len(parts) < 3:
        print(f"Unexpected filename format: {filename}")
        return False, None, None, filename
    
    # The polymer name should be the second part (index 1)
    # First part is "Fourier Transform Infrared Spectroscopy"
    extracted_polymer_name = parts[1]
    polymer_name_lower = extracted_polymer_name.lower()
    
    print(f"Extracted polymer name: '{extracted_polymer_name}'")
    
    # Check against in-distribution classes
    for class_id, class_info in in_dist_classes.items():
        for keyword in class_info['keywords']:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(keyword.lower()) + r'\b'
            if re.search(pattern, polymer_name_lower):
                return True, class_id, keyword, extracted_polymer_name
    
    return False, None, None, extracted_polymer_name

def calculate_correlation_for_spectrum(spectrum_data, library_df_T):
    """
    Calculate correlation for a single spectrum against the library.
    Returns the best correlation and match name.
    """
    if len(spectrum_data) == 0:
        return np.nan, 'no_data'
    
    spectrum_np = spectrum_data.values
    best_correlation = np.nan
    best_match_name = 'no_valid_correlation'
    
    for j in range(library_df_T.shape[0]):
        library_name = library_df_T.index[j]
        library_spectrum_np = library_df_T.iloc[j].values
        
        # Pre-checks for correlation validity
        if np.isnan(spectrum_np).all() or np.isnan(library_spectrum_np).all():
            continue
            
        spectrum_valid = spectrum_np[~np.isnan(spectrum_np)]
        library_valid = library_spectrum_np[~np.isnan(library_spectrum_np)]
        
        if len(spectrum_valid) < 2 or len(library_valid) < 2:
            continue
            
        if np.std(spectrum_valid) == 0 or np.std(library_valid) == 0:
            continue
            
        try:
            correlation, _ = pearsonr(spectrum_np, library_spectrum_np)
            if not np.isnan(correlation) and (np.isnan(best_correlation) or correlation > best_correlation):
                best_correlation = correlation
                best_match_name = library_name
        except ValueError:
            continue
    
    return best_correlation, best_match_name

def process_spectrum_file(file_path, library_df_T, correlation_threshold, in_dist_classes):
    """
    Process a single spectrum file and determine its classification.
    """
    filename = os.path.basename(file_path)
    
    # Classify based on filename
    is_in_dist, matched_class, matched_keyword, extracted_polymer = classify_filename(filename, in_dist_classes)
    
    try:
        # Load spectrum data (assuming wavelength, intensity format)
        spectrum_df = pd.read_csv(file_path, sep='\t')
        
        # Assuming second column is intensity
        if spectrum_df.shape[1] >= 2:
            intensity_data = spectrum_df.iloc[:, 1]  # Second column (Intensity)
        else:
            intensity_data = spectrum_df.iloc[:, 0]  # Fallback to first column
        
        # Calculate correlation
        correlation, best_match = calculate_correlation_for_spectrum(intensity_data, library_df_T)
        
    except Exception as e:
        print(f"Error processing spectrum data: {str(e)}")
        correlation = np.nan
        best_match = 'processing_error'
    
    # Determine destination folder
    if is_in_dist:
        if not np.isnan(correlation) and correlation >= correlation_threshold:
            destination = 'Future Use'
            reason = f'In-dist ({matched_class}: {matched_keyword}), correlation: {correlation:.3f} >= {correlation_threshold}'
        else:
            destination = 'Remove'
            if np.isnan(correlation):
                reason = f'In-dist ({matched_class}: {matched_keyword}), correlation: NaN'
            else:
                reason = f'In-dist ({matched_class}: {matched_keyword}), correlation: {correlation:.3f} < {correlation_threshold}'
    else:
        destination = 'Future Use'
        if np.isnan(correlation):
            reason = f'Out-of-dist (polymer: {extracted_polymer}), correlation: NaN'
        else:
            reason = f'Out-of-dist (polymer: {extracted_polymer}), correlation: {correlation:.3f}'
    
    return {
        'filename': filename,
        'extracted_polymer': extracted_polymer,
        'is_in_distribution': is_in_dist,
        'matched_class': matched_class,
        'matched_keyword': matched_keyword,
        'correlation': correlation,
        'best_match': best_match,
        'destination': destination,
        'reason': reason
    }

def main():
    # --- Configuration ---
    library_path = 'Data/FTIR/databasedata/ATR/reviewed_data/atr_dataset_reviewed_dataset_restructured/fourier-transform-infrared-spectroscopy-plasticSpectra-ATR-plastic-library.txt'
    input_dir = 'hyper_parameter_optimisation/unseen_data/FTIR/old-data'
    base_output_dir = 'hyper_parameter_optimisation/unseen_data'
    correlation_threshold = 0.78
    
    # Create output directories
    remove_dir = os.path.join(base_output_dir, 'Remove')
    future_use_dir = os.path.join(base_output_dir, 'Future Use')
    os.makedirs(remove_dir, exist_ok=True)
    os.makedirs(future_use_dir, exist_ok=True)
    
    # --- Load Library ---
    print("Loading reference library...")
    try:
        library_df = pd.read_csv(library_path, sep='\t', index_col=0)
        library_df_T = library_df.T
        print(f"Library shape: {library_df_T.shape}")
        print(f"Library polymer names: {list(library_df_T.index)}")
    except Exception as e:
        print(f"Error loading library: {str(e)}")
        return
    
    # --- Get In-Distribution Classes ---
    in_dist_classes = get_in_distribution_classes()
    print(f"In-distribution classes loaded: {len(in_dist_classes)} classes")
    for class_id, class_info in in_dist_classes.items():
        print(f"   {class_id}: {class_info['name']}")
    
    # --- Find Files to Process ---
    file_patterns = [
        os.path.join(input_dir, "*.txt"),
        os.path.join(input_dir, "**", "*.txt")
    ]
    
    files_to_process = []
    for pattern in file_patterns:
        files_to_process.extend(glob.glob(pattern, recursive=True))
    
    files_to_process = list(set(files_to_process))  # Remove duplicates
    
    if not files_to_process:
        print(f"No .txt files found in {input_dir}")
        return
    
    print(f"Found {len(files_to_process)} files to process")
    
    # --- Process Files ---
    print(f"Starting classification with correlation threshold: {correlation_threshold}")
    
    results = []
    files_to_remove = []
    files_for_future_use = []
    
    for file_path in tqdm(files_to_process, desc="Processing files"):
        result = process_spectrum_file(file_path, library_df_T, correlation_threshold, in_dist_classes)
        results.append(result)
        
        # Track file destinations
        if result['destination'] == 'Remove':
            files_to_remove.append(file_path)
        else:
            files_for_future_use.append(file_path)
        
        print(f"{result['filename'][:50]:<50} → {result['destination']:<12} | {result['reason']}")
    
    # --- Move Files ---
    print(f"Moving files to destination folders...")
    
    # Move files to Remove folder
    for file_path in files_to_remove:
        filename = os.path.basename(file_path)
        dest_path = os.path.join(remove_dir, filename)
        shutil.copy2(file_path, dest_path)
    
    # Move files to Future Use folder
    for file_path in files_for_future_use:
        filename = os.path.basename(file_path)
        dest_path = os.path.join(future_use_dir, filename)
        shutil.copy2(file_path, dest_path)
    
    # --- Generate Summary Report ---
    results_df = pd.DataFrame(results)
    
    print(f"   Total files processed: {len(files_to_process)}")
    print(f"   Files moved to 'Remove': {len(files_to_remove)}")
    print(f"   Files moved to 'Future Use': {len(files_for_future_use)}")
    
    # In-distribution vs out-of-distribution breakdown
    in_dist_count = results_df['is_in_distribution'].sum()
    out_dist_count = len(results_df) - in_dist_count
    
    print(f"\n DISTRIBUTION BREAKDOWN:")
    print(f"   In-distribution files: {in_dist_count}")
    print(f"   Out-of-distribution files: {out_dist_count}")
    
    # In-distribution files breakdown
    if in_dist_count > 0:
        in_dist_results = results_df[results_df['is_in_distribution'] == True]
        in_dist_remove = len(in_dist_results[in_dist_results['destination'] == 'Remove'])
        in_dist_keep = len(in_dist_results[in_dist_results['destination'] == 'Future Use'])
        
        print(f"\n IN-DISTRIBUTION FILES:")
        print(f"   Removed (correlation < {correlation_threshold}): {in_dist_remove}")
        print(f"   Kept (correlation ≥ {correlation_threshold}): {in_dist_keep}")
        
        # Class distribution
        class_counts = in_dist_results['matched_class'].value_counts()
        print(f"\n CLASS DISTRIBUTION:")
        for class_id, count in class_counts.items():
            class_name = in_dist_classes[class_id]['name']
            print(f"   {class_id} ({class_name}): {count} files")
    
    # Out-of-distribution polymer summary
    if out_dist_count > 0:
        out_dist_results = results_df[results_df['is_in_distribution'] == False]
        unique_polymers = out_dist_results['extracted_polymer'].value_counts()
        print(f"\n  OUT-OF-DISTRIBUTION POLYMERS:")
        for polymer, count in unique_polymers.items():
            print(f"   {polymer}: {count} files")
    
    # Save detailed report
    report_path = os.path.join(base_output_dir, 'classification_report.csv')
    results_df.to_csv(report_path, index=False)
    print(f"\n📋 Detailed report saved to: {report_path}")
    
    print(f"\n Classification complete!")
    print(f"   Remove folder: {remove_dir}")
    print(f"   Future Use folder: {future_use_dir}")

if __name__ == "__main__":
    main()