"""
Author: Dr. Joseph M Levermore
Date: 10.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script executes the second phase of the spectral database construction pipeline, focusing on the aggregation and characterisation of processed spectral data. It recursively scans directory structures for validated spectrum variants (High Quality, Low Quality, Average), performs automated peak detection using `scipy.signal` to extract diagnostic chemical features , and compiles these individual records into unified, column-wise master libraries. The script supports multi-wavelength data management (configured here for 532nm, 633nm, and 785nm) and generates structured JSON/CSV reports detailing polymer nomenclature and peak metadata for downstream search algorithms.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilise this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import os
import glob
import numpy as np
import warnings
import pandas as pd
import json
import csv
from scipy.signal import find_peaks, peak_widths
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Suppress warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

def load_spectrum(filepath: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Load a single two-column spectrum file.
    """
    try:
        data = np.loadtxt(filepath, skiprows=1, comments='#', delimiter='\t')
        if data.ndim == 1 or data.size == 0:
            print(f"                [Warning] Skipping {filepath}: File is empty.")
            return None, None
        if data.shape[1] >= 2:
            wavenumbers = data[:, 0]
            intensities = data[:, 1]
            if np.isnan(intensities).all() or np.isnan(wavenumbers).all():
                print(f"                [Error] Skipping {filepath}: File loaded as all 'NaN'.")
                return None, None
            return wavenumbers, intensities
        else:
            print(f"                [Warning] Skipping {filepath}: Not enough columns.")
            return None, None
    except Exception as e:
        print(f"                [Error] Could not parse {filepath}: {e}")
        return None, None

def analyze_polymer_peaks(wavenumbers: np.ndarray, 
                          intensities: np.ndarray) -> List[Dict]:
    """
    Finds all significant peaks in a single, clean spectrum.
    """
    try:
        peaks, properties = find_peaks(intensities, 
                                       height=0.05, 
                                       prominence=0.01, 
                                       width=3)
        
        if peaks.size == 0:
            return []
        widths_idx, _, _, _ = peak_widths(intensities, peaks, rel_height=0.5)
        resolution = np.mean(np.diff(wavenumbers))
        
        peak_info = []
        for i, peak_idx in enumerate(peaks):
            center_wn = float(wavenumbers[peak_idx])
            height = float(intensities[peak_idx])
            width_wn = float(widths_idx[i] * resolution)
            
            peak_info.append({
                "wavenumber": center_wn,
                "intensity": height,
                "width_wn": width_wn
            })
            
        return peak_info
    except Exception as e:
        print(f"     [Error] Peak finding failed: {e}")
        return []
def save_polymer_list_json(polymer_names: set, output_dir: str):
    """
    Saves the list of polymer names in the user-specified JSON format:
    { "polymer1": "name1", "polymer2": "name2", ... }
    """
    print(f"\n[Report] Saving 'polymer_database_list.json'...")
    try:
        sorted_names = sorted(list(polymer_names))
        polymer_dict = {f"polymer{i+1}": name for i, name in enumerate(sorted_names)}
        
        filepath = os.path.join(output_dir, "polymer_database_list.json")
        with open(filepath, 'w') as f:
            json.dump(polymer_dict, f, indent=4)
        print(f"Saved {len(sorted_names)} polymer names to {filepath}")
    except Exception as e:
        print(f"   [Error] Failed to save polymer_database_list.json: {e}")

def save_peak_report_csv(all_peaks_data: List[Dict], output_dir: str, measurement_type: str):
    """
    Saves the detailed 'polymer_peaks_output.csv' file for a specific measurement type.
    """
    print(f"\n[Report] Saving '{measurement_type}_polymer_peaks_output.csv'...")
    filepath = os.path.join(output_dir, f"{measurement_type}_polymer_peaks_output.csv")
    
    if not all_peaks_data:
        print("   [Warning] No peak data found to save to CSV.")
        return
        
    try:
        # Define headers
        headers = ['polymer_key', 'measurement_type', 'polymer_name', 
                   'peak_wavenumber', 'peak_intensity', 'peak_width_wn']
                   
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row in all_peaks_data:
                writer.writerow(row)
        print(f"Saved {len(all_peaks_data)} total peaks to {filepath}")
    except Exception as e:
        print(f"Failed to save {measurement_type}_polymer_peaks_output.csv: {e}")

def save_peak_database_json(json_peak_db: Dict, output_dir: str, measurement_type: str):
    """
    Saves the 'create_peak_database.json' file for a specific measurement type.
    """
    print(f"\n[Report] Saving '{measurement_type}_plastic_peak_data.json'...")
    try:
        filepath = os.path.join(output_dir, f"{measurement_type}_plastic_peak_data.json")
        with open(filepath, 'w') as f:
            json.dump(json_peak_db, f, indent=4)
        print(f"Saved peak data for {len(json_peak_db)} polymer keys to {filepath}")
    except Exception as e:
        print(f"Failed to save {measurement_type}_plastic_peak_data.json: {e}")

def save_master_libraries(master_libraries: Dict, master_wavenumbers: Dict, output_dir: str):
    """
    Saves the final column-wise 'ATR_plastic_library.txt' and
    'Transmission_plastic_library.txt' files.
    """
    print(f"\n[Report] Saving Master Spectral Libraries...")
    today_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    for measurement_type, spectra_list in master_libraries.items():
        if not spectra_list:
            print(f"   > No spectra found for {measurement_type} library. Skipping.")
            continue
        
        wavenumbers = master_wavenumbers[measurement_type]
        if wavenumbers is None:
            print(f"   > [Error] Wavenumbers not set for {measurement_type} library. Skipping.")
            continue
            
        output_filename = f"{measurement_type}_plastic_library.txt"
        output_path = os.path.join(output_dir, output_filename)
        print(f"   > Saving {measurement_type} library ({len(spectra_list)} entries) to {output_filename}...")

        try:
            with open(output_path, 'w', newline='') as f:
                # Write comments
                f.write(f"# Master {measurement_type} spectral library created on: {today_str}\n")
                f.write(f"# Format: Column-wise spectra. First column is Wavenumber.\n")
                
                # Create and write header
                header_cols = ["Wavenumber"]
                all_intensity_cols = []
                
                for name, intensities in spectra_list:
                    header_cols.append(name)
                    all_intensity_cols.append(intensities)
                
                f.write("\t".join(header_cols) + "\n")
                wavenumbers_col = wavenumbers.reshape(-1, 1)
                intensities_block = np.stack(all_intensity_cols, axis=1)
                data_to_save = np.hstack((wavenumbers_col, intensities_block))
                np.savetxt(f, 
                           data_to_save, 
                           delimiter='\t', 
                           fmt='%.8f') 

            print(f"Saved master spectral library: {output_path}")
        except Exception as e:
            print(f"   [Error] Failed to save master library {output_path}: {e}")
def main():
    """
    Main function to scan processed folders and generate analysis reports.
    """
    base_dir = r"{user_directory}"
    output_dir = r"{user_directory}/plasticSpectra"
  
    ignore_folders = {
        "plasticSpectra", 
        "reference_classification_analysis", 
        "debug_plots",
    }
    
    target_subfolders = ["532", "633", "785"]
    
    print(f"\n{'='*70}")
    print(f"FTIR POLYMER LIBRARY ANALYSIS & GENERATION (STEP 2)")
    print(f"{'='*70}")
    
    # Setup paths
    base_path = Path(base_dir)
    output_path = Path(output_dir)
    os.makedirs(output_path, exist_ok=True)
    
    if not base_path.is_dir():
        print(f"[Error] Base directory not found: {base_path}")
        return

    print(f"Scanning for polymer folders in: {base_path}")
    print(f"Saving reports and libraries to: {output_path}\n")
    
    # --- Data storage ---
    all_polymer_names = set()
    all_peaks_data = {"532": [], "633": [], "785": []} 
    json_peak_db = {"532": {}, "633": {}, "785": {}}   
    master_libraries = {"532": [], "633": [], "785": []}
    master_wavenumbers = {"532": None, "633": None, "785": None}
    
    # --- MAIN PROCESSING LOOP ---
    try:
        for polymer_dir in base_path.iterdir():
            if not polymer_dir.is_dir() or polymer_dir.name in ignore_folders:
                continue

            polymer_base_name = polymer_dir.name
            print(f"--- Processing Polymer: {polymer_base_name} ---")
            all_polymer_names.add(polymer_base_name)
            
            for tech_dir_name in target_subfolders:
                tech_dir_path = polymer_dir / tech_dir_name
                
                if not tech_dir_path.is_dir():
                    continue
                    
                print(f"   Scanning subfolder: {tech_dir_name}")
                
                old_avg_path = tech_dir_path / "average.txt"
                new_avg_path = tech_dir_path / "averageSpectrum.txt"
                
                if old_avg_path.exists() and not new_avg_path.exists():
                    try:
                        old_avg_path.rename(new_avg_path)
                    except Exception as e:
                        print(f"     > [Warning] Could not rename 'average.txt': {e}")
                
                spectra_variants = [
                    # (Filename, Column Name Suffix, Analyze Peaks?)
                    ("average_high_quality.txt", "_high_quality", True),
                    ("average_low_quality.txt", "_low_quality", False),
                    ("averageSpectrum.txt", "_averageSpectrum", True)
                ]
                
                wavenumbers_loaded = False
                peak_source_loaded = False 
                
                polymer_key_base = polymer_base_name 

                for filename, suffix, allow_peak_analysis in spectra_variants:
                    file_path = tech_dir_path / filename
                    
                    if file_path.exists():
                        column_name = f"{polymer_key_base}{suffix}"
                        already_loaded = any(x[0] == column_name for x in master_libraries[tech_dir_name])
                        if already_loaded:
                            continue

                        print(f"     > Found '{filename}'. Loading...")
                        w, i = load_spectrum(str(file_path))
                        
                        if w is not None and i is not None:
                            master_libraries[tech_dir_name].append((column_name, i))
                            
                            # 2. Set Master Wavenumbers (if first time for this technique)
                            if master_wavenumbers[tech_dir_name] is None:
                                master_wavenumbers[tech_dir_name] = w
                            
                            # 3. Analyze Peaks 
                            if allow_peak_analysis and not peak_source_loaded:
                                print(f"     > Analyzing peaks from '{filename}'...")
                                peak_info = analyze_polymer_peaks(w, i)
                                
                                if peak_info:
                                    print(f"     > Found {len(peak_info)} peaks.")
                                    json_peak_db[tech_dir_name][polymer_key_base] = peak_info
                                    
                                    for peak in peak_info:
                                        all_peaks_data[tech_dir_name].append({
                                            "polymer_key": polymer_key_base,
                                            "measurement_type": tech_dir_name,
                                            "polymer_name": polymer_base_name,
                                            "peak_wavenumber": f"{peak['wavenumber']:.2f}",
                                            "peak_intensity": f"{peak['intensity']:.4f}",
                                            "peak_width_wn": f"{peak['width_wn']:.2f}"
                                        })
                                else:
                                    print("No peaks found.")

                                peak_source_loaded = True

    except Exception as e:
        print(f"\n[FATAL ERROR] An error occurred during directory scan: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(f"\n{'='*70}")
    print(f"GENERATING FINAL REPORTS AND LIBRARIES")
    print(f"{'='*70}")
    
    if not json_peak_db["532"] and not json_peak_db["633"] and not json_peak_db["785"] and not all_polymer_names:
        print("[Error] No data was processed.")
        return

    save_polymer_list_json(all_polymer_names, output_path)
    
    for tech_type, db in json_peak_db.items():
        if db: 
            save_peak_database_json(db, output_path, tech_type)
            
    for tech_type, data_list in all_peaks_data.items():
        if data_list: 
            save_peak_report_csv(data_list, output_path, tech_type)
    
    save_master_libraries(master_libraries, master_wavenumbers, output_path)
    
    print(f"\n{'='*70}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*70}")
    print(f"Total polymers found: {len(all_polymer_names)}")
    print(f"Total spectra in ATR library: {len(master_libraries['785'])}")
    print(f"Total spectra in Transmission library: {len(master_libraries['633'])}")
    print(f"Reports and libraries saved to: {output_path}")

if __name__ == "__main__":
    main()