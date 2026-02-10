"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script establishes a robust data harmonisation pipeline for spectroscopic datasets (FTIR and Raman), addressing the challenge of variable spectral resolutions and formats. It implements an automated resampling engine that utilises linear interpolation to map diverse input spectra onto a standardised wavenumber axis (e.g., 1000 points). The script features intelligent format detection to handle both row-wise and column-wise data structures, applies max-normalisation, and aggregates processed outputs into a unified master dataset optimised for subsequent machine learning analysis.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import glob
import os

def resample_spectrum(spectrum_data, target_points=1000, start_wavenumber=4000, end_wavenumber=400):
    """
    Resample a spectrum (FTIR or Raman) to have exactly target_points between start_wavenumber and end_wavenumber.
    
    Parameters:
    spectrum_data (pd.DataFrame or dict): Data containing wavenumbers and intensities
                                         Can be a DataFrame with wavenumbers as x and intensities as y,
                                         or a dictionary with 'x' and 'y' keys
    target_points (int): Number of points in the resampled spectrum (default: 1000)
    start_wavenumber (float): Starting wavenumber for the resampled range 
                              (default: 4000 for FTIR, use 250 for Raman)
    end_wavenumber (float): Ending wavenumber for the resampled range 
                            (default: 400 for FTIR, use 3300 for Raman)
    
    Returns:
    tuple: (resampled_wavenumbers, resampled_intensities)
    """
    # Extract wavenumbers and intensities based on input type
    if isinstance(spectrum_data, pd.DataFrame):
        if len(spectrum_data.columns) >= 2:
            # Assuming first column is wavenumbers, second is intensities
            wavenumbers = spectrum_data.iloc[:, 0].values
            intensities = spectrum_data.iloc[:, 1].values
        else:
            raise ValueError("DataFrame must have at least 2 columns (wavenumbers and intensities)")
    elif isinstance(spectrum_data, dict) and 'x' in spectrum_data and 'y' in spectrum_data:
        wavenumbers = np.array(spectrum_data['x'])
        intensities = np.array(spectrum_data['y'])
    else:
        raise ValueError("Input must be a DataFrame with at least 2 columns or a dict with 'x' and 'y' keys")
    
    # Convert wavenumbers and intensities to float - handle potential string values
    try:
        wavenumbers = np.array(wavenumbers, dtype=float)
        intensities = np.array(intensities, dtype=float)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Unable to convert wavenumbers or intensities to float: {str(e)}")
        
    # Remove any NaN values
    valid_indices = ~(np.isnan(wavenumbers) | np.isnan(intensities))
    if not np.all(valid_indices):
        print(f"Warning: Removed {np.sum(~valid_indices)} NaN values from input data")
        wavenumbers = wavenumbers[valid_indices]
        intensities = intensities[valid_indices]
    
    # Ensure we have enough data points
    if len(wavenumbers) < 2:
        raise ValueError(f"Not enough valid data points for interpolation. Only {len(wavenumbers)} points available.")
    
    # Sort wavenumbers and corresponding intensities if not already sorted
    if not np.all(np.diff(wavenumbers) <= 0) and not np.all(np.diff(wavenumbers) >= 0):
        sort_idx = np.argsort(wavenumbers)
        wavenumbers = wavenumbers[sort_idx]
        intensities = intensities[sort_idx]
    
    # Ensure wavenumbers cover the desired range
    min_wn = min(wavenumbers)
    max_wn = max(wavenumbers)
    
    # Generate target wavenumbers (evenly spaced)
    target_wavenumbers = np.linspace(start_wavenumber, end_wavenumber, target_points)
    
    # Create interpolation function
    # Handle the case where input range doesn't fully cover target range
    if min_wn > end_wavenumber or max_wn < start_wavenumber:
        print(f"Warning: Input spectrum range ({min_wn}-{max_wn}) doesn't fully cover target range ({start_wavenumber}-{end_wavenumber})")
        # Limit interpolation to available range
        valid_min = max(min_wn, end_wavenumber)
        valid_max = min(max_wn, start_wavenumber)
        valid_indices = (target_wavenumbers >= valid_min) & (target_wavenumbers <= valid_max)
        
        # Create interpolation function for valid range
        f = interp1d(wavenumbers, intensities, kind='linear', bounds_error=False, fill_value=0)
        
        # Initialize output with zeros
        resampled_intensities = np.zeros_like(target_wavenumbers)
        # Fill valid range with interpolated values
        resampled_intensities[valid_indices] = f(target_wavenumbers[valid_indices])
    else:
        # Normal case - full interpolation
        f = interp1d(wavenumbers, intensities, kind='linear', bounds_error=False, fill_value=0)
        resampled_intensities = f(target_wavenumbers)
    
    return target_wavenumbers, resampled_intensities

def process_file_rows(file_path, output_folder, target_points=1000, start_wavenumber=4000, end_wavenumber=400, 
                     delimiter=None, spectrum_type="FTIR"):
    """
    Process multiple rows in a spectral data file, assuming the file has a header row
    with sample IDs and wavenumber columns.
    
    Parameters:
    file_path (str): Path to the input spectrum file
    output_folder (str): Folder to save resampled spectra
    target_points (int): Number of points in the resampled spectrum
    start_wavenumber (float): Starting wavenumber for the resampled range
    end_wavenumber (float): Ending wavenumber for the resampled range
    delimiter (str): Delimiter in the file (None for auto-detection)
    spectrum_type (str): Type of spectrum ("FTIR" or "Raman")
    
    Returns:
    tuple: (combined_output DataFrame, restructured_output DataFrame) for wavenumber column format
           or single DataFrame for standard format
    """
    # Try various delimiters if not specified
    if delimiter is None:
        delimiters_to_try = [None, ',', '\t', ';']
    else:
        delimiters_to_try = [delimiter]
        
    df = None
    for delim in delimiters_to_try:
        try:
            df = pd.read_csv(file_path, delimiter=delim)
            print(f"Successfully read file with delimiter: {delim}")
            break
        except Exception as e:
            print(f"Failed to read file with delimiter '{delim}': {str(e)}")
            continue
    
    if df is None:
        print(f"Could not read file {file_path} with any delimiter")
        return None
    
    # Check if file was read properly
    print(f"File has {df.shape[0]} rows and {df.shape[1]} columns")
    print(f"Column names: {df.columns.tolist()[:10]}...")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Determine if this file has row identifiers and wavenumbers as columns (common FTIR/Raman format)
    # or if it's a regular format with wavenumbers and intensities as rows
    try:
        # Try to convert column names to float - typical for spectra with wavenumbers as columns
        col_as_float = []
        for col in df.columns[2:]:
            try:
                col_as_float.append(float(col))
            except (ValueError, TypeError):
                raise ValueError(f"Column '{col}' is not convertible to float")
        
        # If we get here, columns are numeric - process row by row
        print(f"Detected wavenumber columns format - processing {df.shape[0]} rows")
        return process_wavenumber_columns_format(df, file_path, output_folder, target_points, 
                                                start_wavenumber, end_wavenumber, spectrum_type)
    except (ValueError, TypeError) as e:
        # If columns aren't numeric, assume standard format with wavenumbers and intensities in columns
        print(f"Detected standard format (wavenumbers as a column): {str(e)}")
        return process_standard_format(df, file_path, output_folder, target_points, 
                                      start_wavenumber, end_wavenumber, spectrum_type)

def process_wavenumber_columns_format(df, file_path, output_folder, target_points, 
                                     start_wavenumber, end_wavenumber, spectrum_type):
    """Process files where wavenumbers are columns and each row is a spectrum"""
    # Get file name without extension
    file_base = os.path.splitext(os.path.basename(file_path))[0]
    
    # Create a DataFrame for the combined output
    combined_output = pd.DataFrame()
    
    # Assuming the first columns may contain identifiers and the rest are wavenumber columns
    id_cols = df.iloc[:, :2].copy()  
    
    # Convert wavenumber columns to float and sort them
    wave_cols = df.columns[2:]
    
    # Validate and convert wavenumber columns to float
    wavenumbers = []
    valid_wave_cols = []
    for col in wave_cols:
        try:
            wavenumbers.append(float(col))
            valid_wave_cols.append(col)
        except (ValueError, TypeError):
            print(f"Warning: Skipping non-numeric column '{col}'")
    
    if not wavenumbers:
        raise ValueError("No valid numeric wavenumber columns found")
    
    wavenumbers = np.array(wavenumbers)
    wave_cols = valid_wave_cols
    
    # Sort wavenumbers
    sort_idx = np.argsort(wavenumbers)
    if spectrum_type.upper() == "FTIR":
        # FTIR: sort high to low
        sort_idx = sort_idx[::-1] if wavenumbers[0] < wavenumbers[-1] else sort_idx
    else:
        # Raman: sort low to high
        sort_idx = sort_idx if wavenumbers[0] < wavenumbers[-1] else sort_idx[::-1]
    
    wavenumbers = wavenumbers[sort_idx]
    wave_cols = [wave_cols[i] for i in sort_idx]
    
    # Get target wavenumbers
    target_wavenumbers = np.linspace(start_wavenumber, end_wavenumber, target_points)
    
    # Add wavenumber columns to the combined output
    combined_output['Wavenumber'] = target_wavenumbers
    
    # Store sample information for the restructured output format
    sample_data = []
    
    # Process each row (each spectrum)
    for i, row in df.iterrows():
        try:
            # Get row identifiers
            sample_name = str(row.iloc[0])
            class_id = str(row.iloc[1])
            identifier_str = f"{sample_name}_{class_id}"
            
            # Get intensities for this row, sorted by wavenumber
            # Validate and convert intensity values to float
            intensities = []
            for j in range(len(wave_cols)):
                try:
                    intensities.append(float(row[wave_cols[j]]))
                except (ValueError, TypeError):
                    print(f"Warning: Non-numeric intensity value in row {i}, column {wave_cols[j]}")
                    intensities.append(0.0)  
            
            intensities = np.array(intensities)
            
            # Replace NaN values with zeros
            intensities = np.nan_to_num(intensities, nan=0.0)
            
            # Check if we have valid data
            if len(intensities) != len(wavenumbers):
                print(f"Warning: Mismatch in length of wavenumbers and intensities for row {i}")
                continue
                
            # Create spectrum data dictionary
            spectrum_data = {'x': wavenumbers, 'y': intensities}
            
            # Resample the spectrum
            _, resampled_intensities = resample_spectrum(
                spectrum_data, 
                target_points=target_points,
                start_wavenumber=start_wavenumber, 
                end_wavenumber=end_wavenumber
            )
            
            # Normalize the resampled intensities
            max_intensity = np.max(np.abs(resampled_intensities))
            if max_intensity > 0:  # Avoid division by zero
                normalized_intensities = resampled_intensities / max_intensity
            else:
                normalized_intensities = resampled_intensities
            
            # Save individual spectrum to a file
            output_file = os.path.join(output_folder, f"{file_base}_row{i}_{identifier_str}.csv")
            output_df = pd.DataFrame({
                'Wavenumber': target_wavenumbers,
                'Intensity': normalized_intensities
            })
            output_df.to_csv(output_file, index=False)
            
            # Add to combined output
            combined_output[f'Row{i}_{identifier_str}'] = normalized_intensities
            
            # Store sample information for restructured format
            sample_data.append({
                'sample_name': sample_name,
                'class_id': class_id,
                'intensities': normalized_intensities
            })
            
            print(f"Processed row {i}: {identifier_str}")
            
        except Exception as e:
            print(f"Error processing row {i}: {str(e)}")
    
    # Save the combined output in original format
    combined_output_path = os.path.join(output_folder, f"{file_base}_combined.csv")
    combined_output.to_csv(combined_output_path, index=False)
    print(f"Saved combined output to {combined_output_path}")
    
    # Create and save restructured output (sample_name | class_id | wavenumber values)
    restructured_output = pd.DataFrame()
    
    if not sample_data:
        print("Warning: No valid spectra were processed")
        return combined_output, pd.DataFrame()
    
    # Add sample_name and class_id columns
    restructured_output['sample_name'] = [data['sample_name'] for data in sample_data]
    restructured_output['class_id'] = [data['class_id'] for data in sample_data]
    
    # Add wavenumber columns
    for i, wavenumber in enumerate(target_wavenumbers):
        wn_col = f"wn_{wavenumber:.1f}"
        restructured_output[wn_col] = [data['intensities'][i] for data in sample_data]
    
    # Save restructured output
    restructured_output_path = os.path.join(output_folder, f"{file_base}_restructured.csv")
    restructured_output.to_csv(restructured_output_path, index=False)
    print(f"Saved restructured output to {restructured_output_path}")
    
    return combined_output, restructured_output

def process_standard_format(df, file_path, output_folder, target_points, 
                           start_wavenumber, end_wavenumber, spectrum_type):
    """Process files in standard format (wavenumbers as a column)"""
    # Get file name without extension
    file_base = os.path.splitext(os.path.basename(file_path))[0]
    
    # For standard format, just resample the whole spectrum
    try:
        # Identify wavenumber and intensity columns
        # Common column names for wavenumbers
        possible_wave_cols = ['Wavenumber', 'Wave', 'cm-1', 'cm', 'Raman_Shift', 'Shift']
        # Common column names for intensities
        possible_int_cols = ['Intensity', 'Int', 'Absorbance', 'Abs', 'Counts']
        
        # Try to find matching columns
        wave_col = None
        for col in possible_wave_cols:
            matching_cols = [c for c in df.columns if col.lower() in c.lower()]
            if matching_cols:
                wave_col = matching_cols[0]
                break
        
        int_col = None
        for col in possible_int_cols:
            matching_cols = [c for c in df.columns if col.lower() in c.lower()]
            if matching_cols:
                int_col = matching_cols[0]
                break
        
        # If no match, use first two columns
        if wave_col is None or int_col is None:
            wave_col = df.columns[0]
            int_col = df.columns[1]
            print(f"Using columns: {wave_col} for wavenumbers and {int_col} for intensities")
        
        # Convert to numeric and handle errors
        try:
            wavenumbers = pd.to_numeric(df[wave_col], errors='coerce')
            intensities = pd.to_numeric(df[int_col], errors='coerce')
            
            # Drop NaN values
            valid_mask = ~(np.isnan(wavenumbers) | np.isnan(intensities))
            if not np.all(valid_mask):
                print(f"Warning: Dropped {sum(~valid_mask)} rows with non-numeric values")
                wavenumbers = wavenumbers[valid_mask]
                intensities = intensities[valid_mask]
            
            # Ensure we have enough data
            if len(wavenumbers) < 2:
                raise ValueError(f"Not enough valid numeric data points (only {len(wavenumbers)} available)")
                
        except Exception as e:
            print(f"Error converting data to numeric: {str(e)}")
            raise
        
        # Create spectrum data dictionary
        spectrum_data = {'x': wavenumbers.values, 'y': intensities.values}
        
        # Resample the spectrum
        resampled_wavenumbers, resampled_intensities = resample_spectrum(
            spectrum_data, 
            target_points=target_points,
            start_wavenumber=start_wavenumber, 
            end_wavenumber=end_wavenumber
        )
        
        # Normalize the resampled intensities
        max_intensity = np.max(np.abs(resampled_intensities))
        if max_intensity > 0:  # Avoid division by zero
            normalized_intensities = resampled_intensities / max_intensity
        else:
            normalized_intensities = resampled_intensities
        
        # Save resampled spectrum
        output_file = os.path.join(output_folder, f"{file_base}_resampled.csv")
        output_df = pd.DataFrame({
            'Wavenumber': resampled_wavenumbers,
            'Intensity': normalized_intensities
        })
        output_df.to_csv(output_file, index=False)
        print(f"Saved resampled spectrum to {output_file}")
        
        # For standard format, the combined output is the same as the resampled output
        combined_output_path = os.path.join(output_folder, f"{file_base}_combined.csv")
        output_df.to_csv(combined_output_path, index=False)
        
        # Create a restructured format with dummy sample name and class ID
        restructured_df = pd.DataFrame({
            'sample_name': ['sample1'],
            'class_id': ['unknown']
        })
        
        # Add wavenumber columns
        for i, wavenumber in enumerate(resampled_wavenumbers):
            wn_col = f"wn_{wavenumber:.1f}"
            restructured_df[wn_col] = [normalized_intensities[i]]
        
        restructured_output_path = os.path.join(output_folder, f"{file_base}_restructured.csv")
        restructured_df.to_csv(restructured_output_path, index=False)
        print(f"Saved restructured output to {restructured_output_path}")
        
        return output_df, restructured_df
        
    except Exception as e:
        print(f"Error processing file in standard format: {str(e)}")
        return None

def batch_process_files(input_files, output_folder, target_points=1000, start_wavenumber=None, end_wavenumber=None, 
                       spectrum_type="FTIR"):
    """
    Batch process multiple spectral data files, handling various formats.
    
    Parameters:
    input_files (list): List of file paths to process
    output_folder (str): Folder to save resampled spectra
    target_points (int): Number of points in each resampled spectrum
    start_wavenumber (float): Starting wavenumber for the resampled range
    end_wavenumber (float): Ending wavenumber for the resampled range
    spectrum_type (str): Type of spectrum ("FTIR" or "Raman")
    
    Returns:
    tuple: (combined_results, restructured_results)
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Set default wavenumber ranges based on spectrum type
    if start_wavenumber is None:
        start_wavenumber = 250 if spectrum_type.upper() == "RAMAN" else 4000
    if end_wavenumber is None:
        end_wavenumber = 3300 if spectrum_type.upper() == "RAMAN" else 400
    
    print(f"Using {spectrum_type} wavenumber range: {start_wavenumber} to {end_wavenumber} cm⁻¹")
    
    # Lists to store results
    combined_results = []
    restructured_results = []
    
    # Process each file
    for file_path in input_files:
        try:
            print(f"\nProcessing file: {os.path.basename(file_path)}")
            result = process_file_rows(
                file_path, 
                output_folder, 
                target_points=target_points,
                start_wavenumber=start_wavenumber,
                end_wavenumber=end_wavenumber,
                spectrum_type=spectrum_type
            )
            
            if result is not None:
                # Handle multiple return values from process_file_rows
                if isinstance(result, tuple) and len(result) == 2:
                    combined_df, restructured_df = result
                    combined_results.append(combined_df)
                    restructured_results.append(restructured_df)
                else:
                    combined_results.append(result)
                print(f"Successfully processed {os.path.basename(file_path)}")
            else:
                print(f"Failed to process {os.path.basename(file_path)}")
                
        except Exception as e:
            print(f"Error processing {os.path.basename(file_path)}: {str(e)}")
    
    # Create master combined files
    if combined_results:
        try:
            # Create standard master combined file
            master_combined = pd.DataFrame()
            master_combined['Wavenumber'] = np.linspace(start_wavenumber, end_wavenumber, target_points)
            
            file_count = 0
            for i, result in enumerate(combined_results):
                if isinstance(result, pd.DataFrame):
                    for col in result.columns:
                        if col != 'Wavenumber':
                            master_combined[f'File{i}_{col}'] = result[col]
                            file_count += 1
            
            if file_count > 0:
                master_combined_path = os.path.join(output_folder, f"master_combined_{spectrum_type}.csv")
                master_combined.to_csv(master_combined_path, index=False)
                print(f"\nSaved master combined file with {file_count} spectra to {master_combined_path}")
            
            # Create restructured master combined file
            if restructured_results:
                # Filter out empty DataFrames
                valid_restructured = [df for df in restructured_results if not df.empty]
                
                if valid_restructured:
                    master_restructured = pd.concat(valid_restructured, ignore_index=True)
                    master_restructured_path = os.path.join(output_folder, f"master_combined_{spectrum_type}_restructured.csv")
                    master_restructured.to_csv(master_restructured_path, index=False)
                    print(f"\nSaved restructured master combined file with {len(master_restructured)} spectra to {master_restructured_path}")
                else:
                    print("\nNo valid restructured results to combine")
            else:
                print("\nNo restructured results to combine")
        
        except Exception as e:
            print(f"Error creating master combined files: {str(e)}")
    
    return combined_results, restructured_results

if __name__ == "__main__":
    # Set paths and parameters
    input_folder = "Data/FTIR/databasedata/ATR/reviewed_data"
    output_folder = "Data/FTIR/databasedata/ATR/reviewed_data"
    
    # Find all CSV files in the input folder
    input_files = glob.glob(os.path.join(input_folder, "*.csv"))
    
    if not input_files:
        print(f"No CSV files found in {input_folder}")
    else:
        print(f"Found {len(input_files)} files to process")
        
        # Process all files
        combined_results, restructured_results = batch_process_files(
            input_files, 
            output_folder, 
            target_points=1000,
            spectrum_type="FTIR"
        )
        
        print(f"Processing complete. Processed {len(combined_results)} files successfully.")