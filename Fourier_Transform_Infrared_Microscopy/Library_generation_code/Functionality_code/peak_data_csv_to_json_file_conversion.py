
"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script automates the conversion of nested JSON spectral peak data into a flattened, tabular CSV format. It systematically parses a hierarchical JSON structure—where keys represent material names and values contain lists of spectral features (wavenumber, intensity, width)—reorganising them into a structured DataFrame to facilitate easier downstream statistical analysis and data visualisation.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import json
import pandas as pd

# 1. Load the data from the file
with open('C:/Users/josep/Documents/Downloads/Raman Microscopy/plasticSpectra/785_plastic_peak_data.json', 'r') as f:
    data = json.load(f)

# 2. Flatten the JSON
rows = []
for material, measurements in data.items():
    for entry in measurements:
        # Create a new dictionary to avoid modifying the original data in memory
        row = entry.copy() 
        row['Material'] = material  
        rows.append(row)

# 3. Convert to DataFrame
df = pd.DataFrame(rows)

# 4. Reorder columns to put Material first
df = df[['Material', 'wavenumber', 'intensity', 'width_wn']]

# 5. Save to CSV
df.to_csv('C:/Users/josep/Documents/Downloads/Raman Microscopy/plasticSpectra/785_plastic_peak_data_peak_data_output.csv', index=False)

print("Success! 'output_spectral_data.csv' has been created.")