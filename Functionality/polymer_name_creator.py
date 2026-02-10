"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This utility script automates the conversion of a flat CSV list of polymer names into a structured JSON database format. It iterates through the input file, assigning unique sequential identifiers (e.g., "polymer1", "polymer2") to each entry, facilitating the integration of raw nomenclature data into web applications or NoSQL databases.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import csv
import json

input_filename = r'C:\Users\josep\Documents\plastic-analytics-website/polymer-name-list.csv'
output_filename = r'C:\Users\josep\Documents\plastic-analytics-website/polymer_database_list.json'

data_dict = {}

try:
    with open(input_filename, 'r', encoding='utf-8') as f:        
        # Reads file line by line
        lines = [line.strip() for line in f if line.strip()]

    # Build the dictionary
    for index, name in enumerate(lines, start=1):
        key = f"polymer{index}"
        value = f"{name}"
        data_dict[key] = value

    # Write to JSON file
    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(data_dict, f, indent=4)

    print(f"Success! Converted {len(data_dict)} items to {output_filename}")

except FileNotFoundError:
    print(f"Error: Could not find file '{input_filename}'")