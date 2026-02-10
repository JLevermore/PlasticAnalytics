"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script automates the construction of a balanced Out-of-Distribution (OOD) validation dataset for benchmarking machine learning models. It scans a hierarchical directory of ATR spectra, categorising polymers into "In-Distribution" (known classes) and "Out-of-Distribution" (novel/unknown classes) based on a predefined mapping. The script then performs stratified random sampling

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import os
import glob
import random
import shutil

def find_spectra(polymer_list, base_dir):
    """
    Scans the ATR folder for a list of polymers and returns all valid .txt file paths.
    """
    all_files = []
    print(f"--- Scanning {len(polymer_list)} polymer folders ---")
    for polymer_name in polymer_list:
        atr_path = os.path.join(base_dir, polymer_name, "ATR")
        
        if not os.path.isdir(atr_path):
            continue

        # Find all .txt files in the ATR directory
        files = glob.glob(os.path.join(atr_path, "*.txt"))
        
        valid_count = 0
        for f_path in files:
            basename = os.path.basename(f_path)
            # Exclude any pre-calculated average files
            if 'average' not in basename.lower():
                all_files.append(f_path)
                valid_count += 1
                
        if valid_count > 0:
            print(f"  Found {valid_count} valid spectra in {polymer_name}")
            
    return all_files

def copy_files(sampled_list, output_dir, counters_dict):
    """
    Copies and renames a list of sampled files to the output directory.
    """
    files_copied = 0
    for f_path in sampled_list:
        try:
            # Extract polymer name from path
            polymer_name = os.path.basename(os.path.dirname(os.path.dirname(f_path)))
            
            # Clean name for {polymer_name}_{number}.txt format
            cleaned_name = polymer_name.replace(' ', '_').replace('-', '_')
            
            # Get new number for this polymer to avoid overwrites
            count = counters_dict.get(cleaned_name, 1)
            
            # Format: Polypropylene_1.txt, Polypropylene_2.txt, etc.
            new_filename = f"{cleaned_name}_{count}.txt"
            dest_path = os.path.join(output_dir, new_filename)
            
            shutil.copy2(f_path, dest_path)
            
            # Update the counter for this specific polymer
            counters_dict[cleaned_name] = count + 1
            files_copied += 1
            
        except Exception as e:
            print(f"  [Error] Failed to copy {f_path}: {e}")
            
    return files_copied, counters_dict

def create_ood_dataset():
    """
    Main function to build the OOD test set.
    """
    
    # --- 1. Configuration ---
    
    # Source directory
    base_dir = r"{directory}"
    # Destination directory
    output_dir = r"{directory}"
    
    # Your 16 "In-Class" (In-Distribution) polymers
    CLASS_MAP = {
        0: "Polyvinyl chloride",
        1: "Polyurethane",
        2: "Polystyrene",
        3: "Polypropylene - flame retardant",
        4: "Polypropylene - green pigment",
        5: "Polypropylene - white pigment",
        6: "Polypropylene - red pigment",
        7: "Polypropylene - glass fibers",
        8: "Polypropylene with CaCO3 pigment",
        9: "Polypropylene",
        10: "Polyethylene terephthalate",
        11: "Polyester",
        12: "Polyethylene",
        13: "Polyamide",
        14: "Low-density polyethylene",
        15: "High-density polyethylene"
    }
    
    # Sampling targets
    TOTAL_SAMPLES = 104
    IN_CLASS_TARGET = 52
    OUT_CLASS_TARGET = 52
    
    # --- 2. Create Output Directory ---
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory confirmed: {output_dir}\n")

    # --- 3. Categorize Polymer Folders ---
    in_class_names = set(CLASS_MAP.values())
    utility_dirs = {"spectral_plots", "ATR_plots", "OOD_FTIR"} # Folders to ignore
    
    in_class_polymers = []
    out_class_polymers = []
    
    print("Scanning for polymer directories...")
    all_polymer_dirs = [
        d for d in os.listdir(base_dir) 
        if os.path.isdir(os.path.join(base_dir, d))
    ]
    
    for polymer in all_polymer_dirs:
        if polymer in utility_dirs:
            continue
        
        if polymer in in_class_names:
            in_class_polymers.append(polymer)
        else:
            out_class_polymers.append(polymer)
            
    print(f"Found {len(in_class_polymers)} 'In-Class' polymer types.")
    print(f"Found {len(out_class_polymers)} 'Out-of-Class' polymer types.\n")

    # --- 4. Find All Available Spectra ---
    print("Searching for 'In-Class' spectra...")
    in_class_files = find_spectra(in_class_polymers, base_dir)
    print(f"Total 'In-Class' files found: {len(in_class_files)}\n")
    
    print("Searching for 'Out-of-Class' spectra...")
    out_class_files = find_spectra(out_class_polymers, base_dir)
    print(f"Total 'Out-of-Class' files found: {len(out_class_files)}\n")

    # --- 5. Check if Sampling is Possible ---
    if len(in_class_files) < IN_CLASS_TARGET:
        print(f"[Error] Not enough 'In-Class' files. Found {len(in_class_files)}, need {IN_CLASS_TARGET}.")
        return
        
    if len(out_class_files) < OUT_CLASS_TARGET:
        print(f"[Error] Not enough 'Out-of-Class' files. Found {len(out_class_files)}, need {OUT_CLASS_TARGET}.")
        return
        
    print("Sufficient spectra found. Proceeding with sampling...")

    # --- 6. Perform Random Sampling ---
    sampled_in_class = random.sample(in_class_files, IN_CLASS_TARGET)
    sampled_out_class = random.sample(out_class_files, OUT_CLASS_TARGET)
    
    print(f"Randomly selected {len(sampled_in_class)} 'In-Class' files.")
    print(f"Randomly selected {len(sampled_out_class)} 'Out-of-Class' files.\n")

    # --- 7. Copy and Rename Files ---
    print(f"Copying files to {output_dir}...")
    
    # ensures unique filenames
    polymer_counters = {}
    
    in_copied, polymer_counters = copy_files(sampled_in_class, output_dir, polymer_counters)
    out_copied, polymer_counters = copy_files(sampled_out_class, output_dir, polymer_counters)
    
    total_copied = in_copied + out_copied

    print("\n--- Process Complete ---")
    print(f"Copied {in_copied} 'In-Class' files.")
    print(f"Copied {out_copied} 'Out-of-Class' files.")
    print(f"Total files in {output_dir}: {total_copied} / {TOTAL_SAMPLES}")

if __name__ == "__main__":
    create_ood_dataset()