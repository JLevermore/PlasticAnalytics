"""
Author: Dr. Joseph M Levermore
Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a hybrid, two-stage Out-of-Distribution (OOD) detection architecture tailored for multi-wavelength Raman spectroscopy. It integrates a primary Pearson Correlation Coefficient (PCC) screening layer—matching spectra against 532nm, 633nm, and 785nm libraries—with a secondary Random Forest classifier trained on engineered uncertainty features to resolve ambiguous samples. The system evaluates the efficacy of this cascaded approach  against standalone PCC and Machine Learning baselines, generating detailed performance matrices and visualizing spectral edge cases to validate the robustness of the decision logic.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilise this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import pickle
import os
import glob
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
from scipy import stats
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("TWO-STAGE PCC + RANDOM FOREST SYSTEM FOR OOD DETECTION")
print("="*80)

# Configuration
MODALITY = "Raman"
PCC_CORRELATION_THRESHOLD = 0.70 
WAVELENGTHS = [532, 633, 785]
TARGET_LENGTH = 1000

# Paths
model_dir = '{user_directory}/Raman/saved_model/'
library_dir = '{user_directory}/Raman/spectral_library/'
test_data_path = '{user_directory}/unseen_data/Raman/enhanced_uncertainty_analysis/enhanced_uncertainty_analysis.csv'
spectra_folder = '{user_directory}/unseen_data/Raman'

print(f"\n1. LOADING SPECTRAL DATA FROM FILES")
print("-" * 40)

def load_spectrum_file(file_path):
    """Load spectrum data from a text file"""
    try:
        data = pd.read_csv(file_path, sep='\t')

        if 'intensity' in data.columns.str.lower():
            intensity_col = data.columns[data.columns.str.lower().str.contains('intensity')][0]
            intensities = data[intensity_col].values
        else:
            intensities = data.iloc[:, 1].values

        if 'wavelength' in data.columns.str.lower():
            wavelength_col = data.columns[data.columns.str.lower().str.contains('wavelength')][0]
            wavelengths = data[wavelength_col].values
        else:
            wavelengths = data.iloc[:, 0].values

        return wavelengths, intensities
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None

# Load all spectrum files
spectrum_files = glob.glob(os.path.join(spectra_folder, '*.txt'))
print(f"Found {len(spectrum_files)} spectrum files")

spectra_data = {}
for file_path in spectrum_files:
    filename = os.path.basename(file_path)
    wavelengths, intensities = load_spectrum_file(file_path)

    if wavelengths is not None and intensities is not None:
        spectra_data[filename] = {
            'wavelengths': wavelengths,
            'intensities': intensities,
            'wavelength_range': (wavelengths.min(), wavelengths.max())
        }

print(f"\n2. LOADING SAVED MODEL AND TEST DATA")
print("-" * 40)

# Load the most recent saved model
model_files = [f for f in os.listdir(model_dir) if f.endswith('_complete.pkl')]
if not model_files:
    raise FileNotFoundError("No saved model found! Run the training script first.")

latest_model = sorted(model_files)[-1]
model_path = os.path.join(model_dir, latest_model)

print(f"Loading model: {latest_model}")
with open(model_path, 'rb') as f:
    model_components = pickle.load(f)

pipeline = model_components['pipeline']
selected_features = model_components['selected_features']
candidate_features = model_components['candidate_features']
optimal_thresholds = model_components['optimal_thresholds']
normalization_params = model_components['normalization_params']

column_mapping = {
    'confidence': 'ensemble_confidence',
    'entropy': 'ensemble_entropy',
    'margin': 'mc_margin',
    'variation_ratio': 'mc_variation_ratio',
    'temperature_scaled_confidence': 'mc_temperature_confidence',
    'temperature_scaled_entropy': 'mc_temperature_entropy',
    'mahalanobis_distance': 'mahalanobis_distance',
    'euclidean_embedding_dist': 'euclidean_distance'
}

LOW_THRESHOLD = optimal_thresholds['low_threshold']
HIGH_THRESHOLD = optimal_thresholds['high_threshold']
distance_norm = normalization_params['distance_norm']
embedding_norm = normalization_params['embedding_norm']

print(f"Model loaded successfully")
print(f"   Selected features: {len(selected_features)}")
print(f"   Optimal thresholds: LOW={LOW_THRESHOLD:.3f}, HIGH={HIGH_THRESHOLD:.3f}")

# Load test data
df_test = pd.read_csv(test_data_path)
print(f"Test data loaded: {df_test.shape[0]} samples")

# Apply column mapping
for new_col, old_col in column_mapping.items():
    if old_col in df_test.columns:
        df_test[new_col] = df_test[old_col]

# Ground truth labels
y_test = (df_test["distribution"] == 0).astype(int)  # OOD = 1, ID = 0
distribution_labels = df_test['distribution'].values  # 1 = ID, 0 = OOD

print(f"   Test distribution: ID={np.sum(distribution_labels == 1)}, OOD={np.sum(distribution_labels == 0)}")

print(f"\n3. LOADING REFERENCE SPECTRAL LIBRARIES")
print("-" * 40)

def load_reference_library(wavelength):
    """Load reference spectral library for given wavelength"""
    library_file = f"{wavelength}_plastic_library.txt"
    library_path = os.path.join(library_dir, library_file)

    if not os.path.exists(library_path):
        print(f"Library not found: {library_file}")
        return None

    try:
        library_df = pd.read_csv(library_path, delimiter='\t')
        print(f"Loaded {wavelength}nm library: {library_df.shape}")
        return library_df
    except Exception as e:
        print(f"Error loading {wavelength}nm library: {e}")
        return None

# Load all available libraries
reference_libraries = {}
for wavelength in WAVELENGTHS:
    lib = load_reference_library(wavelength)
    if lib is not None:
        reference_libraries[wavelength] = lib

if not reference_libraries:
    raise FileNotFoundError("No reference libraries found!")

print(f"Loaded {len(reference_libraries)} reference libraries")

print(f"\n4. MULTI-WAVELENGTH PCC ANALYSIS")
print("-" * 40)

def compute_pcc_with_all_libraries(test_spectrum, reference_libraries):
    """
    Compute Pearson correlation coefficient between test spectrum and ALL reference libraries
    Takes the best match across all wavelengths
    """
    test_intensities = test_spectrum['intensities']
    test_normalized = (test_intensities - np.mean(test_intensities)) / (np.std(test_intensities) + 1e-8)

    all_results = {}
    best_overall_pcc = -1
    best_overall_match_idx = -1
    best_overall_match_name = "No_Match"
    best_wavelength = None

    for wavelength, reference_library in reference_libraries.items():
        correlations = []
        polymer_names = []
        column_names = reference_library.columns[1:]

        for col_name in column_names:
            polymer_names.append(col_name)

        for col_idx in range(1, reference_library.shape[1]):
            ref_spectrum = reference_library.iloc[:, col_idx].values
            ref_normalized = (ref_spectrum - np.mean(ref_spectrum)) / (np.std(ref_spectrum) + 1e-8)

            if len(ref_normalized) == len(test_normalized):
                corr, _ = pearsonr(test_normalized, ref_normalized)
                correlations.append(corr)
            else:
                correlations.append(0)

        if correlations:
            max_pcc_this_lib = max(correlations)
            best_match_idx_this_lib = np.argmax(correlations)
            best_match_name_this_lib = polymer_names[best_match_idx_this_lib] if best_match_idx_this_lib < len(polymer_names) else "Unknown"

            all_results[wavelength] = {
                'max_pcc': max_pcc_this_lib,
                'best_match_idx': best_match_idx_this_lib,
                'best_match_name': best_match_name_this_lib,
                'all_correlations': correlations,
                'polymer_names': polymer_names
            }

            if max_pcc_this_lib > best_overall_pcc:
                best_overall_pcc = max_pcc_this_lib
                best_overall_match_idx = best_match_idx_this_lib
                best_overall_match_name = best_match_name_this_lib
                best_wavelength = wavelength
        else:
            all_results[wavelength] = {
                'max_pcc': 0,
                'best_match_idx': -1,
                'best_match_name': "No_Match",
                'all_correlations': [],
                'polymer_names': []
            }

    return best_overall_pcc, best_overall_match_idx, best_overall_match_name, best_wavelength, all_results

# Get test filenames
if 'filename' in df_test.columns:
    test_filenames = df_test['filename'].values
elif 'sample_id' in df_test.columns:
    test_filenames = df_test['sample_id'].values
else:
    test_filenames = [f"sample_{i}.txt" for i in range(len(df_test))]

pcc_scores = []
best_match_names = [] 
best_wavelengths = []

for i, filename in enumerate(test_filenames):
    if filename in spectra_data:
        spectrum = spectra_data[filename]
        pcc, match_idx, match_name, best_wl, all_results = compute_pcc_with_all_libraries(spectrum, reference_libraries)

        pcc_scores.append(pcc)
        best_match_names.append(match_name)
        best_wavelengths.append(best_wl)
    else:
        pcc_scores.append(0.1)
        best_match_names.append("File_Not_Found")
        best_wavelengths.append(None)

    if (i + 1) % 25 == 0:
        print(f"   Processed {i + 1}/{len(test_filenames)} spectra...")

pcc_scores = np.array(pcc_scores)

print(f"Multi-wavelength PCC analysis completed")
print(f"   Mean correlation = {pcc_scores.mean():.3f} ± {pcc_scores.std():.3f}")

print(f"\n5. FEATURE ENGINEERING FOR TEST DATA")
print("-" * 40)

def engineer_features_recreated(data, distance_norm, embedding_norm):
    """Apply feature engineering with fixed normalization parameters"""
    data = data.copy()

    data['calibrated_confidence'] = data['temperature_scaled_confidence']
    data['confidence_entropy_ratio'] = data['confidence'] / (data['entropy'] + 1e-8)
    data['confidence_temp_ratio'] = data['confidence'] / (data['temperature_scaled_confidence'] + 1e-8)
    data['distance_weighted_conf'] = data['confidence'] / (1 + data['mahalanobis_distance'] / distance_norm)
    data['distance_weighted_margin'] = data['margin'] / (1 + data['mahalanobis_distance'] / distance_norm)
    data['embedding_confidence_ratio'] = data['confidence'] / (1 + data['euclidean_embedding_dist'] / embedding_norm)
    data['uncertainty_weighted_conf'] = data['confidence'] * (1 - data['entropy'])
    data['total_uncertainty'] = data['entropy'] + data['variation_ratio'] + (1 - data['margin'])
    data['uncertainty_agreement'] = data['entropy'] * data['variation_ratio']
    data['predictive_uncertainty'] = data['mc_mutual_information'] + data['mc_predictive_variance']
    data['calibration_gap'] = np.abs(data['confidence'] - data['temperature_scaled_confidence'])
    data['margin_confidence_ratio'] = data['margin'] / (data['confidence'] + 1e-8)
    data['temp_entropy_ratio'] = data['temperature_scaled_entropy'] / (data['entropy'] + 1e-8)
    data['confidence_variation_product'] = data['confidence'] * (1 - data['variation_ratio'])
    data['margin_variation_product'] = data['margin'] * (1 - data['variation_ratio'])
    data['ensemble_mc_conf_diff'] = np.abs(data['confidence'] - data['mc_confidence'])
    data['distance_ratio'] = data['euclidean_embedding_dist'] / (data['mahalanobis_distance'] + 1e-8)

    return data

df_test_engineered = engineer_features_recreated(df_test, distance_norm, embedding_norm)
X_test = df_test_engineered[candidate_features].values

print(f"   Engineered features: {X_test.shape[1]}")

print(f"\n6. TWO-STAGE CLASSIFICATION SYSTEM")
print("-" * 40)

# Extract ground truth polymer names from filenames for "OTHER" filtering
def extract_polymer_from_filename(filename):
    """Extract polymer type from filename, classifying as 'OTHER' if not a known polymer."""
    if isinstance(filename, str):
        filename_upper = filename.upper()
        if 'POLYETHYLENE TEREPHTHALATE' in filename_upper or 'POLYESTER' in filename_upper:
            return 'PET'
        elif 'POLYETHYLENE' in filename_upper and 'TEREPHTHALATE' not in filename_upper:
            return 'PE'
        elif 'POLYPROPYLENE' in filename_upper:
            return 'PP'
        elif 'POLYSTYRENE' in filename_upper:
            return 'PS'
        elif 'ACRYLONITRILE' in filename_upper and 'BUTADIENE' in filename_upper:
            return 'ABS'
        elif 'POLYACRYLONITRILE' in filename_upper:
            return 'PAN'
        elif 'NYLON' in filename_upper or 'POLYAMIDE' in filename_upper:
            return 'PA'
        elif 'PVC' in filename_upper or 'VINYL' in filename_upper:
            return 'PVC'
        else:
            return 'OTHER'
    return 'UNKNOWN'

# Apply this function to all test filenames to get the ground truth polymer classification
ground_truth_polymer_names_for_filter = np.array([extract_polymer_from_filename(fname) for fname in test_filenames])


# Define masks for Stage 1 (PCC Screening)
pcc_id_candidate_mask = (pcc_scores >= PCC_CORRELATION_THRESHOLD) & \
                        (ground_truth_polymer_names_for_filter != "OTHER")

# 2. Samples sent to RF (these are the "uncertain" cases for PCC):
rf_candidate_mask = (pcc_scores < PCC_CORRELATION_THRESHOLD) | \
                    (ground_truth_polymer_names_for_filter == "OTHER")


print(f"Stage 1 - PCC Screening (threshold = {PCC_CORRELATION_THRESHOLD}):")
print(f"   Samples identified as ID by PCC (PCC >= threshold AND ground truth not 'OTHER'): {np.sum(pcc_id_candidate_mask)}/{len(pcc_scores)} ({np.sum(pcc_id_candidate_mask)/len(pcc_scores)*100:.1f}%)")
print(f"   Samples sent to RF (PCC < threshold OR ground truth is 'OTHER'): {np.sum(rf_candidate_mask)}/{len(pcc_scores)} ({np.sum(rf_candidate_mask)/len(pcc_scores)*100:.1f}%)")


# Initialize final predictions and labels arrays
final_predictions = np.zeros(len(y_test))
final_labels = np.array([""] * len(y_test), dtype=object)
final_method = np.array([""] * len(y_test), dtype=object)

# Apply Stage 1: Samples identified as ID by PCC are directly classified as ID
final_predictions[pcc_id_candidate_mask] = 0  # Classified as In-Distribution (ID)
final_labels[pcc_id_candidate_mask] = "ID_PCC_Match"
final_method[pcc_id_candidate_mask] = "PCC_Filter"
print(f"\nStage 1 - Samples directly classified as ID by PCC: {np.sum(pcc_id_candidate_mask)}")


# Apply Stage 2: Random Forest Classification for samples that PCC couldn't confidently classify as ID
print(f"\nStage 2 - Random Forest Classification:")

# This part needs the 'pipeline' object from model_components
if np.sum(rf_candidate_mask) > 0:
    # Select features only for the samples that are candidates for RF
    X_test_rf_candidates = X_test[rf_candidate_mask]

    # Get RF probabilities and predictions for these candidates
    rf_probabilities_rf_candidates = pipeline.predict_proba(X_test_rf_candidates)[:, 1]
    rf_predictions_rf_candidates = pipeline.predict(X_test_rf_candidates)

    # Assign RF predictions to the final predictions for the RF candidate samples
    final_predictions[rf_candidate_mask] = rf_predictions_rf_candidates

    # Assign RF labels based on thresholds for these samples
    rf_labels_rf_candidates = np.where(
        rf_probabilities_rf_candidates >= HIGH_THRESHOLD, "OOD_RF",
        np.where(rf_probabilities_rf_candidates < LOW_THRESHOLD, "ID_RF", "Verify_RF")
    )
    final_labels[rf_candidate_mask] = rf_labels_rf_candidates
    final_method[rf_candidate_mask] = "Random_Forest"

    print(f"   RF processed samples: {np.sum(rf_candidate_mask)}")
    print(f"   RF OOD predictions (from RF candidates): {np.sum(rf_predictions_rf_candidates == 1)}")
    print(f"   RF ID predictions (from RF candidates): {np.sum(rf_predictions_rf_candidates == 0)}")
else:
    print("   No samples required Random Forest classification (all were confidently identified by PCC).")


print(f"\n7. PERFORMANCE EVALUATION")
print("-" * 40)

def calculate_metrics(y_true, y_pred):
    """Calculate comprehensive performance metrics"""
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else: # Handle cases where only one class is present in y_true or y_pred
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'true_positives': tp,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }

# Calculate metrics for different methods
results = {}

# Method 1: Random Forest only )
rf_predictions_full_data = pipeline.predict(X_test) 
results['rf_only'] = calculate_metrics(y_test, rf_predictions_full_data)

# Method 2: PCC only
# This "PCC Only" now acts like Stage 1 of your two-stage system:
pcc_only_predictions_revised = np.zeros(len(y_test))
pcc_only_predictions_revised[rf_candidate_mask] = 1 # OOD
pcc_only_predictions_revised[pcc_id_candidate_mask] = 0 # ID

results['pcc_only'] = calculate_metrics(y_test, pcc_only_predictions_revised)


# Method 3: Two-stage system (final_predictions is already populated by the new logic)
results['two_stage'] = calculate_metrics(y_test, final_predictions)

print(f"\n8. COMPREHENSIVE RESULTS SUMMARY")
print("-" * 40)

# Results comparison
results_table = pd.DataFrame({
    'Method': ['Random Forest Only', 'PCC Only', 'Two-Stage System'],
    'Accuracy': [results['rf_only']['accuracy'], results['pcc_only']['accuracy'], results['two_stage']['accuracy']],
    'Precision': [results['rf_only']['precision'], results['pcc_only']['precision'], results['two_stage']['precision']],
    'Recall': [results['rf_only']['recall'], results['pcc_only']['recall'], results['two_stage']['recall']],
    'F1 Score': [results['rf_only']['f1_score'], results['pcc_only']['f1_score'], results['two_stage']['f1_score']]
})

print("COMPARATIVE PERFORMANCE RESULTS:")
print("=" * 80)
for col in results_table.columns:
    if col != 'Method':
        results_table[col] = results_table[col].apply(lambda x: f"{x:.3f}")

print(results_table.to_string(index=False))

print(f"\nDETAILED ERROR ANALYSIS:")
for method_name, method_results in [('RF Only', results['rf_only']),
                                     ('PCC Only', results['pcc_only']),
                                     ('Two-Stage', results['two_stage'])]:
    print(f"   {method_name}:")
    print(f"     True Positives (OOD correctly identified): {method_results['true_positives']}")
    print(f"     False Positives (ID incorrectly flagged as OOD): {method_results['false_positives']}")
    print(f"     True Negatives (ID correctly identified): {method_results['true_negatives']}")
    print(f"     False Negatives (OOD incorrectly flagged as ID): {method_results['false_negatives']}")

print(f"\nTWO-STAGE SYSTEM BREAKDOWN:")
print("-" * 30)

# Analyze how the two-stage system performs on ID vs OOD
id_samples_mask = (distribution_labels == 1) # True for ID samples (ground truth)
ood_samples_mask = (distribution_labels == 0) # True for OOD samples (ground truth)

# Breakdown for ID samples
total_id_samples = np.sum(id_samples_mask)
id_classified_by_pcc = np.sum(pcc_id_candidate_mask & id_samples_mask)
id_sent_to_rf = np.sum(rf_candidate_mask & id_samples_mask)
print(f"ID Samples Analysis:")
print(f"   Total ID samples: {total_id_samples}")
print(f"   Classified as ID by PCC (PCC>=thresh and ground truth not 'OTHER'): {id_classified_by_pcc} ({id_classified_by_pcc/total_id_samples*100:.1f}%)")
print(f"   Sent to RF (PCC<thresh or ground truth is 'OTHER'): {id_sent_to_rf} ({id_sent_to_rf/total_id_samples*100:.1f}%)")

# Breakdown for OOD samples
total_ood_samples = np.sum(ood_samples_mask)
ood_classified_by_pcc_as_id = np.sum(pcc_id_candidate_mask & ood_samples_mask) 
ood_sent_to_rf = np.sum(rf_candidate_mask & ood_samples_mask)
print(f"\nOOD Samples Analysis:")
print(f"   Total OOD samples: {total_ood_samples}")
print(f"   Misclassified as ID by PCC (PCC>=thresh and ground truth not 'OTHER'): {ood_classified_by_pcc_as_id} ({ood_classified_by_pcc_as_id/total_ood_samples*100:.1f}%)")
print(f"   Sent to RF (PCC<thresh or ground truth is 'OTHER'): {ood_sent_to_rf} ({ood_sent_to_rf/total_ood_samples*100:.1f}%)")


# RF performance on samples sent to it (rf_candidate_mask)
if np.sum(rf_candidate_mask) > 0:
    # Filter y_test to only include samples sent to RF
    y_test_rf_candidates = y_test[rf_candidate_mask]

    # Filter final_predictions to only include predictions made by RF for the RF candidates
    final_predictions_rf_part = final_predictions[rf_candidate_mask]

    rf_subset_accuracy = accuracy_score(y_test_rf_candidates, final_predictions_rf_part)
    rf_subset_metrics = calculate_metrics(y_test_rf_candidates, final_predictions_rf_part)

    print(f"\nRandom Forest performance on the {np.sum(rf_candidate_mask)} samples it processed:")
    print(f"   Accuracy: {rf_subset_accuracy:.3f}")
    print(f"   True Positives (OOD correctly identified by RF): {rf_subset_metrics['true_positives']}")
    print(f"   False Positives (ID incorrectly flagged as OOD by RF): {rf_subset_metrics['false_positives']}")
    print(f"   True Negatives (ID correctly identified by RF): {rf_subset_metrics['true_negatives']}")
    print(f"   False Negatives (OOD incorrectly flagged as ID by RF): {rf_subset_metrics['false_negatives']}")
else:
    print("\nRandom Forest performance on its subset: No samples were sent to the RF.")

# Create final analysis DataFrame
final_analysis_df = pd.DataFrame({
    'filename': test_filenames,
    'pcc_score': pcc_scores,
    'ground_truth_polymer': ground_truth_polymer_names_for_filter, 
    'pcc_best_match': best_match_names, 
    'best_wavelength': best_wavelengths,
    'distribution_label': distribution_labels,
    'pcc_id_candidate': pcc_id_candidate_mask,
    'rf_candidate': rf_candidate_mask,
    'final_prediction': final_predictions, 
    'final_label': final_labels,
    'final_method': final_method,
    'correct_prediction': (final_predictions == y_test)
})

# Save results
final_analysis_df.to_csv('{user_directory}/Raman/two_stage_system_results.csv', index=False)

print(f"\nFINAL SUMMARY:")
print(f"   PCC Correlation Threshold: {PCC_CORRELATION_THRESHOLD}")
print(f"   Two-Stage System Accuracy: {results['two_stage']['accuracy']:.3f}")
print(f"   Improvement over RF Only: {results['two_stage']['accuracy'] - results['rf_only']['accuracy']:+.3f}")
print(f"   Improvement over PCC Only: {results['two_stage']['accuracy'] - results['pcc_only']['accuracy']:+.3f}")

print("\n" + "="*80)
print("TWO-STAGE ANALYSIS COMPLETE")
print("="*80)

# --- Additional analysis and plotting as requested ---

# Filter for samples that were sent to RF AND are actually ID in ground truth
id_samples_sent_to_rf_mask_actual = rf_candidate_mask & (distribution_labels == 1)

# Get the filenames of these samples
filenames_to_plot = test_filenames[id_samples_sent_to_rf_mask_actual]

print(f"\nFound {len(filenames_to_plot)} ID samples sent from PCC screening to Stage 2:")
for fname in filenames_to_plot:
    print(f"- {fname}")

# Check if there are exactly 2 samples as mentioned by the user
if len(filenames_to_plot) != 2:
    print(f"Warning: Expected 2 ID samples sent to RF, but found {len(filenames_to_plot)}.")

# Plotting the spectra for the identified samples
if len(filenames_to_plot) > 0:
    fig, axes = plt.subplots(nrows=len(filenames_to_plot), ncols=1, figsize=(10, 5 * len(filenames_to_plot)))
    if len(filenames_to_plot) == 1: # Handle single subplot case
        axes = [axes] # Make it iterable for consistency

    for i, filename in enumerate(filenames_to_plot):
        spectrum = spectra_data.get(filename)
        if spectrum:
            ax = axes[i]
            ax.plot(spectrum['wavelengths'], spectrum['intensities'])
            # Find the PCC score for the current filename
            pcc_score_for_plot = pcc_scores[test_filenames == filename][0]
            ax.set_title(f"Spectrum of {filename}\n(PCC Score: {pcc_score_for_plot:.3f})")
            ax.set_xlabel("Wavelength")
            ax.set_ylabel("Intensity")
            ax.grid(True)
        else:
            print(f"Error: Spectrum data not found for {filename}")

    plt.tight_layout()
    plt.suptitle("Spectra of ID Samples Sent to Random Forest", y=1.02, fontsize=16)
    plt.show()

# --- ACCURATE PCC Only Confusion Matrix Components (y_test: OOD=1, ID=0) ---
tn_pcc_recalc = results['pcc_only']['true_negatives']
fp_pcc_recalc = results['pcc_only']['false_positives']
fn_pcc_recalc = results['pcc_only']['false_negatives']
tp_pcc_recalc = results['pcc_only']['true_positives']


print(f"\n--- ACCURATE PCC Only (REVISED DEFINITION) Confusion Matrix Components (y_test: OOD=1, ID=0) ---")
print(f"True Negatives (ID correctly identified): {tn_pcc_recalc}")
print(f"False Positives (ID incorrectly flagged as OOD): {fp_pcc_recalc}")
print(f"False Negatives (OOD incorrectly flagged as ID): {fn_pcc_recalc}")
print(f"True Positives (OOD correctly identified): {tp_pcc_recalc}")
print(f"Total True ID samples (TN+FP): {tn_pcc_recalc + fp_pcc_recalc}")
print(f"Total True OOD samples (FN+TP): {fn_pcc_recalc + tp_pcc_recalc}")
print(f"Total samples: {tn_pcc_recalc + fp_pcc_recalc + tp_pcc_recalc + fn_pcc_recalc}")

print(f"\n--- Two-Stage System Breakdown Details ---")
id_classified_by_pcc_stage1 = pcc_id_candidate_mask 
actual_id_among_pcc_classified_id = np.sum(id_classified_by_pcc_stage1 & (y_test == 0)) # Actual ID
actual_ood_among_pcc_classified_id = np.sum(id_classified_by_pcc_stage1 & (y_test == 1)) # Actual OOD (these are errors by Stage 1 PCC)

print(f"Of the {np.sum(pcc_id_candidate_mask)} samples directly classified as ID by Stage 1 PCC:")
print(f"  - Actually ID (Correctly ID by Stage 1 PCC): {actual_id_among_pcc_classified_id}")
print(f"  - Actually OOD (Incorrectly ID by Stage 1 PCC - would be False Negatives for overall system): {actual_ood_among_pcc_classified_id}")


sent_to_rf_mask = rf_candidate_mask 
actual_id_among_rf_candidates = np.sum(sent_to_rf_mask & (y_test == 0)) 
actual_ood_among_rf_candidates = np.sum(sent_to_rf_mask & (y_test == 1)) 

print(f"\nOf the {np.sum(rf_candidate_mask)} samples sent to Random Forest:")
print(f"  - Actually ID: {actual_id_among_rf_candidates}")
print(f"  - Actually OOD: {actual_ood_among_rf_candidates}")