"""
Author: Dr. Joseph M Levermore
Date: 10.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This library script provides the core analytical engine for Raman spectral analysis, specifically designed for Out-of-Distribution (OOD) detection. It implements advanced neural network architectures (OptimizedSpectralCNN with SE blocks) and a comprehensive `RamanOODAnalyzer` class. Key features include dynamic model loading, intelligent reference library management, and a robust two-stage inference logic that combines Pearson Correlation Coefficient (PCC) screening with deep learning-based uncertainty metrics (Mahalanobis distance, Monte Carlo dropout entropy) 

[Image of neural network architecture]
 to classify spectra and identify anomalies in real-time or batch processing modes.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilise this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import os
import glob
import json
import warnings
import re
import numpy as np
import pandas as pd
import joblib
from scipy.stats import pearsonr
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings('ignore')

class SEBlock_Optimized(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock_Optimized, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(channel // reduction, 1), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(channel // reduction, 1), channel, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class ImprovedResidualModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dropout_rate=0.2):
        super(ImprovedResidualModule, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout_rate)
        self.se_block = SEBlock_Optimized(out_channels)
        self.match_channels = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
    def forward(self, x):
        residual = x if self.match_channels is None else self.match_channels(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.se_block(out)
        out += residual
        out = F.relu(out)
        return out

class OptimizedSpectralCNN(nn.Module):
    def __init__(self, num_classes, config):
        super(OptimizedSpectralCNN, self).__init__()
        self.config = config
        self.conv1 = nn.Conv1d(1, config['initial_channels'], kernel_size=config['initial_kernel'], stride=1, padding=config['initial_kernel']//2)
        self.bn1 = nn.BatchNorm1d(config['initial_channels'])
        self.residual_layers = nn.ModuleList()
        in_channels = config['initial_channels']
        for i in range(config['num_residual_blocks']):
            out_channels = config['channels_progression'][min(i, len(config['channels_progression'])-1)]
            kernel_size = config['kernel_sizes'][i % len(config['kernel_sizes'])]
            self.residual_layers.append(ImprovedResidualModule(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size//2, dropout_rate=config['dropout_rate']))
            in_channels = out_channels
        self.pool = nn.MaxPool1d(kernel_size=config['pool_size'], stride=config['pool_size'])
        self.feature_size = self._get_conv_output_size(config['input_length'])
        fc_layers = []
        prev_size = self.feature_size
        for i, fc_size in enumerate(config['fc_layers']):
            fc_layers.append(nn.Linear(prev_size, fc_size))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(config['dropout_rate']))
            prev_size = fc_size
        fc_layers.append(nn.Linear(prev_size, num_classes))
        self.fc_layers = nn.Sequential(*fc_layers)
    def _get_conv_output_size(self, input_length):
        length = input_length // self.config['pool_size']
        final_channels = self.config['channels_progression'][-1]
        return length * final_channels
    def forward(self, x, return_features=False):
        x = F.relu(self.bn1(self.conv1(x)))
        for layer in self.residual_layers:
            x = layer(x)
        x = self.pool(x)
        features = x.view(x.size(0), -1)
        output = self.fc_layers(features)
        if return_features:
            return output, features
        return output
    
def load_ood_model(model_dir):
    """
    Loads the latest OOD model, scaler, and config using the 'latest_ood_model.json' reference.
    """
    try:
        json_path = os.path.join(model_dir, 'latest_ood_model.json')
        if not os.path.exists(json_path):
            return _load_ood_model_legacy(model_dir)
        

        with open(json_path, 'r') as f:
            paths = json.load(f)
        base_dir = os.path.dirname(json_path)

        # Handle both absolute and relative paths
        model_path = paths['latest_model'] if os.path.isabs(paths['latest_model']) else os.path.join(base_dir, paths['latest_model'])
        scaler_path = paths['latest_scaler'] if os.path.isabs(paths['latest_scaler']) else os.path.join(base_dir, paths['latest_scaler'])
        config_path = paths['latest_config'] if os.path.isabs(paths['latest_config']) else os.path.join(base_dir, paths['latest_config'])
        # print('model_path', model_path)


        ood_model = joblib.load(model_path)
        ood_scaler = joblib.load(scaler_path)
        with open(config_path, 'r') as f:
            ood_config = json.load(f)

        return ood_model, ood_scaler, ood_config

    except Exception as e:
        warnings.warn(f"Could not load OOD model via JSON ref. Error: {e}")
        return None, None, None

def _load_ood_model_legacy(model_dir):
    """Legacy fallback loader using glob."""

    try:
        model_files = sorted(glob.glob(os.path.join(model_dir, "ood_random_forest_*.pkl")), reverse=True)
        scaler_files = sorted(glob.glob(os.path.join(model_dir, "ood_scaler_*.pkl")), reverse=True)
        config_files = sorted(glob.glob(os.path.join(model_dir, "ood_config_*.json")), reverse=True)
        # print(model_files,scaler_files, config_files)

        
        if not model_files or not scaler_files or not config_files:
            return None, None, None
            
        return joblib.load(model_files[0]), joblib.load(scaler_files[0]), json.load(open(config_files[0]))
    except:
        return None, None, None

def load_reference_library(library_path):
    """
    Loads a spectral library text file, skipping comment lines starting with '#'.
    """
    if not os.path.exists(library_path):
        warnings.warn(f"Library file not found: {library_path}")
        return None, None

    try:
        df = pd.read_csv(library_path, sep='\t', header=0, comment='#')
        
        if df.empty or df.shape[1] < 2:
            warnings.warn(f"Library file {library_path} appears empty or has invalid format.")
            return None, None

        spectra = df.iloc[:, 1:].to_numpy().T
        names = [str(name).strip() for name in df.columns[1:]]
        
        return spectra, names

    except Exception as e:
        warnings.warn(f"Could not load library from {library_path}. Error: {e}")
        return None, None

def _calculate_best_pcc_in_library(spectrum_1d, wavelengths, lib_spectra, lib_names, lib_wavelengths):
    """
    Calculates PCC by interpolating library spectra onto the measured spectrum's wavelength grid.
    This handles cases where ranges differ (e.g. 400-4000 vs 250-3300).
    """
    best_corr, best_match_name, best_match_spectrum = -1.0, "No Match", None
    
    if np.std(spectrum_1d) < 1e-6:
        return -1.0, "Flat Spectrum", None

    # Calculate overlaps to avoid interpolating over huge gaps
    common_min = max(wavelengths.min(), lib_wavelengths.min())
    common_max = min(wavelengths.max(), lib_wavelengths.max())
    
    if common_max - common_min < 100: # Need at least some overlap
         return -1.0, "Insufficient Overlap", None

    # Use common grid for fair comparison
    common_grid = np.linspace(common_min, common_max, 1000)
    
    # Interpolate Measured to Common Grid
    meas_interp = np.interp(common_grid, wavelengths, spectrum_1d)
    
    for i, ref_spectrum in enumerate(lib_spectra):
        # Interpolate Reference to Common Grid
        ref_interp = np.interp(common_grid, lib_wavelengths, ref_spectrum)
        
        if np.std(ref_interp) > 1e-6:
            correlation, _ = pearsonr(meas_interp, ref_interp)
            if not np.isnan(correlation) and correlation > best_corr:
                best_corr = correlation
                best_match_name = lib_names[i]
                best_match_spectrum = ref_spectrum 

    return best_corr, best_match_name, best_match_spectrum

def load_class_statistics(model_dir):
    """
    Loads the pre-calculated class means, inverted covariance matrix, AND the PCA transformer.
    """
    try:
        means_path = os.path.join(model_dir, "class_means.npy")
        cov_path = os.path.join(model_dir, "inv_shared_cov.npy")
        pca_path = os.path.join(model_dir, "pca_transformer.pkl")
        
        if not os.path.exists(means_path) or not os.path.exists(cov_path) or not os.path.exists(pca_path):
            print("One or more statistics files are missing.")
            return None, None, None

        class_means = np.load(means_path)
        inv_shared_cov = np.load(cov_path)
        
        try:
            pca_transformer = joblib.load(pca_path)
            if pca_transformer is None:
                print("Warning: pca_transformer loaded as None.")
        except Exception as e:
            print(f"Failed to load pca_transformer via joblib: {e}")
            pca_transformer = None
        
        return class_means, inv_shared_cov, pca_transformer
        
    except Exception as e:
        warnings.warn(f"Error loading class statistics/PCA: {e}")
        return None, None, None

def check_name_match(ml_name, pcc_name):
    """Helper function to check if ML class name is in PCC name."""
    if pd.isna(ml_name) or pd.isna(pcc_name):
        return 0
    return 1 if str(ml_name) in str(pcc_name) else 0

def get_ensemble_predictions_and_metrics(spectrum_raw, models, scalers, device, class_means, inv_shared_cov, pca_transformer):
    """
    Generate predictions and comprehensive uncertainty metrics from ensemble models.
    """
    eps = 1e-8
    all_logits = []
    all_features = []
    
    for i, model in enumerate(models):
        if spectrum_raw.shape[0] != 1000:
            x_old = np.linspace(0, 1, spectrum_raw.shape[0])
            x_new = np.linspace(0, 1, 1000)
            spectrum_interpolated = np.interp(x_new, x_old, spectrum_raw)
        else:
            spectrum_interpolated = spectrum_raw

        input_tensor = torch.FloatTensor(
            scalers[i].transform(spectrum_interpolated.reshape(1, -1))
        ).unsqueeze(1).to(device)
        
        with torch.no_grad():
            logits, features = model(input_tensor, return_features=True)
            all_logits.append(logits.detach().cpu().numpy().flatten())
            all_features.append(features.detach().cpu().numpy().flatten())

    # 2. Convert to arrays
    logits_mc = np.array(all_logits)
    features_mc = np.array(all_features)
    
    # 3. Calculate probabilities
    exp_mc = np.exp(logits_mc)
    probs_mc = exp_mc / exp_mc.sum(axis=1, keepdims=True)
    mean_probs = np.mean(probs_mc, axis=0)
    
    # 4. Calculate Average Embedding and apply PCA Transform
    avg_embedding_full = np.mean(features_mc, axis=0)
    
    if pca_transformer is not None:
        try:
            avg_embedding_reduced = pca_transformer.transform(avg_embedding_full.reshape(1, -1)).flatten()
        except ValueError:
            avg_embedding_reduced = avg_embedding_full
    else:
        avg_embedding_reduced = avg_embedding_full

    # 5. Basic predictions
    predicted_class = np.argmax(mean_probs)
    confidence = np.max(mean_probs)
    
    # 6. Uncertainty metrics
    predictive_variance_sum = np.sum(np.var(probs_mc, axis=0))
    predictive_entropy = -np.sum(mean_probs * np.log(mean_probs + eps))
    entropies_mc = -np.sum(probs_mc * np.log(probs_mc + eps), axis=1)
    expected_entropy = np.mean(entropies_mc)
    mutual_information = predictive_entropy - expected_entropy
    
    sorted_means = np.sort(mean_probs)
    margin = sorted_means[-1] - sorted_means[-2] if len(sorted_means) > 1 else 1.0
    variation_ratio = 1.0 - confidence
    
    # 7. Temperature Scaling (T=1.5)
    temp_exp_mc = np.exp(logits_mc / 1.5)
    temp_probs_mc = temp_exp_mc / temp_exp_mc.sum(axis=1, keepdims=True)
    temp_mean_probs = np.mean(temp_probs_mc, axis=0)
    temperature_scaled_confidence = np.max(temp_mean_probs)
    temperature_scaled_entropy = -np.sum(temp_mean_probs * np.log(temp_mean_probs + eps))
    
    # 8. Feature-based metrics
    mean_feature_activation = np.mean(features_mc)
    std_feature_activation = np.std(features_mc)
    
    # 9. --- DISTANCE METRICS ---
    mahalanobis_distance = 0.0
    euclidean_embedding_dist = 0.0

    if class_means is not None and inv_shared_cov is not None:
        try:
            # Only calculate if dimensions match
            if class_means.shape[1] == avg_embedding_reduced.shape[0]:
                # Euclidean Distance
                dists_euclid = np.linalg.norm(class_means - avg_embedding_reduced, axis=1)
                euclidean_embedding_dist = float(np.min(dists_euclid))
                
                # Mahalanobis Distance
                diffs = class_means - avg_embedding_reduced
                term1 = diffs @ inv_shared_cov
                mdist_sq = np.sum(term1 * diffs, axis=1)
                mahalanobis_distance = float(np.min(np.sqrt(mdist_sq)))
            else:
                warnings.warn(f"Dimension mismatch for distance calc: Means {class_means.shape[1]} vs Embedding {avg_embedding_reduced.shape[0]}")
        except Exception as e:
            warnings.warn(f"Calculation of distance metrics failed: {e}")

    # 10. --- FEATURE ENGINEERING ---
    calibrated_confidence = temperature_scaled_confidence
    confidence_entropy_ratio = confidence / (predictive_entropy + 1e-8)
    confidence_temp_ratio = confidence / (temperature_scaled_confidence + 1e-8)
    distance_weighted_conf = confidence / (1 + mahalanobis_distance)
    distance_weighted_margin = margin / (1 + mahalanobis_distance)
    embedding_confidence_ratio = confidence / (1 + euclidean_embedding_dist)
    uncertainty_weighted_conf = confidence * (1 - predictive_entropy)
    total_uncertainty = predictive_entropy + variation_ratio + (1 - margin)
    uncertainty_agreement = predictive_entropy * variation_ratio
    predictive_uncertainty = mutual_information + predictive_variance_sum
    calibration_gap = np.abs(confidence - temperature_scaled_confidence)
    margin_confidence_ratio = margin / (confidence + 1e-8)
    temp_entropy_ratio = temperature_scaled_entropy / (predictive_entropy + 1e-8)
    confidence_variation_product = confidence * (1 - variation_ratio)
    margin_variation_product = margin * (1 - variation_ratio)

    # 11. Return comprehensive metrics dictionary
    metrics = {
        'confidence': confidence,
        'calibrated_confidence': calibrated_confidence,
        'predictive_entropy': predictive_entropy,
        'expected_entropy': expected_entropy,
        'mutual_information': mutual_information,
        'predictive_variance_sum': predictive_variance_sum,
        'margin': margin,
        'variation_ratio': variation_ratio,
        'temperature_scaled_entropy': temperature_scaled_entropy,
        'mahalanobis_distance': mahalanobis_distance,
        'euclidean_embedding_dist': euclidean_embedding_dist,
        'mean_feature_activation': mean_feature_activation,
        'std_feature_activation': std_feature_activation,
        'confidence_entropy_ratio': confidence_entropy_ratio,
        'confidence_temp_ratio': confidence_temp_ratio,
        'distance_weighted_conf': distance_weighted_conf,
        'distance_weighted_margin': distance_weighted_margin,
        'embedding_confidence_ratio': embedding_confidence_ratio,
        'uncertainty_weighted_conf': uncertainty_weighted_conf,
        'total_uncertainty': total_uncertainty,
        'uncertainty_agreement': uncertainty_agreement,
        'predictive_uncertainty': predictive_uncertainty,
        'calibration_gap': calibration_gap,
        'margin_confidence_ratio': margin_confidence_ratio,
        'temp_entropy_ratio': temp_entropy_ratio,
        'confidence_variation_product': confidence_variation_product,
        'margin_variation_product': margin_variation_product,
        
        # Aliases
        'entropy': predictive_entropy,
        'euclidean_distance': euclidean_embedding_dist,
        'max_softmax': confidence,
        'max_confidence': confidence,
        'var_ratio': variation_ratio,
        'std': std_feature_activation,
        'mean_activation': mean_feature_activation
    }
    
    return predicted_class, confidence, metrics

def _map_library_name_to_known_class(library_name, mapping_dict):
    """Matches a detailed library name to a standardized model class name."""
    lib_name_lower = library_name.lower().replace('_', ' ')
    for standard_name, search_terms in mapping_dict.items():
        if any(term in lib_name_lower for term in search_terms):
            return standard_name
    return None

def two_step_ood_assessment(uncertainty_metrics, pcc_r2, best_match_name, class_mapping, ood_model, ood_scaler, ood_config):
    """
    Performs OOD detection using Random Forest + PCC Override.
    """
    # Step 1: Run Random Forest OOD Model
    uncertainty_metrics['pcc_r2'] = pcc_r2
    
    # Build feature vector
    feature_vector = []
    for name in ood_config['feature_names']:
        feature_vector.append(uncertainty_metrics.get(name, 0.0))
    
    features_scaled = ood_scaler.transform([feature_vector])
    rf_prob = ood_model.predict_proba(features_scaled)[0, 1]
    
    low_thresh = ood_config['optimal_thresholds']['low_threshold']
    high_thresh = ood_config['optimal_thresholds']['high_threshold']
    
    if rf_prob >= high_thresh:
        rf_decision = "ACCEPT"
        rf_reason = f"High confidence (p={rf_prob:.2f} >= {high_thresh:.2f})"
    elif rf_prob < low_thresh:
        rf_decision = "REJECT_UNCERTAINTY"
        rf_reason = f"Low confidence (p={rf_prob:.2f} < {low_thresh:.2f})"
    else:
        rf_decision = "VERIFY"
        rf_reason = "Moderate confidence (requires verification)"

    # Step 2: Apply PCC / Scope Overrides
    final_decision = rf_decision
    final_reason = rf_reason

    mapped_class = _map_library_name_to_known_class(best_match_name, class_mapping)
    if mapped_class is None:
        final_decision = "REJECT_OUT_OF_SCOPE"
        final_reason = f"Best match '{best_match_name}' is not in the model's known classes"

    pcc_threshold = 0.70
    if 'polyvinyl chloride' in best_match_name.lower():
        pcc_threshold = 0.55
        
    if pcc_r2 < pcc_threshold:
        final_decision = "REJECT_PCC"
        final_reason = f"Low spectral similarity (r²={pcc_r2:.2f} < {pcc_threshold:.2f})"

    return final_decision, final_reason, rf_decision, rf_prob, low_thresh, high_thresh


def _calculate_best_pcc_with_range_matching(spectrum_1d, wavelengths, lib_spectra, lib_names, lib_wavelengths):
    """Correlates a spectrum against a library within the overlapping wavelength range."""
    best_corr, best_match_name, best_match_spectrum = -1.0, "No Match", None
    wv_min, wv_max = wavelengths.min(), wavelengths.max()

    for i, ref_spectrum in enumerate(lib_spectra):
        overlap_mask = (lib_wavelengths >= wv_min) & (lib_wavelengths <= wv_max)

        if np.sum(overlap_mask) < 50:
            continue

        ref_overlap = ref_spectrum[overlap_mask]
        lib_wv_overlap = lib_wavelengths[overlap_mask]

        spectrum_resampled_for_pcc = np.interp(lib_wv_overlap, wavelengths, spectrum_1d)

        if np.std(ref_overlap) > 1e-6 and np.std(spectrum_resampled_for_pcc) > 1e-6:
            correlation, _ = pearsonr(spectrum_resampled_for_pcc, ref_overlap)
            if not np.isnan(correlation) and correlation > best_corr:
                best_corr = correlation
                best_match_name = lib_names[i]
                best_match_spectrum = ref_spectrum

    return best_corr, best_match_name, best_match_spectrum

def pad_spectrum_for_ml(spectrum, wavelengths, reference_spectrum, lib_wavelengths, target_range=(250, 3300), target_points=1000, method='reference'):
    """Pads a partial-range spectrum to the full range required by the ML model."""
    target_wv = np.linspace(target_range[0], target_range[1], target_points)
    padded_spectrum = np.zeros_like(target_wv)
    wv_min, wv_max = wavelengths.min(), wavelengths.max()
    
    if method == 'reference' and reference_spectrum is not None:
        padded_spectrum = np.interp(target_wv, lib_wavelengths, reference_spectrum)
        measured_mask = (target_wv >= wv_min) & (target_wv <= wv_max)
        padded_spectrum[measured_mask] = np.interp(target_wv[measured_mask], wavelengths, spectrum)
    elif method == 'edge' or reference_spectrum is None:
        padded_spectrum = np.interp(target_wv, wavelengths, spectrum, left=spectrum[0], right=spectrum[-1])
        
    return padded_spectrum

class RamanOODAnalyzer:
    def __init__(self, models_base_path, library_base_path=None):
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        print(f"Using device: {self.device}")
        self.models_base_path = models_base_path
        self.library_base_path = library_base_path
        self.class_labels = ["ABS", "PA", "PAN", "PE", "PET", "PP", "PS", "PVC"]
        self.class_mapping = {
            'ABS': ['acrylonitrile butadiene styrene'], 'PA': ['polyamide', 'nylon'], 'PAN': ['polyacrylonitrile'],
            'PE': ['polyethylene'], 'PET': ['polyethylene terephthalate', 'polyester'], 'PP': ['polypropylene'],
            'PS': ['polystyrene'], 'PVC': ['polyvinyl chloride', 'polyvinylchloride']
        }
        
        self.primary_ensemble = None
        self.primary_scalers = None
        self.ood_model = None
        self.ood_scaler = None
        self.ood_config = None
        self.class_means = None
        self.inv_shared_cov = None
        self.pca_transformer = None
        self.reference_libraries = {}

    def _lazy_load(self, excitation_wavelength):
        """Loads models, libraries, and statistics on first use."""
        if self.primary_ensemble is None:
            # Load the main OptimizedSpectralCNN model
            model_info = {"path": self.models_base_path, "config_path": os.path.join(self.models_base_path, "ensemble_info.json")}
            with open(model_info['config_path'], 'r') as f: config_data = json.load(f)
            config = config_data['model_config']['model_config']
            
            model_files = sorted(glob.glob(os.path.join(model_info['path'], "model_fold_*.pth")))
            scaler_files = sorted(glob.glob(os.path.join(model_info['path'], "scaler_fold_*.joblib")))
            
            self.primary_ensemble, self.primary_scalers = [], []
            for mf, sf in zip(model_files, scaler_files):
                model = OptimizedSpectralCNN(len(self.class_labels), config)
                model.load_state_dict(torch.load(mf, map_location=self.device))
                model.to(self.device).eval()
                self.primary_ensemble.append(model)
                self.primary_scalers.append(joblib.load(sf))
            
            ood_stats_path = os.path.join(self.models_base_path, "OOD")
            self.class_means, self.inv_shared_cov, self.pca_transformer = load_class_statistics(ood_stats_path)

        if self.ood_model is None:
            self.ood_model, self.ood_scaler, self.ood_config = load_ood_model(os.path.join(self.models_base_path, "OOD"))

        lib_key = str(excitation_wavelength).replace(" nm", "")
        print('lib_key', lib_key)
        if lib_key not in self.reference_libraries:
            if self.library_base_path:
                lib_path = os.path.join(self.library_base_path, f"{lib_key}_plastic_library.txt")
            else:
                lib_path = os.path.join(self.models_base_path, f"OOD/libraries/Raman Microscopy_{lib_key}_plastic_library.txt")
            #print('lib_path', lib_path)

            if os.path.exists(lib_path):
                spectra, names = load_reference_library(lib_path)
                print(spectra.shape)
                print(names)

                wavelengths = np.linspace(250, 3300, spectra.shape[1]) if spectra is not None else None
                
                # Store tuple of THREE items
                self.reference_libraries[lib_key] = (spectra, names, wavelengths)
            else:
                self.reference_libraries[lib_key] = (None, None, None)

    def _calculate_pcc_matches_top3(self, spectrum, wavelengths, lib_spectra, lib_names, lib_wavelengths):
        """Calculates top 3 PCC matches using correct wavelength alignment."""
        correlations = []
        spectrum = np.nan_to_num(spectrum)

        for i, ref_spectrum in enumerate(lib_spectra):
            # Interpolate reference onto measured grid
            ref_aligned = np.interp(wavelengths, lib_wavelengths, ref_spectrum)
            
            if np.std(ref_aligned) > 1e-6 and np.std(spectrum) > 1e-6:
                corr, _ = pearsonr(spectrum, ref_aligned)
                val = 0.0 if np.isnan(corr) else corr
                correlations.append({'name': lib_names[i], 'score': val, 'spectrum': ref_spectrum})
            else:
                correlations.append({'name': lib_names[i], 'score': 0.0, 'spectrum': ref_spectrum})
        
        sorted_correlations = sorted(correlations, key=lambda x: x['score'], reverse=True)
        top_matches = sorted_correlations[:3]
        while len(top_matches) < 3:
            top_matches.append({'name': 'N/A', 'score': 0.0, 'spectrum': None})
            
        return top_matches

    def run_analysis(self, spectrum, excitation_wavelength):
        self._lazy_load(excitation_wavelength)
        print('raman analysis... runnning')
        
        lib_key = str(excitation_wavelength).replace(" nm", "")
        
        # *** Unpack 3 values (Spectra, Names, Wavelengths) ***
        lib_spectra, lib_names, lib_wavelengths = self.reference_libraries.get(lib_key, (None, None, None))

        if lib_spectra is None:
            if "532" in self.reference_libraries:
                 lib_spectra, lib_names, lib_wavelengths = self.reference_libraries["532"]
            else:
                raise FileNotFoundError(f"Reference library for {excitation_wavelength} not found.")

        assumed_wavelengths = np.linspace(250, 3300, 1000)

        # 1. PCC Calculation (Using the corrected strict alignment)
        pcc_r2, pcc_match, best_spectrum = _calculate_best_pcc_in_library(
            spectrum, assumed_wavelengths, lib_spectra, lib_names, lib_wavelengths
        )
        
        # Calculate Top 3 (using helper that also needs range awareness update)
        top_matches = self._calculate_pcc_matches_top3(
            spectrum, assumed_wavelengths, lib_spectra, lib_names, lib_wavelengths
        )
        
        # 2. DL Metrics
        pred_idx, confidence, metrics = get_ensemble_predictions_and_metrics(
            spectrum, self.primary_ensemble, self.primary_scalers, self.device,
            self.class_means, self.inv_shared_cov, self.pca_transformer
        )
        
        # 3. Assemble Features
        ml_class_name = self.class_labels[pred_idx] if pred_idx < len(self.class_labels) else "Unknown"
        
        metrics['pcc_best_match_score'] = pcc_r2
        metrics['pcc_margin_1_2'] = pcc_r2 - top_matches[1]['score']
        metrics['pcc_margin_1_3'] = pcc_r2 - top_matches[2]['score']
        metrics['hybrid_confidence_pcc'] = metrics['confidence'] * pcc_r2
        
        match_1 = check_name_match(ml_class_name, top_matches[0]['name'])
        match_2 = check_name_match(ml_class_name, top_matches[1]['name'])
        match_3 = check_name_match(ml_class_name, top_matches[2]['name'])
        
        metrics['pcc_match_1'] = float(match_1) 
        metrics['pcc_match_2'] = float(match_2)
        metrics['pcc_match_3'] = float(match_3)
        metrics['pcc_ml_match_score'] = (match_1 * 3) + (match_2 * 2) + (match_3 * 1)

        # 4. OOD Assessment
        final_decision, final_reason, rf_decision, rf_prob, low_thresh, high_thresh = two_step_ood_assessment(
            metrics, pcc_r2, pcc_match, self.class_mapping,
            self.ood_model, self.ood_scaler, self.ood_config
        )
        
        return {
            "cnn_prediction": ml_class_name,
            "cnn_confidence": confidence,
            "pcc_best_match": pcc_match,
            "pcc_r2_score": pcc_r2,
            "rf_ood_decision": rf_decision,  
            "rf_ood_probability": rf_prob,
            "final_ood_decision": final_decision, 
            "ood_reason": final_reason,
            "mahalanobis_distance": metrics['mahalanobis_distance'],
            "reference_spectrum": best_spectrum,
            "top_matches": top_matches
        }
    
    def run_analysis_with_range_awareness(self, spectrum, wavelengths, excitation_wavelength):
        """Runs the two-stage analysis for partial-range spectra."""
        self._lazy_load(excitation_wavelength)

        if not self.primary_ensemble or not self.ood_model:
            raise RuntimeError("Required models for OOD analysis could not be loaded.")

        lib_key = str(excitation_wavelength).replace(" nm", "")
        lib_spectra, lib_names, lib_wavelengths = self.reference_libraries.get(lib_key, (None, None, None))

        if lib_spectra is None:
            raise FileNotFoundError(f"Reference library for {excitation_wavelength} not found.")

        pcc_r2, pcc_match, ref_spectrum_full = _calculate_best_pcc_with_range_matching(
            spectrum, wavelengths, lib_spectra, lib_names, lib_wavelengths
        )

        padded_spectrum = pad_spectrum_for_ml(
            spectrum, wavelengths, ref_spectrum_full, lib_wavelengths, method='reference'
        )

        pred_idx, confidence, metrics = get_ensemble_predictions_and_metrics(
            padded_spectrum, self.primary_ensemble, self.primary_scalers, self.device,
            self.class_means, self.inv_shared_cov, self.pca_transformer
        )

        final_decision, final_reason, rf_decision, rf_prob, low_thresh, high_thresh = two_step_ood_assessment(
            metrics, pcc_r2, pcc_match, self.class_mapping,
            self.ood_model, self.ood_scaler, self.ood_config
        )

        cnn_prediction = self.class_labels[pred_idx] if pred_idx < len(self.class_labels) else "Unknown"
        wv_min, wv_max = wavelengths.min(), wavelengths.max()
        full_range_width = 3300 - 250
        coverage = ((wv_max - wv_min) / full_range_width) * 100

        return {
            "cnn_prediction": cnn_prediction,
            "cnn_confidence": confidence,
            "pcc_best_match": pcc_match,
            "pcc_r2_score": pcc_r2,
            "rf_ood_decision": rf_decision,
            "rf_ood_probability": rf_prob,
            "low_thresh": low_thresh,
            "high_thresh": high_thresh,
            "final_ood_decision": final_decision,
            "ood_reason": final_reason,
            "reference_spectrum": ref_spectrum_full,
            "is_partial_range": True,
            "coverage_percent": coverage
        }
    
    # 3. REPLACE _batch_pcc_gpu with this optimized version
    def _batch_pcc_gpu(self, spectra_batch, wavelengths, lib_spectra, lib_names, lib_wavelengths):
        """
        Optimized GPU PCC using matrix multiplication.
        Works on CUDA, MPS (Apple Silicon), and CPU fallback.
        """
        n_spectra = spectra_batch.shape[0]
        n_lib = lib_spectra.shape[0]
        
        # 1. Resample library to match input wavelengths (CPU, one-time)
        if not hasattr(self, '_lib_cache'):
            self._lib_cache = {}
        
        cache_key = (len(wavelengths), tuple(wavelengths[[0, -1]]))
        if cache_key not in self._lib_cache:
            lib_aligned = np.zeros((n_lib, len(wavelengths)), dtype=np.float32)
            for i in range(n_lib):
                lib_aligned[i] = np.interp(wavelengths, lib_wavelengths, lib_spectra[i])
            self._lib_cache[cache_key] = lib_aligned
        else:
            lib_aligned = self._lib_cache[cache_key]
        
        # 2. Single transfer to GPU
        batch_tensor = torch.tensor(spectra_batch.astype(np.float32), device=self.device)
        lib_tensor = torch.tensor(lib_aligned, device=self.device)
        
        # 3. Vectorized normalization (z-score)
        eps = 1e-8
        batch_mean = batch_tensor.mean(dim=1, keepdim=True)
        batch_std = batch_tensor.std(dim=1, keepdim=True)
        batch_norm = (batch_tensor - batch_mean) / (batch_std + eps)
        
        lib_mean = lib_tensor.mean(dim=1, keepdim=True)
        lib_std = lib_tensor.std(dim=1, keepdim=True)
        lib_norm = (lib_tensor - lib_mean) / (lib_std + eps)
        
        # 4. Matrix multiply
        N = batch_tensor.shape[1]
        correlation_matrix = torch.matmul(batch_norm, lib_norm.T) / (N - 1)
        
        # 5. Find best match per spectrum
        best_scores, best_indices = torch.max(correlation_matrix, dim=1)
        
        # 6. Back to CPU
        best_scores_cpu = best_scores.cpu().numpy()
        best_indices_cpu = best_indices.cpu().numpy()
        
        # 7. Build results
        results = []
        for i in range(n_spectra):
            idx = best_indices_cpu[i]
            score = float(np.clip(best_scores_cpu[i], -1.0, 1.0))
            results.append({
                'pcc_r2': score,
                'best_match': lib_names[idx],
                'ref_spectrum': lib_spectra[idx]
            })
        
        return results
    
    def run_batch_analysis(self, spectra_batch, wavelengths, excitation_wavelength, 
                           batch_size=None, progress_callback=None):
        self._lazy_load(excitation_wavelength)
        
        lib_key = str(excitation_wavelength).replace(" nm", "")
        # *** UPDATE: Unpack 3 values ***
        lib_spectra, lib_names, lib_wavelengths = self.reference_libraries.get(lib_key, (None, None, None))
        
        if lib_spectra is None:
            raise FileNotFoundError(f"Reference library for {excitation_wavelength} not found.")
        
        n_spectra = spectra_batch.shape[0]
        if batch_size is None:
            batch_size = 2048 if self.device.type == "cuda" else 128
        
        print(f"🎯 Processing {n_spectra} spectra | batch_size={batch_size} | device={self.device}")
        
        wv_min, wv_max = wavelengths.min(), wavelengths.max()
        full_range_width = 3300 - 250
        coverage = ((wv_max - wv_min) / full_range_width) * 100
        use_range_aware = coverage < 80
        
        results = []
        
        for batch_start in range(0, n_spectra, batch_size):
            batch_end = min(batch_start + batch_size, n_spectra)
            current_batch = spectra_batch[batch_start:batch_end].astype(np.float32)
            
            if progress_callback:
                progress_callback(batch_end / n_spectra)
            
            # --- 1. Batch PCC (Pass lib_wavelengths for alignment) ---
            batch_pcc_results = self._batch_pcc_calculation(
                current_batch, wavelengths, lib_spectra, lib_names, lib_wavelengths, use_range_aware
            )
            
            # --- 2. Prepare for CNN ---
            if use_range_aware:
                padded_batch = np.zeros((len(current_batch), 1000), dtype=np.float32)
                for i, (spectrum, pcc_result) in enumerate(zip(current_batch, batch_pcc_results)):
                    padded_batch[i] = pad_spectrum_for_ml(
                        spectrum, wavelengths, 
                        pcc_result['ref_spectrum'], lib_wavelengths,
                        method='reference'
                    )
            else:
                if current_batch.shape[1] != 1000:
                    x_old = np.linspace(0, 1, current_batch.shape[1])
                    x_new = np.linspace(0, 1, 1000)
                    padded_batch = np.array([np.interp(x_new, x_old, s) for s in current_batch], dtype=np.float32)
                else:
                    padded_batch = current_batch
            
            # --- 3. Batch CNN Inference ---
            batch_cnn_results = self._batch_cnn_inference(padded_batch)
            
            # --- 4. Final Assembly ---
            for i in range(len(current_batch)):
                pcc_result = batch_pcc_results[i]
                cnn_result = batch_cnn_results[i]
                
                metrics = cnn_result['metrics']
                metrics['pcc_best_match_score'] = pcc_result['pcc_r2']
                
                final_decision, final_reason, rf_decision, rf_prob, low_thresh, high_thresh = two_step_ood_assessment(
                    metrics, 
                    pcc_result['pcc_r2'], 
                    pcc_result['best_match'],
                    self.class_mapping,
                    self.ood_model, 
                    self.ood_scaler, 
                    self.ood_config
                )
                
                # Update Top 3 Matches calc to use exact alignment helper
                top_matches = self._calculate_pcc_matches_top3(
                    current_batch[i], wavelengths, lib_spectra, lib_names, lib_wavelengths
                )

                results.append({
                    "cnn_prediction": self.class_labels[cnn_result['pred_idx']],
                    "cnn_confidence": cnn_result['confidence'],
                    "pcc_best_match": pcc_result['best_match'],
                    "pcc_r2_score": pcc_result['pcc_r2'],
                    "rf_ood_decision": rf_decision,
                    "rf_ood_probability": rf_prob,
                    "final_ood_decision": final_decision,
                    "ood_reason": final_reason,
                    "reference_spectrum": pcc_result['ref_spectrum'],
                    "is_partial_range": use_range_aware,
                    "coverage_percent": coverage,
                    "top_matches": top_matches
                })
        
        return results

    def _batch_cnn_inference(self, spectra_batch):
        """
        Optimized batch CNN inference with vectorized metric computation.
        """
        n_spectra = spectra_batch.shape[0]
        n_ensemble = len(self.primary_ensemble)
        eps = 1e-8
        
        # Collect outputs from all ensemble models
        all_logits = []
        all_features = []
        
        with torch.no_grad():
            for i, model in enumerate(self.primary_ensemble):
                scaled = self.primary_scalers[i].transform(spectra_batch)
                input_tensor = torch.FloatTensor(scaled).unsqueeze(1).to(self.device)
                
                logits, features = model(input_tensor, return_features=True)
                all_logits.append(logits.cpu().numpy())
                all_features.append(features.cpu().numpy())
        
        # Stack into (n_spectra, n_ensemble, n_classes/n_features)
        logits_stack = np.stack(all_logits, axis=1)  # (n_spectra, n_ensemble, n_classes)
        features_stack = np.stack(all_features, axis=1)  # (n_spectra, n_ensemble, n_features)
        
        # ===== VECTORIZED METRIC COMPUTATION =====
        
        # Softmax with numerical stability
        logits_max = logits_stack.max(axis=2, keepdims=True)
        exp_logits = np.exp(logits_stack - logits_max)
        probs = exp_logits / exp_logits.sum(axis=2, keepdims=True)  # (n_spectra, n_ensemble, n_classes)
        
        # Mean probabilities across ensemble
        mean_probs = probs.mean(axis=1)  # (n_spectra, n_classes)
        
        # Predictions and confidence (vectorized)
        predicted_classes = np.argmax(mean_probs, axis=1)
        confidences = np.max(mean_probs, axis=1)
        
        # Uncertainty metrics 
        predictive_variance_sum = np.sum(np.var(probs, axis=1), axis=1)
        predictive_entropy = -np.sum(mean_probs * np.log(mean_probs + eps), axis=1)
        
        entropies_per_model = -np.sum(probs * np.log(probs + eps), axis=2)
        expected_entropy = np.mean(entropies_per_model, axis=1)
        mutual_information = predictive_entropy - expected_entropy
        
        # Margin (vectorized sort)
        sorted_probs = np.sort(mean_probs, axis=1)
        margins = sorted_probs[:, -1] - sorted_probs[:, -2]
        variation_ratio = 1.0 - confidences
        
        # Temperature scaling T=1.5 (vectorized)
        temp_logits = logits_stack / 1.5
        temp_max = temp_logits.max(axis=2, keepdims=True)
        temp_exp = np.exp(temp_logits - temp_max)
        temp_probs = temp_exp / temp_exp.sum(axis=2, keepdims=True)
        temp_mean_probs = temp_probs.mean(axis=1)
        temp_scaled_conf = np.max(temp_mean_probs, axis=1)
        temp_scaled_entropy = -np.sum(temp_mean_probs * np.log(temp_mean_probs + eps), axis=1)
        
        # Feature statistics (vectorized)
        mean_feature_activation = np.mean(features_stack, axis=(1, 2))
        std_feature_activation = np.std(features_stack, axis=(1, 2))
        
        # Average embedding and PCA transform
        avg_embeddings = np.mean(features_stack, axis=1)  # (n_spectra, n_features)
        
        if self.pca_transformer is not None:
            try:
                avg_embeddings_reduced = self.pca_transformer.transform(avg_embeddings)
            except ValueError:
                avg_embeddings_reduced = avg_embeddings
        else:
            avg_embeddings_reduced = avg_embeddings
        
        # Distance metrics (vectorized where possible)
        mahalanobis_distances = np.zeros(n_spectra)
        euclidean_distances = np.zeros(n_spectra)
        
        if self.class_means is not None and self.inv_shared_cov is not None:
            if self.class_means.shape[1] == avg_embeddings_reduced.shape[1]:
                for i in range(n_spectra):
                    emb = avg_embeddings_reduced[i]
                    diffs = self.class_means - emb
                    
                    # Euclidean
                    euclid_dists = np.linalg.norm(diffs, axis=1)
                    euclidean_distances[i] = np.min(euclid_dists)
                    
                    # Mahalanobis
                    term1 = diffs @ self.inv_shared_cov
                    mdist_sq = np.sum(term1 * diffs, axis=1)
                    mahalanobis_distances[i] = np.min(np.sqrt(np.maximum(mdist_sq, 0)))
        
        # ===== BUILD RESULTS =====
        results = []
        for i in range(n_spectra):
            conf = confidences[i]
            pred_ent = predictive_entropy[i]
            marg = margins[i]
            temp_conf = temp_scaled_conf[i]
            mahal = mahalanobis_distances[i]
            euclid = euclidean_distances[i]
            var_rat = variation_ratio[i]
            
            metrics = {
                'confidence': conf,
                'calibrated_confidence': temp_conf,
                'predictive_entropy': pred_ent,
                'expected_entropy': expected_entropy[i],
                'mutual_information': mutual_information[i],
                'predictive_variance_sum': predictive_variance_sum[i],
                'margin': marg,
                'variation_ratio': var_rat,
                'temperature_scaled_entropy': temp_scaled_entropy[i],
                'mahalanobis_distance': mahal,
                'euclidean_embedding_dist': euclid,
                'mean_feature_activation': mean_feature_activation[i],
                'std_feature_activation': std_feature_activation[i],
                
                # Advanced engineered features
                'confidence_entropy_ratio': conf / (pred_ent + eps),
                'confidence_temp_ratio': conf / (temp_conf + eps),
                'distance_weighted_conf': conf / (1 + mahal),
                'distance_weighted_margin': marg / (1 + mahal),
                'embedding_confidence_ratio': conf / (1 + euclid),
                'uncertainty_weighted_conf': conf * (1 - pred_ent),
                'total_uncertainty': pred_ent + var_rat + (1 - marg),
                'uncertainty_agreement': pred_ent * var_rat,
                'predictive_uncertainty': mutual_information[i] + predictive_variance_sum[i],
                'calibration_gap': np.abs(conf - temp_conf),
                'margin_confidence_ratio': marg / (conf + eps),
                'temp_entropy_ratio': temp_scaled_entropy[i] / (pred_ent + eps),
                'confidence_variation_product': conf * (1 - var_rat),
                'margin_variation_product': marg * (1 - var_rat),
                
                # Aliases
                'entropy': pred_ent,
                'euclidean_distance': euclid,
                'max_softmax': conf,
                'max_confidence': conf,
                'var_ratio': var_rat,
                'std': std_feature_activation[i],
                'mean_activation': mean_feature_activation[i]
            }
            
            results.append({
                'pred_idx': predicted_classes[i],
                'confidence': conf,
                'metrics': metrics
            })
        
        return results

    def _batch_pcc_calculation(self, spectra_batch, wavelengths, lib_spectra, 
                             lib_names, lib_wavelengths, use_range_aware):
        results = []
        
        # Optimization: Pre-interpolate library to match input wavelengths
        if not use_range_aware:
            # *** KEY FIX: Pre-align library to measured wavelengths ***
            lib_aligned = np.zeros((lib_spectra.shape[0], len(wavelengths)))
            for k in range(lib_spectra.shape[0]):
                lib_aligned[k] = np.interp(wavelengths, lib_wavelengths, lib_spectra[k])
        
        for spectrum in spectra_batch:
            if use_range_aware:
                pcc_r2, best_match, ref_spectrum = _calculate_best_pcc_with_range_matching(
                    spectrum, wavelengths, lib_spectra, lib_names, lib_wavelengths
                )
            else:
                # Use the pre-aligned library for accurate comparison
                best_corr = -1.0
                best_idx = 0
                
                sp_mean = np.mean(spectrum)
                sp_std = np.std(spectrum)
                
                if sp_std < 1e-6:
                     results.append({'pcc_r2': 0, 'best_match': 'Flat', 'ref_spectrum': None})
                     continue
                
                sp_norm = (spectrum - sp_mean) / sp_std
                
                # Normalise aligned library
                lib_means = np.mean(lib_aligned, axis=1, keepdims=True)
                lib_stds = np.std(lib_aligned, axis=1, keepdims=True)
                lib_norm = (lib_aligned - lib_means) / (lib_stds + 1e-8)
                
                # Vectorised Correlation
                corrs = np.dot(lib_norm, sp_norm) / len(spectrum)
                best_idx = np.argmax(corrs)
                pcc_r2 = corrs[best_idx]
                best_match = lib_names[best_idx]
                ref_spectrum = lib_spectra[best_idx] 

            results.append({
                'pcc_r2': pcc_r2,
                'best_match': best_match,
                'ref_spectrum': ref_spectrum
            })
        
        return results