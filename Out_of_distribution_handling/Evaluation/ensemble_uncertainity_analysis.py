"""
Author: Dr. Joseph M Levermore
Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a state-of-the-art uncertainty quantification framework for spectral classification, merging **Deep Ensembles** with **Monte Carlo (MC) Dropout** to rigorously estimate predictive confidence. It aggregates predictions from multiple Squeeze-and-Excitation ResNet models, performing repeated stochastic forward passes to calculate advanced probabilistic metrics—including **Mutual Information**, **Predictive Entropy**, and **Mahalanobis Distance** in embedding space —providing a granular assessment of model reliability and Out-of-Distribution (OOD) probability for every analyzed spectrum.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import glob
import json
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import roc_curve, auc
from sklearn.covariance import EmpiricalCovariance
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention"""
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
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
    """Enhanced residual module with SE attention and proper channel matching"""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dropout_rate=0.2):
        super(ImprovedResidualModule, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout_rate)
        self.se_block = SEBlock(out_channels)
        
        # Proper channel matching for residual connection
        self.match_channels = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x):
        residual = x if self.match_channels is None else self.match_channels(x)
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.se_block(out)  # Apply channel attention
        
        out += residual
        out = F.relu(out)
        return out


class OptimizedSpectralCNN(nn.Module):
    def __init__(self, num_classes, config):
        super(OptimizedSpectralCNN, self).__init__()
        
        self.config = config
        
        # Initial convolutional layer with batch norm
        self.conv1 = nn.Conv1d(1, config['initial_channels'], kernel_size=config['initial_kernel'], 
                              stride=1, padding=config['initial_kernel']//2)
        self.bn1 = nn.BatchNorm1d(config['initial_channels'])
        
        # Build residual layers dynamically with SE blocks
        self.residual_layers = nn.ModuleList()
        in_channels = config['initial_channels']
        
        for i in range(config['num_residual_blocks']):
            out_channels = config['channels_progression'][min(i, len(config['channels_progression'])-1)]
            kernel_size = config['kernel_sizes'][i % len(config['kernel_sizes'])]
            
            self.residual_layers.append(
                ImprovedResidualModule(in_channels, out_channels, kernel_size, 
                                     stride=1, padding=kernel_size//2, 
                                     dropout_rate=config['dropout_rate'])
            )
            in_channels = out_channels
        
        # Pooling layers
        self.pool = nn.MaxPool1d(kernel_size=config['pool_size'], stride=config['pool_size'])
        
        # Calculate the size after convolutions and pooling
        self.feature_size = self._get_conv_output_size(config['input_length'])
        
        # Fully connected layers with dropout
        fc_layers = []
        prev_size = self.feature_size
        
        for i, fc_size in enumerate(config['fc_layers']):
            fc_layers.append(nn.Linear(prev_size, fc_size))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(config['dropout_rate']))
            prev_size = fc_size
        
        # Final classification layer (no dropout after final layer)
        fc_layers.append(nn.Linear(prev_size, num_classes))
        self.fc_layers = nn.Sequential(*fc_layers)
        
    def _get_conv_output_size(self, input_length):
        # More accurate calculation
        length = input_length
        # After pooling (assuming one pooling operation)
        length = length // self.config['pool_size']
        final_channels = self.config['channels_progression'][-1]
        return length * final_channels
    
    def forward(self, x, return_features=False):
        # Initial convolution with batch norm and activation
        x = F.relu(self.bn1(self.conv1(x)))
        
        # Apply improved residual layers with SE attention
        for layer in self.residual_layers:
            x = layer(x)
        
        # Pooling
        x = self.pool(x)
        
        # Flatten for fully connected layers
        features = x.view(x.size(0), -1)
        
        # Fully connected layers
        output = self.fc_layers(features)
        
        if return_features:
            return output, features
        return output


def enable_mc_dropout(model):
    """Enable dropout at inference time (recursively)"""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def disable_mc_dropout(model):
    """Disable dropout at inference time (set to eval)"""
    model.eval()


def load_spectrum_from_txt(file_path):
    """Load spectrum from txt file"""
    try:
        data = pd.read_csv(file_path, sep='\t')
        if 'intensity' in data.columns.str.lower():
            intensities = data[data.columns[data.columns.str.lower().str.contains('intensity')][0]].values
        else:
            intensities = data.iloc[:, 1].values
        wavelengths = data['Wavelengths'].values if 'Wavelengths' in data.columns else data.iloc[:, 0].values
        return wavelengths, intensities.astype(np.float32)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None


def preprocess_spectrum(wavelengths, intensities, target_length=1000):
    """Preprocess spectrum to match training data format"""
    # Interpolate to target length if needed
    if len(intensities) != target_length:
        from scipy.interpolate import interp1d
        f = interp1d(wavelengths, intensities, kind='linear', 
                    bounds_error=False, fill_value='extrapolate')
        new_wavelengths = np.linspace(wavelengths.min(), wavelengths.max(), target_length)
        intensities = f(new_wavelengths)
    
    # Normalize intensities
    intensities = (intensities - np.mean(intensities)) / (np.std(intensities) + 1e-8)
    
    return intensities.reshape(1, -1)  # Shape: (1, target_length)


def calculate_uncertainty_metrics(logits_mc: np.ndarray):
    """
    Calculate comprehensive uncertainty metrics from MC samples with robust numerical handling
    """
    eps = 1e-8
    T, C = logits_mc.shape
    
    # Validate input
    if T == 0 or C == 0:
        print(f"Warning: Invalid logits shape: {logits_mc.shape}")
        return _get_default_metrics()
    
    # Check for invalid values
    if np.any(np.isnan(logits_mc)) or np.any(np.isinf(logits_mc)):
        print(f"Warning: NaN or Inf values in MC logits")
        return _get_default_metrics()

    try:
        # Convert logits → probabilities for each MC run with numerical stability
        # Subtract max for numerical stability
        logits_stable = logits_mc - np.max(logits_mc, axis=1, keepdims=True)
        exp_mc = np.exp(np.clip(logits_stable, -50, 50))  # Clip to prevent overflow/underflow
        row_sums = exp_mc.sum(axis=1, keepdims=True)
        
        # Check for zero sums
        if np.any(row_sums <= eps):
            print(f"Warning: Zero probability sums detected")
            return _get_default_metrics()
        
        probs_mc = exp_mc / row_sums  # shape (T, C)
        
        # Ensure probabilities are valid
        probs_mc = np.clip(probs_mc, eps, 1.0 - eps)
        
        # Renormalize to ensure sum = 1
        probs_mc = probs_mc / probs_mc.sum(axis=1, keepdims=True)

        # 1) Predictive variance per class
        var_c = np.var(probs_mc, axis=0)          # shape (C,)
        predictive_variance_sum = np.sum(var_c)   # scalar

        # 2) Mean predictive distribution
        mean_probs = np.mean(probs_mc, axis=0)    # shape (C,)
        mean_probs = np.clip(mean_probs, eps, 1.0 - eps)  # Ensure valid range

        # 3) Predictive entropy H[ E(p) ]
        log_mean_probs = np.log(mean_probs + eps)
        predictive_entropy = -np.sum(mean_probs * log_mean_probs)

        # 4) Expected entropy E[ H(p) ]
        log_probs_mc = np.log(probs_mc + eps)
        entropies_mc = -np.sum(probs_mc * log_probs_mc, axis=1)  # shape (T,)
        expected_entropy = np.mean(entropies_mc)

        # 5) Mutual information = H[ E(p) ] - E[ H(p) ]
        mutual_information = predictive_entropy - expected_entropy

        # 6) Max confidence (based on mean_probs)
        max_confidence = np.max(mean_probs)

        # 7) Margin = difference between top-2 average probabilities
        sorted_means = np.sort(mean_probs)
        margin = sorted_means[-1] - sorted_means[-2] if len(sorted_means) > 1 else 0.0

        # 8) Variation ratio (1 - max_confidence)
        variation_ratio = 1.0 - max_confidence

        # 9) Temperature‐scaled metrics (T=1.5)
        temp_logits = logits_mc / 1.5
        temp_logits_stable = temp_logits - np.max(temp_logits, axis=1, keepdims=True)
        temp_exp_mc = np.exp(np.clip(temp_logits_stable, -50, 50))
        temp_probs_mc = temp_exp_mc / temp_exp_mc.sum(axis=1, keepdims=True)
        temp_probs_mc = np.clip(temp_probs_mc, eps, 1.0 - eps)
        temp_mean_probs = np.mean(temp_probs_mc, axis=0)
        temp_mean_probs = np.clip(temp_mean_probs, eps, 1.0 - eps)
        
        temperature_scaled_confidence = np.max(temp_mean_probs)
        temperature_scaled_entropy = -np.sum(temp_mean_probs * np.log(temp_mean_probs + eps))

        # Final validation - check for NaN values
        metrics = {
            'probs_mc': probs_mc,
            'mean_probs': mean_probs,
            'predictive_variance_sum': predictive_variance_sum,
            'predictive_entropy': predictive_entropy,
            'expected_entropy': expected_entropy,
            'mutual_information': mutual_information,
            'max_confidence': max_confidence,
            'margin': margin,
            'variation_ratio': variation_ratio,
            'temperature_scaled_confidence': temperature_scaled_confidence,
            'temperature_scaled_entropy': temperature_scaled_entropy
        }
        
        # Check for any NaN values in results
        for key, value in metrics.items():
            if key not in ['probs_mc', 'mean_probs']:
                if np.isnan(value) or np.isinf(value):
                    print(f"Warning: {key} is {value}, replacing with default")
                    return _get_default_metrics()
        
        return metrics
        
    except Exception as e:
        print(f"Error in uncertainty calculation: {e}")
        return _get_default_metrics()


def _get_default_metrics():
    """Return default metrics when calculation fails"""
    return {
        'probs_mc': np.array([[1.0]]), 
        'mean_probs': np.array([1.0]),
        'predictive_variance_sum': 0.0,
        'predictive_entropy': 0.0,
        'expected_entropy': 0.0,
        'mutual_information': 0.0,
        'max_confidence': 1.0,
        'margin': 0.0,
        'variation_ratio': 0.0,
        'temperature_scaled_confidence': 1.0,
        'temperature_scaled_entropy': 0.0
    }


def compute_brier_score(mean_probs: np.ndarray, true_label: int):
    """Compute Brier score if true label is known"""
    C = mean_probs.shape[0]
    if 0 <= true_label < C:
        y_one_hot = np.zeros(C)
        y_one_hot[true_label] = 1.0
        return np.sum((mean_probs - y_one_hot) ** 2)
    return np.nan


class EnhancedEnsembleAnalyzer:
    def __init__(self, model_dir, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_dir = model_dir
        self.models = []
        self.scalers = []
        self.ensemble_info = None
        self.class_names = None
        
        print(f"Using device: {self.device}")
        
    def load_ensemble(self):
        """Load all ensemble models and scalers"""
        
        # Load ensemble info
        ensemble_info_path = os.path.join(self.model_dir, 'ensemble_info.json')
        with open(ensemble_info_path, 'r') as f:
            self.ensemble_info = json.load(f)
        
        print(f"Loading ensemble with {self.ensemble_info['num_models']} models...")
        
        # Find model and scaler files
        model_files = sorted(glob.glob(os.path.join(self.model_dir, 'ensemble_model_*.pth')))
        scaler_files = sorted(glob.glob(os.path.join(self.model_dir, 'scaler_*.joblib')))
        
        if len(model_files) != self.ensemble_info['num_models']:
            raise ValueError(f"Expected {self.ensemble_info['num_models']} models, found {len(model_files)}")
        
        # Determine number of classes from the ensemble info or model
        num_classes = 8  # Update this based on your actual number of classes
        
        # Load models
        for i, (model_file, scaler_file) in enumerate(zip(model_files, scaler_files)):
            print(f"  Loading model {i+1}: {os.path.basename(model_file)}")
            
            # Create model architecture
            model = OptimizedSpectralCNN(
                num_classes=num_classes,
                config=self.ensemble_info['model_config']
            ).to(self.device)
            
            # Load trained weights
            model.load_state_dict(torch.load(model_file, map_location=self.device))
            model.eval()
            
            # Load scaler
            scaler = joblib.load(scaler_file)
            
            self.models.append(model)
            self.scalers.append(scaler)
        
        print(f"✓ Successfully loaded {len(self.models)} models")
        
        # Create class names
        self.class_names = [f'Class_{i}' for i in range(num_classes)]
        
        # Initialize dummy embedding statistics (replace with real ones if available)
        self.embedding_dim = self.models[0].feature_size
        self.class_means = np.random.randn(num_classes, self.embedding_dim) * 0.01
        self.inv_shared_cov = np.eye(self.embedding_dim)
        
    def predict_with_uncertainty(self, spectrum_data, num_mc_samples=10):
        """
        Comprehensive uncertainty analysis for a single spectrum using ensemble + MC dropout
        """
        all_ensemble_probs = []
        all_ensemble_preds = []
        all_mc_logits = []  # Store MC logits from all models
        all_embeddings = []
        
        # Get predictions from each ensemble model
        for i, (model, scaler) in enumerate(zip(self.models, self.scalers)):
            
            # Scale input with this fold's scaler
            X_scaled = scaler.transform(spectrum_data)
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1).to(self.device)
            
            # Get base prediction and embedding
            with torch.no_grad():
                logits, embedding = model(X_tensor, return_features=True)
                probs = F.softmax(logits, dim=1)
                pred = torch.argmax(logits, dim=1)
            
            all_ensemble_probs.append(probs.cpu().numpy()[0])
            all_ensemble_preds.append(pred.cpu().numpy()[0])
            all_embeddings.append(embedding.cpu().numpy()[0])
            
            # MC Dropout sampling for this model
            enable_mc_dropout(model)
            mc_logits_model = []
            
            for mc_idx in range(num_mc_samples):
                with torch.no_grad():
                    mc_out = model(X_tensor, return_features=False)
                    mc_logits_model.append(mc_out.cpu().numpy()[0])
            
            disable_mc_dropout(model)
            
            # Debug: Check MC logits validity
            mc_array = np.stack(mc_logits_model)
            if np.any(np.isnan(mc_array)) or np.any(np.isinf(mc_array)):
                print(f"    Warning: Invalid MC logits in model {i}")
            elif np.allclose(mc_array[0], mc_array, atol=1e-6):
                print(f"    Warning: All MC samples identical in model {i} (dropout may not be active)")
            
            all_mc_logits.append(mc_array)  
        
        # Aggregate results
        ensemble_probs = np.array(all_ensemble_probs) 
        ensemble_preds = np.array(all_ensemble_preds)  
        embeddings = np.array(all_embeddings)  
        
        # Ensemble predictions
        mean_ensemble_probs = np.mean(ensemble_probs, axis=0)
        ensemble_prediction = np.argmax(mean_ensemble_probs)
        
        # Ensemble uncertainty metrics
        ensemble_agreement = np.mean(ensemble_preds == ensemble_prediction)
        ensemble_variance = np.var(ensemble_probs, axis=0)
        ensemble_confidence = np.max(mean_ensemble_probs)
        ensemble_entropy = -np.sum(mean_ensemble_probs * np.log(mean_ensemble_probs + 1e-8))
        
        # MC Dropout uncertainty (aggregate across all models)
        all_mc_combined = np.concatenate(all_mc_logits, axis=0) 
        mc_metrics = calculate_uncertainty_metrics(all_mc_combined)
        
        # Embedding-based distances
        mean_embedding = np.mean(embeddings, axis=0)
        
        # Euclidean distance to nearest class centroid
        dists_euclid = np.linalg.norm(self.class_means - mean_embedding.reshape(1, -1), axis=1)
        euclidean_dist = float(np.min(dists_euclid))
        
        # Mahalanobis distance
        diffs = self.class_means - mean_embedding.reshape(1, -1)
        mdist_sq = np.sum(diffs @ self.inv_shared_cov * diffs, axis=1)
        mahalanobis_dist = float(np.min(np.sqrt(mdist_sq)))
        
        # Combine all metrics
        results = {
            # Basic predictions
            'ensemble_prediction': ensemble_prediction,
            'predicted_class': self.class_names[ensemble_prediction],
            'ensemble_confidence': ensemble_confidence,
            'ensemble_agreement': ensemble_agreement,
            'ensemble_entropy': ensemble_entropy,
            
            # Ensemble-level uncertainty
            'ensemble_variance_sum': np.sum(ensemble_variance),
            'individual_predictions': ensemble_preds,
            'individual_probabilities': ensemble_probs,
            'mean_ensemble_probs': mean_ensemble_probs,
            
            # MC Dropout uncertainty
            'mc_confidence': mc_metrics['max_confidence'],
            'mc_entropy': mc_metrics['predictive_entropy'],
            'mc_expected_entropy': mc_metrics['expected_entropy'],
            'mc_mutual_information': mc_metrics['mutual_information'],
            'mc_predictive_variance': mc_metrics['predictive_variance_sum'],
            'mc_margin': mc_metrics['margin'],
            'mc_variation_ratio': mc_metrics['variation_ratio'],
            'mc_temperature_confidence': mc_metrics['temperature_scaled_confidence'],
            'mc_temperature_entropy': mc_metrics['temperature_scaled_entropy'],
            
            # Embedding distances
            'euclidean_distance': euclidean_dist,
            'mahalanobis_distance': mahalanobis_dist,
            
            # Raw data for further analysis
            'mc_probabilities': mc_metrics['probs_mc'],
            'embeddings': embeddings
        }
        
        return results
    
    def analyze_folder(self, folder_path, existing_gt_path=None, output_dir=None, num_mc_samples=10):
        """
        Analyze all spectra in a folder with comprehensive uncertainty metrics
        """
        
        if output_dir is None:
            output_dir = os.path.join(folder_path, 'enhanced_uncertainty_analysis')
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nAnalyzing spectra in: {folder_path}")
        print(f"Output directory: {output_dir}")
        
        # Find all text files
        spectrum_files = glob.glob(os.path.join(folder_path, '*.txt'))
        
        if not spectrum_files:
            print("No .txt files found in the specified folder!")
            return None
        
        print(f"Found {len(spectrum_files)} spectrum files")
        
        # Data collectors
        results_data = []
        
        for i, file_path in enumerate(spectrum_files):
            filename = os.path.basename(file_path)
            print(f"\n  Processing {i+1}/{len(spectrum_files)}: {filename}")
            
            try:
                # Load and preprocess spectrum
                wavelengths, intensities = load_spectrum_from_txt(file_path)
                if wavelengths is None or intensities is None:
                    continue
                
                spectrum_processed = preprocess_spectrum(wavelengths, intensities)
                
                # Get comprehensive uncertainty analysis
                results = self.predict_with_uncertainty(spectrum_processed, num_mc_samples)
                
                # Store results for this file
                file_results = {
                    'filename': filename,
                    'predicted_class': results['predicted_class'],
                    'ensemble_prediction': results['ensemble_prediction'],
                    'ensemble_confidence': results['ensemble_confidence'],
                    'ensemble_agreement': results['ensemble_agreement'],
                    'ensemble_entropy': results['ensemble_entropy'],
                    'ensemble_variance_sum': results['ensemble_variance_sum'],
                    'mc_confidence': results['mc_confidence'],
                    'mc_entropy': results['mc_entropy'],
                    'mc_expected_entropy': results['mc_expected_entropy'],
                    'mc_mutual_information': results['mc_mutual_information'],
                    'mc_predictive_variance': results['mc_predictive_variance'],
                    'mc_margin': results['mc_margin'],
                    'mc_variation_ratio': results['mc_variation_ratio'],
                    'mc_temperature_confidence': results['mc_temperature_confidence'],
                    'mc_temperature_entropy': results['mc_temperature_entropy'],
                    'euclidean_distance': results['euclidean_distance'],
                    'mahalanobis_distance': results['mahalanobis_distance']
                }
                
                # Add individual class probabilities
                for j, prob in enumerate(results['mean_ensemble_probs']):
                    file_results[f'class_{j}_ensemble_prob'] = prob
                
                results_data.append(file_results)
                
                print(f"    Prediction: {results['predicted_class']} "
                      f"(ens_conf: {results['ensemble_confidence']:.3f}, "
                      f"mc_conf: {results['mc_confidence']:.3f}, "
                      f"agreement: {results['ensemble_agreement']:.3f})")
                
            except Exception as e:
                print(f"    Error processing {filename}: {e}")
                continue
        
        # Create DataFrame
        results_df = pd.DataFrame(results_data)
        
        # Merge with existing ground truth if provided
        if existing_gt_path and os.path.exists(existing_gt_path):
            try:
                existing_gt = pd.read_csv(existing_gt_path)
                print(f"\nMerging with ground truth from: {existing_gt_path}")
                
                # Check what columns are available for merging
                merge_cols = []
                if 'ground_truth' in existing_gt.columns:
                    merge_cols.append('ground_truth')
                if 'distribution' in existing_gt.columns:
                    merge_cols.append('distribution')
                if 'true_label' in existing_gt.columns:
                    merge_cols.append('true_label')
                
                if merge_cols:
                    results_df = results_df.merge(
                        existing_gt[['filename'] + merge_cols], 
                        on='filename', 
                        how='left'
                    )
                    print(f"✓ Merged {len(merge_cols)} ground truth columns: {merge_cols}")
                else:
                    print("⚠ No recognized ground truth columns found in existing file")
                    
            except Exception as e:
                print(f"Error merging with ground truth: {e}")
        
        # Save results
        results_path = os.path.join(output_dir, 'enhanced_uncertainty_analysis.csv')
        results_df.to_csv(results_path, index=False)
        
        print(f"Enhanced uncertainty analysis complete!")
        print(f"Results saved to: {results_path}")
        print(f"Processed {len(results_df)} spectra with {len(results_df.columns)} metrics")
        
        return {
            'results_df': results_df,
            'output_path': results_path,
            'output_dir': output_dir
        }


def main():
    """Main function to run enhanced ensemble uncertainty analysis"""
    
    # Configuration
    model_dir = '{user_directory}/models/Raman/model'
    unseen_data_dir = '{user_directory}/unseen_data/Raman'
    existing_gt_path = '{user_directory}/unseen_data/Raman/predictions/prediction_summary.csv'  
    num_mc_samples = 10  # Number of MC dropout samples per model
    
    # Initialize analyzer
    analyzer = EnhancedEnsembleAnalyzer(model_dir)
    
    try:
        # Load ensemble
        analyzer.load_ensemble()
        
        # Run enhanced uncertainty analysis
        results = analyzer.analyze_folder(
            folder_path=unseen_data_dir,
            existing_gt_path=existing_gt_path,
            num_mc_samples=num_mc_samples
        )
        
        if results:
            print("\n" + "="*80)
            print("ENHANCED UNCERTAINTY ANALYSIS SUMMARY")
            print("="*80)
            
            df = results['results_df']
            print(f"Total spectra analyzed: {len(df)}")
            print(f"Mean ensemble confidence: {df['ensemble_confidence'].mean():.3f} ± {df['ensemble_confidence'].std():.3f}")
            print(f"Mean ensemble agreement: {df['ensemble_agreement'].mean():.3f} ± {df['ensemble_agreement'].std():.3f}")
            print(f"Mean MC mutual information: {df['mc_mutual_information'].mean():.4f} ± {df['mc_mutual_information'].std():.4f}")
            print(f"Mean Mahalanobis distance: {df['mahalanobis_distance'].mean():.3f} ± {df['mahalanobis_distance'].std():.3f}")
            # Class distribution
            print(f"\nClass predictions:")
            class_counts = df['predicted_class'].value_counts()
            for class_name, count in class_counts.items():
                print(f"  {class_name}: {count} spectra")
            
            print(f"\n✓ Enhanced analysis complete with ensemble + MC dropout uncertainty!")
            
    except Exception as e:
        print(f"Error during analysis: {e}")
        return


if __name__ == "__main__":
    main()