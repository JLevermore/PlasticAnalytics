"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script implements a complete deep learning inference pipeline for spectral classification using an ensemble of Squeeze-and-Excitation (SE) ResNet models. It defines the neural network architecture (OptimizedSpectralCNN), loads pre-trained model weights and scalers, processes raw spectra (interpolation, normalisation), and generates ensemble predictions. The script also computes comprehensive uncertainty metrics—including entropy, model agreement, and confidence scores—and produces detailed analytical plots  to assess prediction reliability for unknown samples.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import glob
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

class EnsemblePredictor:
    def __init__(self, model_dir, device='cuda'):
        """
        Initialize ensemble predictor
        
        Args:
            model_dir: Directory containing ensemble models and info
            device: Device to run models on
        """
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
        
        # Load models
        for i, (model_file, scaler_file) in enumerate(zip(model_files, scaler_files)):
            print(f"  Loading model {i+1}: {os.path.basename(model_file)}")
            
            # Create model architecture
            model = OptimizedSpectralCNN(
                num_classes=18,  # Adjust based on your dataset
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
        self.class_names = [f'Class_{i}' for i in range(18)]  
        
    def preprocess_spectrum(self, wavelengths, intensities, target_length=1000):
        """
        Preprocess a single spectrum to match training data format
        
        Args:
            wavelengths: Array of wavelength values
            intensities: Array of intensity values
            target_length: Expected input length for models
            
        Returns:
            Preprocessed intensity array
        """
        
        # Interpolate to target length if needed
        if len(intensities) != target_length:
            print(f"  Interpolating from {len(intensities)} to {target_length} points")
            from scipy.interpolate import interp1d
            f = interp1d(wavelengths, intensities, kind='linear', 
                        bounds_error=False, fill_value='extrapolate')
            new_wavelengths = np.linspace(wavelengths.min(), wavelengths.max(), target_length)
            intensities = f(new_wavelengths)
        
        # Normalise intensities (will help with different scales)
        intensities = (intensities - np.mean(intensities)) / (np.std(intensities) + 1e-8)
        
        return intensities.reshape(1, -1)  # Shape: (1, target_length)
    
    def predict_single_spectrum(self, spectrum_data, return_probabilities=True):
        """
        Predict using ensemble for a single spectrum
        
        Args:
            spectrum_data: Preprocessed spectrum array (1, target_length)
            return_probabilities: Whether to return class probabilities
            
        Returns:
            Dictionary with predictions, probabilities, and uncertainty metrics
        """
        
        all_probabilities = []
        all_predictions = []
        
        # Get predictions from all models
        for i, (model, scaler) in enumerate(zip(self.models, self.scalers)):
            
            # Scale input with this fold's scaler
            X_scaled = scaler.transform(spectrum_data)
            
            # Convert to tensor
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = model(X_tensor)
                probs = F.softmax(outputs, dim=1)
                pred = torch.argmax(outputs, dim=1)
            
            all_probabilities.append(probs.cpu().numpy()[0])
            all_predictions.append(pred.cpu().numpy()[0])
        
        # Aggregate results
        all_probabilities = np.array(all_probabilities)  # Shape: (n_models, n_classes)
        
        # Ensemble prediction (average probabilities)
        mean_probabilities = np.mean(all_probabilities, axis=0)
        ensemble_prediction = np.argmax(mean_probabilities)
        
        # Uncertainty metrics
        prediction_variance = np.var(all_probabilities, axis=0)
        prediction_std = np.std(all_probabilities, axis=0)
        model_agreement = np.mean(np.array(all_predictions) == ensemble_prediction)
        
        # Confidence metrics
        max_prob = np.max(mean_probabilities)
        entropy = -np.sum(mean_probabilities * np.log(mean_probabilities + 1e-8))
        
        results = {
            'ensemble_prediction': ensemble_prediction,
            'predicted_class': self.class_names[ensemble_prediction],
            'ensemble_probabilities': mean_probabilities,
            'individual_predictions': all_predictions,
            'individual_probabilities': all_probabilities,
            'uncertainty_metrics': {
                'model_agreement': model_agreement,
                'prediction_variance': prediction_variance,
                'prediction_std': prediction_std,
                'max_probability': max_prob,
                'entropy': entropy,
                'confidence': max_prob, 
                'uncertainty': 1 - model_agreement  
            }
        }
        
        return results
    
    def predict_spectra_folder(self, folder_path, output_dir=None):
        """
        Predict on all spectra in a folder
        
        Args:
            folder_path: Path to folder containing spectrum text files
            output_dir: Directory to save results (optional)
            
        Returns:
            Dictionary with all predictions and summary statistics
        """
        
        if output_dir is None:
            output_dir = os.path.join(folder_path, 'predictions')
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nPredicting spectra in: {folder_path}")
        print(f"Output directory: {output_dir}")
        
        # Find all text files
        spectrum_files = glob.glob(os.path.join(folder_path, '*.txt'))
        
        if not spectrum_files:
            print("No .txt files found in the specified folder!")
            return None
        
        print(f"Found {len(spectrum_files)} spectrum files")
        
        all_results = {}
        summary_data = []
        
        for i, file_path in enumerate(spectrum_files):
            filename = os.path.basename(file_path)
            print(f"\n  Processing {i+1}/{len(spectrum_files)}: {filename}")
            
            try:
                # Load spectrum data
                data = pd.read_csv(file_path, sep='\t')
                if 'intensity' in data.columns.str.lower():
                    intensities = data[data.columns[data.columns.str.lower().str.contains('intensity')][0]].values
                else:
                    intensities = data.iloc[:, 1].values
                wavelengths = data['Wavelengths'].values
                
                print(f"    Loaded spectrum: {len(wavelengths)} points, "
                      f"range: {wavelengths.min():.1f}-{wavelengths.max():.1f}")
                
                # Preprocess
                spectrum_processed = self.preprocess_spectrum(wavelengths, intensities)
                
                # Predict
                results = self.predict_single_spectrum(spectrum_processed)
                
                # Store results
                all_results[filename] = results
                
                # Summary for CSV
                summary_data.append({
                    'filename': filename,
                    'predicted_class': results['predicted_class'],
                    'confidence': results['uncertainty_metrics']['confidence'],
                    'model_agreement': results['uncertainty_metrics']['model_agreement'],
                    'entropy': results['uncertainty_metrics']['entropy'],
                    'uncertainty': results['uncertainty_metrics']['uncertainty'],
                    'top_probability': np.max(results['ensemble_probabilities']),
                    'second_probability': np.sort(results['ensemble_probabilities'])[-2]
                })
                
                print(f"    Prediction: {results['predicted_class']} "
                      f"(confidence: {results['uncertainty_metrics']['confidence']:.3f}, "
                      f"agreement: {results['uncertainty_metrics']['model_agreement']:.3f})")
                
            except Exception as e:
                print(f"    Error processing {filename}: {e}")
                continue
        
        # Save summary results
        summary_df = pd.DataFrame(summary_data)
        summary_path = os.path.join(output_dir, 'prediction_summary.csv')
        summary_df.to_csv(summary_path, index=False)
        
        # Save detailed results
        detailed_path = os.path.join(output_dir, 'detailed_predictions.json')
        with open(detailed_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = {}
            for filename, result in all_results.items():
                json_results[filename] = {
                    'ensemble_prediction': int(result['ensemble_prediction']),
                    'predicted_class': result['predicted_class'],
                    'ensemble_probabilities': result['ensemble_probabilities'].tolist(),
                    'individual_predictions': [int(x) for x in result['individual_predictions']], 
                    'uncertainty_metrics': {k: float(v) if np.isscalar(v) else v.tolist() 
                                          for k, v in result['uncertainty_metrics'].items()}
                }
            json.dump(json_results, f, indent=2)
        
        # Generate visualization
        self.plot_prediction_results(summary_df, all_results, output_dir)
        
        print(f"\n✓ Completed predictions for {len(all_results)} spectra")
        print(f"✓ Results saved to: {output_dir}")
        
        return {
            'predictions': all_results,
            'summary': summary_df,
            'output_dir': output_dir
        }
    
    def plot_prediction_results(self, summary_df, all_results, output_dir):
        """Generate visualization plots for prediction results"""
        
        plt.figure(figsize=(20, 12))
        
        # 1. Class distribution
        plt.subplot(2, 4, 1)
        class_counts = summary_df['predicted_class'].value_counts()
        plt.bar(range(len(class_counts)), class_counts.values)
        plt.xlabel('Predicted Class')
        plt.ylabel('Count')
        plt.title('Predicted Class Distribution')
        plt.xticks(range(len(class_counts)), class_counts.index, rotation=45)
        
        # 2. Confidence distribution
        plt.subplot(2, 4, 2)
        plt.hist(summary_df['confidence'], bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Prediction Confidence')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution')
        plt.axvline(summary_df['confidence'].mean(), color='r', linestyle='--', 
                   label=f'Mean: {summary_df["confidence"].mean():.3f}')
        plt.legend()
        
        # 3. Model agreement distribution
        plt.subplot(2, 4, 3)
        plt.hist(summary_df['model_agreement'], bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Model Agreement')
        plt.ylabel('Frequency')
        plt.title('Model Agreement Distribution')
        plt.axvline(summary_df['model_agreement'].mean(), color='r', linestyle='--',
                   label=f'Mean: {summary_df["model_agreement"].mean():.3f}')
        plt.legend()
        
        # 4. Uncertainty vs Confidence
        plt.subplot(2, 4, 4)
        plt.scatter(summary_df['confidence'], summary_df['uncertainty'], alpha=0.6)
        plt.xlabel('Confidence')
        plt.ylabel('Uncertainty')
        plt.title('Confidence vs Uncertainty')
        
        # 5. Entropy distribution
        plt.subplot(2, 4, 5)
        plt.hist(summary_df['entropy'], bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Prediction Entropy')
        plt.ylabel('Frequency')
        plt.title('Entropy Distribution')
        
        # 6. Top vs Second probability
        plt.subplot(2, 4, 6)
        plt.scatter(summary_df['top_probability'], summary_df['second_probability'], alpha=0.6)
        plt.xlabel('Top Probability')
        plt.ylabel('Second Probability')
        plt.title('Top vs Second Probability')
        plt.plot([0, 1], [0, 1], 'r--', alpha=0.5)
        
        # 7. Confidence by class
        plt.subplot(2, 4, 7)
        summary_df.boxplot(column='confidence', by='predicted_class', ax=plt.gca())
        plt.title('Confidence by Predicted Class')
        plt.suptitle('')  # Remove automatic title
        plt.xticks(rotation=45)
        
        # 8. Sample spectrum with probabilities (first file)
        plt.subplot(2, 4, 8)
        if all_results:
            first_file = list(all_results.keys())[0]
            first_result = all_results[first_file]
            probs = first_result['ensemble_probabilities']
            
            plt.bar(range(len(probs)), probs)
            plt.xlabel('Class Index')
            plt.ylabel('Probability')
            plt.title(f'Example: {first_file[:20]}...')
            plt.axhline(y=1/len(probs), color='r', linestyle='--', alpha=0.5, 
                       label='Random baseline')
            plt.legend()
        
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'prediction_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✓ Analysis plots saved to: {plot_path}")

def main():
    """Main function to run ensemble predictions"""
    
    # Configuration
    model_dir = '{directory}/models/FTIR/model'  
    unseen_data_dir = '{directory}/unseen_data/FTIR'
    
    # Initialize predictor
    predictor = EnsemblePredictor(model_dir)
       # Load ensemble
    try:
        predictor.load_ensemble()
    except Exception as e:
        print(f"Error loading ensemble: {e}")
        print("Please ensure the model directory contains:")
        print("  - ensemble_info.json")
        print("  - ensemble_model_*.pth files")
        print("  - scaler_*.joblib files")
        return
    
    # Run predictions
    try:
        results = predictor.predict_spectra_folder(unseen_data_dir)
        
        if results:
            print("\n" + "="*60)
            print("ENSEMBLE PREDICTION SUMMARY")
            print("="*60)
            summary = results['summary']
            print(f"Total spectra processed: {len(summary)}")
            print(f"Mean confidence: {summary['confidence'].mean():.3f} ± {summary['confidence'].std():.3f}")
            print(f"Mean model agreement: {summary['model_agreement'].mean():.3f} ± {summary['model_agreement'].std():.3f}")
            print(f"Mean uncertainty: {summary['uncertainty'].mean():.3f} ± {summary['uncertainty'].std():.3f}")
            
            print(f"\nClass predictions:")
            class_counts = summary['predicted_class'].value_counts()
            for class_name, count in class_counts.items():
                print(f"  {class_name}: {count} spectra")
            
            # Identify high and low confidence predictions
            high_conf = summary[summary['confidence'] > 0.9]
            low_conf = summary[summary['confidence'] < 0.5]
            
            print(f"\nHigh confidence predictions (>0.9): {len(high_conf)}")
            print(f"Low confidence predictions (<0.5): {len(low_conf)}")
            
            if len(low_conf) > 0:
                print("Low confidence files:")
                for _, row in low_conf.iterrows():
                    print(f"  {row['filename']}: {row['predicted_class']} (conf: {row['confidence']:.3f})")
            
    except Exception as e:
        print(f"Error during prediction: {e}")
        return

if __name__ == "__main__":
    main()