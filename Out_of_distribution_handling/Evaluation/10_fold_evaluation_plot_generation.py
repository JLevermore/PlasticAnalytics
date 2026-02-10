"""
Author: Dr. Joseph M Levermore Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script serves as a post-training analytical tool for evaluating the performance of FTIR spectral classification models. It ingests JSON logs containing cross-validation and ensemble metrics to generate a comprehensive 4-panel visualisation dashboard. The script plots fold-wise accuracy scores, a representative confusion matrix, score distributions, and individual ensemble model performance, providing a statistical summary to validate the stability and accuracy of the transfer learning workflow.

1. Open Source Core (This Script) The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features) The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilize this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os
from datetime import datetime

def load_model_results(ensemble_path, cv_results_path):
    """Load ensemble info and CV results from JSON files"""
    
    # Load ensemble info
    with open(ensemble_path, 'r') as f:
        ensemble_info = json.load(f)
    
    # Load CV results
    with open(cv_results_path, 'r') as f:
        cv_results = json.load(f)
    
    return ensemble_info, cv_results

def plot_cv_results(ensemble_info, cv_results, output_dir='./'):
    """Plot 10-fold CV results with ensemble model performance"""
    
    # Create timestamp for filename
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Set up the figure
    plt.figure(figsize=(15, 10))
    
    # Extract data
    fold_scores = cv_results['fold_scores']
    mean_score = cv_results['mean_score']
    std_score = cv_results['std_score']
    ensemble_models = [{'test_accuracy': acc} for acc in ensemble_info['test_accuracies']]
    
    # 1. CV scores by fold
    plt.subplot(2, 2, 1)
    plt.bar(range(1, len(fold_scores) + 1), fold_scores)
    plt.axhline(y=mean_score, color='r', linestyle='--', 
                label=f'Mean: {mean_score:.4f}')
    plt.axhline(y=mean_score + std_score, color='orange', 
                linestyle=':', alpha=0.7, label=f'±1 Std')
    plt.axhline(y=mean_score - std_score, color='orange', 
                linestyle=':', alpha=0.7)
    plt.xlabel('Fold')
    plt.ylabel('Accuracy')
    plt.title('10-Fold CV Scores (FTIR Transfer)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim([0.99, 1.0])  # Adjust y-axis to show the small differences
    
    # 2. Confusion matrix (simulated since we don't have actual predictions)
    plt.subplot(2, 2, 2)
    n_samples = 1000  
    accuracy = mean_score
    
    # Simulate confusion matrix for binary classification
    true_pos = int(n_samples * accuracy / 2)
    false_neg = int(n_samples * (1 - accuracy) / 2)
    false_pos = int(n_samples * (1 - accuracy) / 2)
    true_neg = n_samples - true_pos - false_neg - false_pos
    
    cm = np.array([[true_neg, false_pos], [false_neg, true_pos]])
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Simulated Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 3. Distribution of scores
    plt.subplot(2, 2, 3)
    plt.hist(fold_scores, bins=5, alpha=0.7, edgecolor='black')
    plt.axvline(mean_score, color='r', linestyle='--', label='Mean')
    plt.xlabel('Accuracy')
    plt.ylabel('Frequency')
    plt.title('Distribution of CV Scores')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Ensemble validation accuracies
    plt.subplot(2, 2, 4)
    ensemble_accs = [model['test_accuracy'] for model in ensemble_models]
    plt.bar(range(1, len(ensemble_accs) + 1), ensemble_accs)
    plt.axhline(y=np.mean(ensemble_accs), color='r', linestyle='--', 
                label=f'Mean: {np.mean(ensemble_accs):.4f}')
    plt.xlabel('CV Fold Model')
    plt.ylabel('Test Accuracy')
    plt.title('CV Ensemble Model Performance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim([0.99, 1.0])  
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'nested_cv_results_{timestamp}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("=" * 50)
    print("10-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 50)
    print(f"Mean CV Accuracy: {mean_score:.4f} ± {std_score:.4f}")
    print(f"Min CV Accuracy: {min(fold_scores):.4f}")
    print(f"Max CV Accuracy: {max(fold_scores):.4f}")
    print(f"Number of models in ensemble: {ensemble_info['num_models']}")
    print(f"Mean ensemble test accuracy: {np.mean(ensemble_accs):.4f}")
    print(f"Transfer learning used: {cv_results.get('transfer_learning', 'N/A')}")
    print(f"FTIR transfer: {ensemble_info.get('ftir_transfer', 'N/A')}")
    
    return plot_path

def main():
    """Main function to run the analysis"""
    
    # File paths
    ensemble_path = 'hyper_parameter_optimisation/models/FTIR/model/ensemble_info.json'
    cv_results_path = 'hyper_parameter_optimisation/models/FTIR/model/nested_cv_results_20250610_214336.json'
    
    ensemble_info, cv_results = load_model_results(ensemble_path, cv_results_path)
    
    # Create output directory if it doesn't exist
    output_dir = 'hyper_parameter_optimisation/models/FTIR/model/results'
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate plots
    plot_path = plot_cv_results(ensemble_info, cv_results, output_dir)
    print(f"\nPlot saved to: {plot_path}")

if __name__ == "__main__":
    main()