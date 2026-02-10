"""
Author: Dr. Joseph M Levermore
Date: 09.02.2026 (United Kingdom Date Structure: dd/mm/yyyy)

Description: This script serves as a comprehensive post-inference analytical suite for evaluating deep learning model performance, specifically focusing on the distinction between In-Distribution (ID) and Out-of-Distribution (OOD) spectral data. It processes prediction logs to calculate advanced metrics (entropy, model agreement, uncertainty), performs statistical hypothesis testing (Mann-Whitney U), and generates publication-quality "Nature-style" visualisations—including ROC curves , calibration plots, and confidence histograms—to rigorously validate the model's OOD detection capabilities.

1. Open Source Core (This Script)
The source code in this repository is licensed under the GNU General Public License v3.0 (GPLv3). You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

2. Commercial License (GUI & Advanced Features)
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository.

Note: To access the user-friendly UI, or to utilise this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report, 
                           roc_curve, auc, precision_recall_curve, average_precision_score)
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

# Set style for Nature-quality figures
plt.style.use('default')
sns.set_palette("husl")

def load_and_prepare_data(csv_path):
    """Load prediction results with ground truth and distribution labels"""
    df = pd.read_csv(csv_path)
    
    print("Dataset Overview:")
    print(f"Total samples: {len(df)}")
    print(f"In-distribution: {sum(df['distribution'] == 1)} samples")
    print(f"Out-of-distribution: {sum(df['distribution'] == 0)} samples")
    print(f"Correct predictions: {sum(df['ground_truth'] == 1)} samples")
    print(f"Overall accuracy: {df['ground_truth'].mean():.3f}")
    
    return df

def calculate_performance_metrics(df):
    """Calculate comprehensive performance metrics"""
    
    # Split by distribution
    in_dist = df[df['distribution'] == 1]
    out_dist = df[df['distribution'] == 0]
    
    metrics = {
        'overall': {
            'accuracy': df['ground_truth'].mean(),
            'mean_confidence': df['confidence'].mean(),
            'mean_agreement': df['model_agreement'].mean(),
            'mean_uncertainty': df['uncertainty'].mean(),
            'mean_entropy': df['entropy'].mean()
        },
        'in_distribution': {
            'n_samples': len(in_dist),
            'accuracy': in_dist['ground_truth'].mean() if len(in_dist) > 0 else 0,
            'mean_confidence': in_dist['confidence'].mean() if len(in_dist) > 0 else 0,
            'mean_agreement': in_dist['model_agreement'].mean() if len(in_dist) > 0 else 0,
            'mean_uncertainty': in_dist['uncertainty'].mean() if len(in_dist) > 0 else 0,
            'mean_entropy': in_dist['entropy'].mean() if len(in_dist) > 0 else 0
        },
        'out_of_distribution': {
            'n_samples': len(out_dist),
            'accuracy': out_dist['ground_truth'].mean() if len(out_dist) > 0 else 0,
            'mean_confidence': out_dist['confidence'].mean() if len(out_dist) > 0 else 0,
            'mean_agreement': out_dist['model_agreement'].mean() if len(out_dist) > 0 else 0,
            'mean_uncertainty': out_dist['uncertainty'].mean() if len(out_dist) > 0 else 0,
            'mean_entropy': out_dist['entropy'].mean() if len(out_dist) > 0 else 0
        }
    }
    
    return metrics, in_dist, out_dist

def plot_nature_figure_1(df, in_dist, out_dist, metrics):
    """Main performance comparison figure (Nature Fig 1 style)"""
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('Ensemble Performance: In-Distribution vs Out-of-Distribution Samples', 
                 fontsize=16, fontweight='bold')
    
    # A. Accuracy vs Confidence scatter
    ax = axes[0, 0]
    colors = ['red' if x == 0 else 'blue' for x in df['distribution']]
    scatter = ax.scatter(df['confidence'], df['ground_truth'], 
                        c=colors, alpha=0.6, s=30)
    ax.set_xlabel('Prediction Confidence')
    ax.set_ylabel('Ground Truth (Correct=1)')
    ax.set_title('A. Accuracy vs Confidence')
    ax.grid(True, alpha=0.3)
    
    # Add trend lines
    if len(in_dist) > 0:
        z_in = np.polyfit(in_dist['confidence'], in_dist['ground_truth'], 1)
        p_in = np.poly1d(z_in)
        ax.plot(sorted(in_dist['confidence']), p_in(sorted(in_dist['confidence'])), 
                "b--", alpha=0.8, label='In-distribution trend')
    
    if len(out_dist) > 0:
        z_out = np.polyfit(out_dist['confidence'], out_dist['ground_truth'], 1)
        p_out = np.poly1d(z_out)
        ax.plot(sorted(out_dist['confidence']), p_out(sorted(out_dist['confidence'])), 
                "r--", alpha=0.8, label='Out-of-distribution trend')
    
    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
                             markersize=8, label='In-distribution'),
                      Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                             markersize=8, label='Out-of-distribution')]
    ax.legend(handles=legend_elements, loc='lower right')
    
    # B. Confidence distributions
    ax = axes[0, 1]
    if len(in_dist) > 0:
        ax.hist(in_dist['confidence'], bins=20, alpha=0.6, label='In-distribution', 
                color='blue', density=True)
    if len(out_dist) > 0:
        ax.hist(out_dist['confidence'], bins=20, alpha=0.6, label='Out-of-distribution', 
                color='red', density=True)
    ax.set_xlabel('Prediction Confidence')
    ax.set_ylabel('Density')
    ax.set_title('B. Confidence Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # C. Model Agreement distributions
    ax = axes[0, 2]
    if len(in_dist) > 0:
        ax.hist(in_dist['model_agreement'], bins=20, alpha=0.6, label='In-distribution', 
                color='blue', density=True)
    if len(out_dist) > 0:
        ax.hist(out_dist['model_agreement'], bins=20, alpha=0.6, label='Out-of-distribution', 
                color='red', density=True)
    ax.set_xlabel('Model Agreement')
    ax.set_ylabel('Density')
    ax.set_title('C. Model Agreement Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # D. Entropy distributions
    ax = axes[0, 3]
    if len(in_dist) > 0:
        ax.hist(in_dist['entropy'], bins=20, alpha=0.6, label='In-distribution', 
                color='blue', density=True)
    if len(out_dist) > 0:
        ax.hist(out_dist['entropy'], bins=20, alpha=0.6, label='Out-of-distribution', 
                color='red', density=True)
    ax.set_xlabel('Prediction Entropy')
    ax.set_ylabel('Density')
    ax.set_title('D. Entropy Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # E. Performance Metrics Bar Chart
    ax = axes[1, 0]
    metrics_names = ['Accuracy', 'Confidence', 'Agreement', 'Entropy']
    in_values = [metrics['in_distribution']['accuracy'], 
                 metrics['in_distribution']['mean_confidence'],
                 metrics['in_distribution']['mean_agreement'],
                 1 - metrics['in_distribution']['mean_entropy']] 
    out_values = [metrics['out_of_distribution']['accuracy'], 
                  metrics['out_of_distribution']['mean_confidence'],
                  metrics['out_of_distribution']['mean_agreement'],
                  1 - metrics['out_of_distribution']['mean_entropy']]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    ax.bar(x - width/2, in_values, width, label='In-distribution', color='blue', alpha=0.7)
    ax.bar(x + width/2, out_values, width, label='Out-of-distribution', color='red', alpha=0.7)
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('E. Performance Metrics Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    # F. ROC Curve for OOD Detection using Confidence
    ax = axes[1, 1]
    
    # Use confidence as OOD detector (lower confidence = more likely OOD)
    y_true = df['distribution']  
    y_score = df['confidence']   
    
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    
    ax.plot(fpr, tpr, color='darkorange', lw=2, 
           label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('F. OOD Detection (Confidence)')
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    # G. Calibration Plot
    ax = axes[1, 2]
    
    # Only use in-distribution samples for calibration
    if len(in_dist) > 0:
        fraction_of_positives, mean_predicted_value = calibration_curve(
            in_dist['ground_truth'], in_dist['confidence'], n_bins=10)
        
        ax.plot(mean_predicted_value, fraction_of_positives, "s-", 
               label='In-distribution', color='blue')
    
    ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    ax.set_xlabel('Mean Predicted Confidence')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title('G. Calibration Plot')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # H. Threshold Analysis
    ax = axes[1, 3]
    
    thresholds_test = np.arange(0.1, 1.0, 0.05)
    precision_scores = []
    recall_scores = []
    f1_scores = []
    
    for thresh in thresholds_test:
        # Predict in-distribution if confidence > threshold
        pred_in_dist = (df['confidence'] > thresh).astype(int)
        true_in_dist = df['distribution']
        
        tp = sum((pred_in_dist == 1) & (true_in_dist == 1))
        fp = sum((pred_in_dist == 1) & (true_in_dist == 0))
        fn = sum((pred_in_dist == 0) & (true_in_dist == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
    
    ax.plot(thresholds_test, precision_scores, label='Precision', marker='o')
    ax.plot(thresholds_test, recall_scores, label='Recall', marker='s')
    ax.plot(thresholds_test, f1_scores, label='F1-Score', marker='^')
    
    # Find optimal threshold
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds_test[optimal_idx]
    ax.axvline(x=optimal_threshold, color='red', linestyle='--', 
              label=f'Optimal threshold: {optimal_threshold:.2f}')
    
    ax.set_xlabel('Confidence Threshold')
    ax.set_ylabel('Score')
    ax.set_title('H. OOD Detection Threshold Analysis')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig, optimal_threshold, roc_auc

def plot_nature_figure_2(df, in_dist, out_dist):
    """Detailed uncertainty analysis figure"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Uncertainty Quantification and Model Behavior Analysis', 
                 fontsize=16, fontweight='bold')
    
    # A. Confidence vs Uncertainty scatter
    ax = axes[0, 0]
    colors = ['red' if x == 0 else 'blue' for x in df['distribution']]
    ax.scatter(df['confidence'], df['uncertainty'], c=colors, alpha=0.6, s=30)
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Uncertainty (1 - Agreement)')
    ax.set_title('A. Confidence vs Uncertainty')
    ax.grid(True, alpha=0.3)
    
    # Add expected relationship line
    ax.plot([0, 1], [1, 0], 'k--', alpha=0.5, label='Expected relationship')
    ax.legend()
    
    # B. Model Agreement vs Ground Truth
    ax = axes[0, 1]
    if len(in_dist) > 0:
        ax.scatter(in_dist['model_agreement'], in_dist['ground_truth'], 
                  alpha=0.6, label='In-distribution', color='blue', s=30)
    if len(out_dist) > 0:
        ax.scatter(out_dist['model_agreement'], out_dist['ground_truth'], 
                  alpha=0.6, label='Out-of-distribution', color='red', s=30)
    ax.set_xlabel('Model Agreement')
    ax.set_ylabel('Ground Truth')
    ax.set_title('B. Agreement vs Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # C. Top vs Second Probability
    ax = axes[0, 2]
    colors = ['red' if x == 0 else 'blue' for x in df['distribution']]
    ax.scatter(df['top_probability'], df['second_probability'], c=colors, alpha=0.6, s=30)
    ax.set_xlabel('Top Probability')
    ax.set_ylabel('Second Probability')
    ax.set_title('C. Top vs Second Probability')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.grid(True, alpha=0.3)
    
    # D. Error Analysis by Confidence Bins
    ax = axes[1, 0]
    
    # Bin samples by confidence
    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_accuracies = []
    bin_counts = []
    
    for i in range(len(bins)-1):
        mask = (df['confidence'] >= bins[i]) & (df['confidence'] < bins[i+1])
        if mask.sum() > 0:
            bin_accuracies.append(df[mask]['ground_truth'].mean())
            bin_counts.append(mask.sum())
        else:
            bin_accuracies.append(0)
            bin_counts.append(0)
    
    # Create bar plot with height = accuracy, alpha = count
    bars = ax.bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7)
    
    # Color bars by count
    max_count = max(bin_counts) if bin_counts else 1
    for bar, count in zip(bars, bin_counts):
        bar.set_alpha(0.3 + 0.7 * count / max_count)
    
    ax.set_xlabel('Confidence Bin')
    ax.set_ylabel('Accuracy')
    ax.set_title('D. Accuracy vs Confidence Bins')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    # E. Multiple uncertainty metrics comparison
    ax = axes[1, 1]
    
    uncertainty_metrics = ['confidence', 'model_agreement', 'entropy', 'uncertainty']
    in_dist_means = []
    out_dist_means = []
    
    for metric in uncertainty_metrics:
        in_mean = in_dist[metric].mean() if len(in_dist) > 0 else 0
        out_mean = out_dist[metric].mean() if len(out_dist) > 0 else 0
        
        # Normalize entropy and uncertainty (invert for consistency)
        if metric in ['entropy', 'uncertainty']:
            in_mean = 1 - in_mean
            out_mean = 1 - out_mean
            
        in_dist_means.append(in_mean)
        out_dist_means.append(out_mean)
    
    x = np.arange(len(uncertainty_metrics))
    width = 0.35
    
    ax.bar(x - width/2, in_dist_means, width, label='In-distribution', 
           color='blue', alpha=0.7)
    ax.bar(x + width/2, out_dist_means, width, label='Out-of-distribution', 
           color='red', alpha=0.7)
    
    ax.set_xlabel('Uncertainty Metrics')
    ax.set_ylabel('Score (Higher = More Certain)')
    ax.set_title('E. Uncertainty Metrics Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(['Confidence', 'Agreement', '1-Entropy', '1-Uncertainty'])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # F. Prediction confidence by predicted class
    ax = axes[1, 2]
    
    # Group by predicted class and distribution
    class_confidence = {}
    for dist_type, color, label in [(0, 'red', 'OOD'), (1, 'blue', 'In-dist')]:
        subset = df[df['distribution'] == dist_type]
        if len(subset) > 0:
            class_conf = subset.groupby('predicted_class')['confidence'].mean()
            class_confidence[label] = class_conf
    
    if class_confidence:
        all_classes = set()
        for conf_dict in class_confidence.values():
            all_classes.update(conf_dict.index)
        all_classes = sorted(list(all_classes))
        
        x = np.arange(len(all_classes))
        width = 0.35
        
        if 'In-dist' in class_confidence:
            in_conf = [class_confidence['In-dist'].get(cls, 0) for cls in all_classes]
            ax.bar(x - width/2, in_conf, width, label='In-distribution', 
                   color='blue', alpha=0.7)
        
        if 'OOD' in class_confidence:
            ood_conf = [class_confidence['OOD'].get(cls, 0) for cls in all_classes]
            ax.bar(x + width/2, ood_conf, width, label='Out-of-distribution', 
                   color='red', alpha=0.7)
        
        ax.set_xlabel('Predicted Class')
        ax.set_ylabel('Mean Confidence')
        ax.set_title('F. Confidence by Predicted Class')
        ax.set_xticks(x)
        ax.set_xticklabels(all_classes, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def generate_nature_statistics(df, metrics, optimal_threshold, roc_auc):
    """Generate comprehensive statistics for Nature paper"""
    
    print("\n" + "="*80)
    print("ENSEMBLE PERFORMANCE ANALYSIS")
    print("="*80)
    
    # Overall Performance
    print(f"OVERALL PERFORMANCE:")
    print(f"Total samples analyzed: {len(df)}")
    print(f"Overall accuracy: {metrics['overall']['accuracy']:.3f}")
    print(f"Mean prediction confidence: {metrics['overall']['mean_confidence']:.3f}")
    print(f"Mean model agreement: {metrics['overall']['mean_agreement']:.3f}")
    
    # In-Distribution Performance
    in_dist = df[df['distribution'] == 1]
    print(f"IN-DISTRIBUTION PERFORMANCE:")
    print(f"Samples: {len(in_dist)} ({len(in_dist)/len(df)*100:.1f}%)")
    print(f"Accuracy: {metrics['in_distribution']['accuracy']:.3f}")
    print(f"Mean confidence: {metrics['in_distribution']['mean_confidence']:.3f}")
    print(f"Mean agreement: {metrics['in_distribution']['mean_agreement']:.3f}")
    print(f"Mean entropy: {metrics['in_distribution']['mean_entropy']:.3f}")
    
    # Out-of-Distribution Performance  
    out_dist = df[df['distribution'] == 0]
    print(f"OUT-OF-DISTRIBUTION PERFORMANCE:")
    print(f"Samples: {len(out_dist)} ({len(out_dist)/len(df)*100:.1f}%)")
    print(f"Accuracy: {metrics['out_of_distribution']['accuracy']:.3f}")
    print(f"Mean confidence: {metrics['out_of_distribution']['mean_confidence']:.3f}")
    print(f"Mean agreement: {metrics['out_of_distribution']['mean_agreement']:.3f}")
    print(f"Mean entropy: {metrics['out_of_distribution']['mean_entropy']:.3f}")
    
    # Statistical Tests
    from scipy import stats
    
    print(f"STATISTICAL COMPARISONS (In-dist vs Out-dist):")
    
    if len(in_dist) > 0 and len(out_dist) > 0:
        # Confidence comparison
        conf_stat, conf_p = stats.mannwhitneyu(in_dist['confidence'], out_dist['confidence'], 
                                              alternative='greater')
        print(f"Confidence difference: p < {conf_p:.2e} (Mann-Whitney U)")
        
        # Agreement comparison
        agr_stat, agr_p = stats.mannwhitneyu(in_dist['model_agreement'], out_dist['model_agreement'],
                                            alternative='greater')
        print(f"Agreement difference: p < {agr_p:.2e} (Mann-Whitney U)")
        
        # Entropy comparison
        ent_stat, ent_p = stats.mannwhitneyu(out_dist['entropy'], in_dist['entropy'],
                                            alternative='greater')
        print(f"Entropy difference: p < {ent_p:.2e} (Mann-Whitney U)")
    
    # OOD Detection Performance
    print(f"OUT-OF-DISTRIBUTION DETECTION:")
    print(f"ROC-AUC (confidence): {roc_auc:.3f}")
    print(f"Optimal confidence threshold: {optimal_threshold:.3f}")
    
    # Apply optimal threshold
    pred_in_dist = (df['confidence'] > optimal_threshold).astype(int)
    true_in_dist = df['distribution']
    
    tp = sum((pred_in_dist == 1) & (true_in_dist == 1))
    fp = sum((pred_in_dist == 1) & (true_in_dist == 0))
    fn = sum((pred_in_dist == 0) & (true_in_dist == 1))
    tn = sum((pred_in_dist == 0) & (true_in_dist == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"Precision: {precision:.3f}")
    print(f"Recall (Sensitivity): {recall:.3f}")
    print(f"Specificity: {specificity:.3f}")
    print(f"F1-Score: {f1:.3f}")
    
    # Confidence-based filtering
    high_conf_mask = df['confidence'] > 0.9
    high_conf_samples = df[high_conf_mask]
    
    print(f"\n🎯 HIGH-CONFIDENCE PREDICTIONS (>0.9):")
    print(f"Samples: {len(high_conf_samples)} ({len(high_conf_samples)/len(df)*100:.1f}%)")
    if len(high_conf_samples) > 0:
        print(f"Accuracy: {high_conf_samples['ground_truth'].mean():.3f}")
        print(f"In-distribution ratio: {high_conf_samples['distribution'].mean():.3f}")
    
    # Low confidence analysis
    low_conf_mask = df['confidence'] < 0.5
    low_conf_samples = df[low_conf_mask]
    
    print(f"CONFIDENCE PREDICTIONS (<0.5):")
    print(f"Samples: {len(low_conf_samples)} ({len(low_conf_samples)/len(df)*100:.1f}%)")
    if len(low_conf_samples) > 0:
        print(f"Accuracy: {low_conf_samples['ground_truth'].mean():.3f}")
        print(f"Out-of-distribution ratio: {1 - low_conf_samples['distribution'].mean():.3f}")
    
    print(f"1. In-distribution accuracy: {metrics['in_distribution']['accuracy']:.1%}")
    print(f"2. Confidence separation (In vs OOD): {metrics['in_distribution']['mean_confidence'] - metrics['out_of_distribution']['mean_confidence']:.3f}")
    print(f"3. OOD detection ROC-AUC: {roc_auc:.3f}")
    print(f"4. Model agreement reliability: {metrics['in_distribution']['mean_agreement']:.3f} (in-dist) vs {metrics['out_of_distribution']['mean_agreement']:.3f} (OOD)")
    print(f"5. Entropy as uncertainty measure: {metrics['out_of_distribution']['mean_entropy']:.3f} (OOD) vs {metrics['in_distribution']['mean_entropy']:.3f} (in-dist)")
    
    return {
        'overall_accuracy': metrics['overall']['accuracy'],
        'in_dist_accuracy': metrics['in_distribution']['accuracy'],
        'ood_detection_auc': roc_auc,
        'optimal_threshold': optimal_threshold,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confidence_separation': metrics['in_distribution']['mean_confidence'] - metrics['out_of_distribution']['mean_confidence']
    }

def main():
    """Main analysis function"""
    
    # Load data
    csv_path = '{directory}/prediction_summary.csv'
    df = load_and_prepare_data(csv_path)
    
    # Calculate metrics
    metrics, in_dist, out_dist = calculate_performance_metrics(df)
    
    # Generate Nature Figure 1: Main performance analysis
    fig1, optimal_threshold, roc_auc = plot_nature_figure_1(df, in_dist, out_dist, metrics)
    fig1.savefig('{directory}/nature_figure_1_performance_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Generate Nature Figure 2: Uncertainty analysis
    fig2 = plot_nature_figure_2(df, in_dist, out_dist)
    fig2.savefig('{directory}/nature_figure_2_uncertainty_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Generate comprehensive statistics
    key_stats = generate_nature_statistics(df, metrics, optimal_threshold, roc_auc)
    
    print(f"Analysis complete! Figures saved as:")
    print(f" - nature_figure_1_performance_analysis.png")
    print(f" - nature_figure_2_uncertainty_analysis.png")
    
    return df, metrics, key_stats

if __name__ == "__main__":
    df, metrics, key_stats = main()