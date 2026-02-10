# PlasticAnalytics
**A standardised, open-source framework for the automated identification of microplastics via Raman and FTIR spectroscopy.**

This repository contains a comprehensive suite of tools for processing, analysing, and classifying spectroscopic data associated with the publication: PlasticAnalytics: A Deep Learning-Powered Spectral Library and Analytical Suite by Dr. Joseph Michael Levermore, Professor Frank J Kelly, and Dr. Stephanie Wright. 

Publication activity timeline
29.01.2026 - Submitted to Environmental Science & Technology
30.01.2026 - Assigned to Editor


## Table of Contents

* [Overview](#overview)
* [Fourier Transform Infrared Microscopy (FTIR)](#fourier-transform-infrared-microscopy-ftir)
    * [Library Generation](#library-generation)
    * [Preprocessing](#preprocessing)
    * [Prediction Models](#prediction-models-ftir)
* [Raman Microscopy](#raman-microscopy)
    * [Library Generation](#library-generation-raman)
    * [Preprocessing](#preprocessing-raman)
        * [Cosmic Ray Removal](#cosmic-ray-removal)
        * [Dataset Balancing](#dataset-balancing)
    * [Prediction Models](#prediction-models-raman)
    * [Plotting & Graphics](#plotting-and-graphics)
* [Out-of-Distribution Handling](#out-of-distribution-handling)
    * [Functionality](#functionality-ood)
    * [Evaluation](#evaluation-ood)
* [Core Functionality](#functionality-core)
* [License](#license)

---

## Fourier Transform Infrared Microscopy (FTIR)

### Library Generation

* **`peak_data_csv_to_json_file_conversion.py`**
    * *Description:* Automates the conversion of nested JSON spectral peak data into a flattened, tabular CSV format. It parses hierarchical JSON structures to reorganise spectral features (wavenumber, intensity, width) into a structured DataFrame for analysis.
* **`analyse_spectral_library.py`**
    * *Description:* Automates the processing of directory-organised FTIR polymer spectra by statistically classifying them into high-quality "consensus" and modified "variant" reference groups based on correlation thresholds. Generates analytical outputs including average spectral files and consolidated master libraries.
* **`divergent_spectral_analysis.py`**
    * *Description:* Conducts a statistical meta-analysis of divergent spectral peaks identified in FTIR polymer reference data. Calculates metrics such as Root Mean Square Deviation (RMSD) and generates a quantitative report summarising spectral variations between consensus and variant groups.

### Preprocessing

* **`Augment_data.py`**
    * *Description:* Implements a robust data augmentation pipeline for FTIR data using the Asymmetric Reweighted Penalised Least Squares (arPLS) algorithm. Generates synthetic spectral variations through signal noise injection and baseline distortions to expand datasets for machine learning.
* **`co2_removal_application_script.py`**
    * *Description:* Implements a `CO2BandRemover` class to eliminate atmospheric CO2 interference using PCHIP interpolation. employs adaptive edge handling and signal smoothing to reconstruct the spectral baseline while preserving monotonicity.
* **`co2_removal_script_evaluation.py`**
    * *Description:* Provides an evaluation framework for the CO2 removal algorithm. Simulates CO2 contamination to quantify removal efficiency via Root Mean Square Deviation (RMSD) metrics and generates detailed performance visualisations.
* **`co2_removal.py`**
    * *Description:* Implements an enhanced algorithm for removing atmospheric CO2 interference using PCHIP interpolation. Features adaptive edge handling and includes a demonstration module for visualising the correction process on simulated data.
* **`Dataset_pruning.py`**
    * *Description:* Facilitates rigorous curation of FTIR spectral datasets by calculating Pearson correlation coefficients against a reference library. Generates a filtered "master" dataset by retaining samples that surpass a specified correlation threshold.
* **`Test_file_pruning.py`**
    * *Description:* Automates the classification and filtering of FTIR spectral files based on metadata and spectral correlation. Categorises files as "In-Distribution" or "Out-of-Distribution" and sorts them into appropriate directories based on correlation thresholds.
* **`FTIR_preprocessing_script.py`**
    * *Description:* Orchestrates a comprehensive preprocessing pipeline for raw FTIR data. Applies resampling, spectral inversion, arPLS baseline correction, peak alignment, max normalisation, and automated CO2 band removal to produce standardised outputs.

### Prediction Models (FTIR)

* **`FTIR_Analysis_Predictive_Script`**
    * *Description:* (Description matches `divergent_spectral_analysis.py` - Please verify if this is correct or update with specific predictive model description).
* **`ftir_identify_optimal_number_of_pcs_for_generate_file.py`**
    * *Description:* Conducts PCA on spectral data embeddings from a pre-trained Squeeze-and-Excitation ResNet ensemble. Uses GPU acceleration (cuml) to determine the optimal number of components for retaining 95% and 99% variance.
* **`generate_class_statistics_mahalanobis_distances(inv_shared_cov_and_class_means_generator)..py`**
    * *Description:* (Description appears to be a duplicate of `ftir_identify_optimal_number_of_pcs_for_generate_file.py`. Please verify).
* **`generate_statistics_for_FTIR_prediction_models.py`**
    * *Description:* Generates class statistics (means and covariance) for Mahalanobis distance calculation using cuML for GPU acceleration. Loads a trained ensemble, extracts embeddings for all training data, performs PCA, and saves the statistics.

---

## Raman Microscopy

### Library Generation (Raman)

* **`analyse_spectral_library.py`**
    * *Description:* Automates the curation of robust Raman spectral libraries using a Three-Tier Reference System (Consensus, Variant, Complete). Uses an adaptive correlation thresholding algorithm and performs detailed divergence analysis to identify peak variations.
* **`divergent_spectral_analysis.py`**
    * *Description:* Performs a quantitative meta-analysis of spectral variations across polymer reference libraries. Calculates aggregate statistics on RMSD and delta intensity distributions, binning divergent features into key spectral regions.
* **`peak_analysis.py`**
    * *Description:* Executes the second phase of the spectral database construction pipeline. Scans directory structures for validated spectrum variants, performs automated peak detection using `scipy.signal`, and compiles unified master libraries.

### Preprocessing (Raman)

#### Cosmic Ray Removal
* **`pchip_hyperparam_optimisation.py`**
    * *Description:* Pioneers an adaptive, ML-guided optimisation framework for cosmic ray removal. Iteratively fine-tunes PCHIP parameters (FWHM threshold, prominence) by benchmarking against an ML-generated ground truth to maximise detection precision and recall.
* **`cosmic_ray_model_trainning_script.py`**
    * *Description:* Executes the training and hyperparameter optimisation phase for the ML-based cosmic ray detector. Constructs a synthetic "ground truth" dataset and trains Gradient Boosting and Random Forest classifiers using distinct morphological features.
* **`Cosmic_Ray_Removal_Application_Script.py`**
    * *Description:* Constitutes the production-grade inference engine for cosmic ray removal. Encapsulates the `CosmicRayRemover` class to execute the fully validated hybrid detection pipeline and PCHIP reconstruction method.
* **`cosmic_ray_removal_ensemble_model_evaluation.py`**
    * *Description:* (Description duplicates `cosmic_ray_model_trainning_script.py`. Please verify unique functionality).
* **`cosmic_ray_removal_model_development_approach.py`**
    * *Description:* (Description duplicates `pchip_hyperparam_optimisation.py`. Please verify unique functionality).
* **`grid_search_parameter_search.py`**
    * *Description:* (Description duplicates `cosmic_ray_model_trainning_script.py`. Please verify unique functionality).

#### Dataset Balancing
* **`Dataset_Balancing.py`**
    * *Description:* Implements a rigorous data augmentation and balancing workflow for spectral datasets. Utilises random undersampling for majority classes and SMOTE for minority classes to generate realistic synthetic spectra, complete with validation steps.

### Prediction Models (Raman)

* **`generate_statistics_for_Raman_prediction_models.py`**
    * *Description:* Calculates critical statistical parameters for OOD detection by processing spectral embeddings. Leverages PyTorch for GPU-accelerated PCA and computes class-specific centroids and a shared inverse covariance matrix.
* **`Raman_Analysis_Predictive_Script.py`**
    * *Description:* Provides the core analytical engine for Raman spectral analysis. Implements advanced neural network architectures (OptimizedSpectralCNN with SE blocks) and a robust two-stage inference logic combining PCC screening with deep learning-based uncertainty metrics.
* **`raman_generate_class_statistics_mahalanobis_distances(inv_shared_cov_and_class_means_generator).py`**
    * *Description:* Conducts PCA on Raman spectral data embeddings. Leverages GPU acceleration via `cuml` to determine the optimal number of components for retaining 95% and 99% variance.

### Plotting and Graphics

* **`Plotting_of_Raman_Spectral_Library_Dataset.py`**
    * *Description:* A comprehensive data exploration and visualisation tool. Loads a consolidated spectral library, computes descriptive statistics, and generates high-resolution summary plots visualising class distributions and variance bands.

---

## Out-of-Distribution Handling

### Functionality (OOD)

* **`out_of_distribution_dataset_creation.py`**
    * *Description:* Automates the construction of a balanced Out-of-Distribution (OOD) validation dataset. Scans ATR spectra directories, categorises polymers into "In-Distribution" and "Out-of-Distribution", and performs stratified random sampling.

### Evaluation (OOD)

* **`10_fold_ensemble_evaluation.py`**
    * *Description:* A comprehensive post-inference analytical suite for evaluating deep learning model performance on ID vs OOD data. Calculates advanced metrics (entropy, model agreement, uncertainty) and generates publication-quality visualisations like ROC curves and calibration plots.
* **`10_fold_evaluation_plot_generation.py`**
    * *Description:* A post-training analytical tool for evaluating FTIR spectral classification models. Ingests JSON logs to generate a 4-panel visualisation dashboard plotting accuracy scores, confusion matrices, and score distributions.
* **`10_fold_model_test.py`**
    * *Description:* Implements a complete deep learning inference pipeline for spectral classification using SE-ResNet ensembles. Defines neural network architecture, loads pre-trained models, processes raw spectra, and computes comprehensive uncertainty metrics.
* **`10_fold_prediction_against_correlative_predictions_FTIR.py`**
    * *Description:* Executes a comparative benchmarking study between PCC spectral matching and a deep learning ensemble for polymer classification. Implements a two-stage OOD detection system and generates detailed performance metrics and visualizations.
* **`10_fold_prediction_against_correlative_predictions_Raman.py`**
    * *Description:* Similar to the FTIR version, this script benchmarks PCC vs deep learning for Raman data. Implements a two-stage OOD detection system and evaluates classification accuracy on confirmed In-Distribution samples.
* **`ensemble_connected_to_pca_transformation.py`**
    * *Description:* Implements a high-performance, GPU-accelerated pipeline for OOD detection. Orchestrates nested cross-validation to train a robust Random Forest classifier on engineered uncertainty features and features a dual-threshold optimisation engine.
* **`ensemble_random_forest_pcc_out_of_distribution_detector.py`**
    * *Description:* Implements a hybrid, two-stage OOD detection architecture for multi-wavelength Raman spectroscopy. Integrates a primary PCC screening layer with a secondary Random Forest classifier trained on engineered uncertainty features.
* **`ensemble_uncertainity_analysis.py`**
    * *Description:* Implements a state-of-the-art uncertainty quantification framework merging Deep Ensembles with Monte Carlo Dropout. Calculates metrics including Mutual Information, Predictive Entropy, and Mahalanobis Distance to assess model reliability.
* **`ensemble_uncertainty_validator.py`**
    * *Description:* A Quality Assurance (QA) engine that validates model predictions using granular uncertainty metrics. Applies a multi-tiered thresholding system to categorise predictions as "Likely Correct," "Uncertain," or "High Risk."

---

## Core Functionality

* **`baseline_correction_code.py`**
    * *Description:* Provides a collection of advanced baseline correction algorithms (AsLS, airPLS, arPLS) for iterative background signal estimation and subtraction.
* **`Baseline_Resampling_And_Normalisation.py`**
    * *Description:* A comprehensive library of spectral preprocessing algorithms including advanced baseline correction, signal normalization, and targeted artifact removal (CO2 bands, CaF2 peaks) using PCHIP interpolation.
* **`polymer_name_creator.py`**
    * *Description:* Automates the conversion of a flat CSV list of polymer names into a structured JSON database format, assigning unique sequential identifiers to each entry.
* **`resampling_spectral_files.py`**
    * *Description:* Establishes a data harmonisation pipeline for spectroscopic datasets. Implements an automated resampling engine using linear interpolation and features intelligent format detection for various data structures.
* **`smote_visualisation.py`**
    * *Description:* Implements a data augmentation workflow to address class imbalance using random undersampling and SMOTE. Includes validation steps and comparative visualisations of spectral variability.

---

## License

**1. Open Source Core**
The source code in this repository is licensed under the **GNU General Public License v3.0 (GPLv3)**. You are free to copy, distribute, and modify this backend script, provided that any derivative works are also made open source under the same license terms.

**2. Commercial License**
The Graphical User Interface (UI) and enhanced workflow tools associated with this project are not included in this repository. To access the user-friendly UI, or to utilise this software in a proprietary environment without GPLv3 restrictions, please consider becoming a commercial license holder. To find out more, please head to [here](https://plasticanalytics.com/software/desktop-application)

License Cost (One License Holder):
* Annual Subscription: 30 per month
* Monthly Payments: 40 per month