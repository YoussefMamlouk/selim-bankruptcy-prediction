#!/usr/bin/env python3
"""
Main entry point for the bankruptcy prediction project.

This script orchestrates the complete ML pipeline:
1. Load and preprocess data
2. Perform temporal train/test split
3. Train four models (Logistic Regression, Random Forest, XGBoost, SVM)
4. Evaluate models with comprehensive metrics
5. Generate visualizations (ROC, PR curves, SHAP, feature importance)
6. Save results to results/ directory
"""

import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import project modules
from src.data_loader import load_and_split_data
from src.models import get_all_models, calculate_xgb_scale_pos_weight, apply_smote
from src.evaluation import (
    evaluate_model, compute_shap_values, plot_roc_curves, plot_pr_curves,
    plot_feature_importance, plot_shap_summary, plot_confusion_matrices,
    save_metrics
)
from src.utils import create_results_directories, print_metrics_summary, get_project_root


def main(use_smote=False, include_svm=False, optimize_thresholds=True):
    """
    Main pipeline execution.
    
    Args:
        use_smote (bool): Whether to use SMOTE for class balancing (default: False)
        include_svm (bool): Whether to include SVM in training (default: False, SVM is slow and performs poorly)
        optimize_thresholds (bool): Whether to find optimal thresholds for each model (default: True)
    """
    print("="*80)
    print("BANKRUPTCY PREDICTION WITH TEMPORAL VALIDATION")
    print("="*80)
    print()
    print(f"Configuration:")
    print(f"  - SMOTE resampling: {'Enabled' if use_smote else 'Disabled'}")
    print(f"  - Include SVM: {'Yes' if include_svm else 'No (recommended: SVM is slow and performs poorly)'}")
    print(f"  - Threshold optimization: {'Enabled' if optimize_thresholds else 'Disabled'}")
    print()
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Get project root and create results directories
    project_root = get_project_root()
    create_results_directories(project_root)
    
    results_dir = project_root / "results"
    metrics_dir = results_dir / "metrics"
    figures_dir = results_dir / "figures"
    
    # ========================================================================
    # STEP 1: Load and preprocess data with temporal split
    # ========================================================================
    print("STEP 1: Loading and preprocessing data...")
    print("-" * 80)
    
    # Temporal split: Train (1999-2011), Test (2015-2018)
    # Validation set (2012-2014) is available but not used in this pipeline
    data = load_and_split_data(
        train_end_year=2011,
        test_start_year=2015,
        test_end_year=2018,
        scale=False  # We'll scale per model as needed
    )
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    feature_names = data['feature_names']
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print()
    
    # ========================================================================
    # STEP 2: Prepare models
    # ========================================================================
    print("STEP 2: Preparing models...")
    print("-" * 80)
    
    # Apply SMOTE if requested
    if use_smote:
        print("Applying SMOTE for class balancing...")
        X_train, y_train = apply_smote(X_train, y_train, random_state=42)
        print()
    
    # Calculate XGBoost scale_pos_weight for class balancing
    xgb_scale_pos_weight = calculate_xgb_scale_pos_weight(y_train)
    
    # Get all models (optionally exclude SVM)
    models = get_all_models(random_state=42, xgb_scale_pos_weight=xgb_scale_pos_weight)
    
    # Remove SVM if not requested
    if not include_svm and 'SVM' in models:
        del models['SVM']
        print("SVM excluded (use include_svm=True to enable)")
    
    print(f"Models to train: {list(models.keys())}")
    print()
    
    # ========================================================================
    # STEP 3: Train and evaluate models
    # ========================================================================
    print("STEP 3: Training and evaluating models...")
    print("-" * 80)
    
    # Dictionary to store all results
    all_results = {}
    
    # Scale features for models that need it (SVM and Logistic Regression)
    from src.data_loader import scale_features
    
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        
        # Scale features for SVM and Logistic Regression
        if model_name in ['SVM', 'Logistic Regression']:
            X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)
            X_train_model = X_train_scaled
            X_test_model = X_test_scaled
        else:
            X_train_model = X_train
            X_test_model = X_test
        
        # For SVM, use a stratified sample of training data to speed up training
        # SVM training time scales O(n²) to O(n³), so using a sample is necessary
        # We use stratified sampling to maintain class balance
        if model_name == 'SVM':
            from sklearn.model_selection import train_test_split
            # Use larger sample (20k) with stratified sampling for better performance
            sample_size = min(20000, X_train_model.shape[0])
            # Stratified split to maintain class distribution
            X_train_svm, _, y_train_svm, _ = train_test_split(
                X_train_model, y_train,
                train_size=sample_size,
                stratify=y_train,
                random_state=42
            )
            print(f"  Using {len(X_train_svm):,} samples for SVM training (out of {X_train_model.shape[0]:,}) to speed up training")
            print(f"  Class distribution in sample - Alive: {np.sum(y_train_svm == 0)}, Failed: {np.sum(y_train_svm == 1)}")
            model.fit(X_train_svm, y_train_svm)
        else:
            # Train model
            model.fit(X_train_model, y_train)
        print(f"  ✓ {model_name} trained successfully")
        
        # Evaluate model with threshold optimization
        results = evaluate_model(
            model, X_test_model, y_test, model_name, 
            optimize_threshold=optimize_thresholds
        )
        results['y_test'] = y_test  # Store for plotting
        results['model'] = model  # Store model for SHAP
        results['X_test'] = X_test_model  # Store test data for SHAP
        
        all_results[model_name] = results
        
        # Print metrics at default threshold
        metrics = results['metrics']
        print(f"  Metrics (threshold=0.5):")
        print(f"    Accuracy: {metrics['accuracy']:.4f}")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall: {metrics['recall']:.4f}")
        print(f"    F1-Score: {metrics['f1']:.4f}")
        if not np.isnan(metrics['roc_auc']):
            print(f"    ROC-AUC: {metrics['roc_auc']:.4f}")
        if not np.isnan(metrics['pr_auc']):
            print(f"    PR-AUC: {metrics['pr_auc']:.4f}")
        
        # Print optimized metrics if available
        if optimize_thresholds and 'metrics_at_optimal' in results:
            opt_metrics = results['metrics_at_optimal']
            opt_thresh = results['optimal_threshold']
            print(f"  Metrics (optimized threshold={opt_thresh:.3f}):")
            print(f"    Accuracy: {opt_metrics['accuracy']:.4f}")
            print(f"    Precision: {opt_metrics['precision']:.4f}")
            print(f"    Recall: {opt_metrics['recall']:.4f}")
            print(f"    F1-Score: {opt_metrics['f1']:.4f}")
    
    print()
    
    # ========================================================================
    # STEP 4: Compute SHAP values for interpretability
    # ========================================================================
    print("STEP 4: Computing SHAP values for model interpretability...")
    print("-" * 80)
    
    # Use a sample of test data for SHAP (for efficiency)
    sample_size = min(100, X_test.shape[0])
    np.random.seed(42)
    sample_indices = np.random.choice(X_test.shape[0], sample_size, replace=False)
    
    for model_name, results in all_results.items():
        # Skip SHAP for SVM - KernelExplainer is extremely slow for SVM
        if model_name == 'SVM':
            print(f"Skipping SHAP computation for {model_name} (KernelExplainer is too slow for SVM)")
            results['shap_values'] = None
            results['shap_explainer'] = None
            results['X_sample'] = None
            continue
        
        print(f"Computing SHAP values for {model_name}...")
        model = results['model']
        X_test_model = results['X_test']
        
        # Get sample from the test data used for this model (already scaled if needed)
        X_sample = X_test_model[sample_indices]
        
        shap_values, explainer = compute_shap_values(
            model, X_sample, model_name, feature_names
        )
        
        results['shap_values'] = shap_values
        results['shap_explainer'] = explainer
        results['X_sample'] = X_sample
        
        if shap_values is not None:
            print(f"  ✓ SHAP values computed for {model_name}")
        else:
            print(f"  ⚠ SHAP computation skipped for {model_name}")
    
    print()
    
    # ========================================================================
    # STEP 5: Generate visualizations
    # ========================================================================
    print("STEP 5: Generating visualizations...")
    print("-" * 80)
    
    # ROC curves
    print("  Generating ROC curves...")
    plot_roc_curves(all_results, save_path=figures_dir / "roc_curves.png")
    
    # Precision-Recall curves
    print("  Generating Precision-Recall curves...")
    plot_pr_curves(all_results, save_path=figures_dir / "pr_curves.png")
    
    # Confusion matrices
    print("  Generating confusion matrices...")
    plot_confusion_matrices(all_results, save_path=figures_dir / "confusion_matrices.png")
    
    # Feature importance plots (for tree-based models)
    print("  Generating feature importance plots...")
    for model_name, results in all_results.items():
        model = results['model']
        if hasattr(model, 'feature_importances_'):
            plot_feature_importance(
                model, feature_names, model_name,
                save_path=figures_dir / f"feature_importance_{model_name.lower().replace(' ', '_')}.png"
            )
    
    # SHAP summary plots
    print("  Generating SHAP summary plots...")
    for model_name, results in all_results.items():
        shap_values = results.get('shap_values')
        X_sample = results.get('X_sample')
        if shap_values is not None and X_sample is not None:
            plot_shap_summary(
                shap_values, X_sample, feature_names, model_name,
                save_path=figures_dir / f"shap_summary_{model_name.lower().replace(' ', '_')}.png"
            )
    
    print()
    
    # ========================================================================
    # STEP 6: Save metrics
    # ========================================================================
    print("STEP 6: Saving metrics...")
    print("-" * 80)
    
    df_metrics = save_metrics(all_results, save_path=metrics_dir / "model_metrics.csv")
    
    # ========================================================================
    # STEP 7: Print summary
    # ========================================================================
    print_metrics_summary(df_metrics)
    
    print("="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nResults saved to:")
    print(f"  - Metrics: {metrics_dir}")
    print(f"  - Figures: {figures_dir}")
    print()


if __name__ == "__main__":
    # Configuration: Set these to True/False based on your needs
    USE_SMOTE = True  # Set to True to use SMOTE for class balancing
    INCLUDE_SVM = True  # Set to True to include SVM (slow and performs poorly)
    OPTIMIZE_THRESHOLDS = True  # Set to True to find optimal thresholds
    
    main(
        use_smote=USE_SMOTE,
        include_svm=INCLUDE_SVM,
        optimize_thresholds=OPTIMIZE_THRESHOLDS
    )
