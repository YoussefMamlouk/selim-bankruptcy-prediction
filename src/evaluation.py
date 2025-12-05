"""
Evaluation module for bankruptcy prediction models.

This module provides comprehensive evaluation metrics, SHAP analysis,
and visualization functions for model assessment.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def compute_metrics(y_true, y_pred, y_pred_proba=None):
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true (np.array): True labels
        y_pred (np.array): Predicted labels
        y_pred_proba (np.array, optional): Predicted probabilities for positive class
        
    Returns:
        dict: Dictionary of metric names and values
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }
    
    # ROC-AUC and PR-AUC require probability predictions
    if y_pred_proba is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        except ValueError:
            # Handle case where only one class is present
            metrics['roc_auc'] = np.nan
        
        try:
            metrics['pr_auc'] = average_precision_score(y_true, y_pred_proba)
        except ValueError:
            metrics['pr_auc'] = np.nan
    else:
        metrics['roc_auc'] = np.nan
        metrics['pr_auc'] = np.nan
    
    return metrics


def compute_confusion_matrix(y_true, y_pred):
    """
    Compute confusion matrix.
    
    Args:
        y_true (np.array): True labels
        y_pred (np.array): Predicted labels
        
    Returns:
        np.array: Confusion matrix
    """
    return confusion_matrix(y_true, y_pred)


def find_optimal_threshold(y_true, y_pred_proba, metric='f1'):
    """
    Find optimal threshold for binary classification based on a metric.
    
    Args:
        y_true (np.array): True labels
        y_pred_proba (np.array): Predicted probabilities for positive class
        metric (str): Metric to optimize ('f1', 'precision', 'recall', 'f1_precision_recall_balance')
        
    Returns:
        tuple: (optimal_threshold, metrics_at_threshold)
    """
    if y_pred_proba is None:
        return 0.5, {}
    
    thresholds = np.linspace(0.1, 0.9, 81)  # Test thresholds from 0.1 to 0.9
    best_threshold = 0.5
    best_score = 0
    best_metrics = {}
    
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        metrics_thresh = compute_metrics(y_true, y_pred_thresh, y_pred_proba)
        
        if metric == 'f1':
            score = metrics_thresh['f1']
        elif metric == 'precision':
            score = metrics_thresh['precision']
        elif metric == 'recall':
            score = metrics_thresh['recall']
        elif metric == 'f1_precision_recall_balance':
            # Balance between F1 and having reasonable precision/recall
            score = metrics_thresh['f1'] * (1 - abs(metrics_thresh['precision'] - metrics_thresh['recall']))
        else:
            score = metrics_thresh['f1']
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
            best_metrics = metrics_thresh.copy()
            best_metrics['threshold'] = threshold
    
    return best_threshold, best_metrics


def evaluate_model(model, X_test, y_test, model_name='Model', optimize_threshold=False):
    """
    Evaluate a trained model on test data.
    
    Args:
        model: Trained sklearn-compatible model
        X_test (np.array): Test features
        y_test (np.array): Test labels
        model_name (str): Name of the model for display
        optimize_threshold (bool): Whether to find optimal threshold (default: False)
        
    Returns:
        dict: Dictionary containing:
            - 'metrics': Dictionary of computed metrics
            - 'y_pred': Predicted labels
            - 'y_pred_proba': Predicted probabilities
            - 'confusion_matrix': Confusion matrix
            - 'optimal_threshold': Optimal threshold (if optimize_threshold=True)
            - 'metrics_at_optimal': Metrics at optimal threshold (if optimize_threshold=True)
    """
    # Predictions
    y_pred = model.predict(X_test)
    
    # Probability predictions (if available)
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of positive class
    else:
        y_pred_proba = None
    
    # Compute metrics at default threshold (0.5)
    metrics = compute_metrics(y_test, y_pred, y_pred_proba)
    
    # Confusion matrix
    cm = compute_confusion_matrix(y_test, y_pred)
    
    result = {
        'metrics': metrics,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': cm
    }
    
    # Find optimal threshold if requested
    if optimize_threshold and y_pred_proba is not None:
        optimal_threshold, metrics_optimal = find_optimal_threshold(
            y_test, y_pred_proba, metric='f1_precision_recall_balance'
        )
        y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
        cm_optimal = compute_confusion_matrix(y_test, y_pred_optimal)
        
        result['optimal_threshold'] = optimal_threshold
        result['metrics_at_optimal'] = metrics_optimal
        result['y_pred_optimal'] = y_pred_optimal
        result['confusion_matrix_optimal'] = cm_optimal
    
    return result


def compute_shap_values(model, X_sample, model_name='Model', feature_names=None):
    """
    Compute SHAP values for model interpretability.
    
    Uses appropriate SHAP explainer based on model type:
    - TreeExplainer for tree-based models (Random Forest, XGBoost)
    - KernelExplainer for other models (SVM, Logistic Regression)
    
    Args:
        model: Trained model
        X_sample (np.array): Sample of data to explain (can be subset for efficiency)
        model_name (str): Name of the model
        feature_names (list, optional): Names of features
        
    Returns:
        tuple: (shap_values, explainer) or (None, None) if SHAP computation fails
    """
    try:
        model_type = type(model).__name__
        
        # Use TreeExplainer for tree-based models
        if 'RandomForest' in model_type or 'XGB' in model_type:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            
            # TreeExplainer for binary classification returns list with one element
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class SHAP values
                
        # Use KernelExplainer for other models (slower but more general)
        else:
            # For efficiency, use a smaller sample for KernelExplainer
            if X_sample.shape[0] > 100:
                sample_size = min(100, X_sample.shape[0])
                np.random.seed(42)
                sample_indices = np.random.choice(X_sample.shape[0], sample_size, replace=False)
                X_sample = X_sample[sample_indices]
            
            explainer = shap.KernelExplainer(model.predict_proba, X_sample)
            shap_values = explainer.shap_values(X_sample)
            
            # KernelExplainer returns list [negative_class, positive_class]
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use positive class SHAP values
        
        return shap_values, explainer
        
    except Exception as e:
        print(f"Warning: SHAP computation failed for {model_name}: {str(e)}")
        return None, None


def plot_roc_curves(results_dict, save_path=None):
    """
    Plot ROC curves for all models on a single figure.
    
    Args:
        results_dict (dict): Dictionary mapping model names to evaluation results
            Each result should have 'y_test', 'y_pred_proba' keys
        save_path (str, optional): Path to save the figure
    """
    plt.figure(figsize=(10, 8))
    
    for model_name, results in results_dict.items():
        y_test = results['y_test']
        y_pred_proba = results.get('y_pred_proba')
        
        if y_pred_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = results['metrics'].get('roc_auc', np.nan)
            plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})", linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Bankruptcy Prediction Models', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved ROC curves to {save_path}")
    
    plt.close()


def plot_pr_curves(results_dict, save_path=None):
    """
    Plot Precision-Recall curves for all models on a single figure.
    
    Args:
        results_dict (dict): Dictionary mapping model names to evaluation results
        save_path (str, optional): Path to save the figure
    """
    plt.figure(figsize=(10, 8))
    
    for model_name, results in results_dict.items():
        y_test = results['y_test']
        y_pred_proba = results.get('y_pred_proba')
        
        if y_pred_proba is not None:
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_auc = results['metrics'].get('pr_auc', np.nan)
            plt.plot(recall, precision, label=f"{model_name} (AUC = {pr_auc:.3f})", linewidth=2)
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves - Bankruptcy Prediction Models', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved PR curves to {save_path}")
    
    plt.close()


def plot_feature_importance(model, feature_names, model_name='Model', save_path=None, top_n=15):
    """
    Plot feature importance for tree-based models.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names (list): Names of features
        model_name (str): Name of the model
        save_path (str, optional): Path to save the figure
        top_n (int): Number of top features to display (default: 15)
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"Warning: {model_name} does not support feature importance extraction.")
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(top_n), importances[indices], align='center')
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importance - {model_name}', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved feature importance plot to {save_path}")
    
    plt.close()


def plot_shap_summary(shap_values, X_sample, feature_names, model_name='Model', save_path=None):
    """
    Plot SHAP summary plot.
    
    Args:
        shap_values (np.array): SHAP values
        X_sample (np.array): Sample data used for SHAP computation
        feature_names (list): Names of features
        model_name (str): Name of the model
        save_path (str, optional): Path to save the figure
    """
    if shap_values is None:
        print(f"Warning: No SHAP values available for {model_name}.")
        return
    
    try:
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.title(f'SHAP Summary Plot - {model_name}', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved SHAP summary plot to {save_path}")
        
        plt.close()
    except Exception as e:
        print(f"Warning: Failed to create SHAP plot for {model_name}: {str(e)}")


def plot_confusion_matrices(results_dict, save_path=None):
    """
    Plot confusion matrices for all models.
    
    Args:
        results_dict (dict): Dictionary mapping model names to evaluation results
        save_path (str, optional): Path to save the figure
    """
    n_models = len(results_dict)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, (model_name, results) in enumerate(results_dict.items()):
        cm = results['confusion_matrix']
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['Alive', 'Bankruptcy'],
                   yticklabels=['Alive', 'Bankruptcy'])
        axes[idx].set_title(f'{model_name}', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=10)
        axes[idx].set_xlabel('Predicted Label', fontsize=10)
    
    plt.suptitle('Confusion Matrices - All Models', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrices to {save_path}")
    
    plt.close()


def save_metrics(results_dict, save_path, include_optimized=True):
    """
    Save all model metrics to a CSV file.
    
    Args:
        results_dict (dict): Dictionary mapping model names to evaluation results
        save_path (str): Path to save the CSV file
        include_optimized (bool): Whether to include optimized threshold metrics
    """
    metrics_list = []
    
    for model_name, results in results_dict.items():
        # Default threshold metrics
        metrics = results['metrics'].copy()
        metrics['model'] = model_name
        metrics['threshold'] = 0.5
        metrics['threshold_type'] = 'default'
        metrics_list.append(metrics)
        
        # Optimized threshold metrics if available
        if include_optimized and 'metrics_at_optimal' in results:
            opt_metrics = results['metrics_at_optimal'].copy()
            opt_metrics['model'] = model_name
            opt_metrics['threshold_type'] = 'optimized'
            metrics_list.append(opt_metrics)
    
    df_metrics = pd.DataFrame(metrics_list)
    
    # Reorder columns to have model and threshold_type first
    priority_cols = ['model', 'threshold_type', 'threshold']
    other_cols = [col for col in df_metrics.columns if col not in priority_cols]
    cols = priority_cols + other_cols
    df_metrics = df_metrics[cols]
    
    # Save to CSV
    df_metrics.to_csv(save_path, index=False)
    print(f"Saved metrics to {save_path}")
    
    return df_metrics

