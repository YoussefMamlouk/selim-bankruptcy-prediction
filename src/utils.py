"""
Utility functions for the bankruptcy prediction project.

This module provides helper functions for directory management, table formatting,
and other common utilities.
"""

from pathlib import Path
import pandas as pd
from tabulate import tabulate


def ensure_directory(path):
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path (str or Path): Path to the directory
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def create_results_directories(project_root=None):
    """
    Create results directory structure if it doesn't exist.
    
    Creates:
    - results/metrics/
    - results/figures/
    
    Args:
        project_root (str or Path, optional): Project root directory.
            If None, assumes current working directory.
    """
    if project_root is None:
        project_root = Path.cwd()
    else:
        project_root = Path(project_root)
    
    ensure_directory(project_root / "results" / "metrics")
    ensure_directory(project_root / "results" / "figures")


def format_metrics_table(df_metrics):
    """
    Format metrics DataFrame as a nice table for terminal output.
    
    Args:
        df_metrics (pd.DataFrame): DataFrame with model metrics
        
    Returns:
        str: Formatted table string
    """
    # Round numeric columns to 4 decimal places
    numeric_cols = df_metrics.select_dtypes(include=['float64', 'int64']).columns
    df_formatted = df_metrics.copy()
    df_formatted[numeric_cols] = df_formatted[numeric_cols].round(4)
    
    # Create table using tabulate
    table = tabulate(
        df_formatted,
        headers='keys',
        tablefmt='grid',
        showindex=False,
        floatfmt='.4f'
    )
    
    return table


def print_metrics_summary(df_metrics):
    """
    Print a formatted metrics summary table to terminal.
    
    Args:
        df_metrics (pd.DataFrame): DataFrame with model metrics
    """
    print("\n" + "="*80)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*80)
    
    # If we have both default and optimized metrics, show them separately
    if 'threshold_type' in df_metrics.columns:
        # Default threshold metrics
        df_default = df_metrics[df_metrics['threshold_type'] == 'default'].copy()
        if not df_default.empty:
            df_default = df_default.drop(columns=['threshold_type', 'threshold'], errors='ignore')
            print("\nMetrics at Default Threshold (0.5):")
            print("-" * 80)
            print(format_metrics_table(df_default))
        
        # Optimized threshold metrics
        df_optimized = df_metrics[df_metrics['threshold_type'] == 'optimized'].copy()
        if not df_optimized.empty:
            df_opt_display = df_optimized[['model', 'threshold', 'accuracy', 'precision', 'recall', 'f1']].copy()
            print("\nMetrics at Optimized Threshold:")
            print("-" * 80)
            print(format_metrics_table(df_opt_display))
    else:
        # Original format if no threshold optimization
        print(format_metrics_table(df_metrics))
    
    print("="*80 + "\n")


def get_project_root():
    """
    Get the project root directory.
    
    Assumes this file is in src/ directory, so project root is parent.
    
    Returns:
        Path: Project root directory
    """
    return Path(__file__).parent.parent


def compare_against_baseline(all_results, metric='f1', threshold_type='optimized'):
    """
    Compare all models against the baseline model and identify which models beat it.
    
    Success is defined as: models beat baseline on temporal test set.
    
    Args:
        all_results (dict): Dictionary mapping model names to evaluation results
        metric (str): Metric to compare (default: 'f1'). Options: 'f1', 'accuracy', 'precision', 'recall', 'roc_auc', 'pr_auc'
        threshold_type (str): Which threshold to use for comparison (default: 'optimized')
            Options: 'optimized' (use optimized threshold metrics) or 'default' (use default threshold metrics)
    
    Returns:
        dict: Dictionary with:
            - 'baseline_metric': Baseline metric value
            - 'models_beat_baseline': List of model names that beat baseline
            - 'models_below_baseline': List of model names that don't beat baseline
            - 'comparison': Dictionary mapping model names to their metric values and comparison status
    """
    if 'Baseline' not in all_results:
        return {
            'baseline_metric': None,
            'models_beat_baseline': [],
            'models_below_baseline': [],
            'comparison': {},
            'error': 'Baseline model not found in results'
        }
    
    # Get baseline metric
    baseline_results = all_results['Baseline']
    if threshold_type == 'optimized' and 'metrics_at_optimal' in baseline_results:
        baseline_metrics = baseline_results['metrics_at_optimal']
        effective_threshold_type = 'optimized'
    else:
        baseline_metrics = baseline_results['metrics']
        # If we requested optimized but baseline doesn't have it, use default for all models
        effective_threshold_type = 'default'
    
    baseline_metric = baseline_metrics.get(metric, None)
    
    if baseline_metric is None or (isinstance(baseline_metric, float) and pd.isna(baseline_metric)):
        return {
            'baseline_metric': None,
            'models_beat_baseline': [],
            'models_below_baseline': [],
            'comparison': {},
            'error': f'Baseline {metric} metric not available'
        }
    
    # Compare all other models against baseline
    models_beat_baseline = []
    models_below_baseline = []
    comparison = {}
    
    for model_name, results in all_results.items():
        if model_name == 'Baseline':
            continue
        
        # Get model metric (use effective_threshold_type to ensure fair comparison)
        if effective_threshold_type == 'optimized' and 'metrics_at_optimal' in results:
            model_metrics = results['metrics_at_optimal']
        else:
            model_metrics = results['metrics']
        
        model_metric = model_metrics.get(metric, None)
        
        if model_metric is None or (isinstance(model_metric, float) and pd.isna(model_metric)):
            comparison[model_name] = {
                'metric_value': None,
                'beats_baseline': False,
                'status': 'N/A (metric unavailable)'
            }
            continue
        
        beats_baseline = model_metric > baseline_metric
        improvement = model_metric - baseline_metric
        improvement_pct = (improvement / baseline_metric * 100) if baseline_metric > 0 else 0
        
        comparison[model_name] = {
            'metric_value': model_metric,
            'beats_baseline': beats_baseline,
            'improvement': improvement,
            'improvement_pct': improvement_pct,
            'status': '✓ BEATS BASELINE' if beats_baseline else '✗ Below baseline'
        }
        
        if beats_baseline:
            models_beat_baseline.append(model_name)
        else:
            models_below_baseline.append(model_name)
    
    return {
        'baseline_metric': baseline_metric,
        'metric_name': metric,
        'threshold_type': threshold_type,
        'effective_threshold_type': effective_threshold_type,
        'models_beat_baseline': models_beat_baseline,
        'models_below_baseline': models_below_baseline,
        'comparison': comparison
    }


def print_baseline_comparison(all_results, metric='f1', threshold_type='optimized'):
    """
    Print a formatted comparison of all models against the baseline.
    
    Args:
        all_results (dict): Dictionary mapping model names to evaluation results
        metric (str): Metric to compare (default: 'f1')
        threshold_type (str): Which threshold to use (default: 'optimized')
    """
    comparison_result = compare_against_baseline(all_results, metric=metric, threshold_type=threshold_type)
    
    if 'error' in comparison_result:
        print(f"\n⚠ Warning: {comparison_result['error']}")
        return
    
    baseline_metric = comparison_result['baseline_metric']
    metric_name = comparison_result['metric_name'].upper()
    threshold_type = comparison_result['threshold_type']
    effective_threshold_type = comparison_result.get('effective_threshold_type', threshold_type)
    models_beat = comparison_result['models_beat_baseline']
    models_below = comparison_result['models_below_baseline']
    comparison = comparison_result['comparison']
    
    print("\n" + "="*80)
    print(f"BASELINE COMPARISON - {metric_name} (threshold: {effective_threshold_type})")
    if effective_threshold_type != threshold_type:
        print(f"  Note: Requested '{threshold_type}' but baseline doesn't have optimized metrics.")
        print(f"        Using '{effective_threshold_type}' for fair comparison.")
    print("="*80)
    print(f"\nBaseline {metric_name}: {baseline_metric:.4f}")
    print(f"  (Baseline always predicts majority class)")
    print()
    
    if models_beat:
        print(f"✓ SUCCESS: {len(models_beat)} model(s) beat baseline:")
        print("-" * 80)
        for model_name in models_beat:
            comp = comparison[model_name]
            print(f"  {model_name:25s} {metric_name}: {comp['metric_value']:.4f} "
                  f"(+{comp['improvement']:.4f}, +{comp['improvement_pct']:.1f}%)")
        print()
    
    if models_below:
        print(f"✗ {len(models_below)} model(s) below baseline:")
        print("-" * 80)
        for model_name in models_below:
            comp = comparison[model_name]
            print(f"  {model_name:25s} {metric_name}: {comp['metric_value']:.4f} "
                  f"({comp['improvement']:.4f}, {comp['improvement_pct']:.1f}%)")
        print()
    
    # Summary
    total_models = len(comparison)
    success_rate = len(models_beat) / total_models * 100 if total_models > 0 else 0
    print(f"Success Rate: {len(models_beat)}/{total_models} models beat baseline ({success_rate:.1f}%)")
    print("="*80 + "\n")

