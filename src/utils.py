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

