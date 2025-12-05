# Bankruptcy & Financial Distress Prediction with Temporal Validation

A complete machine learning project for predicting financial distress and bankruptcy of American public companies using temporal validation. This project implements four different models (Logistic Regression, Random Forest, XGBoost, and SVM) and provides comprehensive evaluation metrics and interpretability analysis.

## Project Overview

This project predicts bankruptcy of firms using machine learning with **strictly time-based validation** (no random splits). The dataset comprises accounting data from 8,262 distinct American public companies listed on NYSE and NASDAQ, recorded during the period spanning from 1999 to 2018.

### Key Features

- **Temporal Validation**: Strict time-based train/test split (train: 1999-2011, test: 2015-2018)
- **Four ML Models**: Logistic Regression, Random Forest, XGBoost, and SVM (RBF kernel)
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC
- **Model Interpretability**: SHAP values and feature importance analysis
- **Reproducibility**: Fixed random seeds (`random_state=42`) throughout

## Dataset

The dataset used in this project is a novel dataset for bankruptcy prediction related to American public companies listed on the New York Stock Exchange and NASDAQ. The dataset comprises:

- **Total observations**: 78,682 firm-year combinations
- **Time period**: 1999-2018
- **Companies**: 8,262 distinct companies
- **Features**: 18 financial ratios (X1-X18)
- **Target**: Binary classification (0 = Alive, 1 = Bankruptcy)

### Bankruptcy Definition

According to the Security Exchange Commission (SEC), a company in the American market is deemed bankrupt under two circumstances:

1. **Chapter 11**: The firm's management files for Chapter 11 of the Bankruptcy Code, indicating an intention to "reorganize" its business.
2. **Chapter 7**: The firm's management files for Chapter 7 of the Bankruptcy Code, indicating a complete cessation of operations.

In this dataset, the fiscal year prior to the filing of bankruptcy under either Chapter 11 or Chapter 7 is labeled as "Bankruptcy" (1) for the subsequent year.

### Temporal Split

The dataset is divided into three subsets based on time periods:

- **Training set**: 1999-2011
- **Validation set**: 2012-2014 (available but not used in main pipeline)
- **Test set**: 2015-2018

The test set serves as a means to assess the predictive capability of models in real-world scenarios involving unseen cases.

## Installation

### Option 1: Using Conda (Recommended)

```bash
# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate bankruptcy-prediction
```

### Option 2: Using pip

```bash
# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Running the Complete Pipeline

Simply run:

```bash
python main.py
```

**Configuration Options:**

You can customize the pipeline by editing the configuration at the bottom of `main.py`:

```python
USE_SMOTE = True  # Set to True to use SMOTE for class balancing (default: True)
INCLUDE_SVM = True  # Set to True to include SVM (default: True, note: SVM is slow)
OPTIMIZE_THRESHOLDS = True  # Set to True to find optimal thresholds (default: True)
```

**New Features:**
- **Threshold Optimization**: Automatically finds optimal decision thresholds for better precision/recall balance (enabled by default)
- **SMOTE Resampling**: Class balancing using SMOTE (Synthetic Minority Over-sampling) (enabled by default)
- **SVM**: SVM is enabled by default (can be disabled by setting INCLUDE_SVM=False if needed for faster runs)
- **Improved Metrics**: Reports both default (0.5) and optimized threshold metrics

This will:

1. Load and preprocess the dataset from `data/raw/american_bankruptcy.csv`
2. Perform temporal train/test split (train: 1999-2011, test: 2015-2018)
3. Train four models (Logistic Regression, Random Forest, XGBoost, SVM)
4. Evaluate all models with comprehensive metrics
5. Generate visualizations (ROC curves, PR curves, confusion matrices, SHAP plots, feature importance)
6. Save all results to `results/` directory

### Output Structure

After running the pipeline, you'll find:

```
results/
├── metrics/
│   └── model_metrics.csv          # All model metrics in CSV format
└── figures/
    ├── roc_curves.png             # ROC curves for all models
    ├── pr_curves.png              # Precision-Recall curves
    ├── confusion_matrices.png     # Confusion matrices for all models
    ├── feature_importance_*.png   # Feature importance (tree models)
    └── shap_summary_*.png         # SHAP summary plots
```

## Project Structure

```
selim-bankruptcy-prediction/
├── README.md                      # This file
├── PROPOSAL.md                    # Project proposal
├── environment.yml                # Conda environment specification
├── requirements.txt               # Pip requirements
├── main.py                        # Main pipeline script
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Data loading and preprocessing
│   ├── models.py                  # Model definitions
│   ├── evaluation.py              # Evaluation metrics and plotting
│   └── utils.py                   # Utility functions
├── data/
│   └── raw/
│       └── american_bankruptcy.csv # Dataset (must be present)
├── results/
│   ├── metrics/                   # Saved metrics
│   └── figures/                   # Generated plots
└── notebooks/                     # Jupyter notebooks (optional)
```

## Models Implemented

1. **Logistic Regression**: Linear baseline model with class balancing
2. **Random Forest**: Ensemble of 100 decision trees with class balancing
3. **XGBoost**: Gradient boosting framework with class imbalance handling
4. **SVM (RBF)**: Support Vector Machine with RBF kernel and class balancing

All models use `random_state=42` for reproducibility and include class balancing to handle the imbalanced dataset (73,462 alive vs 5,220 failed).

## Evaluation Metrics

The project computes the following metrics for each model:

- **Accuracy**: Overall classification accuracy
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve
- **PR-AUC**: Area under the Precision-Recall curve

## Temporal Validation Methodology

This project uses **strict temporal validation** where:

- Models are trained only on historical data (1999-2011)
- Models are tested on future data (2015-2018)
- No random shuffling or data leakage between train and test sets
- This simulates real-world deployment where we predict future bankruptcies based on past patterns

This approach is crucial for financial prediction tasks where temporal order matters and we want to assess how well models generalize to future time periods.

## Reproducibility

To ensure reproducibility:

- All models use `random_state=42`
- Temporal split boundaries are fixed (train: ≤2011, test: 2015-2018)
- SHAP computation uses fixed random seed
- Data preprocessing is deterministic

Running `python main.py` multiple times will produce identical results.

## Dependencies

Key dependencies:

- Python 3.9+
- scikit-learn: Machine learning models and metrics
- xgboost: Gradient boosting framework
- pandas: Data manipulation
- numpy: Numerical computations
- matplotlib: Plotting
- seaborn: Statistical visualizations
- shap: Model interpretability
- tabulate: Table formatting

See `requirements.txt` or `environment.yml` for complete list.

## Notes

- The dataset is complete with no missing values, so no imputation is needed
- Feature scaling is applied automatically for models that require it (SVM, Logistic Regression)
- **SVM Optimization**: 
  - Due to SVM's O(n²) to O(n³) training complexity, the pipeline uses a stratified sample of 20,000 training instances for SVM to significantly speed up training (from hours to minutes)
  - Stratified sampling maintains class balance for better performance
  - **Note**: SVM may have lower performance than tree-based models on this dataset due to the large size and class imbalance
- **SHAP Analysis**: 
  - SHAP computation is skipped for SVM (KernelExplainer is extremely slow)
  - SHAP values are computed for Logistic Regression, Random Forest, and XGBoost
  - For efficiency, SHAP values are computed on a sample of 100 test instances

## License

This project is for educational and research purposes. Please ensure you have the appropriate license to use the bankruptcy dataset.

## Contact

For questions or issues, please refer to the project repository.

