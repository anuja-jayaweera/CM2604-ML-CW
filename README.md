# Telco Customer Churn Prediction (CM2604 Machine Learning Coursework)

Binary classification of customer churn on the public **Telco Customer Churn** dataset, comparing **K-Nearest Neighbours (KNN)**, **Logistic Regression (LR)** and **Random Forest (RF)**, each with and without **SMOTE**, before and after hyperparameter tuning.

- **Module:** CM2604 Machine Learning, BSc (Hons) Artificial Intelligence and Data Science
- **Institution:** Informatics Institute of Technology (IIT), in affiliation with Robert Gordon University (RGU), Aberdeen
- **Coursework:** Part 01, Individual Assignment (2026/2027)
- **Author:** Anuja Jayaweera (IIT ID 20251171, RGU ID 2609815)

## Project overview

A telecommunications operator can retain customers more cheaply if it knows who is likely to leave. This project:

1. Explores the data (EDA) and documents churn drivers.
2. Prepares the data without leakage (stratified split, scaling and SMOTENC fitted on training data only).
3. Trains KNN, LR and RF baselines with default settings, on scaled data and on SMOTE-balanced data.
4. Tunes each model with `GridSearchCV` (5-fold stratified CV, F1 objective, scaling and SMOTENC refitted inside every fold).
5. Evaluates all 12 experiments on an untouched test set using imbalance-aware metrics.

## Dataset

- **Source:** [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data)
- **Size:** 7,043 customers, 21 attributes
- **Target:** `Churn` (1,869 churners, 26.5%)
- **Not stored in this repository.** `data/` is listed in `.gitignore`, so download `WA_Fn-UseC_-Telco-Customer-Churn.csv` yourself and place it in `data/` (see below).

## Repository structure

```
CM2604-ML-CW/
├── notebooks/
│   ├── common.py               # Shared imports, data loading and evaluate() function
│   ├── eda.ipynb               # Exploratory data analysis and figures
│   ├── preprocessing.ipynb     # Cleaning, encoding, split, scaling, SMOTENC
│   ├── baseline_models.ipynb   # Default-setting KNN, LR, RF (with and without SMOTE)
│   ├── tuning.ipynb            # GridSearchCV for all six model/data settings
│   └── evaluation.ipynb        # Comparison tables, confusion matrices, ROC/PR curves, feature importance
├── results/
│   └── tuned_models.joblib     # Saved tuned pipelines (the CSV results are regenerated locally)
├── .vscode/settings.json
├── .gitignore
└── README.md
```

Folders created locally when you run the notebooks (ignored by Git):

```
data/       # raw dataset, cleaned data and train/test splits (CSV)
figures/    # exported charts (PNG)
results/    # baseline_results.csv, tuned_results.csv, best_params.csv
```

## Getting started

### 1. Clone and set up the environment

```bash
git clone https://github.com/anuja-jayaweera/CM2604-ML-CW.git
cd CM2604-ML-CW

python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate

pip install numpy pandas scipy matplotlib seaborn scikit-learn imbalanced-learn joblib jupyter
```

### 2. Add the dataset

Download the CSV from Kaggle and save it as:

```
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 3. Run the notebooks in order

Open the notebooks in Jupyter or VS Code and run each one top to bottom, from inside the `notebooks/` folder (paths are relative to it).

| Order | Notebook | What it produces |
|-------|----------|------------------|
| 1 | `eda.ipynb` | EDA figures in `figures/` (can be run at any time, it only reads the raw CSV) |
| 2 | `preprocessing.ipynb` | `data/telco_clean.csv` and the train/test/SMOTE splits in `data/` |
| 3 | `baseline_models.ipynb` | `results/baseline_results.csv` |
| 4 | `tuning.ipynb` | `results/tuned_results.csv`, `results/best_params.csv`, `results/tuned_models.joblib` |
| 5 | `evaluation.ipynb` | Final comparison, confusion matrices, ROC/PR curves, feature importance |

All random operations use `SEED = 42`, so results are reproducible. Tuning runs 6 grid searches with 5-fold CV and can take a few minutes.

## Method summary

| Step | Details |
|------|---------|
| Cleaning | 11 blank `TotalCharges` (tenure 0) set to 0; `customerID` dropped; "No internet service" / "No phone service" recoded to "No" |
| Encoding | Yes/No to 1/0; gender to 0/1; one-hot for `InternetService`, `Contract`, `PaymentMethod` (26 features) |
| Split | 80/20 stratified, `random_state=42` (5,634 train / 1,409 test) |
| Scaling | `StandardScaler` on `tenure`, `MonthlyCharges`, `TotalCharges`, fitted on training data only |
| Imbalance | SMOTENC on training data only (`class_weight` also searched for LR and RF without SMOTE) |
| Tuning | `GridSearchCV`, 5-fold stratified CV, scoring = F1, pipeline = scaler, SMOTENC (optional), model |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, train-minus-test F1 gap, cross-validated F1 |

### Hyperparameter grids

| Model | Grid |
|-------|------|
| KNN | `n_neighbors` in {5, 11, 21, 31, 41, 51}, `weights` in {uniform, distance}, `p` in {1, 2} |
| Logistic Regression | `C` in {0.01, 0.1, 1, 10, 100} (+ `class_weight` for no-SMOTE) |
| Random Forest | `n_estimators` in {200, 400}, `max_depth` in {6, 10, None}, `min_samples_leaf` in {1, 5, 10} (+ `class_weight` for no-SMOTE) |

## Key results (test set)

| Model | Setting | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|---------|-----------|--------|----|---------|--------|
| KNN | Tuned, SMOTE | 0.477 | 0.869 | 0.616 | 0.829 | 0.599 |
| Logistic Regression | Tuned, no SMOTE | 0.508 | 0.778 | 0.615 | 0.837 | 0.628 |
| **Random Forest** | **Tuned, no SMOTE** | **0.539** | **0.791** | **0.641** | **0.844** | **0.649** |

Best model: **tuned Random Forest without SMOTE** (400 trees, unlimited depth, `min_samples_leaf=5`, `class_weight="balanced"`), with the highest cross-validated F1 (0.638). It catches 296 of 374 churners with 253 false alarms. Main drivers: month-to-month contract, tenure, total and monthly charges, and fibre-optic internet.

Tuning improved test F1 in five of six settings, and class weighting made SMOTE unnecessary for the best models. The full 12-experiment table is in the report and is regenerated by `evaluation.ipynb`.

## Limitations

- Results rest on a single 80/20 split, so differences of about 0.01 F1 are within noise.
- The decision threshold (0.5) is not cost-optimised and scores are uncalibrated.
- Sensitive attributes (`gender`, `SeniorCitizen`) are used and subgroup performance has not been audited.
- The data is a single undated snapshot, so drift cannot be assessed.

Planned improvements: cost-based thresholding and calibration, gradient boosting, repeated cross-validation, SHAP explanations, a subgroup fairness audit, and time-based validation.

## Version control

The project was developed with Git from the first commit, with each workflow stage (EDA, preprocessing, shared module, baselines, tuning, evaluation) committed separately.

## Notes on `tuned_models.joblib`

The saved pipelines were created with a specific scikit-learn / imbalanced-learn version. If loading fails after installing different versions, re-run `tuning.ipynb` to regenerate the file. Only load `.joblib` files from sources you trust.

## Acknowledgements and GenAI use

Generative AI (Claude) was used under the coursework's "Full AI" category to help with literature search, idea generation, proofreading and wording. See the "Acknowledging use of GenAI" section of the report for details.


## Licence

Coursework submission for academic assessment. The dataset belongs to its original publishers (IBM sample data via Kaggle).
