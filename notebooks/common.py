"""Shared setup for the modelling notebooks: imports, data loading and the evaluation function."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve)

warnings.filterwarnings("ignore")

SEED = 42
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#2a9d6e"
MODEL_COLOURS = {"KNN": BLUE, "Logistic Regression": ORANGE, "Random Forest": GREEN}
sns.set_theme(style="whitegrid", rc={"axes.spines.top": False, "axes.spines.right": False})

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG, RESULTS = ROOT / "data", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def load(name):
    """Read a prepared CSV from data/. The y files become a single column (Series)."""
    d = pd.read_csv(DATA / f"{name}.csv")
    return d.squeeze() if name.startswith("y_") else d


X_train, X_test = load("X_train"), load("X_test")                      # unscaled
X_train_scaled, X_test_scaled = load("X_train_scaled"), load("X_test_scaled")
X_train_smote = load("X_train_smote")
y_train, y_test, y_train_smote = load("y_train"), load("y_test"), load("y_train_smote")


def evaluate(model, name, stage, data, X_te, X_tr, cv_f1=np.nan):
    """Score a fitted model on the test set and return one row of results."""
    pred = model.predict(X_te)
    prob = model.predict_proba(X_te)[:, 1]
    return {
        "model": name, "stage": stage, "data": data,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
        "pr_auc": average_precision_score(y_test, prob),
        "train_f1": f1_score(y_train, model.predict(X_tr)),   # F1 on real training customers
        "cv_f1": cv_f1}
