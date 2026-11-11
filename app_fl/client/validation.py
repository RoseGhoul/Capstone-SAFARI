from typing import Any, Dict, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    CATEGORICAL_VOCABS,
    FORBIDDEN_COLUMNS,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)


def align_and_validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validates that all 39 APP Model B features are present, strips any forbidden
    columns if passed in a raw DataFrame, orders columns strictly to APP_MODEL_B_FEATURES,
    and locks the 4 categorical columns to exact pandas_categorical vocabularies.
    """
    missing = [f for f in APP_MODEL_B_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Feature schema validation failed! Missing required features: {missing}")

    # Select strictly the 39 features in exact positional order
    X = df[APP_MODEL_B_FEATURES].copy()

    # Double-check no forbidden leakage columns remain
    leaked = set(X.columns).intersection(FORBIDDEN_COLUMNS)
    if leaked:
        raise ValueError(f"Target/balance leakage detected in feature matrix: {leaked}")

    # Normalize common casing variations in categorical columns before locking dtype
    salary_map = {
        "under 10k": "Low",
        "10k-30k": "Low",
        "30k-50k": "Medium",
        "50k-80k": "High",
        "80k-100k": "High",
        "100k+": "Very High",
    }
    emp_map = {
        "EMPLOYED": "Employed",
        "SELF_EMPLOYED": "Self-Employed",
        "SELF-EMPLOYED": "Self-Employed",
        "RETIRED": "Retired",
        "STUDENT": "Student",
        "UNEMPLOYED": "Unemployed",
    }
    if "salary_band" in X.columns:
        X["salary_band"] = X["salary_band"].astype(str).replace(salary_map)
    if "employment_status" in X.columns:
        X["employment_status"] = X["employment_status"].astype(str).replace(emp_map)

    for col, vocab in CATEGORICAL_VOCABS.items():
        cat_dtype = pd.CategoricalDtype(categories=vocab, ordered=False)
        X[col] = X[col].astype(str).astype(cat_dtype)

    # Ensure boolean/numeric columns are numeric (not object)
    for col in APP_MODEL_B_FEATURES:
        if col not in CATEGORICAL_VOCABS:
            if X[col].dtype == bool:
                X[col] = X[col].astype(np.int8)
            elif X[col].dtype == object:
                X[col] = pd.to_numeric(X[col], errors="coerce")

    return X


def validate_labels(y: pd.Series) -> np.ndarray:
    """Validates that target labels are strictly binary {0, 1} with no NaNs or UNCERTAIN values."""
    if y.isnull().any():
        raise ValueError("Label validation failed: target series contains NaN/null values.")
    arr = np.asarray(y, dtype=np.int32)
    unique_vals = set(np.unique(arr).tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(f"Label validation failed: labels must be in {{0, 1}}, found {unique_vals}")
    return arr


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Computes classification metrics and confusion matrix at a specific probability threshold."""
    y_pred = (y_prob >= threshold).astype(np.int32)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return {
        "threshold": float(threshold),
        "recall": recall,
        "precision": precision,
        "fpr": fpr,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def evaluate_booster(
    booster: lgb.Booster,
    df_eval: pd.DataFrame,
    th_strict: float = THRESHOLD_STRICT_01_FPR,
    th_std: float = THRESHOLD_STANDARD_10_FPR,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Evaluates a LightGBM Booster on an evaluation DataFrame and returns comprehensive metrics."""
    X_eval = align_and_validate_features(df_eval)
    y_eval = validate_labels(df_eval["app_fraud_label"])

    probs = np.asarray(booster.predict(X_eval), dtype=np.float64)

    roc_auc = float(roc_auc_score(y_eval, probs)) if len(np.unique(y_eval)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_eval, probs)) if len(np.unique(y_eval)) > 1 else 0.0

    m_01 = compute_threshold_metrics(y_eval, probs, th_strict)
    m_10 = compute_threshold_metrics(y_eval, probs, th_std)

    metrics = {
        "sample_count": int(len(y_eval)),
        "pos_count": int((y_eval == 1).sum()),
        "neg_count": int((y_eval == 0).sum()),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "at_01_fpr": m_01,
        "at_10_fpr": m_10,
    }
    return metrics, probs
