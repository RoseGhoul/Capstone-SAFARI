"""
SAFARI — NPA Phase C2.3 Server Validation Evaluation Metrics.

Computes consistent discrimination, weighted objective loss, raw Brier score,
raw mean score, and operating-point statistics on the server validation set
WITHOUT modifying calibration or accessing the held-out test set.
"""

from typing import Any, Dict, Sequence
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from npa_fl.client.local_trainer import stable_sigmoid, validate_binary_targets
from npa_fl.common.config import REFERENCE_SCALE_POS_WEIGHT
from npa_fl.common.leaf_interface import extract_booster
from npa_fl.common.optimization import evaluate_weighted_loss_summary


def _operating_point_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = scores >= float(threshold)
    tp = int(np.sum(preds & (y_true == 1.0)))
    fp = int(np.sum(preds & (y_true == 0.0)))
    fn = int(np.sum((~preds) & (y_true == 1.0)))
    tn = int(np.sum((~preds) & (y_true == 0.0)))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
    }


def _operating_point_at_target_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> Dict[str, float]:
    neg_scores = scores[y_true == 0.0]
    if len(neg_scores) == 0:
        return _operating_point_at_threshold(y_true, scores, 1.0)
    thresh = float(np.quantile(neg_scores, 1.0 - float(target_fpr)))
    res = _operating_point_at_threshold(y_true, scores, thresh)
    res["target_fpr"] = float(target_fpr)
    return res


def evaluate_npa_server_validation(
    model_or_booster: Any,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
    fixed_thresholds: Sequence[float] = (0.50, 0.70, 0.85),
    target_fprs: Sequence[float] = (0.01, 0.05, 0.10),
) -> Dict[str, Any]:
    """
    Evaluates a fixed-topology NPA Booster on the authorized 41,735-row server validation split.

    Notice: Raw scores come from class-weighted training (scale_pos_weight = 35701/3251)
    and are NOT calibrated probabilities of default.
    """
    booster = extract_booster(model_or_booster)
    y_v = validate_binary_targets(y_val, expected_len=len(X_val))
    raw_scores = np.asarray(booster.predict(X_val, raw_score=True), dtype=np.float64)
    nonfinite = int(np.sum(~np.isfinite(raw_scores)))
    if nonfinite > 0:
        raise RuntimeError(f"Non-finite validation margins encountered: {nonfinite}")

    probs = stable_sigmoid(raw_scores)
    loss_summary = evaluate_weighted_loss_summary(raw_scores, y_v, scale_pos_weight=scale_pos_weight)
    raw_brier = float(np.mean((probs - y_v) ** 2, dtype=np.float64))

    op_fixed = {
        f"thr_{t:.2f}": _operating_point_at_threshold(y_v, probs, float(t))
        for t in fixed_thresholds
    }
    op_fpr = {
        f"fpr_{int(round(fpr * 100)):02d}pct": _operating_point_at_target_fpr(y_v, probs, float(fpr))
        for fpr in target_fprs
    }

    return {
        "n_samples": int(len(y_v)),
        "n_positives": int(np.sum(y_v == 1.0)),
        "roc_auc": float(roc_auc_score(y_v, probs)),
        "pr_auc": float(average_precision_score(y_v, probs)),
        "weighted_log_loss_mean": float(loss_summary["weighted_loss_mean"]),
        "weighted_log_loss_sum": float(loss_summary["weighted_loss_sum"]),
        "raw_brier_score": raw_brier,
        "raw_mean_score": float(np.mean(probs)),
        "raw_margin_min": float(np.min(raw_scores)),
        "raw_margin_max": float(np.max(raw_scores)),
        "nonfinite_outputs": nonfinite,
        "operating_points_fixed_threshold": op_fixed,
        "operating_points_target_fpr": op_fpr,
        "calibration_notice": (
            "Raw class-weighted sigmoid outputs are uncalibrated training-scale scores, "
            "NOT calibrated default probabilities."
        ),
    }
