from typing import Any, Dict, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from app_fl.client.validation import (
    align_and_validate_features,
    evaluate_booster,
    validate_labels,
)
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.logging import get_fl_logger

logger = get_fl_logger("ServerValidation")


def calibrate_thresholds_on_val(
    booster: lgb.Booster,
    df_val: pd.DataFrame,
) -> Dict[str, float]:
    """
    Calibrates the operating thresholds for 0.1% FPR (<= 0.001) and 1.0% FPR (<= 0.01)
    strictly on the Gate Validation split, matching train_model.py's select_thresholds.
    Never touches the final test set.
    """
    X_val = align_and_validate_features(df_val)
    y_val = validate_labels(df_val["app_fraud_label"])
    if len(y_val) == 0 or len(np.unique(y_val)) < 2:
        return {
            "strict_01_fpr": THRESHOLD_STRICT_01_FPR,
            "standard_10_fpr": THRESHOLD_STANDARD_10_FPR,
        }

    probs = np.asarray(booster.predict(X_val), dtype=np.float64)
    if not np.all(np.isfinite(probs)):
        return {
            "strict_01_fpr": THRESHOLD_STRICT_01_FPR,
            "standard_10_fpr": THRESHOLD_STANDARD_10_FPR,
        }

    fpr, tpr, thresholds = roc_curve(y_val, probs)

    idx_01_candidates = np.where(fpr <= 0.001)[0]
    idx_01 = idx_01_candidates[-1] if len(idx_01_candidates) > 0 else int(np.argmin(fpr))
    th_01 = float(thresholds[idx_01])

    idx_10_candidates = np.where(fpr <= 0.01)[0]
    idx_10 = idx_10_candidates[-1] if len(idx_10_candidates) > 0 else int(np.argmin(fpr))
    th_10 = float(thresholds[idx_10])

    # Guard against inf thresholds from roc_curve edge cases
    if not np.isfinite(th_01) or th_01 > 1.0 or th_01 < 0.0:
        th_01 = THRESHOLD_STRICT_01_FPR
    if not np.isfinite(th_10) or th_10 > 1.0 or th_10 < 0.0:
        th_10 = THRESHOLD_STANDARD_10_FPR

    return {
        "strict_01_fpr": th_01,
        "standard_10_fpr": th_10,
    }


# Canonical Server Validation Quality Criteria
MIN_VALIDATION_ROC_AUC: float = 0.9800
MAX_VALIDATION_PR_AUC_DROP: float = 0.0150
MAX_VALIDATION_RECALL_01_DROP: float = 0.0200


def validate_candidate_global_model(
    candidate_booster: lgb.Booster,
    reference_booster: lgb.Booster,
    df_val: pd.DataFrame,
    max_pr_auc_drop: float = MAX_VALIDATION_PR_AUC_DROP,
    max_recall_01_drop: float = MAX_VALIDATION_RECALL_01_DROP,
    min_roc_auc: float = MIN_VALIDATION_ROC_AUC,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Phase 6: Candidate Global Model Validation Gate.
    Verifies schema integrity and ensures the candidate global model meets or exceeds
    validation quality criteria relative to the reference global model on the disjoint
    gate validation split (600 < step <= 650).
    If validation fails, the candidate is rejected and the previous model remains active.
    """
    reasons = []

    # 1. Structural & Schema Check
    num_features = candidate_booster.num_feature()
    if num_features != len(APP_MODEL_B_FEATURES):
        reasons.append(
            f"Feature count mismatch: expected {len(APP_MODEL_B_FEATURES)}, got {num_features}"
        )

    num_trees = candidate_booster.num_trees()
    if num_trees < 1:
        reasons.append(f"Invalid tree count: {num_trees}")

    if reasons:
        return False, {"passed": False, "reasons": reasons}

    # 2. Calibrate thresholds on validation split
    cand_thresholds = calibrate_thresholds_on_val(candidate_booster, df_val)
    ref_thresholds = calibrate_thresholds_on_val(reference_booster, df_val)

    # 3. Evaluate both candidate and reference on validation split
    cand_val_metrics, _ = evaluate_booster(
        candidate_booster,
        df_val,
        th_strict=cand_thresholds["strict_01_fpr"],
        th_std=cand_thresholds["standard_10_fpr"],
    )
    ref_val_metrics, _ = evaluate_booster(
        reference_booster,
        df_val,
        th_strict=ref_thresholds["strict_01_fpr"],
        th_std=ref_thresholds["standard_10_fpr"],
    )

    # Also evaluate candidate at fixed baseline thresholds for apples-to-apples comparison
    cand_fixed_metrics, _ = evaluate_booster(
        candidate_booster,
        df_val,
        th_strict=THRESHOLD_STRICT_01_FPR,
        th_std=THRESHOLD_STANDARD_10_FPR,
    )

    # 4. Quality Gates
    if cand_val_metrics["roc_auc"] < min_roc_auc:
        reasons.append(
            f"Candidate ROC-AUC ({cand_val_metrics['roc_auc']:.4f}) below minimum ({min_roc_auc:.4f})"
        )

    pr_auc_diff = cand_val_metrics["pr_auc"] - ref_val_metrics["pr_auc"]
    if pr_auc_diff < -max_pr_auc_drop:
        reasons.append(
            f"Candidate PR-AUC dropped by {abs(pr_auc_diff):.4f} "
            f"({ref_val_metrics['pr_auc']:.4f} -> {cand_val_metrics['pr_auc']:.4f}), exceeding max drop {max_pr_auc_drop}"
        )

    rec_diff = cand_val_metrics["at_01_fpr"]["recall"] - ref_val_metrics["at_01_fpr"]["recall"]
    if rec_diff < -max_recall_01_drop:
        reasons.append(
            f"Candidate Recall@0.1%FPR dropped by {abs(rec_diff):.4f} "
            f"({ref_val_metrics['at_01_fpr']['recall']:.4f} -> {cand_val_metrics['at_01_fpr']['recall']:.4f})"
        )

    passed = len(reasons) == 0
    report = {
        "passed": passed,
        "reasons": reasons if not passed else ["All structural and statistical validation checks passed."],
        "candidate_thresholds": cand_thresholds,
        "reference_val_metrics": ref_val_metrics,
        "candidate_val_metrics": cand_val_metrics,
        "candidate_fixed_threshold_val_metrics": cand_fixed_metrics,
        "pr_auc_delta": float(pr_auc_diff),
        "recall_01_delta": float(rec_diff),
    }

    if passed:
        logger.info(
            f"Validation Gate PASSED | Val PR-AUC: {ref_val_metrics['pr_auc']:.4f} -> {cand_val_metrics['pr_auc']:.4f} "
            f"(delta={pr_auc_diff:+.4f}) | Val Recall@0.1%FPR: {cand_val_metrics['at_01_fpr']['recall']*100:.2f}%"
        )
    else:
        logger.warning(f"Validation Gate FAILED | Reasons: {reasons}")

    return passed, report
