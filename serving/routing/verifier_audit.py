"""SAFARI Recovery Phase R3 — Privileged Verifier-Only Retrospective APP Model Quality Audit.

Strictly separated from the live router (serving/routing/stream_runner.py NEVER imports this module).
Requires VERIFIER_PRIVILEGED_TOKEN to read VerifierLabelStore and computes APP-only retrospective
metrics on genuine PaySim test-origin predictions without mixing APP and NPA tasks or claiming
that retrospective step > 650 records represent a fresh blind holdout.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from serving.stream.label_store import VerifierLabelStore
from serving.stream.schemas import BANK_IDS

from .stream_runner import R3RoutingPredictionStore


def _compute_binary_metrics(y_true: List[int], y_prob: List[float], threshold: float) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_hat = (y_p >= threshold).astype(int)

    tp = int(((y_t == 1) & (y_hat == 1)).sum())
    fp = int(((y_t == 0) & (y_hat == 1)).sum())
    tn = int(((y_t == 0) & (y_hat == 0)).sum())
    fn = int(((y_t == 1) & (y_hat == 0)).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_t, y_p)) if len(set(y_true)) == 2 else None
    pr_auc = float(average_precision_score(y_t, y_p)) if len(set(y_true)) == 2 else None

    return {
        "threshold": threshold,
        "count": int(len(y_true)),
        "positives": int((y_t == 1).sum()),
        "negatives": int((y_t == 0).sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "fpr": round(fpr, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
    }


def run_verifier_retrospective_app_audit(
    *,
    routing_store: R3RoutingPredictionStore,
    verifier_label_store: VerifierLabelStore,
    access_token: str,
) -> Dict[str, Any]:
    """Privileged retrospective APP-only accuracy audit comparing persisted R3 predictions vs VerifierLabelStore.

    Never mixes APP and NPA tasks, never runs inside the live router, and explicitly discloses
    that step > 650 records are a retrospective test-origin cohort (not a pristine blind holdout).
    """
    records = routing_store.list_all_records()
    app_recs = [
        r
        for r in records
        if r["executed_model_family"] == "APP"
        and r["executed_real_inference"]
        and r["execution_scope"] == "GENUINE_APP_TEST_ORIGIN_INFERENCE"
    ]

    y_true_all: List[int] = []
    y_prob_all: List[float] = []
    per_bank_pairs: Dict[str, Dict[str, List[Any]]] = {b: {"y": [], "p": []} for b in BANK_IDS}
    strict_th = 0.998786
    std_th = 0.001162

    for rec in app_recs:
        lbl = verifier_label_store.get_label_by_source_ref(
            rec["source_record_reference"],
            access_token=access_token,
        )
        if lbl is None:
            continue
        prob = float(rec["prediction_probability"])
        y_true_all.append(int(lbl.ground_truth_label))
        y_prob_all.append(prob)
        b_id = rec["simulated_bank_id"]
        if b_id in per_bank_pairs:
            per_bank_pairs[b_id]["y"].append(int(lbl.ground_truth_label))
            per_bank_pairs[b_id]["p"].append(prob)
        th_prov = rec.get("threshold_provenance") or {}
        if th_prov.get("strict_01_fpr"):
            strict_th = float(th_prov["strict_01_fpr"])
        if th_prov.get("standard_10_fpr"):
            std_th = float(th_prov["standard_10_fpr"])

    per_bank_strict = {
        b: _compute_binary_metrics(per_bank_pairs[b]["y"], per_bank_pairs[b]["p"], strict_th)
        for b in BANK_IDS
        if per_bank_pairs[b]["y"]
    }
    per_bank_standard = {
        b: _compute_binary_metrics(per_bank_pairs[b]["y"], per_bank_pairs[b]["p"], std_th)
        for b in BANK_IDS
        if per_bank_pairs[b]["y"]
    }

    return {
        "audit_scope": "PRIVILEGED_VERIFIER_RETROSPECTIVE_AUDIT_ONLY",
        "blind_holdout_claim": False,
        "disclosure": (
            "Retrospective APP_B_v1 evaluation on PaySim test-origin TEST_ORIGIN_FEEDBACK_CANDIDATE records "
            "(step 651..688). Outside APP_B_v1 training (step <= 550), but step > 650 was inspected during earlier "
            "development and is NOT a pristine blind holdout. Executed strictly outside the live router."
        ),
        "APP": {
            "model_version": app_recs[0]["executed_model_version"] if app_recs else None,
            "strict_01_fpr_overall": _compute_binary_metrics(y_true_all, y_prob_all, strict_th),
            "standard_10_fpr_overall": _compute_binary_metrics(y_true_all, y_prob_all, std_th),
            "per_bank_strict_01_fpr": per_bank_strict,
            "per_bank_standard_10_fpr": per_bank_standard,
        },
        "NPA": {
            "status": "UNAVAILABLE_NO_AUTHORIZED_REAL_LABELS",
            "reason": (
                "Home Credit NPA dataset-use authorization remains UNCONFIRMED; NPA stream records are synthetic "
                "35-feature contract fixtures with zero ground truth. Genuine NPA accuracy metrics are NOT computed."
            ),
        },
        "cross_task_combined_metrics": "FORBIDDEN_SEPARATE_TASK_SEMANTICS",
    }
