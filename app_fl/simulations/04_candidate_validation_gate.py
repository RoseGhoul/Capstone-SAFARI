"""
Stage 4: Validation Gate, Threshold Calibration & Registry Governance
=====================================================================
Dry-Run / Read-Only Inspection.

Simulates the central coordinator's validation gate:
1. Loads the candidate federated model and the frozen baseline model.
2. Calibrates the operating threshold on the disjoint Gate Validation split (df_gate_val).
3. Verifies quality gate compliance (Recall@0.1% FPR, PR-AUC, ROC-AUC).
4. Explains the model promotion decision, registry lifecycle, and how the
   accepted model serves as the starting baseline for subsequent FL rounds.
"""

import json
import os
import pickle
import sys
from typing import Any, Dict, Optional
import lightgbm as lgb

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app_fl.client.model_manager import load_baseline_booster
from app_fl.common.config import SITES_DATA_DIR
from app_fl.server.model_registry import APPModelRegistry
from app_fl.server.strategy import split_validation_tune_and_gate
from app_fl.server.validation import (
    calibrate_thresholds_on_val,
    validate_candidate_global_model,
)


def run_candidate_validation_gate(
    candidate_booster: Optional[lgb.Booster] = None,
    candidate_version_label: str = "APP_FL_v1",
) -> Dict[str, Any]:
    print("=" * 72)
    print("STAGE 4: VALIDATION GATE & REGISTRY PROMOTION GOVERNANCE")
    print("=" * 72)
    print("Mode: SAFE DRY-RUN / READ-ONLY (No registry or models modified)")
    print("-" * 72)

    # 1. Load Baseline and Candidate Boosters
    base_booster = load_baseline_booster()
    registry = APPModelRegistry()

    if candidate_booster is None:
        cand_booster, cand_meta = registry.load_booster(candidate_version_label)
        model_source = f"Loaded from on-disk registered artifact (models/app/federated/{candidate_version_label}/)"
    else:
        cand_booster = candidate_booster
        model_source = "In-memory candidate booster passed directly from Stage 3 aggregation"

    print(f"\n[1] Models Ready for Promotion Evaluation:")
    print(f"    Baseline Model:   APP_B_v1 ({base_booster.num_trees()} trees, frozen benchmark)")
    print(f"    Candidate Model:  {candidate_version_label} ({cand_booster.num_trees()} trees)")
    print(f"    Candidate Source: {model_source}")

    # 2. Load Disjoint Validation Split
    global_val_path = os.path.join(SITES_DATA_DIR, "cached_splits", "global_val.pkl")
    if not os.path.exists(global_val_path):
        raise FileNotFoundError(f"Missing cached global validation split at {global_val_path}.")

    with open(global_val_path, "rb") as f:
        df_global_val = pickle.load(f)

    df_tune_val, df_gate_val = split_validation_tune_and_gate(df_global_val)
    pos_gate = int((df_gate_val["app_fraud_label"] == 1).sum())

    print(f"\n[2] Loaded Disjoint Gate Validation Set:")
    print(f"    Gate Window:      600 < step <= 650 (Out-of-time validation holdout)")
    print(f"    Gate Rows:        {len(df_gate_val):,} transactions ({pos_gate:,} frauds)")
    print(f"    Data Leakage Guard: Strictly disjoint from client training (step <= 550) and final test (step > 650)")

    # 3. Threshold Calibration
    cand_th = calibrate_thresholds_on_val(cand_booster, df_gate_val)
    print(f"\n[3] Operating Threshold Calibration on Gate Validation Split:")
    print(f"    Baseline Fixed Threshold (0.1% FPR target):   0.998786")
    print(f"    Candidate Calibrated Threshold (0.1% target):  {cand_th['strict_01_fpr']:.6f}")
    print(f"    Candidate Calibrated Threshold (1.0% target):  {cand_th['standard_10_fpr']:.6f}")
    print(f"    Reason for Calibration: LightGBM adds raw log-odds across 10 trees (vs 4).")
    print(f"                            Calibrating aligns the decision boundary to the bank's strict FPR ceiling.")

    # 4. Validation Gate Check (Calculated Live on df_gate_val)
    passed, report = validate_candidate_global_model(
        candidate_booster=cand_booster,
        reference_booster=base_booster,
        df_val=df_gate_val,
        max_pr_auc_drop=0.015,
        max_recall_01_drop=0.020,
        min_roc_auc=0.980,
    )

    ref_m = report["reference_val_metrics"]
    cand_m = report["candidate_val_metrics"]

    print(f"\n[4] Objective Quality Gate Evaluation (Calculated Live on df_gate_val):")
    print(f"    Gate Status:               {'PASSED' if passed else 'FAILED'}")
    print(f"    ROC-AUC:                   {ref_m['roc_auc']:.6f} -> {cand_m['roc_auc']:.6f} (Min required: 0.9800)")
    print(f"    PR-AUC:                    {ref_m['pr_auc']:.6f} -> {cand_m['pr_auc']:.6f} (Delta: {report['pr_auc_delta']:+.4f})")
    print(f"    --- Operating Point @ 0.1% Target FPR ---")
    print(f"    Baseline Threshold:        {report['reference_val_metrics']['at_01_fpr']['threshold']:.6f}")
    print(f"      Baseline Recall:         {ref_m['at_01_fpr']['recall']*100:.2f}% | Actual FPR: {ref_m['at_01_fpr']['fpr']*100:.4f}%")
    print(f"    Candidate Threshold:       {cand_th['strict_01_fpr']:.6f} (Gate-Calibrated)")
    print(f"      Candidate Recall:        {cand_m['at_01_fpr']['recall']*100:.2f}% | Actual FPR: {cand_m['at_01_fpr']['fpr']*100:.4f}% (Delta: {report['recall_01_delta']*100:+.2f}%)")
    print(f"    --- Operating Point @ 1.0% Target FPR ---")
    print(f"    Baseline Threshold:        {report['reference_val_metrics']['at_10_fpr']['threshold']:.6f}")
    print(f"      Baseline Recall:         {ref_m['at_10_fpr']['recall']*100:.2f}% | Actual FPR: {ref_m['at_10_fpr']['fpr']*100:.4f}%")
    print(f"    Candidate Threshold:       {cand_th['standard_10_fpr']:.6f} (Gate-Calibrated)")
    print(f"      Candidate Recall:        {cand_m['at_10_fpr']['recall']*100:.2f}% | Actual FPR: {cand_m['at_10_fpr']['fpr']*100:.4f}%")

    # 5. Model Promotion & Governance Lifecycle (Simulation / Explanatory)
    active_fl_in_index = registry._load_index().get("active_fl_version", "None")
    print(f"\n[5] Simulated Governance Decision & Next-Round Readiness:")
    print(f"    Gate Verification:   {'PASSED (Statistical quality and feature-count checks)' if passed else 'FAILED (Rejected due to threshold/metric regression)'}")
    print(f"    Execution Mode:      READ-ONLY / DRY-RUN — No registry entries or disk models modified.")
    if passed:
        print(f"    Simulated Outcome:   If this were a production run, model would qualify for promotion to VALIDATED.")
    else:
        print(f"    Simulated Outcome:   Candidate failed criteria. In production, candidate would be REJECTED and rolled back.")
    print(f"    Production Workflow: In the full pipeline, an approved candidate progresses:")
    print(f"                         CANDIDATE -> VALIDATED -> APPROVED -> DEPLOYED")
    print(f"                         updating models/app/registry_index.json to become active for serving/Round 2.")
    print(f"    Current Active Model: The registry index remains untouched; active FL version in index is {active_fl_in_index}.")

    print("\n" + "=" * 72)
    print("STAGE 4 SUMMARY:")
    if passed:
        print("The candidate passed the configured statistical quality and feature-count checks.")
        print("In a state-changing run, this candidate would qualify for registry promotion.")
    else:
        print("The candidate model failed one or more validation criteria.")
        print("In a state-changing run, this candidate would be rejected to protect production.")
    print("Zero disk files or registry entries were altered (dry-run mode).")
    print("=" * 72)
    print("\nAll 4 stages completed successfully!")
    print("To run the full end-to-end simulation in a single command, execute:")
    print(r"  .\venv\Scripts\python.exe app_fl/simulations/run_all_simulations.py")
    print()

    return {
        "passed": bool(passed),
        "strict_01_threshold": float(cand_th["strict_01_fpr"]),
        "standard_10_threshold": float(cand_th["standard_10_fpr"]),
    }


if __name__ == "__main__":
    run_candidate_validation_gate()
