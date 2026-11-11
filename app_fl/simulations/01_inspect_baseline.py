"""
Stage 1: Inspect Baseline Model (APP_B_v1)
=========================================
Strictly Read-Only Inspection.

Inspects the original frozen LightGBM baseline model (APP Model B Ablated),
verifying its tree structure, feature schema, operating thresholds, and
registry status before any federated training occurs.
"""

import os
import sys

# Ensure repository root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app_fl.client.model_manager import load_baseline_booster, parse_lgbm_model_string
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    BASELINE_REGISTRY_DIR,
    CATEGORICAL_VOCABS,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.server.model_registry import APPModelRegistry


def run_inspect_baseline() -> None:
    print("=" * 72)
    print("STAGE 1: INSPECTING BASELINE MODEL (APP_B_v1)")
    print("=" * 72)
    print("Mode: STRICTLY READ-ONLY (Zero files or state will be modified)")
    print("-" * 72)

    # 1. Load baseline booster
    booster = load_baseline_booster()
    num_trees = booster.num_trees()
    num_features = booster.num_feature()

    print(f"\n[1] Baseline Model Artifact:")
    print(f"    Path:            {os.path.relpath(BASELINE_REGISTRY_DIR, PROJECT_ROOT)}")
    print(f"    Model Version:   APP_B_v1 (LightGBM GBDT)")
    print(f"    Total Trees:     {num_trees} trees")
    print(f"    Total Features:  {num_features} features")

    # 2. Inspect tree structures
    parsed = parse_lgbm_model_string(booster.model_to_string())
    print(f"\n[2] Tree Topology Summary (Shared Baseline Trees):")
    for idx, tree in enumerate(parsed["trees"]):
        num_leaves = len(tree["leaf_value"])
        w_sum = tree["leaf_weight"].sum() if tree.get("leaf_weight") is not None else 0.0
        c_sum = tree["leaf_count"].sum() if tree.get("leaf_count") is not None else 0
        print(f"    Tree {idx}: {num_leaves} leaves | Hessian curvature weight: {w_sum:,.1f} | samples: {c_sum:,}")

    # 3. Features & Schema
    print(f"\n[3] Input Feature Schema ({len(APP_MODEL_B_FEATURES)} features):")
    print(f"    Categorical ({len(CATEGORICAL_VOCABS)}): {list(CATEGORICAL_VOCABS.keys())}")
    print(f"    Numerical/Flags ({len(APP_MODEL_B_FEATURES) - len(CATEGORICAL_VOCABS)}): {APP_MODEL_B_FEATURES[1:6]} ... (35 more)")

    # 4. Operating Thresholds
    print(f"\n[4] Calibrated Operating Thresholds:")
    print(f"    Strict Target (0.1% FPR):   {THRESHOLD_STRICT_01_FPR:.6f}")
    print(f"    Standard Target (1.0% FPR): {THRESHOLD_STANDARD_10_FPR:.6f}")

    # 5. Registry Status
    registry = APPModelRegistry()
    reg_info = registry.list_versions()
    idx = reg_info["index"]
    print(f"\n[5] Model Registry Status:")
    print(f"    Baseline Version:     {idx.get('baseline_version')}")
    print(f"    Active FL Version:    {idx.get('active_fl_version')}")
    print(f"    Deployed API Version: {idx.get('deployed_inference_version')}")
    print(f"    Registered Versions:  {idx.get('versions')}")

    print("\n" + "=" * 72)
    print("STAGE 1 SUMMARY:")
    print("The frozen baseline model APP_B_v1 is intact and loaded.")
    print("In the next stage, a single bank client will load these 4 shared trees")
    print("and refit them locally on its private non-IID transaction data.")
    print("=" * 72)
    print("\nRecommended Next Command:")
    print(r"  .\venv\Scripts\python.exe app_fl/simulations/02_single_bank_train.py")
    print()


if __name__ == "__main__":
    run_inspect_baseline()
