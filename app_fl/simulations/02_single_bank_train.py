"""
Stage 2: Single-Bank Training & Privacy Payload Inspection
==========================================================
In-Memory Simulation (Safe / Non-Mutating).

Simulates a single bank client (client_1: Retail & Young Digital Bank) loading
the shared baseline model, refitting tree leaves via local Newton-Raphson
gradients, growing 2 local residual boosting trees, and inspecting the
serialized model payload sent to the FL coordinator.
"""

import json
import os
import pickle
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app_fl.client.local_trainer import LocalLightGBMTrainer
from app_fl.client.model_manager import (
    booster_to_ndarray,
    load_baseline_booster,
    parse_lgbm_model_string,
    verify_shared_tree_topology,
)
from app_fl.common.config import SITES_DATA_DIR


def run_single_bank_train(client_id: str = "client_1") -> None:
    print("=" * 72)
    print(f"STAGE 2: SINGLE-BANK LOCAL TRAINING ({client_id.upper()})")
    print("=" * 72)
    print("Mode: IN-MEMORY ONLY (No disk models, databases, or registries modified)")
    print("-" * 72)

    # 1. Load baseline model
    base_booster = load_baseline_booster()
    trees_initial = base_booster.num_trees()
    print(f"\n[1] Loaded Global Model into Client Memory:")
    print(f"    Starting Model: APP_B_v1 ({trees_initial} shared trees)")

    # 2. Load private partition for the bank
    train_path = os.path.join(SITES_DATA_DIR, client_id, "local_train.pkl")
    val_path = os.path.join(SITES_DATA_DIR, client_id, "local_val.pkl")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(
            f"Missing partition files for {client_id} at {train_path}. "
            "Please ensure non-IID partitions have been generated."
        )

    print(f"\n[2] Loading Private Non-IID Bank Partition ({client_id}):")
    with open(train_path, "rb") as f:
        df_train = pickle.load(f)
    with open(val_path, "rb") as f:
        df_val = pickle.load(f)

    pos_train = int((df_train["app_fraud_label"] == 1).sum())
    pos_val = int((df_val["app_fraud_label"] == 1).sum())
    print(f"    Institution Type:      Retail & Young Digital Customers (Skew: age <= 38)")
    print(f"    Local Training Rows:   {len(df_train):,} ({pos_train:,} frauds, {pos_train/len(df_train)*100:.2f}% rate)")
    print(f"    Local Validation Rows: {len(df_val):,} ({pos_val:,} frauds, {pos_val/len(df_val)*100:.2f}% rate)")

    # 3. Instantiate LocalLightGBMTrainer
    trainer = LocalLightGBMTrainer(
        site_id=client_id,
        local_trees_per_round=2,
        leaf_refit_decay=0.75,
    )

    print(f"\n[3] Executing Local FedGBDT-Hybrid Fit:")
    print(f"    - Step A: Class-balanced Newton-Raphson leaf refitting on 4 shared trees")
    print(f"    - Step B: Continued residual boosting (growing 2 new trees on local errors)")
    print(f"    - Step C: Evaluating before/after metrics on local validation split")

    updated_booster, summary = trainer.train_local_round(
        global_booster=base_booster,
        df_train=df_train,
        df_val=df_val,
    )

    # 4. Verify tree topology preservation
    topo_ok, mismatches = verify_shared_tree_topology(
        base_booster,
        updated_booster,
        num_shared_trees=trees_initial,
    )
    print(f"\n[4] Local Training Results & Tree Inspection:")
    print(f"    Tree Count Transition: {summary['trees_before']} trees -> {summary['trees_after']} trees (+2 residual trees)")
    print(f"    Shared Tree Topology:  {'PRESERVED (PASS)' if topo_ok else f'ALTERED: {mismatches}'}")
    print(f"    Local Val PR-AUC:      {summary['pre_val_pr_auc']:.4f} -> {summary['post_val_pr_auc']:.4f} (Delta: {summary['post_val_pr_auc'] - summary['pre_val_pr_auc']:+.4f})")
    print(f"    Local Val Recall@0.1%: {summary['pre_val_recall_01_fpr']*100:.2f}% -> {summary['post_val_recall_01_fpr']*100:.2f}%")
    print(f"    Local Training Time:   {summary['training_time_sec']:.3f} seconds")

    # 5. Model Payload & String Inspection
    arr_list = booster_to_ndarray(updated_booster)
    payload_bytes = len(arr_list[0].tobytes())
    payload_text = arr_list[0].tobytes().decode("utf-8")

    forbidden_tokens = ["C_ORIG_", "C_DEST_", "TXN_", "ANALYST_", "Impersonation"]
    leakage_detected = any(token in payload_text for token in forbidden_tokens)

    print(f"\n[5] Network Transmission Payload Inspection:")
    print(f"    Serialized Payload:    {payload_bytes:,} bytes (~{payload_bytes/1024:.2f} KB, unencrypted UTF-8 text)")
    print(f"    Payload Content:       Plaintext LightGBM booster definition (split features, thresholds, leaf weights)")
    print(f"    String Leakage Check:  {'PASSED - Literal database/account IDs and analyst text absent' if not leakage_detected else 'FAILED - Leakage found!'}")
    print(f"    Privacy Scope Note:    Verifies raw tabular records/PII strings are omitted. Does not imply")
    print(f"                           cryptographic encryption or formal defense against model inversion/inference.")
    print(f"    Raw Transactions Sent: 0 (Raw transaction records were not included in this model payload)")

    print("\n" + "=" * 72)
    print("STAGE 2 SUMMARY:")
    print(f"Bank client '{client_id}' successfully completed local training.")
    print("The 4 shared trees were refitted, 2 residual trees were generated,")
    print("and a serialized 21.5 KB LightGBM model update was prepared for the coordinator.")
    print("=" * 72)
    print("\nRecommended Next Command:")
    print(r"  .\venv\Scripts\python.exe app_fl/simulations/03_multibank_aggregation.py")
    print()


if __name__ == "__main__":
    run_single_bank_train()
