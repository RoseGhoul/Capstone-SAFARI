"""
Stage 3: Multi-Bank Federation & Server Aggregation
===================================================
In-Memory Simulation (Safe / Non-Mutating).

Simulates all 3 participating non-IID banks (client_1, client_2, client_3)
training locally in parallel, transmitting their model updates to the
central coordinator, and executing the FedGBDT-Hybrid aggregation algorithm
(Hessian-weighted leaf refitting + residual tree concatenation) to construct
the 10-tree candidate global model in memory.
"""

import json
import os
import pickle
import sys
import time
from typing import Dict, List, Tuple
import lightgbm as lgb

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app_fl.client.local_trainer import LocalLightGBMTrainer
from app_fl.client.model_manager import (
    booster_to_ndarray,
    load_baseline_booster,
    verify_shared_tree_topology,
)
from app_fl.common.config import SITES_DATA_DIR
from app_fl.server.strategy import aggregate_boosters_hybrid


def run_multibank_aggregation() -> Tuple[lgb.Booster, lgb.Booster]:
    print("=" * 72)
    print("STAGE 3: MULTI-BANK FEDERATION & FedGBDT-HYBRID AGGREGATION")
    print("=" * 72)
    print("Mode: IN-MEMORY ONLY (No disk models, databases, or registries modified)")
    print("-" * 72)

    # 1. Load shared baseline model
    base_booster = load_baseline_booster()
    num_base_trees = base_booster.num_trees()
    print(f"\n[1] Central Coordinator Dispatches Global Model:")
    print(f"    Shared Base Model: APP_B_v1 ({num_base_trees} shared trees)")

    client_configs = {
        "client_1": "Retail & Young Digital Bank (age <= 38, low/mid salary)",
        "client_2": "Affluent & Senior Wealth Bank (age >= 50, high salary, retired)",
        "client_3": "Commercial & SME Bank (self-employed, invoice/payroll velocity)",
    }

    client_boosters: List[lgb.Booster] = []
    client_weights: List[float] = []
    client_payload_bytes: List[int] = []

    print(f"\n[2] Parallel Local Bank Training (3 Non-IID Institutions):")

    for sid, description in client_configs.items():
        t_start = time.perf_counter()
        train_path = os.path.join(SITES_DATA_DIR, sid, "local_train.pkl")
        val_path = os.path.join(SITES_DATA_DIR, sid, "local_val.pkl")

        with open(train_path, "rb") as f:
            df_train = pickle.load(f)
        with open(val_path, "rb") as f:
            df_val = pickle.load(f)

        trainer = LocalLightGBMTrainer(site_id=sid, local_trees_per_round=2, leaf_refit_decay=0.75)
        c_booster, summary = trainer.train_local_round(
            global_booster=base_booster,
            df_train=df_train,
            df_val=df_val,
        )

        arrs = booster_to_ndarray(c_booster)
        p_bytes = len(arrs[0].tobytes())

        client_boosters.append(c_booster)
        client_weights.append(float(summary["train_samples"]))
        client_payload_bytes.append(p_bytes)

        print(f"    * [{sid.upper()}] {description}")
        print(f"      Rows: {summary['train_samples']:,} | Pre Val PR-AUC: {summary['pre_val_pr_auc']:.4f} -> Post: {summary['post_val_pr_auc']:.4f}")
        print(f"      Trees: {summary['trees_before']} -> {summary['trees_after']} (+2 residual) | Payload: {p_bytes:,} B | Fit Time: {time.perf_counter()-t_start:.2f}s")

    # 2. Server Aggregation
    print(f"\n[3] Central Server FedGBDT-Hybrid Aggregation:")
    print(f"    Aggregation Strategy: Hessian-weighted leaf refitting (shared trees 0..3)")
    print(f"                          + Sample-weighted residual tree concatenation (trees 4..9)")

    total_samples = sum(client_weights)
    norm_weights = [w / total_samples for w in client_weights]
    for idx, sid in enumerate(client_configs.keys()):
        print(f"    Client Weight gamma_{idx+1} ({sid}): {norm_weights[idx]:.4f} ({client_weights[idx]:,.0f} samples)")

    candidate_booster, agg_meta = aggregate_boosters_hybrid(
        base_booster=base_booster,
        client_boosters=client_boosters,
        client_weights=client_weights,
        leaf_aggregation_mode="hessian",
    )

    num_cand_trees = candidate_booster.num_trees()
    total_bytes = sum(client_payload_bytes)

    print(f"\n[4] Candidate Global Model Inspection:")
    print(f"    Original Baseline Trees:  {num_base_trees} trees")
    print(f"    Aggregated Candidate:     {num_cand_trees} trees ({num_base_trees} refitted shared + 6 concatenated residuals)")
    print(f"    Total Payload Exchanged:  {total_bytes:,} bytes (~{total_bytes/1024:.2f} KB across all 3 banks)")
    print(f"    Raw Transactions Pooled:  0 (Zero customer data crossed institutional firewalls)")

    print("\n" + "=" * 72)
    print("STAGE 3 SUMMARY:")
    print("All 3 banks contributed their updates without sharing raw records.")
    print("The coordinator synthesized their knowledge into an in-memory 10-tree candidate.")
    print("In the next stage, the server validation gate will evaluate this candidate.")
    print("=" * 72)
    print("\nRecommended Next Command:")
    print(r"  .\venv\Scripts\python.exe app_fl/simulations/04_candidate_validation_gate.py")
    print()

    return base_booster, candidate_booster


if __name__ == "__main__":
    run_multibank_aggregation()
