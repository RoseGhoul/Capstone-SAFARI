"""
Isolated Privacy-Utility Benchmark for Phase 2 (Differential Privacy in SAFARI APP FL).

Compares non-private and differentially private Federated Learning across 5 rounds
starting from the fixed baseline prior APP_B_v1 in an isolated temporary workspace:
  1. non_dp_fixed_topology : dp_mode='off', local_trees_per_round=0 (4-tree fixed-topology reference)
  2. non_dp_hybrid_pruned  : dp_mode='off', local_trees_per_round=2, max_total_trees=30, pruning='combined'
  3. record_dp_sigma_5_0   : dp_mode='record_level', adjacency='add_remove', sigma=5.0, C_g=1.0, C_h=0.25, delta=1e-5
  4. record_dp_sigma_2_5   : dp_mode='record_level', adjacency='add_remove', sigma=2.5, C_g=1.0, C_h=0.25, delta=1e-5
  5. record_dp_sigma_1_5   : dp_mode='record_level', adjacency='add_remove', sigma=1.5, C_g=1.0, C_h=0.25, delta=1e-5
  6. client_dp_sigma_1_5   : dp_mode='client_level', adjacency='add_remove', sigma=1.5, C_client=0.5, delta=1e-5

Strict Isolation & Evaluation Rules:
- Uses tempfile.TemporaryDirectory for all registries, models, accountant state, and feedback DB copies.
- Never writes to models/app/registry_index.json, models/app/baseline/, models/app/federated/,
  app_fl/sites_data/*/feedback.db, or app_fl/logs/tree_pruning_benchmark.json.
- Uses df_tune_val (550 < step <= 600) exclusively for aggregation step selection.
- Uses df_gate_val (600 < step <= 650) exclusively for validation gating and threshold calibration.
- Evaluates df_global_test (step > 650, 80,826 rows) passively post-round as an exploratory comparative
  benchmark (never used to select hyperparameters, thresholds, or DP configurations).
"""

import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd

from app_fl.client.app_fl_client import APPFlowerClient
from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.validation import align_and_validate_features, evaluate_booster
from app_fl.common.config import (
    FL_LEAF_REFIT_DECAY,
    FL_MAX_TOTAL_TREES,
    FL_PROTECTED_BASE_TREES,
    FL_TRIGGER_MIN_LABELS,
    PROJECT_ROOT,
    SITES_DATA_DIR,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.orchestrator import measure_inference_latency_ms
from app_fl.server.flower_server import run_flower_federated_rounds
from app_fl.server.model_registry import APPModelRegistry
from app_fl.server.strategy import LightGBMHybridFedStrategy, split_validation_tune_and_gate
from app_fl.simulation.bank_partitioner import load_or_create_bank_partitions


def copy_sites_feedback_to_sandbox(sandbox_sites_dir: str, site_ids: List[str]) -> None:
    """Copies read-only feedback.db files into the isolated sandbox directory."""
    for sid in site_ids:
        src_db = os.path.join(SITES_DATA_DIR, sid, "feedback.db")
        dst_dir = os.path.join(sandbox_sites_dir, sid)
        os.makedirs(dst_dir, exist_ok=True)
        dst_db = os.path.join(dst_dir, "feedback.db")
        if os.path.exists(src_db):
            shutil.copy2(src_db, dst_db)


def evaluate_model_on_split(
    booster: Any,
    df_split: pd.DataFrame,
    X_aligned: pd.DataFrame,
    th_strict_cal: float,
    th_std_cal: float,
) -> Dict[str, Any]:
    """Evaluates a Booster under both Fixed Baseline and Gate-Calibrated thresholds."""
    m_fixed, _ = evaluate_booster(
        booster,
        df_split,
        th_strict=THRESHOLD_STRICT_01_FPR,
        th_std=THRESHOLD_STANDARD_10_FPR,
    )
    m_cal, _ = evaluate_booster(
        booster,
        df_split,
        th_strict=th_strict_cal,
        th_std=th_std_cal,
    )
    lat_ms = measure_inference_latency_ms(booster, X_aligned, n_repeats=7)
    size_bytes = len(booster.model_to_string().encode("utf-8"))
    num_trees = int(booster.num_trees())

    return {
        "num_trees": num_trees,
        "model_size_bytes": size_bytes,
        "inference_ms_1k": lat_ms,
        "roc_auc": float(m_cal["roc_auc"]),
        "pr_auc": float(m_cal["pr_auc"]),
        "calibrated_01_fpr": {
            "threshold": float(th_strict_cal),
            "recall": float(m_cal["at_01_fpr"]["recall"]),
            "precision": float(m_cal["at_01_fpr"]["precision"]),
            "f1": float(m_cal["at_01_fpr"]["f1"]),
            "fpr": float(m_cal["at_01_fpr"]["fpr"]),
            "tp": int(m_cal["at_01_fpr"]["tp"]),
            "fp": int(m_cal["at_01_fpr"]["fp"]),
            "tn": int(m_cal["at_01_fpr"]["tn"]),
            "fn": int(m_cal["at_01_fpr"]["fn"]),
        },
        "fixed_01_fpr": {
            "threshold": float(THRESHOLD_STRICT_01_FPR),
            "recall": float(m_fixed["at_01_fpr"]["recall"]),
            "precision": float(m_fixed["at_01_fpr"]["precision"]),
            "f1": float(m_fixed["at_01_fpr"]["f1"]),
            "fpr": float(m_fixed["at_01_fpr"]["fpr"]),
            "tp": int(m_fixed["at_01_fpr"]["tp"]),
            "fp": int(m_fixed["at_01_fpr"]["fp"]),
            "tn": int(m_fixed["at_01_fpr"]["tn"]),
            "fn": int(m_fixed["at_01_fpr"]["fn"]),
        },
    }


def run_single_configuration(
    config_spec: Dict[str, Any],
    site_splits: Dict[str, Dict[str, pd.DataFrame]],
    df_tune_val: pd.DataFrame,
    df_gate_val: pd.DataFrame,
    df_global_test: pd.DataFrame,
    X_gate_aligned: pd.DataFrame,
    X_test_aligned: pd.DataFrame,
    num_rounds: int = 5,
) -> Dict[str, Any]:
    """Runs a 5-round isolated FL progression for a single DP or non-DP configuration."""
    cfg_name = config_spec["name"]
    dp_mode = config_spec["dp_mode"]
    dp_adjacency = config_spec.get("dp_adjacency", "add_remove")
    dp_clip_norm = float(config_spec.get("dp_clip_norm", 1.0))
    dp_hessian_clip_norm = float(config_spec.get("dp_hessian_clip_norm", 0.25))
    dp_noise_multiplier = float(config_spec.get("dp_noise_multiplier", 2.5))
    dp_delta = float(config_spec.get("dp_delta", 1e-5))
    dp_max_epsilon = float(config_spec.get("dp_max_epsilon", 25.0))
    local_trees = int(config_spec.get("local_trees_per_round", 0))
    pruning_strategy = str(config_spec.get("pruning_strategy", "combined"))

    t0 = time.perf_counter()
    site_ids = list(site_splits.keys())

    with tempfile.TemporaryDirectory(prefix=f"safari_dp_bench_{cfg_name}_") as sandbox_dir:
        sandbox_models_root = os.path.join(sandbox_dir, "models", "app")
        sandbox_sites_dir = os.path.join(sandbox_dir, "sites_data")
        dp_state_path = os.path.join(sandbox_models_root, "dp_accountant_state.json")

        copy_sites_feedback_to_sandbox(sandbox_sites_dir, site_ids)
        registry = APPModelRegistry(models_root=sandbox_models_root)

        clients: List[APPFlowerClient] = []
        for idx, sid in enumerate(site_ids):
            db_path = os.path.join(sandbox_sites_dir, sid, "feedback.db")
            local_models_dir = os.path.join(sandbox_sites_dir, sid, "models")
            fb_db = FeedbackDatabase(site_id=sid, db_path=db_path)
            client = APPFlowerClient(
                site_id=sid,
                df_base_train=site_splits[sid]["train"],
                df_base_val=site_splits[sid]["val"],
                feedback_db=fb_db,
                min_new_labels=FL_TRIGGER_MIN_LABELS,
                local_trees_per_round=local_trees,
                leaf_refit_decay=FL_LEAF_REFIT_DECAY,
                local_models_dir=local_models_dir,
                dp_mode=dp_mode,
                dp_adjacency=dp_adjacency,
                dp_clip_norm=dp_clip_norm,
                dp_hessian_clip_norm=dp_hessian_clip_norm,
                dp_noise_multiplier=dp_noise_multiplier,
                dp_random_seed=2026 + idx * 100,
            )
            clients.append(client)

        strategy = LightGBMHybridFedStrategy(
            registry=registry,
            df_global_val=df_tune_val,
            df_gate_val=df_gate_val,
            min_fit_clients=len(clients),
            min_available_clients=len(clients),
            local_trees_per_round=local_trees,
            leaf_refit_decay=FL_LEAF_REFIT_DECAY,
            starting_version="APP_B_v1",
            leaf_aggregation_mode="sample" if dp_mode == "client_level" else "hessian",
            version_prefix=f"APP_DP_{cfg_name.upper()}_v",
            max_total_trees=FL_MAX_TOTAL_TREES,
            protected_base_trees=FL_PROTECTED_BASE_TREES,
            pruning_strategy=pruning_strategy,
            dp_mode=dp_mode,
            dp_adjacency=dp_adjacency,
            dp_clip_norm=dp_clip_norm,
            dp_hessian_clip_norm=dp_hessian_clip_norm,
            dp_noise_multiplier=dp_noise_multiplier,
            dp_delta=dp_delta,
            dp_max_epsilon=dp_max_epsilon,
            dp_state_path=dp_state_path,
        )

        fl_res = run_flower_federated_rounds(
            clients=clients,
            strategy=strategy,
            num_rounds=num_rounds,
        )

        rounds_data: List[Dict[str, Any]] = []
        for r_rec in fl_res["round_history"]:
            r_num = int(r_rec["server_round"])
            cand_v = r_rec["candidate_version"]
            active_v = r_rec["active_version_after_round"]
            accepted = bool(r_rec["accepted"])

            cand_booster, cand_meta = registry.load_booster(cand_v)
            active_booster, _ = registry.load_booster(active_v)

            cand_th = r_rec["validation_report"]["candidate_thresholds"]
            gate_eval_cand = evaluate_model_on_split(
                cand_booster,
                df_gate_val,
                X_gate_aligned,
                th_strict_cal=float(cand_th["strict_01_fpr"]),
                th_std_cal=float(cand_th["standard_10_fpr"]),
            )
            test_eval_cand = evaluate_model_on_split(
                cand_booster,
                df_global_test,
                X_test_aligned,
                th_strict_cal=float(cand_th["strict_01_fpr"]),
                th_std_cal=float(cand_th["standard_10_fpr"]),
            )

            # Also evaluate the active (accepted/retained) model after the round
            active_th = cand_th if accepted else {
                "strict_01_fpr": THRESHOLD_STRICT_01_FPR,
                "standard_10_fpr": THRESHOLD_STANDARD_10_FPR,
            }
            gate_eval_active = evaluate_model_on_split(
                active_booster,
                df_gate_val,
                X_gate_aligned,
                th_strict_cal=float(active_th["strict_01_fpr"]),
                th_std_cal=float(active_th["standard_10_fpr"]),
            )
            test_eval_active = evaluate_model_on_split(
                active_booster,
                df_global_test,
                X_test_aligned,
                th_strict_cal=float(active_th["strict_01_fpr"]),
                th_std_cal=float(active_th["standard_10_fpr"]),
            )

            dp_acc_rec = r_rec.get("dp_accounting", {})
            round_acc = dp_acc_rec.get("round_accounting", {})

            rounds_data.append(
                {
                    "round": r_num,
                    "candidate_version": cand_v,
                    "accepted": accepted,
                    "active_version_after_round": active_v,
                    "selected_beta_shared": r_rec["aggregation_meta"]["selected_shared_leaf_step"],
                    "selected_alpha_res": r_rec["aggregation_meta"]["selected_residual_tree_scale"],
                    "total_communication_bytes": int(r_rec["total_communication_bytes"]),
                    "dp_round_epsilon": float(round_acc.get("round_epsilon", 0.0)),
                    "dp_cumulative_epsilon": float(dp_acc_rec.get("cumulative_epsilon", 0.0)),
                    "dp_cumulative_epsilon_classical": float(
                        dp_acc_rec.get("cumulative_epsilon_classical_mironov", 0.0)
                    ),
                    "dp_cumulative_epsilon_replacement": float(
                        dp_acc_rec.get("cumulative_epsilon_replacement", 0.0)
                    ),
                    "dp_delta": float(dp_acc_rec.get("delta", dp_delta)),
                    "dp_noise_multiplier": float(dp_noise_multiplier) if dp_mode != "off" else 0.0,
                    "candidate_gate_val": gate_eval_cand,
                    "candidate_exploratory_test": test_eval_cand,
                    "active_gate_val": gate_eval_active,
                    "active_exploratory_test": test_eval_active,
                    "registered_dp_metadata": cand_meta.get("dp_metadata", {}),
                }
            )

        elapsed_sec = round(time.perf_counter() - t0, 3)
        accountant_summary = strategy.dp_accountant.get_detailed_accounting()
        accountant_ledger = list(strategy.dp_accountant.round_ledger)

        return {
            "config_name": cfg_name,
            "description": config_spec["description"],
            "dp_mode": dp_mode,
            "dp_adjacency": dp_adjacency if dp_mode != "off" else "none",
            "dp_noise_multiplier": dp_noise_multiplier if dp_mode != "off" else None,
            "dp_clip_norm": dp_clip_norm if dp_mode != "off" else None,
            "dp_hessian_clip_norm": dp_hessian_clip_norm if dp_mode == "record_level" else None,
            "dp_delta": dp_delta if dp_mode != "off" else None,
            "local_trees_per_round": local_trees,
            "num_rounds": num_rounds,
            "elapsed_sec": elapsed_sec,
            "final_active_version": strategy.active_version,
            "accountant_summary": accountant_summary,
            "accountant_ledger": accountant_ledger,
            "rounds": rounds_data,
        }


def main() -> None:
    print("=" * 88)
    print(" SAFARI APP FL — PHASE 2E: ISOLATED DIFFERENTIAL PRIVACY BENCHMARK")
    print("=" * 88)

    site_splits, df_global_val, df_global_test, partition_summary = load_or_create_bank_partitions(
        force_rebuild=False
    )
    df_tune_val, df_gate_val = split_validation_tune_and_gate(df_global_val)
    X_gate_aligned = align_and_validate_features(df_gate_val)
    X_test_aligned = align_and_validate_features(df_global_test)

    # Evaluate fixed prior APP_B_v1 on df_gate_val and df_global_test
    with tempfile.TemporaryDirectory(prefix="safari_dp_base_eval_") as tmp_base:
        base_reg = APPModelRegistry(models_root=os.path.join(tmp_base, "models", "app"))
        base_booster, _ = base_reg.load_booster("APP_B_v1")
        baseline_gate_eval = evaluate_model_on_split(
            base_booster,
            df_gate_val,
            X_gate_aligned,
            th_strict_cal=THRESHOLD_STRICT_01_FPR,
            th_std_cal=THRESHOLD_STANDARD_10_FPR,
        )
        baseline_test_eval = evaluate_model_on_split(
            base_booster,
            df_global_test,
            X_test_aligned,
            th_strict_cal=THRESHOLD_STRICT_01_FPR,
            th_std_cal=THRESHOLD_STANDARD_10_FPR,
        )

    configs: List[Dict[str, Any]] = [
        {
            "name": "non_dp_fixed_topology",
            "description": "Non-Private Fixed-Topology Newton Leaf Refitting (4 shared trees, 0 residual trees)",
            "dp_mode": "off",
            "local_trees_per_round": 0,
            "pruning_strategy": "none",
        },
        {
            "name": "non_dp_hybrid_pruned",
            "description": "Non-Private Hybrid FedGBDT (Newton Leaf Refit + 2 residual trees/client/round, 30-tree combined pruning)",
            "dp_mode": "off",
            "local_trees_per_round": 2,
            "pruning_strategy": "combined",
        },
        {
            "name": "record_dp_sigma_5_0",
            "description": "Record-Level DP Fixed-Topology Leaf Refitting (Add/Remove Adjacency, sigma=5.0, C_g=1.0, C_h=0.25)",
            "dp_mode": "record_level",
            "dp_adjacency": "add_remove",
            "dp_noise_multiplier": 5.0,
            "dp_clip_norm": 1.0,
            "dp_hessian_clip_norm": 0.25,
            "dp_delta": 1e-5,
            "dp_max_epsilon": 25.0,
            "local_trees_per_round": 0,
        },
        {
            "name": "record_dp_sigma_2_5",
            "description": "Record-Level DP Fixed-Topology Leaf Refitting (Add/Remove Adjacency, sigma=2.5, C_g=1.0, C_h=0.25)",
            "dp_mode": "record_level",
            "dp_adjacency": "add_remove",
            "dp_noise_multiplier": 2.5,
            "dp_clip_norm": 1.0,
            "dp_hessian_clip_norm": 0.25,
            "dp_delta": 1e-5,
            "dp_max_epsilon": 25.0,
            "local_trees_per_round": 0,
        },
        {
            "name": "record_dp_sigma_1_5",
            "description": "Record-Level DP Fixed-Topology Leaf Refitting (Add/Remove Adjacency, sigma=1.5, C_g=1.0, C_h=0.25)",
            "dp_mode": "record_level",
            "dp_adjacency": "add_remove",
            "dp_noise_multiplier": 1.5,
            "dp_clip_norm": 1.0,
            "dp_hessian_clip_norm": 0.25,
            "dp_delta": 1e-5,
            "dp_max_epsilon": 25.0,
            "local_trees_per_round": 0,
        },
        {
            "name": "client_dp_sigma_1_5",
            "description": "Client-Level DP Fixed-Topology Leaf Refitting (Client Add/Remove Adjacency, sigma=1.5, C_client=0.5)",
            "dp_mode": "client_level",
            "dp_adjacency": "add_remove",
            "dp_noise_multiplier": 1.5,
            "dp_clip_norm": 0.5,
            "dp_delta": 1e-5,
            "dp_max_epsilon": 25.0,
            "local_trees_per_round": 0,
        },
    ]

    results: Dict[str, Any] = {}
    for spec in configs:
        print(f"\n>>> Running configuration: {spec['name']} ({spec['description']}) ...")
        res = run_single_configuration(
            config_spec=spec,
            site_splits=site_splits,
            df_tune_val=df_tune_val,
            df_gate_val=df_gate_val,
            df_global_test=df_global_test,
            X_gate_aligned=X_gate_aligned,
            X_test_aligned=X_test_aligned,
            num_rounds=5,
        )
        results[spec["name"]] = res
        r5 = res["rounds"][-1]
        eps_str = (
            f"eps={r5['dp_cumulative_epsilon']:.4f} (delta={r5['dp_delta']:.0e})"
            if res["dp_mode"] != "off"
            else "Non-DP"
        )
        print(
            f"    Completed {spec['name']} in {res['elapsed_sec']:.2f}s | {eps_str} | "
            f"R5 Gate PR-AUC={r5['active_gate_val']['pr_auc']:.4f} | "
            f"R5 Exploratory Test PR-AUC={r5['active_exploratory_test']['pr_auc']:.4f} | "
            f"R5 Trees={r5['active_gate_val']['num_trees']}"
        )

    output_payload = {
        "benchmark_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prior_model_version": "APP_B_v1",
        "prior_privacy_scope_disclosure": (
            "APP_B_v1 is a fixed centralized prior trained on historical steps <= 500. "
            "Differential privacy guarantees reported here are conditional on APP_B_v1 and "
            "apply strictly to records accessed during the federated learning rounds."
        ),
        "test_split_exploratory_disclosure": (
            "df_global_test (step > 650, 80,826 rows) was previously used in Phase 1 comparative "
            "evaluations and is therefore reported here strictly as an exploratory comparative "
            "benchmark split, never as an untouched holdout or for parameter/DP configuration selection."
        ),
        "dataset_splits": {
            "tune_val_rows": int(len(df_tune_val)),
            "tune_val_positives": int(df_tune_val["app_fraud_label"].sum()),
            "gate_val_rows": int(len(df_gate_val)),
            "gate_val_positives": int(df_gate_val["app_fraud_label"].sum()),
            "exploratory_test_rows": int(len(df_global_test)),
            "exploratory_test_positives": int(df_global_test["app_fraud_label"].sum()),
            "client_partitions": partition_summary,
        },
        "baseline_APP_B_v1": {
            "gate_val": baseline_gate_eval,
            "exploratory_test": baseline_test_eval,
        },
        "configurations": results,
    }

    out_path = os.path.join(PROJECT_ROOT, "app_fl", "logs", "dp_benchmark.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    print(f"\nSaved complete benchmark results to: {out_path}")


if __name__ == "__main__":
    main()
