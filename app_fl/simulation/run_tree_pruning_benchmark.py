"""
Isolated Multi-Round Benchmark for Phase 1 (Task 1): Tree Pruning & Maximum Tree Cap.

Compares four tree-budget strategies across a 10-round Flower FedGBDT-Hybrid progression
(with FL_MAX_TOTAL_TREES = 30 and FL_PROTECTED_BASE_TREES = 4):
  1. 'none'             — Unbounded tree growth reference (4 -> 64 trees).
  2. 'gain'             — Split-gain & Hessian curvature ranking (capped at 30 trees).
  3. 'val_contribution' — Cumulative ensemble validation contribution on df_tune_val (capped at 30 trees).
  4. 'combined'         — Hybrid validation contribution + second-order Hessian energy + post-prune scale refinement (capped at 30 trees).

Strict Isolation Guarantees:
- Uses tempfile.TemporaryDirectory for all registries, model artifacts, and copied feedback DBs.
- Never writes to models/app/registry_index.json, models/app/baseline/, models/app/federated/,
  or app_fl/sites_data/*/feedback.db.
- Uses df_tune_val (550 < step <= 600) exclusively for hyperparameter selection and tree pruning.
- Uses df_gate_val (600 < step <= 650) exclusively for validation gating and threshold calibration.
- Evaluates df_global_test (step > 650, 80,826 rows) post-round as an exploratory comparative benchmark across strategies (never passed into LightGBMHybridFedStrategy).
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd

from app_fl.client.app_fl_client import APPFlowerClient
from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.validation import align_and_validate_features, evaluate_booster
from app_fl.common.config import (
    FL_LEAF_REFIT_DECAY,
    FL_LOCAL_TREES_PER_ROUND,
    FL_MAX_TOTAL_TREES,
    FL_PROTECTED_BASE_TREES,
    FL_TRIGGER_MIN_LABELS,
    MODELS_ROOT,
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


def run_benchmark() -> Dict[str, Any]:
    t_start = time.perf_counter()
    np.random.seed(42)

    # Record production registry hash before running
    prod_index_path = os.path.join(MODELS_ROOT, "registry_index.json")
    with open(prod_index_path, "rb") as f:
        prod_sha_before = hashlib.sha256(f.read()).hexdigest()

    # Load read-only cached bank partitions and validation/test splits
    site_splits, df_global_val, df_global_test, partition_summary = (
        load_or_create_bank_partitions(force_rebuild=False)
    )
    site_ids = list(site_splits.keys())
    df_tune_val, df_gate_val = split_validation_tune_and_gate(df_global_val)

    X_gate_aligned = align_and_validate_features(df_gate_val)
    X_test_aligned = align_and_validate_features(df_global_test)

    results: Dict[str, Any] = {
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "max_total_trees": FL_MAX_TOTAL_TREES,
            "protected_base_trees": FL_PROTECTED_BASE_TREES,
            "num_rounds_total": 10,
            "local_trees_per_round": FL_LOCAL_TREES_PER_ROUND,
            "leaf_refit_decay": FL_LEAF_REFIT_DECAY,
            "tune_val_rows": int(len(df_tune_val)),
            "gate_val_rows": int(len(df_gate_val)),
            "test_rows": int(len(df_global_test)),
        },
        "strategies": {},
    }

    with tempfile.TemporaryDirectory(prefix="safari_tree_prune_bench_") as sandbox_root:
        # 1. Execute Rounds 1..4 once in a shared pre-cap sandbox (since 10, 16, 22, 28 <= 30)
        precap_reg_dir = os.path.join(sandbox_root, "precap_models")
        precap_sites_dir = os.path.join(sandbox_root, "precap_sites")
        copy_sites_feedback_to_sandbox(precap_sites_dir, site_ids)
        precap_reg = APPModelRegistry(models_root=precap_reg_dir)

        baseline_booster, _ = precap_reg.load_booster("APP_B_v1")
        results["baseline_APP_B_v1"] = {
            "gate_val": evaluate_model_on_split(
                baseline_booster,
                df_gate_val,
                X_gate_aligned,
                THRESHOLD_STRICT_01_FPR,
                THRESHOLD_STANDARD_10_FPR,
            ),
            "test": evaluate_model_on_split(
                baseline_booster,
                df_global_test,
                X_test_aligned,
                THRESHOLD_STRICT_01_FPR,
                THRESHOLD_STANDARD_10_FPR,
            ),
        }

        precap_clients = []
        for sid in site_ids:
            fb_db = FeedbackDatabase(
                site_id=sid, db_path=os.path.join(precap_sites_dir, sid, "feedback.db")
            )
            precap_clients.append(
                APPFlowerClient(
                    site_id=sid,
                    df_base_train=site_splits[sid]["train"],
                    df_base_val=site_splits[sid]["val"],
                    feedback_db=fb_db,
                    min_new_labels=FL_TRIGGER_MIN_LABELS,
                    local_trees_per_round=FL_LOCAL_TREES_PER_ROUND,
                    leaf_refit_decay=FL_LEAF_REFIT_DECAY,
                    local_models_dir=os.path.join(precap_sites_dir, sid, "models"),
                )
            )

        precap_strategy = LightGBMHybridFedStrategy(
            registry=precap_reg,
            df_global_val=df_tune_val,
            df_gate_val=df_gate_val,
            starting_version="APP_FL_v1",
            max_total_trees=30,
            protected_base_trees=4,
            pruning_strategy="combined",
        )
        print("[Benchmark] Running common pre-cap Rounds 1..4 (trees: 4 -> 10 -> 16 -> 22 -> 28)...")
        precap_res = run_flower_federated_rounds(
            clients=precap_clients, strategy=precap_strategy, num_rounds=4
        )
        r4_version = precap_res["active_version"]  # APP_FL_v5 in registry (which is Round 4 model, 28 trees)

        # Pre-compute evaluations for Rounds 1..4
        precap_round_records = []
        for r_rec in precap_res["round_history"]:
            cand_v = r_rec["candidate_version"]
            b_r, _ = precap_reg.load_booster(cand_v)
            th_r = r_rec["validation_report"]["candidate_thresholds"]
            precap_round_records.append(
                {
                    "server_round": r_rec["server_round"],
                    "candidate_version": cand_v,
                    "accepted": r_rec["accepted"],
                    "aggregation_meta": r_rec["aggregation_meta"],
                    "gate_val": evaluate_model_on_split(
                        b_r,
                        df_gate_val,
                        X_gate_aligned,
                        th_r["strict_01_fpr"],
                        th_r["standard_10_fpr"],
                    ),
                    "test": evaluate_model_on_split(
                        b_r,
                        df_global_test,
                        X_test_aligned,
                        th_r["strict_01_fpr"],
                        th_r["standard_10_fpr"],
                    ),
                }
            )

        # 2. For each of the 4 strategies, clone the Round 4 state into its own sandbox and run Rounds 5..10
        strategies_to_test = [
            ("none", None),
            ("gain", 30),
            ("val_contribution", 30),
            ("combined", 30),
        ]

        for strat_name, cap_val in strategies_to_test:
            print(f"[Benchmark] Running Rounds 5..10 for strategy='{strat_name}' (cap={cap_val})...")
            t_strat = time.perf_counter()
            strat_reg_dir = os.path.join(sandbox_root, f"reg_{strat_name}")
            strat_sites_dir = os.path.join(sandbox_root, f"sites_{strat_name}")
            shutil.copytree(precap_reg_dir, strat_reg_dir)
            copy_sites_feedback_to_sandbox(strat_sites_dir, site_ids)

            strat_reg = APPModelRegistry(models_root=strat_reg_dir)
            strat_clients = []
            for sid in site_ids:
                fb_db = FeedbackDatabase(
                    site_id=sid, db_path=os.path.join(strat_sites_dir, sid, "feedback.db")
                )
                strat_clients.append(
                    APPFlowerClient(
                        site_id=sid,
                        df_base_train=site_splits[sid]["train"],
                        df_base_val=site_splits[sid]["val"],
                        feedback_db=fb_db,
                        min_new_labels=FL_TRIGGER_MIN_LABELS,
                        local_trees_per_round=FL_LOCAL_TREES_PER_ROUND,
                        leaf_refit_decay=FL_LEAF_REFIT_DECAY,
                        local_models_dir=os.path.join(strat_sites_dir, sid, "models"),
                    )
                )

            strat_runner = LightGBMHybridFedStrategy(
                registry=strat_reg,
                df_global_val=df_tune_val,
                df_gate_val=df_gate_val,
                starting_version=r4_version,
                max_total_trees=cap_val,
                protected_base_trees=4,
                pruning_strategy=strat_name,
            )

            postcap_res = run_flower_federated_rounds(
                clients=strat_clients, strategy=strat_runner, num_rounds=6
            )

            full_round_records = [dict(r) for r in precap_round_records]
            for idx_offset, r_rec in enumerate(postcap_res["round_history"], start=5):
                cand_v = r_rec["candidate_version"]
                b_r, _ = strat_reg.load_booster(cand_v)
                th_r = r_rec["validation_report"]["candidate_thresholds"]
                full_round_records.append(
                    {
                        "server_round": idx_offset,
                        "candidate_version": cand_v,
                        "accepted": r_rec["accepted"],
                        "aggregation_meta": r_rec["aggregation_meta"],
                        "gate_val": evaluate_model_on_split(
                            b_r,
                            df_gate_val,
                            X_gate_aligned,
                            th_r["strict_01_fpr"],
                            th_r["standard_10_fpr"],
                        ),
                        "test": evaluate_model_on_split(
                            b_r,
                            df_global_test,
                            X_test_aligned,
                            th_r["strict_01_fpr"],
                            th_r["standard_10_fpr"],
                        ),
                    }
                )

            final_active_v = postcap_res["active_version"]
            final_b, _ = strat_reg.load_booster(final_active_v)
            final_sha256 = hashlib.sha256(
                final_b.model_to_string().encode("utf-8")
            ).hexdigest()

            results["strategies"][strat_name] = {
                "strategy_name": strat_name,
                "max_total_trees": cap_val,
                "elapsed_sec_rounds_5_to_10": round(time.perf_counter() - t_strat, 3),
                "final_model_sha256": final_sha256,
                "round_5_summary": full_round_records[4],
                "round_10_summary": full_round_records[9],
                "rounds": full_round_records,
            }

    with open(prod_index_path, "rb") as f:
        prod_sha_after = hashlib.sha256(f.read()).hexdigest()
    assert prod_sha_after == prod_sha_before, "Production registry_index.json was modified!"

    results["total_benchmark_time_sec"] = round(time.perf_counter() - t_start, 2)
    out_path = os.path.join(PROJECT_ROOT, "app_fl", "logs", "tree_pruning_benchmark.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Benchmark] Completed in {results['total_benchmark_time_sec']}s -> {out_path}")
    return results


if __name__ == "__main__":
    run_benchmark()
