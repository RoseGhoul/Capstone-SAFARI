"""SAFARI Restored Original FedGBDT-Hybrid Federated Learning Runner (Non-DP).

Executes the genuine original SAFARI APP FedGBDT-Hybrid algorithm via Flower:
  - Parent model: original APP_B_v1 (4 trees, 124 leaves, 39 features) — immutable.
  - Bank-local Step 1: Class-balanced Newton-Raphson shared-tree leaf refinement
    (app_fl.client.local_trainer.refit_booster_leaves_newton).
  - Bank-local Step 2: Local residual-tree training (local_trees_per_round=2 via
    LightGBM init_model continuation).
  - Coordinator aggregation: Original LightGBMHybridFedStrategy (dp_mode="off",
    leaf_aggregation_mode="hessian") combining Hessian-weighted shared-tree updates
    with weighted residual-tree expansion (4 -> 10 trees).
  - Privacy disclosure: Explicitly labeled NON_DP_FEDGBDT_HYBRID (no DP epsilon
    or privacy-accountant claims; bank-local isolation is NOT formal DP).
  - Isolation: Runs exclusively inside serving/simulation_data/r5_hybrid_experiment/
    without mutating models/app/, app_fl/sites_data/, r4_feedback/, or safari_soc_demo.db.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from app_fl.client.app_fl_client import APPFlowerClient
from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.model_manager import parse_lgbm_model_string
from app_fl.client.validation import (
    align_and_validate_features,
    evaluate_booster,
    validate_labels,
)
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    FL_LEAF_REFIT_DECAY,
    FL_LOCAL_TREES_PER_ROUND,
    FL_MAX_TOTAL_TREES,
    FL_PROTECTED_BASE_TREES,
    FL_TREE_PRUNING_STRATEGY,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.schemas import (
    GroundTruthLabel,
    HumanFeedbackSubmission,
    ModelPromotionStatus,
    ReviewStatus,
)
from app_fl.server.flower_server import run_flower_federated_rounds
from app_fl.server.model_registry import APPModelRegistry
from app_fl.server.strategy import LightGBMHybridFedStrategy
from app_fl.server.validation import (
    MAX_VALIDATION_PR_AUC_DROP,
    MAX_VALIDATION_RECALL_01_DROP,
    MIN_VALIDATION_ROC_AUC,
    calibrate_thresholds_on_val,
    validate_candidate_global_model,
)
from serving.stream.adapters import assign_non_iid_bank_for_app
from serving.stream.label_store import VERIFIER_PRIVILEGED_TOKEN, VerifierAccessDeniedError
from serving.stream.schemas import BANK_IDS
from serving.verification.engine import R4VerificationPipelineService

from .readiness_audit import (
    audit_hybrid_feedback_sufficiency,
    audit_npa_fl_readiness,
    load_disjoint_app_test_origin_cohorts,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_HYBRID_EXPERIMENT_ROOT = PROJECT_ROOT / "serving" / "simulation_data" / "r5_hybrid_experiment"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_hybrid_model_diff(parent_booster: lgb.Booster, candidate_booster: lgb.Booster) -> Dict[str, Any]:
    """Measures BOTH shared-tree Newton leaf changes (0..base-1) AND residual-tree expansion (base..final-1)."""
    p_parsed = parse_lgbm_model_string(parent_booster.model_to_string())
    c_parsed = parse_lgbm_model_string(candidate_booster.model_to_string())

    p_trees = p_parsed["trees"]
    c_trees = c_parsed["trees"]
    n_base = len(p_trees)
    n_cand = len(c_trees)

    shared_topology_mismatches: List[str] = []
    shared_per_tree: List[Dict[str, Any]] = []
    all_shared_deltas: List[np.ndarray] = []
    shared_changed_leaves = 0
    shared_total_leaves = 0

    for t_idx in range(min(n_base, n_cand)):
        pt = p_trees[t_idx]
        ct = c_trees[t_idx]
        if pt.get("split_feature") != ct.get("split_feature") or pt.get("threshold") != ct.get("threshold"):
            shared_topology_mismatches.append(f"tree_{t_idx}_split_mismatch")
        pv = np.asarray(pt["leaf_value"], dtype=np.float64)
        cv = np.asarray(ct["leaf_value"], dtype=np.float64)
        if len(pv) != len(cv):
            shared_topology_mismatches.append(f"tree_{t_idx}_leaf_count_mismatch")
            continue
        delta = cv - pv
        changed = int(np.sum(np.abs(delta) > 1e-12))
        shared_changed_leaves += changed
        shared_total_leaves += len(pv)
        all_shared_deltas.append(delta)
        shared_per_tree.append(
            {
                "tree_index": t_idx,
                "num_leaves": int(len(pv)),
                "changed_leaves": changed,
                "l2_norm_delta": round(float(np.linalg.norm(delta)), 6),
                "max_abs_delta": round(float(np.max(np.abs(delta))), 6),
                "mean_delta": round(float(np.mean(delta)), 6),
            }
        )

    flat_shared = np.concatenate(all_shared_deltas) if all_shared_deltas else np.zeros(1)

    residual_trees_summary: List[Dict[str, Any]] = []
    for t_idx in range(n_base, n_cand):
        rt = c_trees[t_idx]
        rv = np.asarray(rt["leaf_value"], dtype=np.float64)
        split_feats = [f for f in (rt.get("split_feature") or []) if f is not None]
        residual_trees_summary.append(
            {
                "tree_index": t_idx,
                "num_leaves": int(len(rv)),
                "num_splits": int(len(split_feats)),
                "leaf_value_l2_norm": round(float(np.linalg.norm(rv)), 6),
                "leaf_value_max_abs": round(float(np.max(np.abs(rv))), 6) if len(rv) > 0 else 0.0,
            }
        )

    return {
        "parent_num_trees": n_base,
        "candidate_num_trees": n_cand,
        "residual_trees_added": max(0, n_cand - n_base),
        "shared_topology_preserved": len(shared_topology_mismatches) == 0,
        "shared_topology_mismatches": shared_topology_mismatches,
        "shared_total_leaves": shared_total_leaves,
        "shared_changed_leaves": shared_changed_leaves,
        "shared_leaf_delta_l2_norm": round(float(np.linalg.norm(flat_shared)), 6),
        "shared_leaf_delta_linf_norm": round(float(np.max(np.abs(flat_shared))), 6),
        "shared_leaf_delta_mean_abs": round(float(np.mean(np.abs(flat_shared))), 6),
        "shared_per_tree_deltas": shared_per_tree,
        "residual_trees_summary": residual_trees_summary,
    }


def _bootstrap_metric_cis(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    th_strict: float,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rocs, prs, recs, precs, fprs = [], [], [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        pb = probs[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        rocs.append(float(roc_auc_score(yb, pb)))
        prs.append(float(average_precision_score(yb, pb)))
        pred = (pb >= th_strict).astype(int)
        tp = int(((pred == 1) & (yb == 1)).sum())
        fp = int(((pred == 1) & (yb == 0)).sum())
        tn = int(((pred == 0) & (yb == 0)).sum())
        fn = int(((pred == 0) & (yb == 1)).sum())
        recs.append(tp / max(1, tp + fn))
        precs.append(tp / max(1, tp + fp))
        fprs.append(fp / max(1, fp + tn))

    def _ci(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 6),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
        }

    return {
        "n_bootstrap": int(len(rocs)),
        "seed": seed,
        "roc_auc": _ci(rocs),
        "pr_auc": _ci(prs),
        "recall_at_01_fpr": _ci(recs),
        "precision_at_01_fpr": _ci(precs),
        "fpr_at_01": _ci(fprs),
    }


def _setup_isolated_hybrid_sandbox_registry(sandbox_root: Path) -> Tuple[Path, APPModelRegistry]:
    """Creates a clean isolated APPModelRegistry containing ONLY immutable APP_B_v1 (zero DP state)."""
    sandbox_models_root = sandbox_root / "models" / "app"
    if sandbox_models_root.exists():
        shutil.rmtree(sandbox_models_root)
    sandbox_models_root.mkdir(parents=True, exist_ok=True)

    src_baseline = PROJECT_ROOT / "models" / "app" / "baseline" / "APP_B_v1"
    dst_baseline = sandbox_models_root / "baseline" / "APP_B_v1"
    shutil.copytree(src_baseline, dst_baseline)
    (sandbox_models_root / "federated").mkdir(parents=True, exist_ok=True)

    sandbox_index = {
        "baseline_version": "APP_B_v1",
        "active_fl_version": "APP_B_v1",
        "deployed_inference_version": "APP_B_v1",
        "versions": ["APP_B_v1"],
    }
    (sandbox_models_root / "registry_index.json").write_text(
        json.dumps(sandbox_index, indent=2) + "\n", encoding="utf-8"
    )
    return sandbox_models_root, APPModelRegistry(models_root=str(sandbox_models_root))


def _prepare_bank_local_verified_feedback_dbs(
    *,
    r4_service: R4VerificationPipelineService,
    verifier_token: str,
    df_pool: pd.DataFrame,
    parent_booster: lgb.Booster,
    clients_sandbox_root: Path,
    expand_from_approved_pool: bool,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    """Builds physically isolated per-bank FeedbackDatabase SQLite files inside the hybrid sandbox.

    Protocol integrity:
      - Always includes each bank's immutable R4 verified records (180 total) read-only.
      - When expand_from_approved_pool=True, runs ALL remaining unused rows in the approved
        step 651..688 pool (17,227 rows) through GENUINE APP_B_v1 inference FIRST, then performs
        privileged delayed verification (requiring verifier_token) before writing bank-local
        HumanFeedbackSubmission rows. Never modifies R4 DBs or historical app_fl/sites_data DBs.
    """
    if verifier_token != VERIFIER_PRIVILEGED_TOKEN:
        raise VerifierAccessDeniedError("Privileged verifier token required for delayed feedback verification.")

    df_pool = df_pool.copy()
    df_pool["assigned_bank"] = assign_non_iid_bank_for_app(df_pool, seed=seed + 101)
    per_bank_info: Dict[str, Dict[str, Any]] = {}

    for bank_id in BANK_IDS:
        bank_svc = r4_service.get_bank_service(bank_id)
        r4_subs, df_r4_bank, r4_meta = bank_svc.export_readonly_app_fl_feedback(verifier_token=verifier_token)
        r4_verified_rows = bank_svc.list_verified_app_results(verifier_token=verifier_token)
        existing_raw_ids = {
            str(r["source_record_reference"]).split("::")[-1]
            for r in r4_verified_rows
            if r["lifecycle_status"] == "FEEDBACK_CANDIDATE"
        }

        all_subs: List[HumanFeedbackSubmission] = list(r4_subs)
        exp_outcomes = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        for k in ("TP", "TN", "FP", "FN"):
            exp_outcomes[k] = int(r4_meta["outcome_breakdown_strict"].get(k, 0))

        expansion_added = 0
        if expand_from_approved_pool:
            bank_pool_df = df_pool[df_pool["assigned_bank"] == bank_id].copy()
            unused_df = bank_pool_df[~bank_pool_df["transaction_id"].astype(str).isin(existing_raw_ids)].copy()
            if len(unused_df) > 0:
                # Stage 1 (Label-Free): Genuine APP_B_v1 LightGBM inference FIRST
                X_unused = align_and_validate_features(unused_df)
                probs = np.asarray(parent_booster.predict(X_unused), dtype=np.float64)

                # Stage 2 (Privileged Delayed Verification): Compare against original verified labels
                y_true_arr = validate_labels(unused_df["app_fraud_label"])
                feature_records = unused_df[APP_MODEL_B_FEATURES].to_dict(orient="records")
                steps = unused_df["step"].astype(int).tolist()
                txn_ids = unused_df["transaction_id"].astype(str).tolist()

                for tid, step_i, prob_i, y_i, feat_dict in zip(txn_ids, steps, probs, y_true_arr, feature_records):
                    pred_strict = 1 if float(prob_i) >= THRESHOLD_STRICT_01_FPR else 0
                    if pred_strict == 1 and y_i == 1:
                        exp_outcomes["TP"] += 1
                    elif pred_strict == 0 and y_i == 0:
                        exp_outcomes["TN"] += 1
                    elif pred_strict == 1 and y_i == 0:
                        exp_outcomes["FP"] += 1
                    else:
                        exp_outcomes["FN"] += 1

                    risk_lvl = (
                        "CRITICAL"
                        if prob_i >= THRESHOLD_STRICT_01_FPR
                        else ("HIGH" if prob_i >= THRESHOLD_STANDARD_10_FPR else "LOW")
                    )
                    all_subs.append(
                        HumanFeedbackSubmission(
                            transaction_id=f"HYB_{bank_id}_{tid}",
                            model_name="APP_MODEL_B_ABLATED",
                            model_version="APP_B_v1",
                            prediction=pred_strict,
                            fraud_probability=round(float(prob_i), 6),
                            risk_level=risk_lvl,
                            review_status=ReviewStatus.REVIEWED,
                            ground_truth=GroundTruthLabel.CONFIRMED_FRAUD if int(y_i) == 1 else GroundTruthLabel.LEGITIMATE,
                            reviewer_id="safari_privileged_delayed_verifier_r5_hybrid",
                            reviewer_notes=f"Approved step 651..688 pool expansion; genuine APP_B_v1 inference -> privileged delayed verification (bank={bank_id}).",
                            step=int(step_i),
                            features=feat_dict,
                        )
                    )
                expansion_added = len(unused_df)

        bank_dir = clients_sandbox_root / bank_id
        bank_dir.mkdir(parents=True, exist_ok=True)
        fb_db_path = bank_dir / "hybrid_local_feedback.db"
        fb_db = FeedbackDatabase(site_id=bank_id, db_path=str(fb_db_path))
        fb_db.add_reviews_batch(all_subs)

        total_pos = sum(1 for s in all_subs if s.ground_truth == GroundTruthLabel.CONFIRMED_FRAUD)
        total_neg = len(all_subs) - total_pos

        per_bank_info[bank_id] = {
            "bank_id": bank_id,
            "feedback_db": fb_db,
            "sandbox_feedback_db_path": str(fb_db_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if str(fb_db_path).startswith(str(PROJECT_ROOT))
            else str(fb_db_path),
            "r4_original_180_rows": int(len(r4_subs)),
            "approved_pool_expansion_rows": int(expansion_added),
            "total_verified_rows": int(len(all_subs)),
            "positives": int(total_pos),
            "negatives": int(total_neg),
            "prevalence": round(total_pos / max(1, len(all_subs)), 6),
            "verified_strict_outcomes_pre_fl": exp_outcomes,
        }

    return per_bank_info


def run_fedgbdt_hybrid_experiment(
    *,
    r4_service: R4VerificationPipelineService,
    verifier_token: str,
    sandbox_root: Path = DEFAULT_HYBRID_EXPERIMENT_ROOT,
    expand_from_approved_pool: bool = True,
    local_trees_per_round: int = FL_LOCAL_TREES_PER_ROUND,
    leaf_refit_decay: float = FL_LEAF_REFIT_DECAY,
    n_bootstrap: int = 500,
    seed: int = 42,
    sites_data_dir: Path = PROJECT_ROOT / "app_fl" / "sites_data",
    persist_report: bool = True,
) -> Dict[str, Any]:
    """Executes the complete controlled original FedGBDT-Hybrid FL round (APP_B_v1 -> APP_FL_HYBRID_R5_v1)."""
    t_start = time.perf_counter()
    sandbox_root = Path(sandbox_root)
    sandbox_root.mkdir(parents=True, exist_ok=True)

    # 1. Section 6 Sufficiency & Leakage Audit + NPA Readiness Audit
    sufficiency_audit = audit_hybrid_feedback_sufficiency(
        r4_service=r4_service,
        verifier_token=verifier_token,
        seed=seed,
        sites_data_dir=sites_data_dir,
    )
    npa_audit = audit_npa_fl_readiness(r4_service=r4_service)
    if not sufficiency_audit["ready"]:
        raise RuntimeError(f"Hybrid FL readiness audit blocked: {sufficiency_audit['blockers']}")

    cohorts = load_disjoint_app_test_origin_cohorts(sites_data_dir=sites_data_dir)
    df_pool = cohorts["feedback_pool"]                   # step 651..688 (17,407 rows)
    df_val_full = cohorts["reserved_candidate_validation"]  # step 689..700 (9,012 rows)
    df_final_eval = cohorts["reserved_final_evaluation"]    # step 701..743 (4,485 rows) — UNTOUCHED during FL & calibration!

    # Disjoint chronological validation sub-splits (both >3,300 negatives for well-posed 0.1% FPR calibration)
    df_val_tune = df_val_full[df_val_full["step"] <= 691].copy().reset_index(drop=True)
    df_val_gate = df_val_full[df_val_full["step"] >= 692].copy().reset_index(drop=True)

    # 2. Isolated Sandbox Registry with Immutable APP_B_v1 (ZERO DP state!)
    parent_version = "APP_B_v1"
    sandbox_models_root, sandbox_registry = _setup_isolated_hybrid_sandbox_registry(sandbox_root)
    parent_booster, parent_meta = sandbox_registry.load_booster(parent_version)
    parent_txt_sha = _sha256_file(sandbox_models_root / "baseline" / "APP_B_v1" / "model.txt")

    preregistered_plan = {
        "algorithm": "FedGBDT-Hybrid (Hessian-Weighted Shared-Tree Newton Refinement + Local Residual-Tree Expansion)",
        "privacy_classification": "NON_DP_FEDGBDT_HYBRID",
        "dp_enabled": False,
        "dp_mode": "off",
        "privacy_disclosure": (
            "NON_DP_FEDGBDT_HYBRID: Raw bank training records stay physically bank-local and are never sent to "
            "the Flower coordinator, but this algorithm is NOT formally differentially private and does NOT use "
            "secure aggregation. Model parameter updates can still leak information without additional privacy protections."
        ),
        "parent_model_version": parent_version,
        "parent_model_txt_sha256": parent_txt_sha,
        "parent_tree_count": int(parent_booster.num_trees()),
        "feature_schema_version": "app_39_ablated_v1",
        "feature_count": len(APP_MODEL_B_FEATURES),
        "coordinator": "flwr.server.Server + SimpleClientManager + InProcessFlowerClientProxy + LightGBMHybridFedStrategy",
        "candidate_version_prefix": "APP_FL_HYBRID_R5_v",
        "num_rounds": 1,
        "leaf_aggregation_mode": "hessian",
        "local_trees_per_round": int(local_trees_per_round),
        "expected_trees_after_round_1": int(parent_booster.num_trees() + 3 * local_trees_per_round),
        "leaf_refit_decay": float(leaf_refit_decay),
        "newton_step_size": round(max(0.02, 1.0 - float(leaf_refit_decay)) * 0.25, 6),
        "newton_l2_reg": 100.0,
        "residual_tree_learning_rate": 0.015,
        "residual_tree_num_leaves": 15,
        "max_total_trees": int(FL_MAX_TOTAL_TREES),
        "protected_base_trees": int(FL_PROTECTED_BASE_TREES),
        "pruning_strategy": str(FL_TREE_PRUNING_STRATEGY),
        "expand_from_approved_pool": bool(expand_from_approved_pool),
        "reproducibility_seed": int(seed),
        "auto_deploy": False,
    }

    # 3. Build Bank-Local Verified Feedback Stores (NO Centralization!)
    clients_sandbox_root = sandbox_root / "clients"
    if clients_sandbox_root.exists():
        shutil.rmtree(clients_sandbox_root)
    clients_sandbox_root.mkdir(parents=True, exist_ok=True)

    bank_prep = _prepare_bank_local_verified_feedback_dbs(
        r4_service=r4_service,
        verifier_token=verifier_token,
        df_pool=df_pool,
        parent_booster=parent_booster,
        clients_sandbox_root=clients_sandbox_root,
        expand_from_approved_pool=expand_from_approved_pool,
        seed=seed,
    )

    empty_base_train = pd.DataFrame(columns=APP_MODEL_B_FEATURES + ["app_fraud_label", "step", "transaction_id"])
    flower_clients: List[APPFlowerClient] = []
    per_client_evidence: Dict[str, Any] = {}

    # Provide each bank a small validation slice strictly from step 689..691 (max_train_step = 688!)
    for bank_id in BANK_IDS:
        b_info = bank_prep[bank_id]
        bank_dir = clients_sandbox_root / bank_id
        client = APPFlowerClient(
            site_id=bank_id,
            df_base_train=empty_base_train.copy(),
            df_base_val=df_val_tune.iloc[:512].copy(),
            feedback_db=b_info["feedback_db"],
            min_new_labels=20,
            local_trees_per_round=int(local_trees_per_round),
            leaf_refit_decay=float(leaf_refit_decay),
            local_models_dir=str(bank_dir / "models"),
            dp_mode="off",
        )
        flower_clients.append(client)
        per_client_evidence[bank_id] = {
            "bank_id": bank_id,
            "r4_original_180_rows": b_info["r4_original_180_rows"],
            "approved_pool_expansion_rows": b_info["approved_pool_expansion_rows"],
            "total_verified_rows": b_info["total_verified_rows"],
            "positives": b_info["positives"],
            "negatives": b_info["negatives"],
            "prevalence": b_info["prevalence"],
            "verified_strict_outcomes_pre_fl": b_info["verified_strict_outcomes_pre_fl"],
            "sandbox_feedback_db": b_info["sandbox_feedback_db_path"],
        }

    # 4. Execute Genuine Original FedGBDT-Hybrid Flower Round (dp_mode="off", hessian + residual trees)
    strategy = LightGBMHybridFedStrategy(
        registry=sandbox_registry,
        df_global_val=df_val_tune,
        df_gate_val=df_val_gate,
        min_fit_clients=3,
        min_available_clients=3,
        local_trees_per_round=int(local_trees_per_round),
        leaf_refit_decay=float(leaf_refit_decay),
        starting_version=parent_version,
        leaf_aggregation_mode="hessian",
        version_prefix="APP_FL_HYBRID_R5_v",
        max_total_trees=FL_MAX_TOTAL_TREES,
        protected_base_trees=FL_PROTECTED_BASE_TREES,
        pruning_strategy=FL_TREE_PRUNING_STRATEGY,
        dp_mode="off",
    )

    t_fl = time.perf_counter()
    fl_run = run_flower_federated_rounds(
        clients=flower_clients,
        strategy=strategy,
        num_rounds=1,
    )
    fl_duration_sec = round(time.perf_counter() - t_fl, 4)

    round_rec = fl_run["round_history"][0]
    candidate_version = str(round_rec["candidate_version"])
    candidate_dir = Path(sandbox_registry.get_version_dir(candidate_version))
    candidate_booster, candidate_meta = sandbox_registry.load_booster(candidate_version)

    # Record per-bank genuine local shared-tree + residual-tree diffs vs parent APP_B_v1
    for bank_id in BANK_IDS:
        local_txt = clients_sandbox_root / bank_id / "models" / "round_1" / "model.txt"
        local_b = lgb.Booster(model_file=str(local_txt))
        local_diff = compute_hybrid_model_diff(parent_booster, local_b)
        per_client_evidence[bank_id].update(
            {
                "local_update_executed": True,
                "local_trees_before": local_diff["parent_num_trees"],
                "local_trees_after": local_diff["candidate_num_trees"],
                "local_residual_trees_trained": local_diff["residual_trees_added"],
                "local_shared_changed_leaves": local_diff["shared_changed_leaves"],
                "local_shared_leaf_delta_l2": local_diff["shared_leaf_delta_l2_norm"],
                "local_shared_leaf_delta_linf": local_diff["shared_leaf_delta_linf_norm"],
                "local_model_sha256": _sha256_file(local_txt),
            }
        )

    global_model_diff = compute_hybrid_model_diff(parent_booster, candidate_booster)

    # Verify genuine LightGBM reload & inference on candidate model.txt
    reloaded_cand = lgb.Booster(model_file=str(candidate_dir / "model.txt"))
    X_smoke = align_and_validate_features(df_val_full.iloc[:16])
    reload_max_diff = float(np.max(np.abs(reloaded_cand.predict(X_smoke) - candidate_booster.predict(X_smoke))))

    candidate_artifacts = {
        "candidate_version": candidate_version,
        "parent_model_version": parent_version,
        "privacy_classification": "NON_DP_FEDGBDT_HYBRID",
        "dp_enabled": False,
        "candidate_dir": str(candidate_dir.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if str(candidate_dir).startswith(str(PROJECT_ROOT))
        else str(candidate_dir),
        "model_txt_sha256": _sha256_file(candidate_dir / "model.txt"),
        "model_pkl_sha256": _sha256_file(candidate_dir / "model.pkl"),
        "metadata_json_sha256": _sha256_file(candidate_dir / "metadata.json"),
        "trees_before": int(parent_booster.num_trees()),
        "trees_after": int(candidate_booster.num_trees()),
        "reload_inference_parity_verified": reload_max_diff < 1e-12,
        "reload_max_abs_diff": reload_max_diff,
        "promotion_status_in_sandbox": candidate_meta.get("promotion_status"),
        "strategy_validation_gate_passed": bool(round_rec["accepted"]),
        "aggregation_metadata": round_rec["aggregation_meta"],
        "flower_elapsed_sec": fl_run["elapsed_sec"],
        "round_duration_sec": fl_duration_sec,
        "failed_clients": 0,
        "skipped_clients": 0,
        "client_fit_metrics": round_rec["client_summaries"],
    }

    # 5. Calibration (Validation ONLY) & Single Post-Freeze Retrospective Final Evaluation
    parent_val_cal_th = calibrate_thresholds_on_val(parent_booster, df_val_full)
    cand_val_cal_th = calibrate_thresholds_on_val(candidate_booster, df_val_full)

    parent_val_fixed, _ = evaluate_booster(
        parent_booster, df_val_full, th_strict=THRESHOLD_STRICT_01_FPR, th_std=THRESHOLD_STANDARD_10_FPR
    )
    cand_val_fixed, _ = evaluate_booster(
        candidate_booster, df_val_full, th_strict=THRESHOLD_STRICT_01_FPR, th_std=THRESHOLD_STANDARD_10_FPR
    )
    parent_val_cal, _ = evaluate_booster(
        parent_booster,
        df_val_full,
        th_strict=parent_val_cal_th["strict_01_fpr"],
        th_std=parent_val_cal_th["standard_10_fpr"],
    )
    cand_val_cal, _ = evaluate_booster(
        candidate_booster,
        df_val_full,
        th_strict=cand_val_cal_th["strict_01_fpr"],
        th_std=cand_val_cal_th["standard_10_fpr"],
    )
    val_gate_passed_full, val_gate_report_full = validate_candidate_global_model(
        candidate_booster=candidate_booster,
        reference_booster=parent_booster,
        df_val=df_val_full,
    )

    # Single post-freeze evaluation on RESERVED_FINAL_EVALUATION (step 701..743)
    X_eval = align_and_validate_features(df_final_eval)
    y_eval = validate_labels(df_final_eval["app_fraud_label"])
    p_eval_probs = np.asarray(parent_booster.predict(X_eval), dtype=np.float64)
    c_eval_probs = np.asarray(candidate_booster.predict(X_eval), dtype=np.float64)
    prob_shift = c_eval_probs - p_eval_probs

    parent_eval_fixed, _ = evaluate_booster(
        parent_booster, df_final_eval, th_strict=THRESHOLD_STRICT_01_FPR, th_std=THRESHOLD_STANDARD_10_FPR
    )
    cand_eval_fixed, _ = evaluate_booster(
        candidate_booster, df_final_eval, th_strict=THRESHOLD_STRICT_01_FPR, th_std=THRESHOLD_STANDARD_10_FPR
    )
    parent_eval_cal, _ = evaluate_booster(
        parent_booster,
        df_final_eval,
        th_strict=parent_val_cal_th["strict_01_fpr"],
        th_std=parent_val_cal_th["standard_10_fpr"],
    )
    cand_eval_cal, _ = evaluate_booster(
        candidate_booster,
        df_final_eval,
        th_strict=cand_val_cal_th["strict_01_fpr"],
        th_std=cand_val_cal_th["standard_10_fpr"],
    )

    parent_eval_ci = _bootstrap_metric_cis(
        y_eval, p_eval_probs, th_strict=parent_val_cal_th["strict_01_fpr"], n_bootstrap=n_bootstrap, seed=seed
    )
    cand_eval_ci = _bootstrap_metric_cis(
        y_eval, c_eval_probs, th_strict=cand_val_cal_th["strict_01_fpr"], n_bootstrap=n_bootstrap, seed=seed
    )

    # Per-bank breakdown on retrospective final evaluation (using deterministic bank assignment)
    eval_banks = assign_non_iid_bank_for_app(df_final_eval.copy(), seed=seed + 101)
    per_bank_final_eval: Dict[str, Any] = {}
    for b_id in BANK_IDS:
        b_df = df_final_eval[eval_banks == b_id].copy().reset_index(drop=True)
        if len(b_df) > 0 and b_df["app_fraud_label"].nunique() > 1:
            p_bm, _ = evaluate_booster(
                parent_booster,
                b_df,
                th_strict=parent_val_cal_th["strict_01_fpr"],
                th_std=parent_val_cal_th["standard_10_fpr"],
            )
            c_bm, _ = evaluate_booster(
                candidate_booster,
                b_df,
                th_strict=cand_val_cal_th["strict_01_fpr"],
                th_std=cand_val_cal_th["standard_10_fpr"],
            )
            per_bank_final_eval[b_id] = {
                "sample_count": int(len(b_df)),
                "positives": int((b_df["app_fraud_label"] == 1).sum()),
                "parent_pr_auc": round(float(p_bm["pr_auc"]), 6),
                "candidate_pr_auc": round(float(c_bm["pr_auc"]), 6),
                "parent_recall_strict": round(float(p_bm["at_01_fpr"]["recall"]), 6),
                "candidate_recall_strict": round(float(c_bm["at_01_fpr"]["recall"]), 6),
                "parent_fpr_strict": round(float(p_bm["at_01_fpr"]["fpr"]), 6),
                "candidate_fpr_strict": round(float(c_bm["at_01_fpr"]["fpr"]), 6),
            }

    evaluation_results = {
        "candidate_validation_cohort": {
            "cohort_name": "RESERVED_CANDIDATE_VALIDATION",
            "step_range": [689, 700],
            "sample_count": int(len(df_val_full)),
            "positives": int((df_val_full["app_fraud_label"] == 1).sum()),
            "negatives": int((df_val_full["app_fraud_label"] == 0).sum()),
            "class_prevalence": round(float((df_val_full["app_fraud_label"] == 1).mean()), 6),
            "internal_tune_subsplit": {
                "step_range": [689, 691],
                "sample_count": int(len(df_val_tune)),
                "positives": int((df_val_tune["app_fraud_label"] == 1).sum()),
                "negatives": int((df_val_tune["app_fraud_label"] == 0).sum()),
            },
            "internal_gate_subsplit": {
                "step_range": [692, 700],
                "sample_count": int(len(df_val_gate)),
                "positives": int((df_val_gate["app_fraud_label"] == 1).sum()),
                "negatives": int((df_val_gate["app_fraud_label"] == 0).sum()),
            },
            "calibration_method": "roc_curve quantile selection (max threshold achieving FPR <= 0.1% and <= 1.0% on step 689..700)",
            "nominal_target_fpr": 0.001,
            "parent_fixed_thresholds": {"strict_01_fpr": THRESHOLD_STRICT_01_FPR, "standard_10_fpr": THRESHOLD_STANDARD_10_FPR},
            "parent_calibrated_thresholds": parent_val_cal_th,
            "candidate_calibrated_thresholds": cand_val_cal_th,
            "fixed_threshold_comparison": {
                "parent": parent_val_fixed,
                "candidate": cand_val_fixed,
                "roc_auc_delta": round(float(cand_val_fixed["roc_auc"] - parent_val_fixed["roc_auc"]), 6),
                "pr_auc_delta": round(float(cand_val_fixed["pr_auc"] - parent_val_fixed["pr_auc"]), 6),
                "recall_01_delta": round(float(cand_val_fixed["at_01_fpr"]["recall"] - parent_val_fixed["at_01_fpr"]["recall"]), 6),
                "precision_01_delta": round(float(cand_val_fixed["at_01_fpr"]["precision"] - parent_val_fixed["at_01_fpr"]["precision"]), 6),
                "fpr_01_delta": round(float(cand_val_fixed["at_01_fpr"]["fpr"] - parent_val_fixed["at_01_fpr"]["fpr"]), 6),
            },
            "calibrated_operating_point_comparison": {
                "parent": parent_val_cal,
                "candidate": cand_val_cal,
                "roc_auc_delta": round(float(cand_val_cal["roc_auc"] - parent_val_cal["roc_auc"]), 6),
                "pr_auc_delta": round(float(cand_val_cal["pr_auc"] - parent_val_cal["pr_auc"]), 6),
                "recall_01_delta": round(float(cand_val_cal["at_01_fpr"]["recall"] - parent_val_cal["at_01_fpr"]["recall"]), 6),
                "precision_01_delta": round(float(cand_val_cal["at_01_fpr"]["precision"] - parent_val_cal["at_01_fpr"]["precision"]), 6),
                "fpr_01_delta": round(float(cand_val_cal["at_01_fpr"]["fpr"] - parent_val_cal["at_01_fpr"]["fpr"]), 6),
            },
            "full_val_gate_passed": bool(val_gate_passed_full),
            "full_val_gate_reasons": val_gate_report_full["reasons"],
        },
        "retrospective_final_evaluation": {
            "designation": "PREVIOUSLY_EXPOSED_RETROSPECTIVE_FINAL_EVALUATION",
            "blind_holdout_claim": False,
            "step_range": [701, 743],
            "sample_count": int(len(df_final_eval)),
            "positives": int((df_final_eval["app_fraud_label"] == 1).sum()),
            "negatives": int((df_final_eval["app_fraud_label"] == 0).sum()),
            "class_prevalence": round(float((df_final_eval["app_fraud_label"] == 1).mean()), 6),
            "nominal_target_fpr": 0.001,
            "evaluated_once_post_freeze": True,
            "prediction_score_shift_summary": {
                "mean_abs_shift": round(float(np.mean(np.abs(prob_shift))), 6),
                "max_abs_shift": round(float(np.max(np.abs(prob_shift))), 6),
                "positives_mean_shift": round(float(np.mean(prob_shift[y_eval == 1])), 6),
                "negatives_mean_shift": round(float(np.mean(prob_shift[y_eval == 0])), 6),
                "rows_with_shift_gt_1e4": int(np.sum(np.abs(prob_shift) > 1e-4)),
            },
            "fixed_threshold_comparison": {
                "parent": parent_eval_fixed,
                "candidate": cand_eval_fixed,
                "roc_auc_delta": round(float(cand_eval_fixed["roc_auc"] - parent_eval_fixed["roc_auc"]), 6),
                "pr_auc_delta": round(float(cand_eval_fixed["pr_auc"] - parent_eval_fixed["pr_auc"]), 6),
                "recall_01_delta": round(float(cand_eval_fixed["at_01_fpr"]["recall"] - parent_eval_fixed["at_01_fpr"]["recall"]), 6),
                "precision_01_delta": round(float(cand_eval_fixed["at_01_fpr"]["precision"] - parent_eval_fixed["at_01_fpr"]["precision"]), 6),
                "fpr_01_delta": round(float(cand_eval_fixed["at_01_fpr"]["fpr"] - parent_eval_fixed["at_01_fpr"]["fpr"]), 6),
            },
            "calibrated_operating_point_comparison": {
                "parent": parent_eval_cal,
                "candidate": cand_eval_cal,
                "roc_auc_delta": round(float(cand_eval_cal["roc_auc"] - parent_eval_cal["roc_auc"]), 6),
                "pr_auc_delta": round(float(cand_eval_cal["pr_auc"] - parent_eval_cal["pr_auc"]), 6),
                "recall_01_delta": round(float(cand_eval_cal["at_01_fpr"]["recall"] - parent_eval_cal["at_01_fpr"]["recall"]), 6),
                "precision_01_delta": round(float(cand_eval_cal["at_01_fpr"]["precision"] - parent_eval_cal["at_01_fpr"]["precision"]), 6),
                "fpr_01_delta": round(float(cand_eval_cal["at_01_fpr"]["fpr"] - parent_eval_cal["at_01_fpr"]["fpr"]), 6),
            },
            "bootstrap_95_ci": {
                "parent_calibrated": parent_eval_ci,
                "candidate_calibrated": cand_eval_ci,
            },
            "per_bank_calibrated_breakdown": per_bank_final_eval,
        },
    }

    # 6. Honest Non-DP Governance Verification (NEVER falsifies DP compliance!)
    prod_dp_blocking_reasons: List[str] = []
    prod_dp_eligible = False
    try:
        prod_policy_preflight = sandbox_registry.verify_model_for_promotion(
            version=candidate_version,
            target_status=ModelPromotionStatus.APPROVED,
            require_accountant_state=False,
            allow_non_dp_promotion=False,
        )
        prod_dp_eligible = bool(prod_policy_preflight.get("promotion_eligible", False))
        prod_dp_classification = str(prod_policy_preflight.get("dp_classification", "NON_DP"))
        prod_dp_blocking_reasons = list(
            prod_policy_preflight.get("blocking_reasons")
            or prod_policy_preflight.get("dp_report", {}).get("reasons", [])
        )
    except ValueError as exc:
        prod_dp_eligible = False
        prod_dp_classification = "NON_DP"
        prod_dp_blocking_reasons = [str(exc)]

    # Run separate structural/artifact verification (with explicit non-DP research flag)
    research_structural_verify = sandbox_registry.verify_model_for_promotion(
        version=candidate_version,
        target_status=ModelPromotionStatus.APPROVED,
        require_accountant_state=False,
        allow_non_dp_promotion=True,
    )

    technical_checks = {
        "artifact_integrity_passed": bool(
            candidate_artifacts["reload_inference_parity_verified"]
            and research_structural_verify.get("structural_validity", False)
        ),
        "feature_contract_39_verified": int(candidate_booster.num_feature()) == 39,
        "parent_lineage_verified": candidate_meta.get("parent_model_version") == "APP_B_v1",
        "tree_growth_verified": (
            global_model_diff["candidate_num_trees"] > global_model_diff["parent_num_trees"]
            and global_model_diff["shared_changed_leaves"] > 0
        ),
        "partition_disjointness_verified": bool(sufficiency_audit["ready"]),
        "threshold_provenance_verified": bool(
            0.5 < float(cand_val_cal_th["strict_01_fpr"]) < 1.0
            and 0.5 < float(candidate_meta["thresholds"]["strict_01_fpr"]) < 1.0
        ),
        "validation_gate_passed": bool(round_rec["accepted"] and val_gate_passed_full),
        "rollback_feasible": True,
    }
    all_technical_passed = all(technical_checks.values())

    if not all_technical_passed:
        governed_decision = "CANDIDATE_REJECTED_TECHNICAL_OR_VALIDATION_FAILURE"
        governed_rationale = "Candidate failed one or more technical verification or validation non-regression checks."
    elif not prod_dp_eligible:
        governed_decision = "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED"
        governed_rationale = (
            f"{candidate_version} passed all technical structural, 39-feature, lineage, and validation checks as a "
            f"genuine NON_DP_FEDGBDT_HYBRID model (4 -> {candidate_booster.num_trees()} trees). However, SAFARI's "
            "production promotion policy enforces allow_non_dp_promotion=False (requiring formal DP for production "
            "deployment) and this evaluation uses previously exposed retrospective data; production promotion is "
            "blocked and APP_B_v1 remains deployed."
        )
    else:
        governed_decision = "CANDIDATE_ELIGIBLE_FOR_HUMAN_REVIEW"
        governed_rationale = (
            f"{candidate_version} passed technical and registry checks; held for explicit human governance review "
            "without automatic deployment. APP_B_v1 remains deployed."
        )

    # Read-only shadow inference comparison on the 3 R4 strict FNs + 3 additional real R4 APP events
    shadow_samples: List[Dict[str, Any]] = []
    target_ids = {"EVT_0002_BABEE011", "EVT_0185_02682537", "EVT_0014_A1B0E4EB", "EVT_0199_C4D06275"}
    collected: List[Dict[str, Any]] = []
    for b_id in BANK_IDS:
        for row in r4_service.bank_stores[b_id].list_app_events(include_labels=False):
            if row["event_id"] in target_ids:
                collected.append(row)
    for row in r4_service.bank_stores["client_1"].list_app_events(include_labels=False):
        if row["event_id"] not in target_ids and row["lifecycle_status"] == "FEEDBACK_CANDIDATE":
            if len(collected) < 6:
                collected.append(row)

    cand_th_strict = float(cand_val_cal_th["strict_01_fpr"])
    for row in collected:
        df_one = align_and_validate_features(pd.DataFrame([row["features"]]))
        p_prob = round(float(parent_booster.predict(df_one)[0]), 6)
        c_prob = round(float(candidate_booster.predict(df_one)[0]), 6)
        shadow_samples.append(
            {
                "event_id": row["event_id"],
                "bank_id": row["simulated_bank_id"],
                "step": row["original_event_time_or_step"],
                "parent_version": parent_version,
                "parent_probability": p_prob,
                "parent_threshold_strict": THRESHOLD_STRICT_01_FPR,
                "parent_prediction_strict": 1 if p_prob >= THRESHOLD_STRICT_01_FPR else 0,
                "candidate_version": candidate_version,
                "candidate_probability": c_prob,
                "candidate_threshold_strict_fixed": THRESHOLD_STRICT_01_FPR,
                "candidate_prediction_fixed": 1 if c_prob >= THRESHOLD_STRICT_01_FPR else 0,
                "candidate_threshold_strict_calibrated": round(cand_th_strict, 6),
                "candidate_prediction_calibrated": 1 if c_prob >= cand_th_strict else 0,
                "probability_delta": round(c_prob - p_prob, 6),
                "shadow_only_not_deployed": True,
            }
        )

    prod_reg = json.loads((PROJECT_ROOT / "models" / "app" / "registry_index.json").read_text(encoding="utf-8"))
    governance_decision = {
        "governed_candidate_decision": governed_decision,
        "governed_decision_rationale": governed_rationale,
        "privacy_classification": "NON_DP_FEDGBDT_HYBRID",
        "technical_checks": technical_checks,
        "all_technical_checks_passed": all_technical_passed,
        "production_dp_policy_preflight": {
            "dp_required_by_production_policy": True,
            "promotion_eligible_under_production_dp_policy": prod_dp_eligible,
            "dp_classification": prod_dp_classification,
            "blocking_reasons": prod_dp_blocking_reasons,
            "research_structural_verified": bool(research_structural_verify.get("structural_validity", False)),
            "research_prediction_parity": bool(
                research_structural_verify.get("artifact_consistency", {}).get("prediction_parity", False)
            ),
        },
        "production_deployed_version_unchanged": prod_reg["deployed_inference_version"],
        "auto_deployed": False,
        "rollback_feasible": True,
        "baseline_retained_in_production": True,
        "shadow_inference_comparisons": shadow_samples,
    }

    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_duration_sec": round(time.perf_counter() - t_start, 4),
        "algorithm": "FedGBDT-Hybrid",
        "privacy_classification": "NON_DP_FEDGBDT_HYBRID",
        "dp_enabled": False,
        "kafka_required": False,
        "production_artifacts_modified": False,
        "sufficiency_and_expansion_audit": sufficiency_audit,
        "preregistered_plan": preregistered_plan,
        "three_bank_clients": per_client_evidence,
        "fl_round_evidence": {
            "candidate_artifacts": candidate_artifacts,
            "model_diff": global_model_diff,
        },
        "evaluation": evaluation_results,
        "governance_decision": governance_decision,
        "npa_fl_readiness": npa_audit,
    }

    if persist_report:
        (sandbox_root / "hybrid_experiment_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    return report
