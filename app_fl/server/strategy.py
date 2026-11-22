import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union
import flwr as fl
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

from app_fl.client.model_manager import (
    assemble_lgbm_booster,
    booster_to_ndarray,
    extract_tree_topology_signature,
    ndarray_to_booster,
    parse_lgbm_model_string,
    update_tree_leaves,
    verify_shared_tree_topology,
)
from app_fl.client.validation import (
    align_and_validate_features,
    evaluate_booster,
    validate_labels,
)
from app_fl.common.config import (
    FL_DP_ADJACENCY,
    FL_DP_CLIP_NORM,
    FL_DP_DELTA,
    FL_DP_HESSIAN_CLIP_NORM,
    FL_DP_L2_REG,
    FL_DP_MAX_EPSILON,
    FL_DP_MODE,
    FL_DP_NOISE_MULTIPLIER,
    FL_DP_POS_WEIGHT,
    FL_DP_STEP_SIZE,
    FL_LEAF_REFIT_DECAY,
    FL_LOCAL_TREES_PER_ROUND,
    FL_MAX_TOTAL_TREES,
    FL_MIN_CLIENTS,
    FL_PROTECTED_BASE_TREES,
    FL_TREE_PRUNING_STRATEGY,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.dp_accountant import PrivacyBudgetExhaustedError, RDPPrivacyAccountant

from app_fl.common.logging import get_fl_logger
from app_fl.common.schemas import ModelPromotionStatus
from app_fl.server.model_registry import APPModelRegistry
from app_fl.server.validation import validate_candidate_global_model

logger = get_fl_logger("FedGBDTStrategy")

SUPPORTED_PRUNING_STRATEGIES = ("none", "gain", "val_contribution", "combined")


def extract_tree_structural_scores(
    trees: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes per-tree structural importance metrics across a list of parsed LightGBM trees:
    1. split_gain_sums: sum of internal node split_gain values per tree.
    2. hess_energies: second-order Taylor loss reduction proxy 0.5 * sum_l H_{t,l} * v_{t,l}^2.
    3. combined_struct_scores: normalized [0, 1] blend of log split gain and log Hessian energy.
    """
    n_trees = len(trees)
    split_gain_sums = np.zeros(n_trees, dtype=np.float64)
    hess_energies = np.zeros(n_trees, dtype=np.float64)

    for t_idx, tree in enumerate(trees):
        gain_sum = 0.0
        for line in tree.get("lines", []):
            if line.startswith("split_gain="):
                parts = line.split("=", 1)[1].strip().split()
                if parts:
                    vals = np.array([float(x) for x in parts], dtype=np.float64)
                    vals = np.where(np.isfinite(vals) & (vals > 0.0), vals, 0.0)
                    gain_sum = float(np.sum(vals))
                break
        split_gain_sums[t_idx] = gain_sum

        leaf_v = tree.get("leaf_value")
        leaf_w = tree.get("leaf_weight")
        if leaf_v is not None:
            v_arr = np.asarray(leaf_v, dtype=np.float64)
            v_arr = np.where(np.isfinite(v_arr), v_arr, 0.0)
            if leaf_w is not None and len(leaf_w) == len(v_arr):
                w_arr = np.asarray(leaf_w, dtype=np.float64)
                w_arr = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 1.0)
            else:
                w_arr = np.ones_like(v_arr)
            hess_energies[t_idx] = float(0.5 * np.sum(w_arr * (v_arr ** 2)))

    log_gain = np.log1p(np.maximum(0.0, split_gain_sums))
    log_hess = np.log1p(np.maximum(0.0, hess_energies))
    norm_gain = log_gain / (float(np.max(log_gain)) + 1e-12)
    norm_hess = log_hess / (float(np.max(log_hess)) + 1e-12)
    combined_struct_scores = 0.50 * norm_gain + 0.50 * norm_hess
    return split_gain_sums, hess_energies, combined_struct_scores


def score_raw_margin_on_val(
    raw_scores: np.ndarray,
    y_val: np.ndarray,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    max_fp_01: int,
    th_strict_raw: float,
) -> Tuple[float, Dict[str, float]]:
    """
    Evaluates an additive log-odds margin vector on the tuning validation split.
    Because sigmoid(x) is strictly monotonic, PR-AUC and quantile thresholds on
    raw_scores are mathematically identical to probability-space evaluation while
    avoiding repeated exp() and Booster reconstruction overhead.
    """
    pos_count = int(pos_mask.sum())
    neg_count = int(neg_mask.sum())
    if pos_count == 0 or neg_count == 0:
        return 0.0, {"pr_auc": 0.0, "rec_fixed": 0.0, "prec_fixed": 0.0, "rec_cal": 0.0, "prec_cal": 0.0}

    pr_auc = float(average_precision_score(y_val, raw_scores))

    # 1. Fixed baseline threshold performance (strict_01_fpr = 0.998786)
    pred_fixed_pos = raw_scores[pos_mask] >= th_strict_raw
    pred_fixed_neg = raw_scores[neg_mask] >= th_strict_raw
    tp_f = int(pred_fixed_pos.sum())
    fp_f = int(pred_fixed_neg.sum())
    rec_fixed = float(tp_f / pos_count)
    prec_fixed = float(tp_f / max(1, tp_f + fp_f))

    # 2. Calibrated 0.1% target FPR threshold performance on tuning split
    neg_scores = raw_scores[neg_mask]
    part_idx = max(0, min(neg_count - 1, neg_count - max_fp_01 - 1))
    th_cal_raw = float(np.partition(neg_scores, part_idx)[part_idx])
    tp_c = int((raw_scores[pos_mask] > th_cal_raw).sum())
    fp_c = int((neg_scores > th_cal_raw).sum())
    rec_cal = float(tp_c / pos_count)
    prec_cal = float(tp_c / max(1, tp_c + fp_c))

    rec_blend = 0.50 * rec_fixed + 0.50 * rec_cal
    prec_blend = 0.50 * prec_fixed + 0.50 * prec_cal
    composite_score = 0.55 * pr_auc + 0.25 * rec_blend + 0.20 * prec_blend

    return float(composite_score), {
        "pr_auc": pr_auc,
        "rec_fixed": rec_fixed,
        "prec_fixed": prec_fixed,
        "rec_cal": rec_cal,
        "prec_cal": prec_cal,
    }


def prune_candidate_trees(
    header_lines: List[str],
    candidate_trees: List[Dict[str, Any]],
    footer_block: str,
    max_total_trees: Optional[int] = FL_MAX_TOTAL_TREES,
    protected_base_trees: int = FL_PROTECTED_BASE_TREES,
    pruning_strategy: str = FL_TREE_PRUNING_STRATEGY,
    df_tune_val: Optional[pd.DataFrame] = None,
) -> Tuple[List[Dict[str, Any]], List[int], List[int], Dict[str, Any]]:
    """
    Phase 13 (Task 1): Configurable Tree-Budget Management & Pruning for FedGBDT-Hybrid.
    Always preserves the first `protected_base_trees` (4 baseline trees: Tree=0..3).
    When len(candidate_trees) > max_total_trees, selects the best (max_total_trees - protected_base_trees)
    residual trees from indices [protected_base_trees .. len(candidate_trees)-1] using:
      - 'none': No pruning (returns all candidate trees).
      - 'gain': Feature split-gain and Hessian curvature ranking.
      - 'val_contribution': Stepwise backward elimination maximizing cumulative ensemble
        performance on df_tune_val (550 < step <= 600).
      - 'combined': Hybrid stepwise backward elimination on df_tune_val regularized by
        second-order Taylor Hessian leaf energy + post-pruning residual scale refinement.
    """
    t_prune_start = time.perf_counter()
    if pruning_strategy not in SUPPORTED_PRUNING_STRATEGIES:
        raise ValueError(
            f"Unsupported pruning_strategy '{pruning_strategy}'. "
            f"Must be one of {SUPPORTED_PRUNING_STRATEGIES}."
        )

    n_total = len(candidate_trees)
    n_protect = min(max(0, int(protected_base_trees)), n_total)

    if max_total_trees is not None and int(max_total_trees) < n_protect:
        raise ValueError(
            f"max_total_trees ({max_total_trees}) cannot be smaller than "
            f"protected_base_trees ({n_protect})."
        )

    if (
        max_total_trees is None
        or pruning_strategy == "none"
        or n_total <= int(max_total_trees)
    ):
        all_indices = list(range(n_total))
        return (
            list(candidate_trees),
            all_indices,
            [],
            {
                "pruning_applied": False,
                "pruning_strategy": pruning_strategy,
                "max_total_trees": int(max_total_trees) if max_total_trees is not None else None,
                "protected_base_trees": n_protect,
                "pre_prune_trees_count": n_total,
                "final_trees_count": n_total,
                "trees_pruned_count": 0,
                "kept_tree_indices": all_indices,
                "pruned_tree_indices": [],
                "post_prune_scale_factor": 1.0,
                "pruning_time_sec": round(time.perf_counter() - t_prune_start, 4),
            },
        )

    cap = int(max_total_trees)
    budget_residual = cap - n_protect
    protected_indices = list(range(n_protect))
    residual_pool = list(range(n_protect, n_total))

    split_gain_sums, hess_energies, combined_struct_scores = extract_tree_structural_scores(
        candidate_trees
    )

    if budget_residual == 0:
        kept_indices = protected_indices
        pruned_indices = residual_pool
        pruned_trees = [candidate_trees[i] for i in kept_indices]
        return (
            pruned_trees,
            kept_indices,
            pruned_indices,
            {
                "pruning_applied": True,
                "pruning_strategy": pruning_strategy,
                "max_total_trees": cap,
                "protected_base_trees": n_protect,
                "pre_prune_trees_count": n_total,
                "final_trees_count": len(pruned_trees),
                "trees_pruned_count": len(pruned_indices),
                "kept_tree_indices": kept_indices,
                "pruned_tree_indices": pruned_indices,
                "post_prune_scale_factor": 1.0,
                "pruning_time_sec": round(time.perf_counter() - t_prune_start, 4),
            },
        )

    has_valid_tune_df = False
    X_tune = None
    y_tune = None
    if df_tune_val is not None and len(df_tune_val) > 0 and pruning_strategy in ("val_contribution", "combined"):
        label_col = "app_fraud_label" if "app_fraud_label" in df_tune_val.columns else "isFraud"
        if label_col in df_tune_val.columns:
            X_tune = align_and_validate_features(df_tune_val)
            y_tune = validate_labels(df_tune_val[label_col])
            if len(np.unique(y_tune)) > 1:
                has_valid_tune_df = True

    post_prune_scale = 1.0

    if pruning_strategy == "gain" or not has_valid_tune_df:
        # Rank residual trees by split_gain descending, tie-breaking by Hessian leaf energy and earlier index
        ranked_res = sorted(
            residual_pool,
            key=lambda t: (split_gain_sums[t], hess_energies[t], -t),
            reverse=True,
        )
        kept_res = sorted(ranked_res[:budget_residual])
        kept_indices = protected_indices + kept_res
        kept_set = set(kept_indices)
        pruned_indices = [t for t in range(n_total) if t not in kept_set]
        pruned_trees = [candidate_trees[i] for i in kept_indices]
    else:
        # Stepwise backward elimination on df_tune_val using exact per-tree log-odds margins
        unpruned_booster, _ = assemble_lgbm_booster(header_lines, candidate_trees, footer_block)
        leaf_matrix = np.asarray(unpruned_booster.predict(X_tune, pred_leaf=True), dtype=np.int32)
        if leaf_matrix.ndim == 1:
            leaf_matrix = leaf_matrix[:, None]

        n_samples = len(y_tune)
        tree_margins = np.zeros((n_total, n_samples), dtype=np.float64)
        for t_idx in range(n_total):
            leaf_vals = np.asarray(candidate_trees[t_idx]["leaf_value"], dtype=np.float64)
            tree_margins[t_idx] = leaf_vals[leaf_matrix[:, t_idx]]

        pos_mask = y_tune == 1
        neg_mask = y_tune == 0
        max_fp_01 = int(0.001 * int(neg_mask.sum()))
        th_strict_raw = float(np.log(THRESHOLD_STRICT_01_FPR / (1.0 - THRESHOLD_STRICT_01_FPR)))

        active_set = list(range(n_total))
        current_raw = np.sum(tree_margins, axis=0)

        while len(active_set) > cap:
            best_remove_t = -1
            best_remove_obj = -1e18

            for t_cand in active_set:
                if t_cand < n_protect:
                    continue
                trial_raw = current_raw - tree_margins[t_cand]
                val_score, _ = score_raw_margin_on_val(
                    trial_raw, y_tune, pos_mask, neg_mask, max_fp_01, th_strict_raw
                )
                if pruning_strategy == "val_contribution":
                    # Maximize post-removal validation score; tie-break by dropping smaller split gain
                    rem_obj = val_score - 1e-12 * combined_struct_scores[t_cand]
                else:
                    # 'combined': penalize dropping trees with high second-order Hessian & split-gain energy
                    rem_obj = val_score - 1.5e-4 * combined_struct_scores[t_cand]

                if rem_obj > best_remove_obj:
                    best_remove_obj = rem_obj
                    best_remove_t = t_cand

            active_set.remove(best_remove_t)
            current_raw = current_raw - tree_margins[best_remove_t]

        kept_indices = sorted(active_set)
        kept_set = set(kept_indices)
        pruned_indices = [t for t in range(n_total) if t not in kept_set]

        if pruning_strategy == "combined":
            # Post-pruning residual scale refinement on df_tune_val
            base_margin = np.sum(tree_margins[protected_indices], axis=0)
            kept_res_indices = [t for t in kept_indices if t >= n_protect]
            if kept_res_indices:
                res_margin = np.sum(tree_margins[kept_res_indices], axis=0)
                best_scale_score, _ = score_raw_margin_on_val(
                    base_margin + res_margin, y_tune, pos_mask, neg_mask, max_fp_01, th_strict_raw
                )
                for gamma_cand in (0.85, 0.92, 0.96, 1.04, 1.08, 1.15, 1.25):
                    cand_score, _ = score_raw_margin_on_val(
                        base_margin + gamma_cand * res_margin,
                        y_tune,
                        pos_mask,
                        neg_mask,
                        max_fp_01,
                        th_strict_raw,
                    )
                    if cand_score > best_scale_score + 1e-6:
                        best_scale_score = cand_score
                        post_prune_scale = float(gamma_cand)

        pruned_trees = []
        for idx in kept_indices:
            t_dict = candidate_trees[idx]
            if idx >= n_protect and abs(post_prune_scale - 1.0) > 1e-9:
                scaled_v = np.asarray(t_dict["leaf_value"], dtype=np.float64) * post_prune_scale
                scaled_w = (
                    np.asarray(t_dict["leaf_weight"], dtype=np.float64) * post_prune_scale
                    if t_dict.get("leaf_weight") is not None
                    else None
                )
                t_dict = update_tree_leaves(t_dict, scaled_v, scaled_w, t_dict.get("leaf_count"))
            pruned_trees.append(t_dict)

    return (
        pruned_trees,
        kept_indices,
        pruned_indices,
        {
            "pruning_applied": True,
            "pruning_strategy": pruning_strategy,
            "max_total_trees": cap,
            "protected_base_trees": n_protect,
            "pre_prune_trees_count": n_total,
            "final_trees_count": len(pruned_trees),
            "trees_pruned_count": len(pruned_indices),
            "kept_tree_indices": kept_indices,
            "pruned_tree_indices": pruned_indices,
            "post_prune_scale_factor": round(float(post_prune_scale), 4),
            "pruning_time_sec": round(time.perf_counter() - t_prune_start, 4),
        },
    )


def aggregate_boosters_hybrid(
    base_booster: lgb.Booster,
    client_boosters: List[lgb.Booster],
    client_weights: List[float],
    df_val: Optional[pd.DataFrame] = None,
    leaf_aggregation_mode: str = "hessian",
    beta_shared_fixed: Optional[float] = None,
    alpha_res_fixed: Optional[float] = None,
    max_total_trees: Optional[int] = FL_MAX_TOTAL_TREES,
    protected_base_trees: int = FL_PROTECTED_BASE_TREES,
    pruning_strategy: str = FL_TREE_PRUNING_STRATEGY,
) -> Tuple[lgb.Booster, Dict[str, Any]]:
    """
    Phase 5 & 6: Mathematically verified Hybrid Federated GBDT Aggregation (FedGBDT-Hybrid).

    1. Shared base trees (0 .. T_base-1) have identical split topologies across all clients:
       - If leaf_aggregation_mode == "hessian" (Default / Option A):
             v_global(t, l) = sum_m [ H_m(t, l) * v_m(t, l) ] / sum_m [ H_m(t, l) ]
             H_global(t, l) = sum_m [ H_m(t, l) ]
         Fallback for zero-Hessian / missing leaf_weight leaves (where sum_m H_m(t, l) <= 1e-12):
             Falls back per-leaf to sample-weighted average sum_m [ gamma_m * v_m(t, l) ]
             (or uniform 1/M if all client sample counts are zero).
       - If leaf_aggregation_mode == "sample" (Option B comparison):
             v_global(t, l) = sum_m [ gamma_m * v_m(t, l) ]
             H_global(t, l) = sum_m [ H_m(t, l) ]

    2. Newly grown residual trees (t >= T_base) from each client m have their leaf values
       scaled by normalized client sample weight gamma_m = n_m / sum_j(n_j) (and optional
       step factor alpha_res tuned strictly on df_tune_val) and are concatenated into the
       unified LightGBM Booster ensemble.
    """
    t0 = time.perf_counter()
    if not client_boosters:
        raise ValueError("Cannot aggregate empty list of client boosters.")
    if leaf_aggregation_mode not in ("hessian", "sample"):
        raise ValueError(f"Unsupported leaf_aggregation_mode: {leaf_aggregation_mode}")

    # Sanitize client sample weights (handle 0, negative, or non-finite counts safely)
    raw_weights = np.asarray(
        [
            max(0.0, float(w)) if (w is not None and np.isfinite(w)) else 0.0
            for w in client_weights
        ],
        dtype=np.float64,
    )
    if len(raw_weights) != len(client_boosters) or raw_weights.sum() <= 0.0:
        gamma = np.full(len(client_boosters), 1.0 / len(client_boosters), dtype=np.float64)
    else:
        gamma = raw_weights / raw_weights.sum()

    base_parsed = parse_lgbm_model_string(base_booster.model_to_string())
    num_base_trees = len(base_parsed["trees"])
    parsed_clients = [parse_lgbm_model_string(b.model_to_string()) for b in client_boosters]

    # Verify all clients have at least num_base_trees
    for m_idx, p_client in enumerate(parsed_clients):
        if len(p_client["trees"]) < num_base_trees:
            raise ValueError(
                f"Client {m_idx} has fewer trees ({len(p_client['trees'])}) "
                f"than base_booster ({num_base_trees})."
            )

    # 1. Aggregate shared trees (0 .. num_base_trees - 1)
    aggregated_shared_trees = []
    zero_hessian_fallback_leaves = 0

    for t_idx in range(num_base_trees):
        base_tree = base_parsed["trees"][t_idx]
        base_leaf_val = np.asarray(base_tree["leaf_value"], dtype=np.float64)
        num_leaves = len(base_leaf_val)

        # Collect per-client leaf_value, leaf_weight (Hessian), and leaf_count matrices: shape (M, L)
        val_matrix = np.zeros((len(parsed_clients), num_leaves), dtype=np.float64)
        hess_matrix = np.zeros((len(parsed_clients), num_leaves), dtype=np.float64)
        count_matrix = np.zeros((len(parsed_clients), num_leaves), dtype=np.float64)

        for m_idx, p_client in enumerate(parsed_clients):
            c_tree = p_client["trees"][t_idx]
            c_val = c_tree["leaf_value"]
            if c_val is not None and len(c_val) == num_leaves:
                val_matrix[m_idx] = np.where(np.isfinite(c_val), c_val, base_leaf_val)
            else:
                val_matrix[m_idx] = base_leaf_val

            c_w = c_tree["leaf_weight"]
            if c_w is not None and len(c_w) == num_leaves:
                hess_matrix[m_idx] = np.where(np.isfinite(c_w) & (c_w > 0.0), c_w, 0.0)

            c_c = c_tree["leaf_count"]
            if c_c is not None and len(c_c) == num_leaves:
                count_matrix[m_idx] = np.where(np.isfinite(c_c) & (c_c > 0), c_c, 0.0)

        agg_w = np.sum(hess_matrix, axis=0)
        agg_c = np.sum(count_matrix, axis=0)
        sample_weighted_val = np.sum(gamma[:, None] * val_matrix, axis=0)

        if leaf_aggregation_mode == "hessian":
            hess_numerator = np.sum(hess_matrix * val_matrix, axis=0)
            valid_hess_mask = agg_w > 1e-12
            zero_hessian_fallback_leaves += int((~valid_hess_mask).sum())
            agg_val = np.where(
                valid_hess_mask,
                hess_numerator / np.where(valid_hess_mask, agg_w, 1.0),
                sample_weighted_val,
            )
        else:
            agg_val = sample_weighted_val

        # Guard against any non-finite values
        agg_val = np.where(np.isfinite(agg_val), agg_val, base_leaf_val)

        aggregated_shared_trees.append(
            update_tree_leaves(base_tree, agg_val, agg_w, agg_c)
        )

    # 2. Collect and weight newly grown residual trees from each client (t >= num_base_trees)
    residual_trees_raw = []
    for m_idx, p_client in enumerate(parsed_clients):
        client_new_trees = p_client["trees"][num_base_trees:]
        for r_tree in client_new_trees:
            r_val = np.asarray(r_tree["leaf_value"], dtype=np.float64)
            r_val = np.where(np.isfinite(r_val), r_val, 0.0)
            scaled_val = gamma[m_idx] * r_val
            scaled_w = (
                gamma[m_idx] * np.where(np.isfinite(r_tree["leaf_weight"]), r_tree["leaf_weight"], 0.0)
                if r_tree["leaf_weight"] is not None
                else None
            )
            residual_trees_raw.append((r_tree, scaled_val, scaled_w))

    best_booster = None
    best_candidate_trees: List[Dict[str, Any]] = []
    best_score = -1.0
    best_beta_shared = float(beta_shared_fixed) if beta_shared_fixed is not None else 1.0
    best_alpha_res = float(alpha_res_fixed) if alpha_res_fixed is not None else (1.0 if residual_trees_raw else 0.0)

    # 3. Hyperparameter selection on tuning validation split ONLY (if provided and not fixed)
    if (
        df_val is not None
        and len(df_val) > 0
        and beta_shared_fixed is None
        and alpha_res_fixed is None
    ):
        beta_candidates = [0.10, 0.25, 0.50, 1.0]
        alpha_candidates = [0.02, 0.05, 0.10, 0.25, 0.50, 1.0] if residual_trees_raw else [0.0]

        for beta_shared in beta_candidates:
            blended_shared = []
            for t_idx in range(num_base_trees):
                base_tree = base_parsed["trees"][t_idx]
                refit_tree = aggregated_shared_trees[t_idx]
                v_blend = (
                    (1.0 - beta_shared) * base_tree["leaf_value"]
                    + beta_shared * refit_tree["leaf_value"]
                )
                blended_shared.append(
                    update_tree_leaves(
                        base_tree,
                        v_blend,
                        refit_tree["leaf_weight"],
                        refit_tree["leaf_count"],
                    )
                )

            for alpha_res in alpha_candidates:
                candidate_trees = list(blended_shared)
                if alpha_res > 0 and residual_trees_raw:
                    for r_tree, scaled_val, scaled_w in residual_trees_raw:
                        candidate_trees.append(
                            update_tree_leaves(
                                r_tree,
                                alpha_res * scaled_val,
                                scaled_w,
                                r_tree["leaf_count"],
                            )
                        )

                cand_booster, _ = assemble_lgbm_booster(
                    base_parsed["header_lines"],
                    candidate_trees,
                    base_parsed["footer_block"],
                )
                val_m, _ = evaluate_booster(
                    cand_booster,
                    df_val,
                    th_strict=THRESHOLD_STRICT_01_FPR,
                    th_std=THRESHOLD_STANDARD_10_FPR,
                )
                score = (
                    0.55 * val_m["pr_auc"]
                    + 0.25 * val_m["at_01_fpr"]["recall"]
                    + 0.20 * val_m["at_01_fpr"]["precision"]
                )
                if score > best_score:
                    best_score = score
                    best_booster = cand_booster
                    best_candidate_trees = candidate_trees
                    best_alpha_res = alpha_res
                    best_beta_shared = beta_shared
    else:
        blended_shared = []
        for t_idx in range(num_base_trees):
            base_tree = base_parsed["trees"][t_idx]
            refit_tree = aggregated_shared_trees[t_idx]
            v_blend = (
                (1.0 - best_beta_shared) * base_tree["leaf_value"]
                + best_beta_shared * refit_tree["leaf_value"]
            )
            blended_shared.append(
                update_tree_leaves(
                    base_tree,
                    v_blend,
                    refit_tree["leaf_weight"],
                    refit_tree["leaf_count"],
                )
            )
        candidate_trees = list(blended_shared)
        if best_alpha_res > 0 and residual_trees_raw:
            for r_tree, scaled_val, scaled_w in residual_trees_raw:
                candidate_trees.append(
                    update_tree_leaves(
                        r_tree,
                        best_alpha_res * scaled_val,
                        scaled_w,
                        r_tree["leaf_count"],
                    )
                )
        best_candidate_trees = candidate_trees
        best_booster, _ = assemble_lgbm_booster(
            base_parsed["header_lines"],
            candidate_trees,
            base_parsed["footer_block"],
        )

    # 4. Phase 13 (Task 1): Tree-budget management & pruning on df_tune_val ONLY
    pruned_trees, kept_indices, pruned_indices, pruning_meta = prune_candidate_trees(
        header_lines=base_parsed["header_lines"],
        candidate_trees=best_candidate_trees,
        footer_block=base_parsed["footer_block"],
        max_total_trees=max_total_trees,
        protected_base_trees=protected_base_trees,
        pruning_strategy=pruning_strategy,
        df_tune_val=df_val,
    )
    if pruning_meta["pruning_applied"]:
        best_booster, _ = assemble_lgbm_booster(
            base_parsed["header_lines"],
            pruned_trees,
            base_parsed["footer_block"],
        )

    # 5. Verify shared tree topology integrity (protected baseline trees + retained shared trees)
    n_protect_check = (
        num_base_trees
        if not pruning_meta["pruning_applied"]
        else min(int(protected_base_trees), num_base_trees)
    )
    topo_ok, topo_mismatches = verify_shared_tree_topology(
        base_booster, best_booster, num_shared_trees=n_protect_check
    )
    if topo_ok and pruning_meta["pruning_applied"]:
        # Also verify every retained shared tree matches its source tree topology in base_booster
        final_parsed = parse_lgbm_model_string(best_booster.model_to_string())
        for new_pos, orig_idx in enumerate(kept_indices):
            if orig_idx < num_base_trees:
                ref_sig = extract_tree_topology_signature(base_parsed["trees"][orig_idx])
                cand_sig = extract_tree_topology_signature(final_parsed["trees"][new_pos])
                if ref_sig != cand_sig:
                    topo_ok = False
                    topo_mismatches.append(
                        f"Retained shared tree {orig_idx} (at pos {new_pos}) topology mismatch."
                    )

    if not topo_ok:
        raise RuntimeError(f"Shared tree topology integrity check failed: {topo_mismatches}")

    elapsed = time.perf_counter() - t0
    agg_meta = {
        "leaf_aggregation_mode": leaf_aggregation_mode,
        "client_count": len(client_boosters),
        "normalized_client_weights": [round(float(g), 6) for g in gamma],
        "base_trees_count": num_base_trees,
        "residual_trees_collected": len(residual_trees_raw),
        "pre_prune_trees_count": pruning_meta["pre_prune_trees_count"],
        "trees_pruned_count": pruning_meta["trees_pruned_count"],
        "final_trees_count": int(best_booster.num_trees()),
        "max_total_trees": pruning_meta["max_total_trees"],
        "protected_base_trees": pruning_meta["protected_base_trees"],
        "pruning_strategy": pruning_meta["pruning_strategy"],
        "pruning_applied": pruning_meta["pruning_applied"],
        "kept_tree_indices": kept_indices,
        "pruned_tree_indices": pruned_indices,
        "post_prune_scale_factor": pruning_meta["post_prune_scale_factor"],
        "selected_shared_leaf_step": float(best_beta_shared),
        "selected_residual_tree_scale": float(best_alpha_res),
        "zero_hessian_fallback_leaves": int(zero_hessian_fallback_leaves),
        "shared_topology_verified": bool(topo_ok),
        "aggregation_time_sec": round(elapsed, 4),
    }
    return best_booster, agg_meta


def split_validation_tune_and_gate(df_val: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the temporal validation dataset into two strictly disjoint subsets:
    1. df_tune_val: Earlier validation steps (550 < step <= 600), used ONLY to select
       aggregation hyperparameters (beta_shared, alpha_res).
    2. df_gate_val: Later validation steps (600 < step <= 650), used ONLY for
       threshold calibration (strict_01_fpr, standard_10_fpr) and the promotion gate.
    Eliminates validation-set selection bias while keeping the final test set (step > 650)
    100% untouched.
    """
    if "step" in df_val.columns:
        tune_mask = df_val["step"] <= 600
        gate_mask = df_val["step"] > 600
        if tune_mask.sum() >= 20 and gate_mask.sum() >= 20:
            return (
                df_val[tune_mask].copy().reset_index(drop=True),
                df_val[gate_mask].copy().reset_index(drop=True),
            )
    mid = max(1, len(df_val) // 2)
    return (
        df_val.iloc[:mid].copy().reset_index(drop=True),
        df_val.iloc[mid:].copy().reset_index(drop=True),
    )


class LightGBMHybridFedStrategy(fl.server.strategy.Strategy):
    """
    Phase 6: Custom Flower Strategy for APP LightGBM Federated Learning.
    Coordinates client training, performs FedGBDT-Hybrid aggregation, runs the
    disjoint validation gate, and versions accepted models in APPModelRegistry.
    """

    def __init__(
        self,
        registry: APPModelRegistry,
        df_global_val: pd.DataFrame,
        df_gate_val: Optional[pd.DataFrame] = None,
        min_fit_clients: int = FL_MIN_CLIENTS,
        min_available_clients: int = FL_MIN_CLIENTS,
        local_trees_per_round: int = FL_LOCAL_TREES_PER_ROUND,
        leaf_refit_decay: float = FL_LEAF_REFIT_DECAY,
        starting_version: Optional[str] = None,
        leaf_aggregation_mode: str = "hessian",
        version_prefix: str = "APP_FL_v",
        max_total_trees: Optional[int] = FL_MAX_TOTAL_TREES,
        protected_base_trees: int = FL_PROTECTED_BASE_TREES,
        pruning_strategy: str = FL_TREE_PRUNING_STRATEGY,
        dp_mode: str = FL_DP_MODE,
        dp_adjacency: str = FL_DP_ADJACENCY,
        dp_clip_norm: float = FL_DP_CLIP_NORM,
        dp_hessian_clip_norm: float = FL_DP_HESSIAN_CLIP_NORM,
        dp_noise_multiplier: float = FL_DP_NOISE_MULTIPLIER,
        dp_delta: float = FL_DP_DELTA,
        dp_max_epsilon: float = FL_DP_MAX_EPSILON,
        dp_pos_weight: float = FL_DP_POS_WEIGHT,
        dp_step_size: float = FL_DP_STEP_SIZE,
        dp_l2_reg: float = FL_DP_L2_REG,
        dp_accountant: Optional[RDPPrivacyAccountant] = None,
        dp_state_path: Optional[str] = None,
        session_id: Optional[str] = None,
    ):
        super().__init__()
        self.session_id: str = (
            session_id
            or f"fl_sess_{uuid.uuid4().hex[:12]}_{int(datetime.now(timezone.utc).timestamp())}"
        )
        self.registry = registry
        if df_gate_val is not None:
            self.df_tune_val = df_global_val
            self.df_gate_val = df_gate_val
        else:
            self.df_tune_val, self.df_gate_val = split_validation_tune_and_gate(df_global_val)
        self.df_global_val = df_global_val
        self.min_fit_clients = min_fit_clients
        self.min_available_clients = min_available_clients
        self.dp_mode = dp_mode
        self.dp_adjacency = dp_adjacency
        self.dp_clip_norm = float(dp_clip_norm)
        self.dp_hessian_clip_norm = float(dp_hessian_clip_norm)
        self.dp_noise_multiplier = float(dp_noise_multiplier)
        self.dp_delta = float(dp_delta)
        self.dp_max_epsilon = float(dp_max_epsilon)
        self.dp_pos_weight = float(dp_pos_weight)
        self.dp_step_size = float(dp_step_size)
        self.dp_l2_reg = float(dp_l2_reg)

        if self.dp_mode in ("record_level", "client_level"):
            # Strict DP mode disables residual tree generation
            self.local_trees_per_round = 0
            if self.dp_mode == "client_level":
                self.leaf_aggregation_mode = "sample"
            else:
                self.leaf_aggregation_mode = leaf_aggregation_mode
        else:
            self.local_trees_per_round = local_trees_per_round
            self.leaf_aggregation_mode = leaf_aggregation_mode

        self.leaf_refit_decay = leaf_refit_decay
        self.version_prefix = version_prefix
        self.max_total_trees = max_total_trees
        self.protected_base_trees = protected_base_trees
        self.pruning_strategy = pruning_strategy

        self.active_booster, active_meta = self.registry.load_booster(starting_version)
        self.active_version: str = active_meta.get("model_version", starting_version or "APP_B_v1")
        self.initial_prior_version: str = self.active_version
        self.round_history: List[Dict[str, Any]] = []

        if dp_accountant is not None:
            self.dp_accountant = dp_accountant
            if hasattr(self.dp_accountant, "session_id") and not getattr(self.dp_accountant, "session_id", None):
                self.dp_accountant.session_id = self.session_id
        else:
            resolved_dp_state_path = (
                dp_state_path
                if dp_state_path is not None
                else (
                    os.path.join(self.registry.models_root, "dp_accountant_state.json")
                    if self.dp_mode in ("record_level", "client_level")
                    else None
                )
            )
            self.dp_accountant = RDPPrivacyAccountant(
                dp_mode=self.dp_mode,
                adjacency=self.dp_adjacency,
                delta=self.dp_delta,
                max_epsilon=self.dp_max_epsilon,
                default_noise_multiplier=self.dp_noise_multiplier,
                default_clip_norm_g=self.dp_clip_norm,
                default_clip_norm_h=self.dp_hessian_clip_norm,
                state_path=resolved_dp_state_path,
                prior_model_version="APP_B_v1",
                session_id=self.session_id,
                privacy_reference_version="APP_B_v1",
            )

        logger.info(
            f"Resolved parent model version for federated training: {self.active_version} "
            f"(dp_mode={self.dp_mode})"
        )

    def initialize_parameters(self, client_manager: ClientManager) -> Optional[Parameters]:
        logger.info(f"Initializing Flower global parameters from version {self.active_version}")
        return ndarrays_to_parameters(booster_to_ndarray(self.active_booster))

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> List[Tuple[ClientProxy, FitIns]]:
        sample_size = max(self.min_fit_clients, client_manager.num_available())
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_available_clients,
        )

        # Pre-check and pre-commit privacy budget BEFORE dispatching FitIns to clients
        if self.dp_mode in ("record_level", "client_level"):
            r_id = f"{self.session_id}_r{int(server_round)}"
            self.dp_accountant.precommit_round(
                server_round=server_round,
                num_trees=int(self.active_booster.num_trees()),
                noise_multiplier=self.dp_noise_multiplier,
                clip_norm_g=self.dp_clip_norm,
                clip_norm_h=self.dp_hessian_clip_norm,
                participating_clients=len(clients),
                session_id=self.session_id,
                round_id=r_id,
                parent_model_version=self.active_version,
                privacy_reference_version="APP_B_v1",
            )

        config: Dict[str, Scalar] = {
            "server_round": int(server_round),
            "local_trees_per_round": int(self.local_trees_per_round),
            "leaf_refit_decay": float(self.leaf_refit_decay),
            "dp_mode": str(self.dp_mode),
            "dp_adjacency": str(self.dp_adjacency),
            "dp_clip_norm": float(self.dp_clip_norm),
            "dp_hessian_clip_norm": float(self.dp_hessian_clip_norm),
            "dp_noise_multiplier": float(self.dp_noise_multiplier),
            "dp_pos_weight": float(self.dp_pos_weight),
            "dp_step_size": float(self.dp_step_size),
            "dp_l2_reg": float(self.dp_l2_reg),
        }
        fit_ins = FitIns(parameters, config)
        return [(client, fit_ins) for client in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            logger.warning(f"Round {server_round}: No client fit results received.")
            return None, {}

        # Ensure round is pre-committed in accountant if aggregate_fit was invoked directly
        if self.dp_mode in ("record_level", "client_level"):
            r_id = f"{self.session_id}_r{int(server_round)}"
            already_precommitted = any(
                isinstance(e, dict)
                and e.get("round_id") == r_id
                and e.get("status") == "dispatched_private_data_accessed"
                for e in self.dp_accountant.round_ledger
            )
            if not already_precommitted:
                self.dp_accountant.precommit_round(
                    server_round=server_round,
                    num_trees=int(self.active_booster.num_trees()),
                    noise_multiplier=self.dp_noise_multiplier,
                    clip_norm_g=self.dp_clip_norm,
                    clip_norm_h=self.dp_hessian_clip_norm,
                    participating_clients=len(results),
                    session_id=self.session_id,
                    round_id=r_id,
                    parent_model_version=self.active_version,
                    privacy_reference_version="APP_B_v1",
                )

        client_boosters: List[lgb.Booster] = []
        client_weights: List[float] = []
        client_summaries: List[Dict[str, Any]] = []
        total_samples = 0
        total_positives = 0
        total_comm_bytes = 0
        expected_base_trees = int(self.active_booster.num_trees())

        ordered_results = sorted(
            results,
            key=lambda pair: (
                str(getattr(pair[0], "cid", "")),
                str(pair[1].metrics.get("site_id", "")),
            ),
        )
        for _, fit_res in ordered_results:
            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            booster_m = ndarray_to_booster(ndarrays)

            if self.dp_mode in ("record_level", "client_level"):
                # Enforce strict server-side verification of client DP payload sanitization
                if int(booster_m.num_trees()) != expected_base_trees:
                    raise RuntimeError(
                        f"DP payload violation: client returned {booster_m.num_trees()} trees, "
                        f"expected fixed topology of {expected_base_trees} trees."
                    )
                if int(fit_res.num_examples) != 1:
                    raise RuntimeError(
                        f"DP payload violation: client returned private num_examples={fit_res.num_examples} != 1."
                    )
                if int(fit_res.metrics.get("train_positives", 0)) != 0 or int(fit_res.metrics.get("train_samples", 0)) != 0:
                    raise RuntimeError(
                        "DP payload violation: client returned non-zero private sample/positive counts in FitRes.metrics."
                    )
                parsed_m = parse_lgbm_model_string(booster_m.model_to_string())
                for t_idx, c_tree in enumerate(parsed_m["trees"]):
                    if c_tree["leaf_count"] is not None and np.any(np.asarray(c_tree["leaf_count"]) != 0):
                        raise RuntimeError(
                            f"DP payload violation: client tree {t_idx} contains non-zero private leaf_count!"
                        )

            client_boosters.append(booster_m)
            client_weights.append(1.0 if self.dp_mode in ("record_level", "client_level") else float(fit_res.num_examples))
            total_samples += 0 if self.dp_mode in ("record_level", "client_level") else int(fit_res.num_examples)
            pos_m = 0 if self.dp_mode in ("record_level", "client_level") else int(fit_res.metrics.get("train_positives", 0))
            total_positives += pos_m
            comm_b = int(fit_res.metrics.get("payload_bytes", len(ndarrays[0].tobytes())))
            total_comm_bytes += comm_b
            client_summaries.append(dict(fit_res.metrics))

        # 1. Aggregate client updates using df_tune_val ONLY for (beta_shared, alpha_res) selection and pruning
        candidate_booster, agg_meta = aggregate_boosters_hybrid(
            base_booster=self.active_booster,
            client_boosters=client_boosters,
            client_weights=client_weights,
            df_val=self.df_tune_val,
            leaf_aggregation_mode=self.leaf_aggregation_mode,
            max_total_trees=self.max_total_trees,
            protected_base_trees=self.protected_base_trees,
            pruning_strategy=self.pruning_strategy,
        )

        # 2. Validate candidate & calibrate thresholds on disjoint df_gate_val ONLY
        passed, val_report = validate_candidate_global_model(
            candidate_booster=candidate_booster,
            reference_booster=self.active_booster,
            df_val=self.df_gate_val,
        )

        candidate_version = self.registry.get_next_available_version(prefix=self.version_prefix)
        cand_val_m = val_report["candidate_val_metrics"]
        cand_thresholds = val_report["candidate_thresholds"]
        model_size_bytes = len(candidate_booster.model_to_string().encode("utf-8"))

        # 3. Finalize privacy accounting for this round (expenditure stands regardless of gate pass/fail)
        r_id = f"{self.session_id}_r{int(server_round)}"
        dp_round_entry = self.dp_accountant.finalize_round(
            server_round=server_round,
            candidate_version=candidate_version,
            accepted=passed,
            status="completed",
            session_id=self.session_id,
            round_id=r_id,
        )
        dp_summary = self.dp_accountant.get_detailed_accounting()
        if self.dp_mode in ("record_level", "client_level"):
            dp_metadata_for_registry: Dict[str, Any] = {
                **dp_summary,
                "session_id": self.session_id,
                "round_id": r_id,
                "privacy_reference_version": "APP_B_v1",
                "round_accounting": dp_round_entry,
            }
            training_method_str = (
                f"FedGBDT-DP-{self.dp_mode} "
                f"(Fixed-Topology {self.dp_adjacency} Adjacency, sigma={self.dp_noise_multiplier})"
            )
        else:
            dp_metadata_for_registry = {
                "dp_enabled": False,
                "dp_mode": "off",
            }
            training_method_str = "FedGBDT-Hybrid (Hessian Leaf Refit + Weighted Residual Trees)"

        # Structured server validation gate report bound to candidate_version
        vg_report = dict(val_report)
        vg_report["candidate_version"] = candidate_version

        flat_eval_metrics = {
            "validation_gate": vg_report,
            "pr_auc_delta": float(val_report.get("pr_auc_delta", 0.0)),
            "recall_01_delta": float(val_report.get("recall_01_delta", 0.0)),
            "val_roc_auc": cand_val_m["roc_auc"],
            "val_pr_auc": cand_val_m["pr_auc"],
            "val_recall_at_01_fpr": cand_val_m["at_01_fpr"]["recall"],
            "val_precision_at_01_fpr": cand_val_m["at_01_fpr"]["precision"],
            "val_fpr_at_01": cand_val_m["at_01_fpr"]["fpr"],
            "val_f1_at_01_fpr": cand_val_m["at_01_fpr"]["f1"],
            "val_recall_at_10_fpr": cand_val_m["at_10_fpr"]["recall"],
            "val_precision_at_10_fpr": cand_val_m["at_10_fpr"]["precision"],
            "total_communication_bytes": total_comm_bytes,
            "model_size_bytes": model_size_bytes,
            "tune_val_rows": int(len(self.df_tune_val)),
            "gate_val_rows": int(len(self.df_gate_val)),
            "aggregation_details": agg_meta,
            "client_metrics": client_summaries,
            "dp_accounting": dp_metadata_for_registry,
        }

        if passed:
            self.registry.register_federated_model(
                version=candidate_version,
                booster=candidate_booster,
                training_round=server_round,
                client_count=len(results),
                training_sample_count=total_samples,
                positive_sample_count=total_positives,
                evaluation_metrics=flat_eval_metrics,
                parent_model_version=self.active_version,
                promotion_status=ModelPromotionStatus.VALIDATED,
                thresholds=cand_thresholds,
                training_method=training_method_str,
                dp_metadata=dp_metadata_for_registry,
            )
            self.active_booster = candidate_booster
            self.active_version = candidate_version
        else:
            self.registry.register_federated_model(
                version=candidate_version,
                booster=candidate_booster,
                training_round=server_round,
                client_count=len(results),
                training_sample_count=total_samples,
                positive_sample_count=total_positives,
                evaluation_metrics=flat_eval_metrics,
                parent_model_version=self.active_version,
                promotion_status=ModelPromotionStatus.REJECTED,
                thresholds=cand_thresholds,
                training_method=training_method_str,
                dp_metadata=dp_metadata_for_registry,
            )
            logger.warning(
                f"Round {server_round}: Candidate {candidate_version} rejected! "
                f"Keeping {self.active_version} active."
            )

        round_record = {
            "server_round": server_round,
            "candidate_version": candidate_version,
            "accepted": passed,
            "active_version_after_round": self.active_version,
            "client_count": len(results),
            "total_train_samples": total_samples,
            "total_train_positives": total_positives,
            "total_communication_bytes": total_comm_bytes,
            "model_size_bytes": model_size_bytes,
            "validation_report": val_report,
            "aggregation_meta": agg_meta,
            "client_summaries": client_summaries,
            "dp_accounting": dp_metadata_for_registry,
        }
        self.round_history.append(round_record)

        out_params = ndarrays_to_parameters(booster_to_ndarray(self.active_booster))
        out_metrics: Dict[str, Scalar] = {
            "accepted": bool(passed),
            "active_version": str(self.active_version),
            "val_pr_auc": float(cand_val_m["pr_auc"]),
            "val_roc_auc": float(cand_val_m["roc_auc"]),
            "val_recall_01_fpr": float(cand_val_m["at_01_fpr"]["recall"]),
            "total_comm_bytes": int(total_comm_bytes),
            "dp_mode": str(self.dp_mode),
            "dp_cumulative_epsilon": float(dp_summary.get("cumulative_epsilon", 0.0)),
        }
        return out_params, out_metrics

    def configure_evaluate(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> List[Tuple[ClientProxy, EvaluateIns]]:
        sample_size = max(self.min_fit_clients, client_manager.num_available())
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_available_clients,
        )
        eval_ins = EvaluateIns(
            parameters,
            {
                "server_round": int(server_round),
                "dp_mode": str(self.dp_mode),
            },
        )
        return [(client, eval_ins) for client in clients]


    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        if not results:
            return None, {}

        total_examples = sum(r.num_examples for _, r in results)
        weighted_loss = sum(r.num_examples * r.loss for _, r in results) / max(1, total_examples)
        weighted_pr_auc = (
            sum(r.num_examples * float(r.metrics.get("val_pr_auc", 0.0)) for _, r in results)
            / max(1, total_examples)
        )
        return float(weighted_loss), {"federated_val_pr_auc": float(weighted_pr_auc)}

    def evaluate(
        self,
        server_round: int,
        parameters: Parameters,
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        booster = ndarray_to_booster(parameters_to_ndarrays(parameters))
        val_m, _ = evaluate_booster(booster, self.df_gate_val)
        loss = float(1.0 - val_m["pr_auc"])
        return loss, {
            "global_val_pr_auc": float(val_m["pr_auc"]),
            "global_val_roc_auc": float(val_m["roc_auc"]),
            "global_val_recall_01_fpr": float(val_m["at_01_fpr"]["recall"]),
        }
