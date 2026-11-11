import math
import time
from typing import Any, Dict, List, Optional, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd

from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.model_manager import (
    assemble_lgbm_booster,
    parse_lgbm_model_string,
    update_tree_leaves,
)
from app_fl.client.validation import (
    align_and_validate_features,
    evaluate_booster,
    validate_labels,
)
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    BASELINE_LGBM_PARAMS,
    FL_DP_ADJACENCY,
    FL_DP_CLIP_NORM,
    FL_DP_HESSIAN_CLIP_NORM,
    FL_DP_L2_REG,
    FL_DP_MODE,
    FL_DP_NOISE_MULTIPLIER,
    FL_DP_POS_WEIGHT,
    FL_DP_STEP_SIZE,
    FL_LEAF_REFIT_DECAY,
    FL_LOCAL_TREES_PER_ROUND,
    FL_TRIGGER_MIN_LABELS,
)
from app_fl.common.logging import get_fl_logger

logger = get_fl_logger("LocalTrainer")



def refit_booster_leaves_newton(
    booster: lgb.Booster,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    scale_pos_weight: float = 1.0,
    step_size: float = 0.08,
    l2_reg: float = 50.0,
) -> lgb.Booster:
    """
    Performs sequential coordinate-descent class-balanced Newton-Raphson leaf value
    updates across the shared trees of a LightGBM Booster using local gradients and Hessians:
        g_i = w_i * (p_i - y_i)
        h_i = w_i * p_i * (1 - p_i)
        delta_v_{t, l} = - step_size * sum(g_i) / (sum(h_i) + l2_reg)
    After updating tree t, raw_scores are updated by delta_v_{t, l_i} before computing
    gradients and Hessians for tree t+1, ensuring additive GBDT consistency.
    Leaves with zero local samples or zero Hessian receive delta_v = 0.0 and leaf_weight = 0.0.
    """
    parsed = parse_lgbm_model_string(booster.model_to_string())
    if len(X_train) == 0 or len(y_train) == 0:
        empty_trees = []
        for tree in parsed["trees"]:
            old_v = tree["leaf_value"].copy()
            zeros_w = np.zeros_like(old_v, dtype=np.float64)
            zeros_c = np.zeros(len(old_v), dtype=np.int64)
            empty_trees.append(update_tree_leaves(tree, old_v, zeros_w, zeros_c))
        refitted_empty, _ = assemble_lgbm_booster(
            parsed["header_lines"], empty_trees, parsed["footer_block"]
        )
        return refitted_empty

    raw_scores = np.asarray(booster.predict(X_train, raw_score=True), dtype=np.float64)
    leaf_matrix = np.asarray(booster.predict(X_train, pred_leaf=True), dtype=np.int32)
    if leaf_matrix.ndim == 1:
        leaf_matrix = leaf_matrix[:, None]

    safe_spw = float(scale_pos_weight) if (np.isfinite(scale_pos_weight) and scale_pos_weight > 0) else 1.0
    sample_weights = np.where(y_train == 1, safe_spw, 1.0)

    updated_trees = []
    for t_idx, tree in enumerate(parsed["trees"]):
        old_v = tree["leaf_value"].copy()
        num_leaves = len(old_v)
        leaves_t = leaf_matrix[:, t_idx]

        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -30.0, 30.0)))
        grads = sample_weights * (probs - y_train)
        hess = sample_weights * probs * (1.0 - probs)

        grad_sum = np.bincount(leaves_t, weights=grads, minlength=num_leaves).astype(np.float64)
        hess_sum = np.bincount(leaves_t, weights=hess, minlength=num_leaves).astype(np.float64)
        count_sum = np.bincount(leaves_t, minlength=num_leaves).astype(np.int64)

        active_mask = (count_sum > 0) & (hess_sum > 1e-12)
        delta_v = np.zeros(num_leaves, dtype=np.float64)
        delta_v[active_mask] = -step_size * (
            grad_sum[active_mask] / (hess_sum[active_mask] + l2_reg)
        )
        delta_v = np.clip(delta_v, -1.5, 1.5)
        new_v = old_v + delta_v

        # Sequentially update additive raw_scores before proceeding to tree t+1
        raw_scores = raw_scores + delta_v[leaves_t]

        updated_trees.append(
            update_tree_leaves(
                tree,
                new_leaf_value=new_v,
                new_leaf_weight=np.where(active_mask, hess_sum, 0.0),
                new_leaf_count=count_sum,
            )
        )

    refitted_booster, _ = assemble_lgbm_booster(
        parsed["header_lines"],
        updated_trees,
        parsed["footer_block"],
    )
    return refitted_booster


def compute_bounded_record_statistics(
    booster: lgb.Booster,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    clip_norm_g: float = FL_DP_CLIP_NORM,
    clip_norm_h: float = FL_DP_HESSIAN_CLIP_NORM,
    dp_pos_weight: float = FL_DP_POS_WEIGHT,
    adjacency: str = FL_DP_ADJACENCY,
) -> Dict[str, Any]:
    """
    Computes bounded per-record gradient and Hessian sufficient statistics simultaneously
    at the frozen incoming global model margins z_i^(0) = f_global(x_i), and verifies
    the Orthogonal Leaf-Routing Sensitivity Bound:
      - Every record i routes to at most 1 leaf coordinate per tree t in {0, ..., T-1}.
      - |g_bar_i| <= C_g and 0 <= h_bar_i <= C_h.
      - Stacked vector L2 sensitivity under Add/Remove adjacency:
            Delta_2(G) = C_g * sqrt(T),   Delta_2(H) = C_h * sqrt(T)
        (and 2x under Replacement adjacency).
    """
    if clip_norm_g <= 0.0 or clip_norm_h <= 0.0:
        raise ValueError(f"clip_norm_g ({clip_norm_g}) and clip_norm_h ({clip_norm_h}) must be > 0.")
    if adjacency not in ("add_remove", "replacement"):
        raise ValueError(f"Invalid adjacency '{adjacency}'.")

    parsed = parse_lgbm_model_string(booster.model_to_string())
    trees = parsed["trees"]
    num_trees = len(trees)
    if num_trees == 0:
        raise ValueError("Incoming booster has 0 trees.")

    leaf_counts_per_tree = [len(t["leaf_value"]) for t in trees]
    total_leaves = int(sum(leaf_counts_per_tree))
    sens_scale = 1.0 if adjacency == "add_remove" else 2.0
    delta_2_g = float(sens_scale * clip_norm_g * math.sqrt(num_trees))
    delta_2_h = float(sens_scale * clip_norm_h * math.sqrt(num_trees))

    if len(X_train) == 0 or len(y_train) == 0:
        return {
            "parsed": parsed,
            "num_trees": num_trees,
            "leaf_counts_per_tree": leaf_counts_per_tree,
            "total_leaves": total_leaves,
            "stacked_G": np.zeros(total_leaves, dtype=np.float64),
            "stacked_H": np.zeros(total_leaves, dtype=np.float64),
            "delta_2_g": delta_2_g,
            "delta_2_h": delta_2_h,
            "max_record_grad_l2": 0.0,
            "max_record_hess_l2": 0.0,
            "orthogonal_routing_verified": True,
        }

    # Simultaneous evaluation at frozen incoming global model margins z_i^(0)
    X_aligned = align_and_validate_features(X_train)
    raw_scores = np.asarray(booster.predict(X_aligned, raw_score=True), dtype=np.float64)
    leaf_matrix = np.asarray(booster.predict(X_aligned, pred_leaf=True), dtype=np.int32)

    if leaf_matrix.ndim == 1:
        leaf_matrix = leaf_matrix[:, None]

    if leaf_matrix.shape != (len(X_train), num_trees):
        raise RuntimeError(
            f"Unexpected leaf_matrix shape {leaf_matrix.shape}; expected {(len(X_train), num_trees)}."
        )

    # Public data-independent class weighting
    pub_w = float(dp_pos_weight) if (np.isfinite(dp_pos_weight) and dp_pos_weight > 0.0) else 1.0
    record_weights = np.where(y_train == 1, pub_w, 1.0)

    probs = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -30.0, 30.0)))
    raw_grads = record_weights * (probs - y_train)
    raw_hess = record_weights * probs * (1.0 - probs)

    clipped_grads = np.clip(raw_grads, -float(clip_norm_g), float(clip_norm_g))
    clipped_hess = np.clip(raw_hess, 0.0, float(clip_norm_h))

    # Mathematical verification of per-record stacked L2 norms and orthogonal leaf routing
    max_abs_g = float(np.max(np.abs(clipped_grads)))
    max_abs_h = float(np.max(clipped_hess))
    max_record_grad_l2 = float(max_abs_g * math.sqrt(num_trees))
    max_record_hess_l2 = float(max_abs_h * math.sqrt(num_trees))

    if max_record_grad_l2 > clip_norm_g * math.sqrt(num_trees) + 1e-9:
        raise RuntimeError("Per-record stacked gradient L2 bound violated!")
    if max_record_hess_l2 > clip_norm_h * math.sqrt(num_trees) + 1e-9:
        raise RuntimeError("Per-record stacked Hessian L2 bound violated!")

    grad_slices: List[np.ndarray] = []
    hess_slices: List[np.ndarray] = []
    for t_idx, num_leaves in enumerate(leaf_counts_per_tree):
        leaves_t = leaf_matrix[:, t_idx]
        if np.any((leaves_t < 0) | (leaves_t >= num_leaves)):
            raise RuntimeError(f"Tree {t_idx} leaf routing index out of bounds [0, {num_leaves}).")
        g_sum_t = np.bincount(leaves_t, weights=clipped_grads, minlength=num_leaves).astype(np.float64)
        h_sum_t = np.bincount(leaves_t, weights=clipped_hess, minlength=num_leaves).astype(np.float64)
        grad_slices.append(g_sum_t)
        hess_slices.append(h_sum_t)

    stacked_G = np.concatenate(grad_slices, axis=0)
    stacked_H = np.concatenate(hess_slices, axis=0)

    return {
        "parsed": parsed,
        "num_trees": num_trees,
        "leaf_counts_per_tree": leaf_counts_per_tree,
        "total_leaves": total_leaves,
        "stacked_G": stacked_G,
        "stacked_H": stacked_H,
        "delta_2_g": delta_2_g,
        "delta_2_h": delta_2_h,
        "max_record_grad_l2": max_record_grad_l2,
        "max_record_hess_l2": max_record_hess_l2,
        "orthogonal_routing_verified": True,
    }


def refit_booster_leaves_dp_record_level(
    booster: lgb.Booster,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    clip_norm_g: float = FL_DP_CLIP_NORM,
    clip_norm_h: float = FL_DP_HESSIAN_CLIP_NORM,
    noise_multiplier: float = FL_DP_NOISE_MULTIPLIER,
    dp_pos_weight: float = FL_DP_POS_WEIGHT,
    step_size: float = FL_DP_STEP_SIZE,
    l2_reg: float = FL_DP_L2_REG,
    adjacency: str = FL_DP_ADJACENCY,
    random_seed: Optional[int] = None,
) -> Tuple[lgb.Booster, Dict[str, Any]]:
    """
    Fixed-Topology Record-Level Differentially Private Leaf Refitting (Approach A).

    Mathematical Guarantees:
    1. Evaluates per-record derivatives (g_i, h_i) simultaneously once at frozen global margins.
    2. Clips per-record gradient to [-C_g, C_g] and Hessian to [0, C_h] using public weight.
    3. Stacked leaf-sum vectors G and H have exact global L2 sensitivity:
           Delta_2(G) = C_g * sqrt(T),   Delta_2(H) = C_h * sqrt(T)
       (scaled by 2.0 if adjacency == 'replacement').
    4. Two-release Gaussian mechanism with sigma_G = sigma * sqrt(2) and sigma_H = sigma * sqrt(2):
           G_tilde = G + N(0, sigma_G^2 * Delta_2(G)^2 * I)
           H_tilde_raw = H + N(0, sigma_H^2 * Delta_2(H)^2 * I)
    5. Deterministic post-processing:
           H_tilde = max(0.0, H_tilde_raw)
           v_tilde_{t,l} = v_{t,l}^(0) + clip(-(step_size / T) * G_tilde_{t,l} / (H_tilde_{t,l} + l2_reg), -1.5, 1.5)
    6. Complete suppression of private sample counts (leaf_count = 0) and verbatim preservation
       of incoming global header_lines and footer_block.
    """
    if noise_multiplier <= 0.0:
        raise ValueError(f"noise_multiplier must be > 0 in record_level DP mode, got {noise_multiplier}")

    stats = compute_bounded_record_statistics(
        booster=booster,
        X_train=X_train,
        y_train=y_train,
        clip_norm_g=clip_norm_g,
        clip_norm_h=clip_norm_h,
        dp_pos_weight=dp_pos_weight,
        adjacency=adjacency,
    )
    parsed = stats["parsed"]
    num_trees = stats["num_trees"]
    leaf_counts = stats["leaf_counts_per_tree"]
    stacked_G = stats["stacked_G"]
    stacked_H = stats["stacked_H"]
    delta_2_g = stats["delta_2_g"]
    delta_2_h = stats["delta_2_h"]

    # Two-release Gaussian noise calibration: sigma_G = sigma * sqrt(2), sigma_H = sigma * sqrt(2)
    sigma_g = float(noise_multiplier) * math.sqrt(2.0)
    sigma_h = float(noise_multiplier) * math.sqrt(2.0)
    std_g = sigma_g * delta_2_g
    std_h = sigma_h * delta_2_h

    rng = np.random.default_rng(random_seed)
    noise_G = rng.normal(loc=0.0, scale=std_g, size=stacked_G.shape)
    noise_H = rng.normal(loc=0.0, scale=std_h, size=stacked_H.shape)

    noisy_G = stacked_G + noise_G
    noisy_H_raw = stacked_H + noise_H
    # Post-processing: project noisy Hessians onto non-negative reals
    noisy_H = np.maximum(0.0, noisy_H_raw)

    # Simultaneous ensemble-damped Newton step across all T shared trees
    eff_step = float(step_size) / float(max(1, num_trees))
    safe_l2 = max(1.0, float(l2_reg))

    updated_trees = []
    offset = 0
    for t_idx, tree in enumerate(parsed["trees"]):
        n_leaves = leaf_counts[t_idx]
        old_v = tree["leaf_value"].copy()
        g_tilde_t = noisy_G[offset : offset + n_leaves]
        h_tilde_t = noisy_H[offset : offset + n_leaves]
        offset += n_leaves

        delta_v_t = -eff_step * (g_tilde_t / (h_tilde_t + safe_l2))
        delta_v_t = np.clip(delta_v_t, -1.5, 1.5)
        new_v_t = old_v + delta_v_t
        zeros_count = np.zeros(n_leaves, dtype=np.int64)

        updated_trees.append(
            update_tree_leaves(
                tree,
                new_leaf_value=new_v_t,
                new_leaf_weight=h_tilde_t,
                new_leaf_count=zeros_count,
            )
        )

    dp_booster, _ = assemble_lgbm_booster(
        parsed["header_lines"],
        updated_trees,
        parsed["footer_block"],
    )
    dp_details = {
        "dp_mode": "record_level",
        "adjacency": adjacency,
        "num_trees": num_trees,
        "total_leaves": stats["total_leaves"],
        "clip_norm_g": float(clip_norm_g),
        "clip_norm_h": float(clip_norm_h),
        "delta_2_g": delta_2_g,
        "delta_2_h": delta_2_h,
        "noise_multiplier": float(noise_multiplier),
        "sigma_g": sigma_g,
        "sigma_h": sigma_h,
        "std_g": std_g,
        "std_h": std_h,
        "max_record_grad_l2": stats["max_record_grad_l2"],
        "max_record_hess_l2": stats["max_record_hess_l2"],
        "orthogonal_routing_verified": stats["orthogonal_routing_verified"],
    }
    return dp_booster, dp_details


def refit_booster_leaves_dp_client_level(
    booster: lgb.Booster,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    clip_norm_client: float = FL_DP_CLIP_NORM,
    noise_multiplier: float = FL_DP_NOISE_MULTIPLIER,
    dp_pos_weight: float = FL_DP_POS_WEIGHT,
    step_size: float = FL_DP_STEP_SIZE,
    l2_reg: float = FL_DP_L2_REG,
    adjacency: str = FL_DP_ADJACENCY,
    random_seed: Optional[int] = None,
) -> Tuple[lgb.Booster, Dict[str, Any]]:
    """
    Fixed-Topology Client-Level Differentially Private Leaf Refitting (Optional Secondary Mode).

    Mathematical Guarantees:
    1. Computes the complete client leaf-update vector Delta_v_k across all T shared trees.
    2. Clips the entire stacked vector Delta_v_k in L2 norm to C_client (clip_norm_client):
           Delta_v_bar_k = Delta_v_k * min(1.0, C_client / (||Delta_v_k||_2 + 1e-12))
    3. Adds calibrated Gaussian noise N(0, (sigma * Delta_2_client)^2 I) locally BEFORE serialization
       so no unnoised client update ever leaves the client or reaches the coordinator.
    4. Sets uniform data-independent leaf_weight = 1.0 and suppresses leaf_count = 0.
    """
    if clip_norm_client <= 0.0:
        raise ValueError(f"clip_norm_client must be > 0, got {clip_norm_client}")
    if noise_multiplier <= 0.0:
        raise ValueError(f"noise_multiplier must be > 0, got {noise_multiplier}")

    base_parsed = parse_lgbm_model_string(booster.model_to_string())
    num_trees = len(base_parsed["trees"])
    leaf_counts = [len(t["leaf_value"]) for t in base_parsed["trees"]]
    total_leaves = int(sum(leaf_counts))

    # Compute local refitted booster on shared trees using public weight
    X_aligned = align_and_validate_features(X_train) if len(X_train) > 0 else X_train
    local_refit = refit_booster_leaves_newton(
        booster=booster,
        X_train=X_aligned,
        y_train=y_train,
        scale_pos_weight=float(dp_pos_weight),
        step_size=float(step_size),
        l2_reg=float(l2_reg),
    )

    local_parsed = parse_lgbm_model_string(local_refit.model_to_string())

    base_v = np.concatenate([t["leaf_value"] for t in base_parsed["trees"]], axis=0)
    local_v = np.concatenate([t["leaf_value"] for t in local_parsed["trees"]], axis=0)
    delta_v = local_v - base_v

    unclipped_norm = float(np.linalg.norm(delta_v, ord=2))
    clip_factor = min(1.0, float(clip_norm_client) / (unclipped_norm + 1e-12))
    clipped_delta_v = delta_v * clip_factor
    clipped_norm = float(np.linalg.norm(clipped_delta_v, ord=2))

    sens_scale = 1.0 if adjacency == "add_remove" else 2.0
    delta_2_client = float(sens_scale * clip_norm_client)
    std_client = float(noise_multiplier) * delta_2_client

    rng = np.random.default_rng(random_seed)
    noise_vec = rng.normal(loc=0.0, scale=std_client, size=clipped_delta_v.shape)
    noisy_delta_v = clipped_delta_v + noise_vec
    final_v = base_v + noisy_delta_v

    updated_trees = []
    offset = 0
    for t_idx, tree in enumerate(base_parsed["trees"]):
        n_leaves = leaf_counts[t_idx]
        new_v_t = final_v[offset : offset + n_leaves]
        offset += n_leaves
        uniform_weights = np.ones(n_leaves, dtype=np.float64)
        zeros_count = np.zeros(n_leaves, dtype=np.int64)
        updated_trees.append(
            update_tree_leaves(
                tree,
                new_leaf_value=new_v_t,
                new_leaf_weight=uniform_weights,
                new_leaf_count=zeros_count,
            )
        )

    dp_booster, _ = assemble_lgbm_booster(
        base_parsed["header_lines"],
        updated_trees,
        base_parsed["footer_block"],
    )
    dp_details = {
        "dp_mode": "client_level",
        "adjacency": adjacency,
        "num_trees": num_trees,
        "total_leaves": total_leaves,
        "clip_norm_client": float(clip_norm_client),
        "delta_2_client": delta_2_client,
        "unclipped_l2_norm": unclipped_norm,
        "clipped_l2_norm": clipped_norm,
        "noise_multiplier": float(noise_multiplier),
        "std_client": std_client,
    }
    return dp_booster, dp_details



class LocalDatasetBuilder:
    """
    Phase 3: Local Training Dataset Builder.
    Combines local base training partition with confirmed human feedback records
    while enforcing:
    - Minimum batch size N of confirmed labels before triggering
    - UNCERTAIN label exclusion
    - Duplicate detection & resolution (human ground truth overrides prior record)
    - 39-feature schema & categorical vocabulary alignment
    - Strict chronological ordering (by 'step') and train/val separation
    - Zero target or balance leakage
    """

    def __init__(
        self,
        site_id: str,
        feedback_db: FeedbackDatabase,
        min_new_labels: int = FL_TRIGGER_MIN_LABELS,
    ):
        self.site_id = site_id
        self.feedback_db = feedback_db
        self.min_new_labels = min_new_labels

    def has_sufficient_feedback(self, only_untrained: bool = True) -> Tuple[bool, int]:
        """Checks whether at least N confirmed human feedback labels are available."""
        df_fb = self.feedback_db.export_labelled_dataframe(only_untrained=only_untrained)
        count = len(df_fb)
        return count >= self.min_new_labels, count

    def build_local_datasets(
        self,
        df_base_train: pd.DataFrame,
        df_base_val: pd.DataFrame,
        only_untrained_feedback: bool = False,
        require_min_labels: bool = False,
        feedback_upsample_factor: int = 8,
        dp_mode: str = "off",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """
        Builds validated, chronologically ordered (train_df, val_df) combining
        base partition data and confirmed human feedback.
        In record-level DP mode, feedback upsampling is disabled (feedback_upsample_factor=1)
        and records are strictly deduplicated by transaction_id so each physical transaction
        contributes at most once to the local dataset.
        """
        effective_upsample = 1 if dp_mode == "record_level" else int(feedback_upsample_factor)
        df_fb = self.feedback_db.export_labelled_dataframe(only_untrained=only_untrained_feedback)
        fb_count = len(df_fb)

        if require_min_labels and fb_count < self.min_new_labels:
            raise RuntimeError(
                f"[{self.site_id}] Insufficient new confirmed feedback labels: "
                f"{fb_count} < required minimum {self.min_new_labels}"
            )

        required_cols = APP_MODEL_B_FEATURES + ["app_fraud_label"]
        for c in required_cols:
            if c not in df_base_train.columns:
                raise ValueError(f"[{self.site_id}] Base training dataframe missing column: {c}")
            if c not in df_base_val.columns:
                raise ValueError(f"[{self.site_id}] Base validation dataframe missing column: {c}")

        cols_to_keep = APP_MODEL_B_FEATURES + ["app_fraud_label"]
        if "step" in df_base_train.columns:
            cols_to_keep.append("step")
        if "transaction_id" in df_base_train.columns:
            cols_to_keep.append("transaction_id")

        base_clean = df_base_train[cols_to_keep].copy()
        if "step" not in base_clean.columns:
            base_clean["step"] = 500
        if "transaction_id" not in base_clean.columns:
            base_clean["transaction_id"] = [f"{self.site_id}_BASE_{i}" for i in range(len(base_clean))]

        max_train_step = int(df_base_val["step"].min()) - 1 if "step" in df_base_val.columns else 550

        feedback_tx_ids: List[str] = []
        duplicates_removed = 0

        if fb_count > 0:
            df_fb_train = df_fb[df_fb["step"] <= max_train_step].copy()
            if dp_mode == "record_level" and "transaction_id" in df_fb_train.columns:
                df_fb_train = df_fb_train.drop_duplicates(subset=["transaction_id"], keep="last")
            feedback_tx_ids = df_fb_train["transaction_id"].tolist()

            before_dedup = len(base_clean)
            base_clean = base_clean[~base_clean["transaction_id"].isin(set(feedback_tx_ids))]
            duplicates_removed = before_dedup - len(base_clean)

            if effective_upsample > 1 and len(df_fb_train) > 0:
                df_fb_weighted = pd.concat([df_fb_train] * effective_upsample, ignore_index=True)
            else:
                df_fb_weighted = df_fb_train

            combined_train = pd.concat(
                [base_clean, df_fb_weighted[base_clean.columns]],
                ignore_index=True,
            )
        else:
            combined_train = base_clean

        if dp_mode == "record_level" and "transaction_id" in combined_train.columns:
            combined_train = combined_train.drop_duplicates(subset=["transaction_id"], keep="last")

        combined_train = combined_train.sort_values("step", kind="mergesort").reset_index(drop=True)
        val_clean = (
            df_base_val.sort_values("step", kind="mergesort").reset_index(drop=True)
            if "step" in df_base_val.columns
            else df_base_val.copy()
        )

        X_train_valid = align_and_validate_features(combined_train)
        y_train_valid = validate_labels(combined_train["app_fraud_label"])

        X_val_valid = align_and_validate_features(val_clean)
        y_val_valid = validate_labels(val_clean["app_fraud_label"])

        train_out = X_train_valid.copy()
        train_out["app_fraud_label"] = y_train_valid
        train_out["step"] = combined_train["step"].values

        val_out = X_val_valid.copy()
        val_out["app_fraud_label"] = y_val_valid
        if "step" in val_clean.columns:
            val_out["step"] = val_clean["step"].values

        stats = {
            "site_id": self.site_id,
            "base_train_rows": int(len(df_base_train)),
            "confirmed_feedback_rows": int(fb_count),
            "duplicates_resolved": int(duplicates_removed),
            "feedback_upsample_factor_applied": int(effective_upsample),
            "unique_record_enforced": bool(dp_mode == "record_level"),
            "final_train_rows": int(len(train_out)),
            "final_train_positives": int((y_train_valid == 1).sum()),
            "final_train_negatives": int((y_train_valid == 0).sum()),
            "val_rows": int(len(val_out)),
            "val_positives": int((y_val_valid == 1).sum()),
            "feedback_transaction_ids": feedback_tx_ids,
        }
        return train_out, val_out, stats


class LocalLightGBMTrainer:
    """
    Phase 4 & Phase 14 (DP): Local LightGBM Trainer for APP Federated Learning.
    Supports:
    - Non-private FedGBDT-Hybrid mode (dp_mode="off"): Newton leaf refitting + K residual trees.
    - Fixed-Topology Record-Level DP mode (dp_mode="record_level"): Simultaneous bounded
      gradient/Hessian sufficient statistics + calibrated Gaussian noise + zero residual trees.
    - Fixed-Topology Client-Level DP mode (dp_mode="client_level"): Stacked update L2 clipping
      + calibrated Gaussian noise + uniform leaf weights + zero residual trees.
    """

    def __init__(
        self,
        site_id: str,
        local_trees_per_round: int = FL_LOCAL_TREES_PER_ROUND,
        leaf_refit_decay: float = FL_LEAF_REFIT_DECAY,
        dp_mode: str = FL_DP_MODE,
        dp_adjacency: str = FL_DP_ADJACENCY,
        dp_clip_norm: float = FL_DP_CLIP_NORM,
        dp_hessian_clip_norm: float = FL_DP_HESSIAN_CLIP_NORM,
        dp_noise_multiplier: float = FL_DP_NOISE_MULTIPLIER,
        dp_pos_weight: float = FL_DP_POS_WEIGHT,
        dp_step_size: float = FL_DP_STEP_SIZE,
        dp_l2_reg: float = FL_DP_L2_REG,
        dp_random_seed: Optional[int] = None,
    ):
        self.site_id = site_id
        self.local_trees_per_round = local_trees_per_round
        self.leaf_refit_decay = leaf_refit_decay
        self.dp_mode = dp_mode
        self.dp_adjacency = dp_adjacency
        self.dp_clip_norm = float(dp_clip_norm)
        self.dp_hessian_clip_norm = float(dp_hessian_clip_norm)
        self.dp_noise_multiplier = float(dp_noise_multiplier)
        self.dp_pos_weight = float(dp_pos_weight)
        self.dp_step_size = float(dp_step_size)
        self.dp_l2_reg = float(dp_l2_reg)
        self.dp_random_seed = dp_random_seed

    def train_local_round(
        self,
        global_booster: lgb.Booster,
        df_train: pd.DataFrame,
        df_val: pd.DataFrame,
        server_round: int = 1,
    ) -> Tuple[lgb.Booster, Dict[str, Any]]:
        t0 = time.perf_counter()

        X_train = align_and_validate_features(df_train)
        y_train = validate_labels(df_train["app_fraud_label"])

        if self.dp_mode in ("record_level", "client_level"):
            # Deterministic per-site, per-round seed derivation if a base seed is configured
            round_seed: Optional[int] = None
            if self.dp_random_seed is not None:
                site_hash = sum(ord(c) * (idx + 1) for idx, c in enumerate(str(self.site_id)))
                round_seed = int(self.dp_random_seed) + int(server_round) * 1009 + site_hash

            if self.dp_mode == "record_level":
                updated_booster, dp_details = refit_booster_leaves_dp_record_level(
                    booster=global_booster,
                    X_train=X_train,
                    y_train=y_train,
                    clip_norm_g=self.dp_clip_norm,
                    clip_norm_h=self.dp_hessian_clip_norm,
                    noise_multiplier=self.dp_noise_multiplier,
                    dp_pos_weight=self.dp_pos_weight,
                    step_size=self.dp_step_size,
                    l2_reg=self.dp_l2_reg,
                    adjacency=self.dp_adjacency,
                    random_seed=round_seed,
                )
            else:
                updated_booster, dp_details = refit_booster_leaves_dp_client_level(
                    booster=global_booster,
                    X_train=X_train,
                    y_train=y_train,
                    clip_norm_client=self.dp_clip_norm,
                    noise_multiplier=self.dp_noise_multiplier,
                    dp_pos_weight=self.dp_pos_weight,
                    step_size=self.dp_step_size,
                    l2_reg=self.dp_l2_reg,
                    adjacency=self.dp_adjacency,
                    random_seed=round_seed,
                )

            elapsed = time.perf_counter() - t0
            payload_bytes = len(updated_booster.model_to_string().encode("utf-8"))

            # Strict DP telemetry sanitization: zero out all private sample/label counts and local val metrics
            training_summary = {
                "site_id": self.site_id,
                "dp_mode": self.dp_mode,
                "dp_adjacency": self.dp_adjacency,
                "dp_noise_multiplier": float(self.dp_noise_multiplier),
                "dp_clip_norm": float(self.dp_clip_norm),
                "dp_hessian_clip_norm": float(self.dp_hessian_clip_norm) if self.dp_mode == "record_level" else 0.0,
                "train_samples": 0,
                "train_positives": 0,
                "val_samples": 0,
                "val_positives": 0,
                "pre_val_pr_auc": 0.0,
                "pre_val_recall_01_fpr": 0.0,
                "post_val_pr_auc": 0.0,
                "post_val_roc_auc": 0.0,
                "post_val_recall_01_fpr": 0.0,
                "post_val_precision_01_fpr": 0.0,
                "post_val_fpr_01": 0.0,
                "post_val_recall_10_fpr": 0.0,
                "training_time_sec": 0.0,
                "payload_bytes": int(payload_bytes),
                "trees_before": int(global_booster.num_trees()),
                "trees_after": int(updated_booster.num_trees()),
                "dp_details": dp_details,
            }
            logger.info(
                f"[{self.site_id}] Local DP FL fit complete | "
                f"dp_mode={self.dp_mode} | adjacency={self.dp_adjacency} | "
                f"sigma={self.dp_noise_multiplier} | trees={updated_booster.num_trees()} "
                "(private counts and local validation metrics suppressed)"
            )
            return updated_booster, training_summary

        # Non-private standard FedGBDT-Hybrid mode (dp_mode == "off")
        X_val = align_and_validate_features(df_val)
        y_val = validate_labels(df_val["app_fraud_label"])

        pre_metrics, _ = evaluate_booster(global_booster, df_val)

        pos_count_raw = int((y_train == 1).sum())
        neg_count_raw = int((y_train == 0).sum())
        has_both_classes = (pos_count_raw > 0) and (neg_count_raw > 0)

        if has_both_classes:
            local_scale_pos_weight = float(np.clip(neg_count_raw / pos_count_raw, 1.0, 1000.0))
        else:
            local_scale_pos_weight = 1.0

        # Step 1: Class-balanced Newton-Raphson leaf refitting on shared global trees
        step_size = max(0.02, 1.0 - self.leaf_refit_decay) * 0.25
        refitted_booster = refit_booster_leaves_newton(
            booster=global_booster,
            X_train=X_train,
            y_train=y_train,
            scale_pos_weight=local_scale_pos_weight,
            step_size=step_size,
            l2_reg=100.0,
        )

        # Step 2: Continued Residual Boosting (grow K new trees on local residuals)
        if self.local_trees_per_round > 0 and has_both_classes and len(X_train) >= 10:
            params = dict(BASELINE_LGBM_PARAMS)
            params["learning_rate"] = 0.015
            params["scale_pos_weight"] = local_scale_pos_weight
            params["num_leaves"] = 15
            params["min_data_in_leaf"] = min(50, max(1, len(X_train) // 4))

            lgb_train = lgb.Dataset(
                X_train,
                label=y_train,
                categorical_feature=["type", "salary_band", "employment_status", "cop_result"],
                free_raw_data=False,
            )
            valid_sets = [lgb_train]
            if len(X_val) > 0 and len(np.unique(y_val)) > 1:
                lgb_val = lgb.Dataset(
                    X_val,
                    label=y_val,
                    reference=lgb_train,
                    categorical_feature=["type", "salary_band", "employment_status", "cop_result"],
                    free_raw_data=False,
                )
                valid_sets = [lgb_val]

            updated_booster = lgb.train(
                params=params,
                train_set=lgb_train,
                num_boost_round=self.local_trees_per_round,
                init_model=refitted_booster,
                valid_sets=valid_sets,
            )
        else:
            updated_booster = refitted_booster

        post_metrics, _ = evaluate_booster(updated_booster, df_val)

        elapsed = time.perf_counter() - t0
        payload_bytes = len(updated_booster.model_to_string().encode("utf-8"))

        training_summary = {
            "site_id": self.site_id,
            "dp_mode": "off",
            "train_samples": int(len(y_train)),
            "train_positives": int((y_train == 1).sum()),
            "val_samples": int(len(y_val)),
            "val_positives": int((y_val == 1).sum()),
            "pre_val_pr_auc": float(pre_metrics["pr_auc"]),
            "pre_val_recall_01_fpr": float(pre_metrics["at_01_fpr"]["recall"]),
            "post_val_pr_auc": float(post_metrics["pr_auc"]),
            "post_val_roc_auc": float(post_metrics["roc_auc"]),
            "post_val_recall_01_fpr": float(post_metrics["at_01_fpr"]["recall"]),
            "post_val_precision_01_fpr": float(post_metrics["at_01_fpr"]["precision"]),
            "post_val_fpr_01": float(post_metrics["at_01_fpr"]["fpr"]),
            "post_val_recall_10_fpr": float(post_metrics["at_10_fpr"]["recall"]),
            "training_time_sec": round(elapsed, 4),
            "payload_bytes": int(payload_bytes),
            "trees_before": int(global_booster.num_trees()),
            "trees_after": int(updated_booster.num_trees()),
        }

        logger.info(
            f"[{self.site_id}] Local FL fit complete in {elapsed:.2f}s | "
            f"Samples={len(y_train):,} (Pos={int((y_train==1).sum())}) | "
            f"Val PR-AUC: {pre_metrics['pr_auc']:.4f} -> {post_metrics['pr_auc']:.4f} | "
            f"Val Recall@0.1%FPR: {pre_metrics['at_01_fpr']['recall']*100:.2f}% -> {post_metrics['at_01_fpr']['recall']*100:.2f}%"
        )

        return updated_booster, training_summary
