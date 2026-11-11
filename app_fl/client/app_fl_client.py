import os
from typing import Any, Dict, List, Optional, Tuple
import flwr as fl
import lightgbm as lgb
import numpy as np
import pandas as pd

from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.local_trainer import LocalDatasetBuilder, LocalLightGBMTrainer
from app_fl.client.model_manager import (
    booster_to_ndarray,
    load_baseline_booster,
    ndarray_to_booster,
    save_booster_artifacts,
)
from app_fl.client.validation import evaluate_booster
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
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
    SITES_DATA_DIR,
)
from app_fl.common.logging import get_fl_logger

logger = get_fl_logger("APPFlowerClient")


class APPFlowerClient(fl.client.NumPyClient):
    """
    Phase 4 & Phase 14 (DP): Dedicated Flower Federated Learning Client for APP Fraud Model B.
    Operates independently at each bank site (client_1, client_2, client_3).
    Never transmits raw transaction records, customer IDs, or investigator notes.
    When Differential Privacy is enabled (dp_mode in {'record_level', 'client_level'}),
    all exact sample counts, positive label counts, leaf_count arrays, residual trees,
    and unprivatized local validation metrics are suppressed before leaving the client.
    """

    def __init__(
        self,
        site_id: str,
        df_base_train: pd.DataFrame,
        df_base_val: pd.DataFrame,
        feedback_db: Optional[FeedbackDatabase] = None,
        min_new_labels: int = FL_TRIGGER_MIN_LABELS,
        local_trees_per_round: int = FL_LOCAL_TREES_PER_ROUND,
        leaf_refit_decay: float = FL_LEAF_REFIT_DECAY,
        local_models_dir: Optional[str] = None,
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
        self.df_base_train = df_base_train
        self.df_base_val = df_base_val
        self.feedback_db = feedback_db or FeedbackDatabase(site_id=site_id)
        self.dp_mode = dp_mode
        self.dp_adjacency = dp_adjacency
        self.dp_clip_norm = float(dp_clip_norm)
        self.dp_hessian_clip_norm = float(dp_hessian_clip_norm)
        self.dp_noise_multiplier = float(dp_noise_multiplier)
        self.dp_pos_weight = float(dp_pos_weight)
        self.dp_step_size = float(dp_step_size)
        self.dp_l2_reg = float(dp_l2_reg)
        self.dp_random_seed = dp_random_seed

        effective_local_trees = 0 if dp_mode in ("record_level", "client_level") else int(local_trees_per_round)
        self.dataset_builder = LocalDatasetBuilder(
            site_id=site_id,
            feedback_db=self.feedback_db,
            min_new_labels=min_new_labels,
        )
        self.trainer = LocalLightGBMTrainer(
            site_id=site_id,
            local_trees_per_round=effective_local_trees,
            leaf_refit_decay=leaf_refit_decay,
            dp_mode=dp_mode,
            dp_adjacency=dp_adjacency,
            dp_clip_norm=dp_clip_norm,
            dp_hessian_clip_norm=dp_hessian_clip_norm,
            dp_noise_multiplier=dp_noise_multiplier,
            dp_pos_weight=dp_pos_weight,
            dp_step_size=dp_step_size,
            dp_l2_reg=dp_l2_reg,
            dp_random_seed=dp_random_seed,
        )
        self.current_booster: lgb.Booster = load_baseline_booster()
        self.local_models_dir = local_models_dir or os.path.join(SITES_DATA_DIR, site_id, "models")
        os.makedirs(self.local_models_dir, exist_ok=True)

    def get_properties(self, config: Dict[str, Any]) -> Dict[str, Any]:
        active_dp_mode = str(config.get("dp_mode", self.dp_mode))
        if active_dp_mode in ("record_level", "client_level"):
            return {
                "site_id": str(self.site_id),
                "feature_count": int(len(APP_MODEL_B_FEATURES)),
                "dp_mode": active_dp_mode,
                "confirmed_feedback_rows": 0,
                "base_train_rows": 0,
                "base_val_rows": 0,
            }
        _, fb_count = self.dataset_builder.has_sufficient_feedback(only_untrained=False)
        return {
            "site_id": str(self.site_id),
            "feature_count": int(len(APP_MODEL_B_FEATURES)),
            "dp_mode": "off",
            "confirmed_feedback_rows": int(fb_count),
            "base_train_rows": int(len(self.df_base_train)),
            "base_val_rows": int(len(self.df_base_val)),
        }

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        return booster_to_ndarray(self.current_booster)

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        server_round = int(config.get("server_round", 1))
        active_dp_mode = str(config.get("dp_mode", self.dp_mode))
        active_dp_adj = str(config.get("dp_adjacency", self.dp_adjacency))
        active_clip_g = float(config.get("dp_clip_norm", self.dp_clip_norm))
        active_clip_h = float(config.get("dp_hessian_clip_norm", self.dp_hessian_clip_norm))
        active_sigma = float(config.get("dp_noise_multiplier", self.dp_noise_multiplier))
        active_pos_w = float(config.get("dp_pos_weight", self.dp_pos_weight))
        active_step = float(config.get("dp_step_size", self.dp_step_size))
        active_l2 = float(config.get("dp_l2_reg", self.dp_l2_reg))

        if active_dp_mode in ("record_level", "client_level"):
            local_trees = 0
        else:
            local_trees = int(config.get("local_trees_per_round", self.trainer.local_trees_per_round))
        decay = float(config.get("leaf_refit_decay", self.trainer.leaf_refit_decay))

        self.trainer.local_trees_per_round = local_trees
        self.trainer.leaf_refit_decay = decay
        self.trainer.dp_mode = active_dp_mode
        self.trainer.dp_adjacency = active_dp_adj
        self.trainer.dp_clip_norm = active_clip_g
        self.trainer.dp_hessian_clip_norm = active_clip_h
        self.trainer.dp_noise_multiplier = active_sigma
        self.trainer.dp_pos_weight = active_pos_w
        self.trainer.dp_step_size = active_step
        self.trainer.dp_l2_reg = active_l2

        # 1. Load incoming global LightGBM Booster
        if parameters and len(parameters) > 0:
            self.current_booster = ndarray_to_booster(parameters)

        # 2. Build local training dataset (disables feedback upsampling & deduplicates in record_level DP)
        df_train, df_val, ds_stats = self.dataset_builder.build_local_datasets(
            df_base_train=self.df_base_train,
            df_base_val=self.df_base_val,
            only_untrained_feedback=False,
            require_min_labels=False,
            dp_mode=active_dp_mode,
        )

        # 3. Train local model update
        updated_booster, train_metrics = self.trainer.train_local_round(
            global_booster=self.current_booster,
            df_train=df_train,
            df_val=df_val,
            server_round=server_round,
        )
        self.current_booster = updated_booster

        # 4. Version local model snapshot
        round_dir = os.path.join(self.local_models_dir, f"round_{server_round}")
        save_booster_artifacts(updated_booster, round_dir)

        # 5. Mark feedback records used in this FL round
        if ds_stats["feedback_transaction_ids"]:
            self.feedback_db.mark_used_in_round(ds_stats["feedback_transaction_ids"], server_round)

        # 6. Return serialized Booster and scalar summary metrics (NO raw data; sanitized in DP mode)
        out_ndarrays = booster_to_ndarray(updated_booster)

        if active_dp_mode in ("record_level", "client_level"):
            # Suppress exact dataset size and all private counts / local validation metrics
            num_examples = 1
            client_metrics: Dict[str, Any] = {
                "site_id": str(self.site_id),
                "server_round": int(server_round),
                "dp_mode": active_dp_mode,
                "dp_adjacency": active_dp_adj,
                "dp_noise_multiplier": float(active_sigma),
                "dp_clip_norm": float(active_clip_g),
                "dp_hessian_clip_norm": float(active_clip_h) if active_dp_mode == "record_level" else 0.0,
                "train_samples": 0,
                "train_positives": 0,
                "confirmed_feedback_rows": 0,
                "pre_val_pr_auc": 0.0,
                "post_val_pr_auc": 0.0,
                "post_val_roc_auc": 0.0,
                "post_val_recall_01_fpr": 0.0,
                "post_val_precision_01_fpr": 0.0,
                "post_val_recall_10_fpr": 0.0,
                "training_time_sec": 0.0,
                "payload_bytes": int(train_metrics["payload_bytes"]),
                "trees_after": int(train_metrics["trees_after"]),
            }
            return out_ndarrays, num_examples, client_metrics

        num_examples = int(ds_stats["final_train_rows"])
        client_metrics = {
            "site_id": str(self.site_id),
            "server_round": int(server_round),
            "dp_mode": "off",
            "train_samples": int(ds_stats["final_train_rows"]),
            "train_positives": int(ds_stats["final_train_positives"]),
            "confirmed_feedback_rows": int(ds_stats["confirmed_feedback_rows"]),
            "pre_val_pr_auc": float(train_metrics["pre_val_pr_auc"]),
            "post_val_pr_auc": float(train_metrics["post_val_pr_auc"]),
            "post_val_roc_auc": float(train_metrics["post_val_roc_auc"]),
            "post_val_recall_01_fpr": float(train_metrics["post_val_recall_01_fpr"]),
            "post_val_precision_01_fpr": float(train_metrics["post_val_precision_01_fpr"]),
            "post_val_recall_10_fpr": float(train_metrics["post_val_recall_10_fpr"]),
            "training_time_sec": float(train_metrics["training_time_sec"]),
            "payload_bytes": int(train_metrics["payload_bytes"]),
            "trees_after": int(train_metrics["trees_after"]),
        }

        return out_ndarrays, num_examples, client_metrics

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[float, int, Dict[str, Any]]:
        active_dp_mode = str(config.get("dp_mode", self.dp_mode))
        if active_dp_mode in ("record_level", "client_level"):
            # Suppress private local validation evaluation and sample counts in DP mode
            return 0.0, 1, {
                "site_id": str(self.site_id),
                "dp_mode": active_dp_mode,
                "val_pr_auc": 0.0,
                "val_roc_auc": 0.0,
                "val_recall_01_fpr": 0.0,
                "val_precision_01_fpr": 0.0,
                "val_fpr_01": 0.0,
                "val_recall_10_fpr": 0.0,
            }

        booster = ndarray_to_booster(parameters)
        eval_metrics, _ = evaluate_booster(booster, self.df_base_val)

        # Use (1.0 - PR-AUC) as scalar loss for Flower evaluation tracking
        loss = float(1.0 - eval_metrics["pr_auc"])
        num_val = int(eval_metrics["sample_count"])

        flat_metrics: Dict[str, Any] = {
            "site_id": str(self.site_id),
            "dp_mode": "off",
            "val_pr_auc": float(eval_metrics["pr_auc"]),
            "val_roc_auc": float(eval_metrics["roc_auc"]),
            "val_recall_01_fpr": float(eval_metrics["at_01_fpr"]["recall"]),
            "val_precision_01_fpr": float(eval_metrics["at_01_fpr"]["precision"]),
            "val_fpr_01": float(eval_metrics["at_01_fpr"]["fpr"]),
            "val_recall_10_fpr": float(eval_metrics["at_10_fpr"]["recall"]),
        }
        return loss, num_val, flat_metrics
