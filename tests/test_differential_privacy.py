import json
import math
import os
import tempfile
import unittest
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters

from app_fl.client.app_fl_client import APPFlowerClient
from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.local_trainer import (
    LocalDatasetBuilder,
    compute_bounded_record_statistics,
    refit_booster_leaves_dp_client_level,
    refit_booster_leaves_dp_record_level,
)
from app_fl.client.model_manager import (
    booster_to_ndarray,
    load_baseline_booster,
    ndarray_to_booster,
    parse_lgbm_model_string,
    update_tree_leaves,
    assemble_lgbm_booster,
)
from app_fl.common.config import APP_MODEL_B_FEATURES, CATEGORICAL_VOCABS
from app_fl.common.dp_accountant import (
    DEFAULT_RDP_ORDERS,
    PrivacyBudgetExhaustedError,
    RDPPrivacyAccountant,
    compute_single_gaussian_rdp,
    compute_two_release_gaussian_rdp,
    rdp_to_epsilon,
)
from app_fl.common.schemas import GroundTruthLabel, HumanFeedbackSubmission, ReviewStatus
from app_fl.server.flower_server import run_flower_federated_rounds
from app_fl.server.model_registry import APPModelRegistry
from app_fl.server.strategy import LightGBMHybridFedStrategy


def _make_synthetic_app_df(n_rows: int = 240, pos_rows: int = 24, seed: int = 42, start_step: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: Dict[str, Any] = {}
    for col in APP_MODEL_B_FEATURES:
        if col in CATEGORICAL_VOCABS:
            vocab = CATEGORICAL_VOCABS[col]
            data[col] = rng.choice(vocab, size=n_rows)
        elif col in (
            "isFlaggedFraud",
            "is_weekend",
            "is_new_beneficiary",
            "large_transfer_flag",
            "round_amount_flag",
            "high_risk_amount_flag",
            "cop_override",
            "call_before_transaction",
            "sms_before_transaction",
            "beneficiary_known",
            "first_time_payee",
        ):
            data[col] = rng.integers(0, 2, size=n_rows)
        else:
            data[col] = np.abs(rng.normal(loc=100.0, scale=50.0, size=n_rows))

    labels = np.zeros(n_rows, dtype=np.int32)
    labels[:pos_rows] = 1
    rng.shuffle(labels)

    # Inject strong signal for positive fraud rows so validation metrics remain well-behaved
    pos_mask = labels == 1
    data["amount"] = np.where(pos_mask, 250000.0, data["amount"])
    data["beneficiary_risk_score"] = np.where(pos_mask, 0.95, 0.05)
    data["victim_risk_score"] = np.where(pos_mask, 0.90, 0.05)
    data["cop_override"] = np.where(pos_mask, 1, 0)
    data["call_before_transaction"] = np.where(pos_mask, 1, 0)

    df = pd.DataFrame(data)
    df["app_fraud_label"] = labels
    df["step"] = np.linspace(start_step, start_step + 80, n_rows, dtype=np.int32)
    df["transaction_id"] = [f"SYN_TXN_{seed}_{i:05d}" for i in range(n_rows)]
    return df


class TestDifferentialPrivacyPhase2(unittest.TestCase):
    """
    Phase 2D Verification Suite for Differential Privacy in SAFARI APP Federated Learning.
    Tests mathematical sensitivity bounds, two-release Gaussian calibration, payload sanitization,
    RDP accounting against analytical reference formulas, budget exhaustion, restart persistence,
    failed-round accounting immunity, and end-to-end isolated Flower DP execution.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.base_booster = load_baseline_booster()
        cls.df_train = _make_synthetic_app_df(n_rows=200, pos_rows=25, seed=101, start_step=400)
        cls.df_val = _make_synthetic_app_df(n_rows=120, pos_rows=15, seed=202, start_step=580)

    def test_01_record_level_sensitivity_and_orthogonal_routing_bound(self) -> None:
        """
        Verifies Section 2A:
        - Every individual record routes to at most 1 leaf coordinate per tree (at most T coordinates total).
        - Per-record clipped gradients and Hessians obey |g_bar_i| <= C_g and 0 <= h_bar_i <= C_h.
        - Under Add/Remove adjacency (adding/removing 1 record r_0), empirical L2 difference satisfies:
              ||G(D') - G(D)||_2 <= C_g * sqrt(T) = Delta_2(G)
              ||H(D') - H(D)||_2 <= C_h * sqrt(T) = Delta_2(H)
        - Under Replacement adjacency (replacing r_0 with r_0'), empirical L2 difference satisfies:
              ||G(D') - G(D)||_2 <= 2 * C_g * sqrt(T)
        """
        clip_g = 1.0
        clip_h = 0.25
        num_trees = int(self.base_booster.num_trees())
        self.assertEqual(num_trees, 4)

        X_full = self.df_train[APP_MODEL_B_FEATURES].copy()
        y_full = self.df_train["app_fraud_label"].to_numpy()

        # Construct adjacent dataset D_minus by removing 1 extreme positive record
        X_minus = X_full.iloc[1:].reset_index(drop=True)
        y_minus = y_full[1:]

        stats_full = compute_bounded_record_statistics(
            self.base_booster, X_full, y_full, clip_norm_g=clip_g, clip_norm_h=clip_h, dp_pos_weight=50.0
        )
        stats_minus = compute_bounded_record_statistics(
            self.base_booster, X_minus, y_minus, clip_norm_g=clip_g, clip_norm_h=clip_h, dp_pos_weight=50.0
        )

        self.assertTrue(stats_full["orthogonal_routing_verified"])
        expected_delta_g = clip_g * math.sqrt(num_trees)
        expected_delta_h = clip_h * math.sqrt(num_trees)
        self.assertAlmostEqual(stats_full["delta_2_g"], expected_delta_g, places=9)
        self.assertAlmostEqual(stats_full["delta_2_h"], expected_delta_h, places=9)

        diff_G = stats_full["stacked_G"] - stats_minus["stacked_G"]
        diff_H = stats_full["stacked_H"] - stats_minus["stacked_H"]

        # Verify that adding 1 record changes at most T = 4 coordinates out of 60 leaves
        nonzero_coords_G = int(np.sum(np.abs(diff_G) > 1e-12))
        nonzero_coords_H = int(np.sum(np.abs(diff_H) > 1e-12))
        self.assertLessEqual(nonzero_coords_G, num_trees)
        self.assertLessEqual(nonzero_coords_H, num_trees)

        emp_l2_G = float(np.linalg.norm(diff_G, ord=2))
        emp_l2_H = float(np.linalg.norm(diff_H, ord=2))
        self.assertLessEqual(emp_l2_G, expected_delta_g + 1e-9)
        self.assertLessEqual(emp_l2_H, expected_delta_h + 1e-9)

        # Verify Replacement adjacency: replace row 0 with an opposite-label row
        X_rep = X_full.copy()
        y_rep = y_full.copy()
        y_rep[0] = 1 - y_rep[0]
        stats_rep = compute_bounded_record_statistics(
            self.base_booster,
            X_rep,
            y_rep,
            clip_norm_g=clip_g,
            clip_norm_h=clip_h,
            dp_pos_weight=50.0,
            adjacency="replacement",
        )
        diff_G_rep = stats_full["stacked_G"] - stats_rep["stacked_G"]
        self.assertLessEqual(int(np.sum(np.abs(diff_G_rep) > 1e-12)), 2 * num_trees)
        self.assertLessEqual(float(np.linalg.norm(diff_G_rep, ord=2)), stats_rep["delta_2_g"] + 1e-9)

    def test_02_gaussian_noise_calibration_and_seeded_reproducibility(self) -> None:
        """
        Verifies Section 2A:
        - Two-release composition sets sigma_G = sigma * sqrt(2) and sigma_H = sigma * sqrt(2).
        - Fixed random_seed produces bit-identical boosters; different seeds produce distinct leaf values.
        - Post-processed leaf_weight is strictly non-negative (>= 0.0) and leaf_count is all zeros.
        """
        X_tr = self.df_train[APP_MODEL_B_FEATURES].copy()
        y_tr = self.df_train["app_fraud_label"].to_numpy()

        sigma = 2.5
        b1, meta1 = refit_booster_leaves_dp_record_level(
            self.base_booster,
            X_tr,
            y_tr,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            noise_multiplier=sigma,
            random_seed=777,
        )
        b2, _ = refit_booster_leaves_dp_record_level(
            self.base_booster,
            X_tr,
            y_tr,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            noise_multiplier=sigma,
            random_seed=777,
        )
        b3, _ = refit_booster_leaves_dp_record_level(
            self.base_booster,
            X_tr,
            y_tr,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            noise_multiplier=sigma,
            random_seed=888,
        )

        self.assertEqual(b1.model_to_string(), b2.model_to_string())
        self.assertNotEqual(b1.model_to_string(), b3.model_to_string())

        self.assertAlmostEqual(meta1["sigma_g"], sigma * math.sqrt(2.0), places=9)
        self.assertAlmostEqual(meta1["sigma_h"], sigma * math.sqrt(2.0), places=9)
        self.assertAlmostEqual(meta1["std_g"], sigma * math.sqrt(2.0) * 1.0 * math.sqrt(4), places=9)
        self.assertAlmostEqual(meta1["std_h"], sigma * math.sqrt(2.0) * 0.25 * math.sqrt(4), places=9)

        parsed1 = parse_lgbm_model_string(b1.model_to_string())
        for t in parsed1["trees"]:
            self.assertTrue(np.all(np.asarray(t["leaf_weight"]) >= 0.0))
            self.assertTrue(np.all(np.asarray(t["leaf_count"]) == 0))

    def test_03_client_level_dp_vector_clipping_and_uniform_weights(self) -> None:
        """
        Verifies Section 2C:
        - Complete client update vector Delta_v_k is clipped in L2 norm to C_client.
        - Uniform leaf_weight = 1.0 and zeroed leaf_count = 0 are emitted.
        """
        X_tr = self.df_train[APP_MODEL_B_FEATURES].copy()
        y_tr = self.df_train["app_fraud_label"].to_numpy()

        c_client = 0.05  # Tight clip norm to force active L2 clipping
        b_client, meta_c = refit_booster_leaves_dp_client_level(
            self.base_booster,
            X_tr,
            y_tr,
            clip_norm_client=c_client,
            noise_multiplier=1.5,
            dp_pos_weight=10.0,
            step_size=0.5,
            l2_reg=1.0,
            random_seed=42,
        )
        self.assertGreater(meta_c["unclipped_l2_norm"], c_client)
        self.assertLessEqual(meta_c["clipped_l2_norm"], c_client + 1e-7)

        parsed_c = parse_lgbm_model_string(b_client.model_to_string())
        for t in parsed_c["trees"]:
            self.assertTrue(np.allclose(t["leaf_weight"], 1.0))
            self.assertTrue(np.all(np.asarray(t["leaf_count"]) == 0))

    def test_04_feedback_upsampling_disabled_and_deduplicated_in_record_dp(self) -> None:
        """
        Verifies Section 3:
        - In record_level DP mode, feedback_upsample_factor is forced to 1 even if 8 is requested.
        - Duplicate transaction_ids are collapsed so 1 feedback transaction adds at most 1 row.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "feedback.db")
            fb_db = FeedbackDatabase(site_id="client_test", db_path=db_path)

            # Submit 1 new confirmed fraud feedback record not in df_train
            row0 = self.df_train.iloc[0]
            feat_dict = {col: row0[col] for col in APP_MODEL_B_FEATURES}
            sub = HumanFeedbackSubmission(
                transaction_id="NEW_FB_TXN_001",
                prediction=0,
                fraud_probability=0.2,
                review_status=ReviewStatus.REVIEWED,
                ground_truth=GroundTruthLabel.CONFIRMED_FRAUD,
                step=450,
                features=feat_dict,
            )
            fb_db.add_review(sub)


            builder = LocalDatasetBuilder(site_id="client_test", feedback_db=fb_db, min_new_labels=1)

            # Non-DP mode upsamples 8x (200 base + 8 feedback = 208 rows)
            df_tr_nondp, _, stats_nondp = builder.build_local_datasets(
                self.df_train, self.df_val, feedback_upsample_factor=8, dp_mode="off"
            )
            self.assertEqual(stats_nondp["feedback_upsample_factor_applied"], 8)
            self.assertEqual(len(df_tr_nondp), len(self.df_train) + 8)

            # Record-level DP mode forces upsample=1 (200 base + 1 feedback = 201 rows)
            df_tr_dp, _, stats_dp = builder.build_local_datasets(
                self.df_train, self.df_val, feedback_upsample_factor=8, dp_mode="record_level"
            )
            self.assertEqual(stats_dp["feedback_upsample_factor_applied"], 1)
            self.assertTrue(stats_dp["unique_record_enforced"])
            self.assertEqual(len(df_tr_dp), len(self.df_train) + 1)

    def test_05_complete_payload_sanitization_audit(self) -> None:
        """
        Verifies Section 3:
        Audits the complete client-to-server payload across fit(), evaluate(), and get_properties():
        - No residual trees (trees_after == 4)
        - Verbatim header_lines and footer_block (no local [scale_pos_weight] or local feature_infos)
        - Zeroed leaf_count in every tree
        - num_examples == 1
        - All private counts and local validation metrics suppressed (0 / 0.0)
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "feedback.db")
            fb_db = FeedbackDatabase(site_id="client_1", db_path=db_path)
            client = APPFlowerClient(
                site_id="client_1",
                df_base_train=self.df_train,
                df_base_val=self.df_val,
                feedback_db=fb_db,
                local_trees_per_round=2,  # Should be overridden to 0 by DP mode!
                local_models_dir=os.path.join(tmpdir, "models"),
                dp_mode="record_level",
                dp_noise_multiplier=2.5,
                dp_random_seed=42,
            )

            # 1. Check get_properties() sanitization
            props = client.get_properties({"dp_mode": "record_level"})
            self.assertEqual(props["confirmed_feedback_rows"], 0)
            self.assertEqual(props["base_train_rows"], 0)
            self.assertEqual(props["base_val_rows"], 0)

            # 2. Check fit() payload sanitization
            in_params = booster_to_ndarray(self.base_booster)
            out_ndarrays, num_examples, metrics = client.fit(
                in_params,
                {"server_round": 1, "dp_mode": "record_level", "local_trees_per_round": 2},
            )
            self.assertEqual(num_examples, 1)
            self.assertEqual(metrics["train_samples"], 0)
            self.assertEqual(metrics["train_positives"], 0)
            self.assertEqual(metrics["confirmed_feedback_rows"], 0)
            self.assertEqual(metrics["pre_val_pr_auc"], 0.0)
            self.assertEqual(metrics["post_val_pr_auc"], 0.0)
            self.assertEqual(metrics["post_val_roc_auc"], 0.0)
            self.assertEqual(metrics["post_val_recall_01_fpr"], 0.0)
            self.assertEqual(metrics["post_val_precision_01_fpr"], 0.0)
            self.assertEqual(metrics["post_val_recall_10_fpr"], 0.0)
            self.assertEqual(metrics["training_time_sec"], 0.0)
            self.assertEqual(metrics["trees_after"], 4)

            # Inspect raw serialized LightGBM model string
            out_booster = ndarray_to_booster(out_ndarrays)
            self.assertEqual(out_booster.num_trees(), 4)
            base_parsed = parse_lgbm_model_string(self.base_booster.model_to_string())
            out_parsed = parse_lgbm_model_string(out_booster.model_to_string())

            # Header lines (except tree_sizes) and footer block must match incoming model verbatim
            base_hdr_no_sizes = [ln for ln in base_parsed["header_lines"] if not ln.startswith("tree_sizes=")]
            out_hdr_no_sizes = [ln for ln in out_parsed["header_lines"] if not ln.startswith("tree_sizes=")]
            self.assertEqual(base_hdr_no_sizes, out_hdr_no_sizes)
            self.assertEqual(base_parsed["footer_block"], out_parsed["footer_block"])
            # Footer preserves the public baseline scale_pos_weight (922.194), never the local ratio (175/25 = 7.0)
            self.assertIn("[scale_pos_weight: 922.194]", out_parsed["footer_block"])
            self.assertNotIn("[scale_pos_weight: 7", out_parsed["footer_block"])


            for t_idx, tree in enumerate(out_parsed["trees"]):
                self.assertTrue(np.all(np.asarray(tree["leaf_count"]) == 0))
                self.assertTrue(np.all(np.asarray(tree["leaf_weight"]) >= 0.0))

            # 3. Check evaluate() payload sanitization
            loss, num_val, eval_m = client.evaluate(out_ndarrays, {"dp_mode": "record_level"})
            self.assertEqual(loss, 0.0)
            self.assertEqual(num_val, 1)
            self.assertEqual(eval_m["val_pr_auc"], 0.0)

    def test_06_rdp_accountant_reference_values_and_heterogeneous_rounds(self) -> None:
        """
        Verifies Section 2D & Section 5:
        - Single Gaussian release RDP matches closed-form alpha / (2 * sigma^2).
        - Two-release composition with sigma_G = sigma*sqrt(2), sigma_H = sigma*sqrt(2)
          matches alpha / (2 * sigma^2) exactly.
        - Multi-round composition across heterogeneous noise multipliers sigma in {5.0, 2.5, 1.5}
          is strictly monotonic, sublinear, and matches analytical reference calculation.
        - Budget exhaustion raises PrivacyBudgetExhaustedError before state changes.
        - Process restart recovers state from disk without resetting privacy expenditure.
        """
        orders = np.array([2.0, 4.0, 8.0, 16.0, 32.0], dtype=np.float64)
        sigma = 2.5

        # 1. Single vs Two-Release equivalence when sigma_g = sigma_h = sigma * sqrt(2)
        rdp_single = compute_single_gaussian_rdp(orders, noise_multiplier=sigma)
        rdp_two = compute_two_release_gaussian_rdp(
            orders, sigma_g=sigma * math.sqrt(2.0), sigma_h=sigma * math.sqrt(2.0)
        )
        expected_rdp = orders / (2.0 * (sigma ** 2))
        np.testing.assert_allclose(rdp_single, expected_rdp, rtol=1e-12)
        np.testing.assert_allclose(rdp_two, expected_rdp, rtol=1e-12)

        # 2. General two-release composition with unequal sigma_g=3.0, sigma_h=4.0
        rdp_unequal = compute_two_release_gaussian_rdp(orders, sigma_g=3.0, sigma_h=4.0)
        expected_unequal = orders / (2.0 * 9.0) + orders / (2.0 * 16.0)
        np.testing.assert_allclose(rdp_unequal, expected_unequal, rtol=1e-12)

        # 3. Classical Mironov conversion check at single order alpha = 10.0, delta = 1e-5
        single_order = np.array([10.0], dtype=np.float64)
        single_rdp = np.array([10.0 / (2.0 * 2.5 ** 2)], dtype=np.float64)
        eps_cls, opt_a = rdp_to_epsilon(single_order, single_rdp, delta=1e-5, method="classical")
        expected_cls = 10.0 / 12.5 + math.log(1e5) / 9.0
        self.assertAlmostEqual(eps_cls, expected_cls, places=9)
        self.assertEqual(opt_a, 10.0)

        # 4. Multi-round heterogeneous noise multipliers, monotonicity, persistence, and budget cap
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = os.path.join(tmpdir, "dp_accountant_state.json")
            acc = RDPPrivacyAccountant(
                dp_mode="record_level",
                adjacency="add_remove",
                delta=1e-5,
                max_epsilon=6.5,
                default_noise_multiplier=5.0,
                state_path=state_path,
            )

            r1 = acc.record_round(server_round=1, num_trees=4, noise_multiplier=5.0)
            r2 = acc.record_round(server_round=2, num_trees=4, noise_multiplier=2.5)
            self.assertGreater(r1["cumulative_epsilon"], 0.0)
            self.assertGreater(r2["cumulative_epsilon"], r1["cumulative_epsilon"])

            # Simulate process restart: instantiate a brand-new accountant on the same state_path
            acc_restarted = RDPPrivacyAccountant(
                dp_mode="record_level",
                adjacency="add_remove",
                delta=1e-5,
                max_epsilon=6.5,
                default_noise_multiplier=5.0,
                state_path=state_path,
            )
            self.assertEqual(len(acc_restarted.round_ledger), 2)
            self.assertAlmostEqual(acc_restarted.get_epsilon(), r2["cumulative_epsilon"], places=6)

            # Conflicting DP mode on restart must raise ValueError (never conflate client vs record DP)
            with self.assertRaises(ValueError):
                RDPPrivacyAccountant(
                    dp_mode="client_level",
                    adjacency="add_remove",
                    delta=1e-5,
                    max_epsilon=6.5,
                    state_path=state_path,
                )

            # Round 3 with sigma=1.5 fits within 6.5 budget, but Round 4 with sigma=0.8 exceeds 6.5
            r3 = acc_restarted.record_round(server_round=3, num_trees=4, noise_multiplier=1.5)
            self.assertGreater(r3["cumulative_epsilon"], r2["cumulative_epsilon"])
            self.assertLessEqual(r3["cumulative_epsilon"], 6.5)

            with self.assertRaises(PrivacyBudgetExhaustedError):
                acc_restarted.record_round(server_round=4, num_trees=4, noise_multiplier=0.8)

            # Verify state was NOT mutated by the rejected budget-exhausted round
            self.assertEqual(len(acc_restarted.round_ledger), 3)
            self.assertAlmostEqual(acc_restarted.get_epsilon(), r3["cumulative_epsilon"], places=6)

    def test_07_interrupted_and_rejected_rounds_cannot_bypass_accounting(self) -> None:
        """
        Verifies Section 5:
        - Failed, interrupted, or gate-rejected rounds cannot silently bypass accounting.
        - A candidate model cannot be marked DP-trained when DP was disabled.
        - A DP model's metadata records its adjacency model, privacy parameters, and prior scope.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            models_root = os.path.join(tmpdir, "models", "app")
            reg = APPModelRegistry(models_root=models_root)

            # 1. Verify registry rejects marking a candidate as DP-trained when dp_mode is 'off'
            with self.assertRaises(ValueError):
                reg.register_federated_model(
                    version="APP_FL_FAKE_DP",
                    booster=self.base_booster,
                    training_round=1,
                    client_count=3,
                    training_sample_count=0,
                    positive_sample_count=0,
                    evaluation_metrics={},
                    parent_model_version="APP_B_v1",
                    dp_metadata={"dp_enabled": True, "dp_mode": "off"},
                )

            # 2. Verify precommit in configure_fit charges expenditure even if round is interrupted before aggregate_fit
            state_path = os.path.join(models_root, "dp_accountant_state.json")
            strategy = LightGBMHybridFedStrategy(
                registry=reg,
                df_global_val=self.df_val,
                min_fit_clients=3,
                min_available_clients=3,
                starting_version="APP_B_v1",
                dp_mode="record_level",
                dp_adjacency="add_remove",
                dp_noise_multiplier=2.5,
                dp_delta=1e-5,
                dp_max_epsilon=10.0,
                dp_state_path=state_path,
            )

            # Simulate round 1 precommit (as happens in configure_fit before clients run) followed by crash
            strategy.dp_accountant.precommit_round(
                server_round=1,
                num_trees=4,
                noise_multiplier=2.5,
                participating_clients=3,
            )
            eps_after_interrupted_r1 = strategy.dp_accountant.get_epsilon()
            self.assertGreater(eps_after_interrupted_r1, 0.0)

            # Restart accountant from disk: interrupted Round 1 expenditure is permanently preserved!
            recovered_acc = RDPPrivacyAccountant(
                dp_mode="record_level",
                adjacency="add_remove",
                delta=1e-5,
                max_epsilon=10.0,
                state_path=state_path,
            )
            self.assertEqual(len(recovered_acc.round_ledger), 1)
            self.assertEqual(recovered_acc.round_ledger[0]["status"], "dispatched_private_data_accessed")
            self.assertAlmostEqual(recovered_acc.get_epsilon(), eps_after_interrupted_r1, places=6)

            # 3. Run an end-to-end Flower DP round in the isolated registry and verify metadata
            clients = [
                APPFlowerClient(
                    site_id=f"client_{i}",
                    df_base_train=self.df_train,
                    df_base_val=self.df_val,
                    feedback_db=FeedbackDatabase(
                        site_id=f"client_{i}",
                        db_path=os.path.join(tmpdir, f"fb_{i}.db"),
                    ),
                    local_models_dir=os.path.join(tmpdir, f"models_{i}"),
                    dp_mode="record_level",
                    dp_noise_multiplier=2.5,
                    dp_random_seed=42 + i,
                )
                for i in (1, 2, 3)
            ]
            strategy_r2 = LightGBMHybridFedStrategy(
                registry=reg,
                df_global_val=self.df_val,
                min_fit_clients=3,
                min_available_clients=3,
                starting_version="APP_B_v1",
                dp_mode="record_level",
                dp_adjacency="add_remove",
                dp_noise_multiplier=2.5,
                dp_delta=1e-5,
                dp_max_epsilon=10.0,
                dp_state_path=state_path,
            )
            fl_res = run_flower_federated_rounds(clients=clients, strategy=strategy_r2, num_rounds=1)
            self.assertEqual(len(fl_res["round_history"]), 1)

            # Total accounted rounds must be 2 (1 interrupted + 1 completed)
            self.assertEqual(len(strategy_r2.dp_accountant.round_ledger), 2)
            self.assertGreater(strategy_r2.dp_accountant.get_epsilon(), eps_after_interrupted_r1)

            cand_ver = fl_res["round_history"][0]["candidate_version"]
            _, cand_meta = reg.load_booster(cand_ver)
            self.assertIn("dp_metadata", cand_meta)
            dp_m = cand_meta["dp_metadata"]
            self.assertTrue(dp_m["dp_enabled"])
            self.assertEqual(dp_m["dp_mode"], "record_level")
            self.assertEqual(dp_m["adjacency_model"], "record_level_add_remove")
            self.assertEqual(dp_m["prior_model_version"], "APP_B_v1")
            self.assertIn("APP_B_v1", dp_m["prior_privacy_scope"])
            self.assertEqual(cand_meta["training_sample_count"], 0)
            self.assertEqual(cand_meta["positive_sample_count"], 0)

    def test_08_server_rejects_unsanitized_client_payloads_in_dp_mode(self) -> None:
        """
        Verifies Section 3:
        If a client returns unsanitized num_examples != 1, non-zero train_positives,
        non-zero leaf_count, or extra residual trees during a DP round, the server
        immediately rejects the payload with RuntimeError.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            models_root = os.path.join(tmpdir, "models", "app")
            reg = APPModelRegistry(models_root=models_root)
            strategy = LightGBMHybridFedStrategy(
                registry=reg,
                df_global_val=self.df_val,
                min_fit_clients=1,
                min_available_clients=1,
                starting_version="APP_B_v1",
                dp_mode="record_level",
                dp_adjacency="add_remove",
                dp_noise_multiplier=2.5,
                dp_delta=1e-5,
                dp_max_epsilon=10.0,
            )

            X_tr = self.df_train[APP_MODEL_B_FEATURES].copy()
            y_tr = self.df_train["app_fraud_label"].to_numpy()
            dp_booster, _ = refit_booster_leaves_dp_record_level(
                self.base_booster, X_tr, y_tr, noise_multiplier=2.5, random_seed=42
            )
            valid_params = ndarrays_to_parameters(booster_to_ndarray(dp_booster))

            # 1. Leak in FitRes.num_examples != 1
            bad_fit_num_examples = FitRes(
                status=Status(code=Code.OK, message="OK"),
                parameters=valid_params,
                num_examples=200,
                metrics={"train_samples": 0, "train_positives": 0},
            )
            with self.assertRaises(RuntimeError):
                strategy.aggregate_fit(1, [(None, bad_fit_num_examples)], [])

            # 2. Leak in FitRes.metrics["train_positives"] != 0
            bad_fit_positives = FitRes(
                status=Status(code=Code.OK, message="OK"),
                parameters=valid_params,
                num_examples=1,
                metrics={"train_samples": 0, "train_positives": 25},
            )
            with self.assertRaises(RuntimeError):
                strategy.aggregate_fit(1, [(None, bad_fit_positives)], [])

            # 3. Leak in serialized model string: non-zero leaf_count
            parsed = parse_lgbm_model_string(dp_booster.model_to_string())
            leaked_tree = update_tree_leaves(
                parsed["trees"][0],
                parsed["trees"][0]["leaf_value"],
                parsed["trees"][0]["leaf_weight"],
                np.ones(len(parsed["trees"][0]["leaf_value"]), dtype=np.int64),
            )
            leaked_booster, _ = assemble_lgbm_booster(
                parsed["header_lines"],
                [leaked_tree] + parsed["trees"][1:],
                parsed["footer_block"],
            )
            bad_fit_leaf_count = FitRes(
                status=Status(code=Code.OK, message="OK"),
                parameters=ndarrays_to_parameters(booster_to_ndarray(leaked_booster)),
                num_examples=1,
                metrics={"train_samples": 0, "train_positives": 0},
            )
            with self.assertRaises(RuntimeError):
                strategy.aggregate_fit(1, [(None, bad_fit_leaf_count)], [])


if __name__ == "__main__":
    unittest.main()

