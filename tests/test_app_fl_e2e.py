"""
PHASE 13 & TECHNICAL AUDIT — Comprehensive Unit, Mathematical, Edge-Case, and E2E Tests
for SAFARI APP Federated Learning.

Tests covered:
1. Feedback submission (`add_review`, `add_reviews_batch`) & `UNCERTAIN` exclusion
2. Label validation (strictly binary {0, 1}) & 39-feature schema / categorical dtype locking
3. Local dataset generation & local training (exact K residual trees, no deletion of shared trees)
4. Round-trip serialization (Booster -> ndarray -> Booster and parse -> update -> assemble -> Booster)
5. Privacy payload inspection (zero raw transactions, customer IDs, or reviewer notes)
6. LightGBM shared tree topology integrity (`split_feature`, `threshold`, `decision_type`,
   `left_child`, `right_child`, `internal_value`, `internal_weight`, `internal_count`, `pandas_categorical`)
7. Structural & mathematical leaf aggregation verification:
   - Case 1: Proportional Hessian vs Sample weights (both equal 5.0)
   - Case 2: Disproportionate Hessian vs Sample weights (Hessian-weighted = 2.8 vs Sample-weighted = 5.0)
   - Residual tree gamma_m scaling and additive log-odds verification: F_global(x) = F_shared(x) + sum_m gamma_m G_m(x)
8. Zero-Hessian, zero-samples, missing leaf_weight/leaf_count, empty leaf, single-class (all-0 / all-1),
   and single-client edge cases (guaranteed zero NaN/inf)
9. Validation tuning/gate split separation (`df_tune_val` vs `df_gate_val`), threshold calibration,
   model versioning, and failed-validation rollback
10. End-to-End FastAPI `/health`, `/predict`, `/feedback`, and `/registry/models` workflow
"""

import os
import pickle
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.local_trainer import (
    LocalDatasetBuilder,
    LocalLightGBMTrainer,
    refit_booster_leaves_newton,
)
from app_fl.client.model_manager import (
    BoosterWrapperClassifier,
    assemble_lgbm_booster,
    booster_to_ndarray,
    extract_tree_topology_signature,
    load_baseline_booster,
    ndarray_to_booster,
    parse_lgbm_model_string,
    update_tree_leaves,
    verify_shared_tree_topology,
)
from app_fl.client.validation import (
    align_and_validate_features,
    validate_labels,
)
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    CATEGORICAL_VOCABS,
    FORBIDDEN_COLUMNS,
    PROJECT_ROOT,
)
from app_fl.common.schemas import (
    ErrorType,
    GroundTruthLabel,
    HumanFeedbackSubmission,
    ModelPromotionStatus,
    ReviewStatus,
)
from app_fl.server.model_registry import APPModelRegistry
from app_fl.server.strategy import aggregate_boosters_hybrid, split_validation_tune_and_gate
from app_fl.server.validation import validate_candidate_global_model
from app_fl.orchestrator import APPFederatedOrchestrator
from serving.main import app as fastapi_app


def _make_synthetic_transactions(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Creates a synthetic DataFrame containing all 39 exact APP Model B features + metadata."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_rows):
        is_fraud = 1 if (i % 8 == 0) else 0
        row = {
            "transaction_id": f"SYN_TXN_{seed}_{i:05d}",
            "step": int(100 + (i * 2)),
            "app_fraud_label": is_fraud,
            "type": "TRANSFER" if is_fraud else str(rng.choice(["PAYMENT", "CASH_OUT", "TRANSFER", "CASH_IN", "DEBIT"])),
            "amount": float(rng.uniform(25000, 250000) if is_fraud else rng.uniform(50, 4000)),
            "isFlaggedFraud": int(1 if (is_fraud and i % 16 == 0) else 0),
            "transaction_hour": int(2 if is_fraud else rng.integers(8, 20)),
            "transaction_day": int(rng.integers(1, 28)),
            "is_weekend": int(rng.integers(0, 2)),
            "customer_transaction_count": int(rng.integers(2, 45)),
            "customer_avg_transaction": float(rng.uniform(300, 3500)),
            "customer_std_transaction": float(rng.uniform(50, 900)),
            "customer_max_transaction": float(rng.uniform(1000, 9000)),
            "customer_amount_zscore": float(8.5 if is_fraud else 0.4),
            "amount_vs_average_ratio": float(15.0 if is_fraud else 1.1),
            "days_since_first_transaction": int(rng.integers(10, 800)),
            "beneficiary_transaction_count": int(1 if is_fraud else rng.integers(5, 50)),
            "beneficiary_total_received": float(rng.uniform(1000, 80000)),
            "beneficiary_avg_received": float(rng.uniform(500, 5000)),
            "beneficiary_unique_senders": int(12 if is_fraud else 2),
            "is_new_beneficiary": int(1 if is_fraud else 0),
            "balance_change_ratio": float(-0.95 if is_fraud else -0.05),
            "transfer_percentage_of_balance": float(0.95 if is_fraud else 0.08),
            "large_transfer_flag": int(1 if is_fraud else 0),
            "round_amount_flag": int(1 if is_fraud else 0),
            "high_risk_amount_flag": int(1 if is_fraud else 0),
            "transaction_velocity_1h": int(4 if is_fraud else 1),
            "transaction_velocity_24h": int(9 if is_fraud else 2),
            "customer_age": int(rng.integers(21, 82)),
            "account_age_days": int(rng.integers(30, 2000)),
            "salary_band": str(rng.choice(["Low", "Medium", "High", "Very High"])),
            "employment_status": str(rng.choice(["Employed", "Retired", "Self-Employed", "Student", "Unemployed"])),
            "beneficiary_age_days": int(3 if is_fraud else 600),
            "beneficiary_risk_score": float(0.88 if is_fraud else 0.08),
            "cop_result": "FAIL" if is_fraud else "PASS",
            "cop_override": int(1 if is_fraud else 0),
            "call_before_transaction": int(1 if is_fraud else 0),
            "sms_before_transaction": int(1 if is_fraud else 0),
            "victim_previous_fraud_count": int(1 if is_fraud else 0),
            "victim_risk_score": float(0.82 if is_fraud else 0.12),
            "beneficiary_known": int(0 if is_fraud else 1),
            "first_time_payee": int(1 if is_fraud else 0),
            # Forbidden leakage columns to verify automatic stripping
            "nameOrig": f"C_ORIG_{i:05d}",
            "nameDest": f"C_DEST_{i:05d}",
            "oldbalanceOrg": 100000.0,
            "newbalanceOrig": 5000.0,
            "scam_type": "Authorized_Push_Scam" if is_fraud else "None",
        }
        rows.append(row)
    return pd.DataFrame(rows)


class TestAPPFederatedLearningSuite(unittest.TestCase):
    """Comprehensive Phase 13 + Audit test suite for APP Federated Learning."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="safari_app_fl_test_")
        self.baseline_booster = load_baseline_booster()
        self.synth_df = _make_synthetic_transactions(300, seed=101)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 1. Feedback Submission & UNCERTAIN Exclusion
    # ------------------------------------------------------------------
    def test_01_feedback_submission_and_uncertain_exclusion(self) -> None:
        db_path = os.path.join(self.temp_dir, "feedback.db")
        fb_db = FeedbackDatabase(site_id="test_site", db_path=db_path)

        feat_dict = {col: self.synth_df.iloc[0][col] for col in APP_MODEL_B_FEATURES}
        feat_with_leakage = {
            **feat_dict,
            "nameOrig": "C_SECRET_999",
            "oldbalanceOrg": 50000.0,
            "scam_type": "Impersonation",
        }

        sub_fn = HumanFeedbackSubmission(
            transaction_id="TXN_FN_1",
            model_name="APP_MODEL_B_ABLATED",
            model_version="APP_B_v1",
            prediction=0,
            fraud_probability=0.12,
            risk_level="LOW_RISK",
            review_status=ReviewStatus.REVIEWED,
            ground_truth=GroundTruthLabel.CONFIRMED_FRAUD,
            reviewer_id="ANALYST_01",
            reviewer_notes="Customer reported APP impersonation scam",
            step=450,
            features=feat_with_leakage,
        )
        sub_fp = HumanFeedbackSubmission(
            transaction_id="TXN_FP_1",
            model_name="APP_MODEL_B_ABLATED",
            model_version="APP_B_v1",
            prediction=1,
            fraud_probability=0.9992,
            risk_level="CRITICAL_RISK",
            review_status=ReviewStatus.REVIEWED,
            ground_truth=GroundTruthLabel.LEGITIMATE,
            reviewer_id="ANALYST_01",
            reviewer_notes="Verified legitimate property deposit",
            step=451,
            features=feat_with_leakage,
        )
        sub_uncertain = HumanFeedbackSubmission(
            transaction_id="TXN_UNC_1",
            model_name="APP_MODEL_B_ABLATED",
            model_version="APP_B_v1",
            prediction=1,
            fraud_probability=0.65,
            risk_level="ELEVATED_RISK",
            review_status=ReviewStatus.ESCALATED,
            ground_truth=GroundTruthLabel.UNCERTAIN,
            reviewer_id="ANALYST_02",
            reviewer_notes="Awaiting callback from customer",
            step=452,
            features=feat_with_leakage,
        )

        self.assertEqual(sub_fn.error_type, ErrorType.FALSE_NEGATIVE)
        self.assertEqual(sub_fn.training_label, 1)
        self.assertTrue(sub_fn.eligible_for_training)

        self.assertEqual(sub_fp.error_type, ErrorType.FALSE_POSITIVE)
        self.assertEqual(sub_fp.training_label, 0)
        self.assertTrue(sub_fp.eligible_for_training)

        self.assertEqual(sub_uncertain.error_type, ErrorType.UNCERTAIN_SKIP)
        self.assertIsNone(sub_uncertain.training_label)
        self.assertFalse(sub_uncertain.eligible_for_training)

        fb_db.add_reviews_batch([sub_fn, sub_fp, sub_uncertain])

        df_exported = fb_db.export_labelled_dataframe(only_untrained=False)
        self.assertEqual(len(df_exported), 2)
        self.assertNotIn("TXN_UNC_1", df_exported["transaction_id"].values)
        for col in FORBIDDEN_COLUMNS:
            if col not in ("step", "app_fraud_label"):
                self.assertNotIn(col, df_exported.columns)

        summary = fb_db.get_feedback_summary()
        self.assertEqual(summary["total_reviews"], 3)
        self.assertEqual(summary["confirmed_total"], 2)
        self.assertEqual(summary["uncertain_excluded"], 1)
        self.assertEqual(summary["false_negatives"], 1)
        self.assertEqual(summary["false_positives"], 1)

    # ------------------------------------------------------------------
    # 2. Label Validation & Feature-Schema Validation
    # ------------------------------------------------------------------
    def test_02_label_and_feature_schema_validation(self) -> None:
        y_valid = validate_labels(pd.Series([0, 1, 0, 1]))
        self.assertEqual(list(y_valid), [0, 1, 0, 1])

        with self.assertRaises(ValueError):
            validate_labels(pd.Series([0, 1, 2]))
        with self.assertRaises(ValueError):
            validate_labels(pd.Series([0.0, np.nan]))

        X_aligned = align_and_validate_features(self.synth_df)
        self.assertEqual(list(X_aligned.columns), APP_MODEL_B_FEATURES)
        for forbidden_col in FORBIDDEN_COLUMNS:
            self.assertNotIn(forbidden_col, X_aligned.columns)
        for cat_col, vocab in CATEGORICAL_VOCABS.items():
            self.assertIsInstance(X_aligned[cat_col].dtype, pd.CategoricalDtype)
            self.assertEqual(list(X_aligned[cat_col].cat.categories), vocab)

    # ------------------------------------------------------------------
    # 3. Local Dataset Generation & Residual Tree Count Verification
    # ------------------------------------------------------------------
    def test_03_local_dataset_and_residual_tree_count(self) -> None:
        train_raw = self.synth_df.iloc[:200].copy()
        val_raw = self.synth_df.iloc[200:280].copy()

        fb_db = FeedbackDatabase(site_id="client_test", db_path=os.path.join(self.temp_dir, "fb.db"))
        builder = LocalDatasetBuilder(site_id="client_test", feedback_db=fb_db, min_new_labels=1)

        train_df, val_df, stats = builder.build_local_datasets(
            df_base_train=train_raw,
            df_base_val=val_raw,
            only_untrained_feedback=False,
            require_min_labels=False,
        )
        self.assertEqual(stats["final_train_rows"], 200)
        self.assertEqual(stats["val_rows"], 80)

        for k_trees in [0, 2, 3]:
            trainer = LocalLightGBMTrainer(
                site_id="client_test",
                local_trees_per_round=k_trees,
                leaf_refit_decay=0.75,
            )
            updated_booster, metrics = trainer.train_local_round(
                global_booster=self.baseline_booster,
                df_train=train_df,
                df_val=val_df,
            )
            self.assertEqual(
                updated_booster.num_trees(),
                self.baseline_booster.num_trees() + k_trees,
            )
            topo_ok, mismatches = verify_shared_tree_topology(
                self.baseline_booster,
                updated_booster,
                num_shared_trees=self.baseline_booster.num_trees(),
            )
            self.assertTrue(topo_ok, f"Shared tree topology altered: {mismatches}")

    # ------------------------------------------------------------------
    # 4. Round-Trip Serialization & Privacy Payload Check
    # ------------------------------------------------------------------
    def test_04_round_trip_serialization_and_privacy(self) -> None:
        # Part A: Booster -> model_to_string -> booster_to_ndarray -> ndarray_to_booster -> predictions
        arr_list = booster_to_ndarray(self.baseline_booster)
        self.assertEqual(len(arr_list), 1)
        self.assertEqual(arr_list[0].dtype, np.uint8)

        payload_text = arr_list[0].tobytes().decode("utf-8")
        self.assertIn("Tree=0", payload_text)
        for forbidden_token in ["C_ORIG_", "C_DEST_", "SYN_TXN_", "ANALYST_", "Impersonation"]:
            self.assertNotIn(forbidden_token, payload_text)

        reconstructed = ndarray_to_booster(arr_list)
        X_test = align_and_validate_features(self.synth_df.iloc[:50])
        np.testing.assert_allclose(
            self.baseline_booster.predict(X_test),
            reconstructed.predict(X_test),
            rtol=1e-12,
            atol=1e-12,
        )

        # Part B: parse -> update_tree_leaves -> assemble_lgbm_booster -> Booster -> predictions
        parsed = parse_lgbm_model_string(self.baseline_booster.model_to_string())
        shifted_trees = []
        for t in parsed["trees"]:
            # Add exactly +0.05 to every leaf of each of the 4 trees -> raw score increases by +0.20
            shifted_trees.append(
                update_tree_leaves(
                    t,
                    t["leaf_value"] + 0.05,
                    t["leaf_weight"],
                    t["leaf_count"],
                )
            )
        assembled_booster, _ = assemble_lgbm_booster(
            parsed["header_lines"], shifted_trees, parsed["footer_block"]
        )
        orig_raw = self.baseline_booster.predict(X_test, raw_score=True)
        shifted_raw = assembled_booster.predict(X_test, raw_score=True)
        expected_shift = 0.05 * self.baseline_booster.num_trees()
        np.testing.assert_allclose(shifted_raw - orig_raw, expected_shift, rtol=1e-12, atol=1e-12)

    # ------------------------------------------------------------------
    # 5. LightGBM Tree Structure & Topology Integrity (Section 8)
    # ------------------------------------------------------------------
    def test_05_tree_topology_integrity_under_leaf_updates(self) -> None:
        X_sub = align_and_validate_features(self.synth_df.iloc[:120])
        y_sub = validate_labels(self.synth_df.iloc[:120]["app_fraud_label"])

        refitted = refit_booster_leaves_newton(
            self.baseline_booster, X_sub, y_sub, scale_pos_weight=5.0
        )

        base_parsed = parse_lgbm_model_string(self.baseline_booster.model_to_string())
        refit_parsed = parse_lgbm_model_string(refitted.model_to_string())

        self.assertEqual(len(base_parsed["trees"]), len(refit_parsed["trees"]))
        for t_idx in range(len(base_parsed["trees"])):
            sig_base = extract_tree_topology_signature(base_parsed["trees"][t_idx])
            sig_refit = extract_tree_topology_signature(refit_parsed["trees"][t_idx])
            self.assertEqual(sig_base, sig_refit)
            for key in [
                "split_feature",
                "threshold",
                "decision_type",
                "left_child",
                "right_child",
                "internal_value",
                "internal_weight",
                "internal_count",
            ]:
                self.assertIn(key, sig_base)
                self.assertEqual(sig_base[key], sig_refit[key])

    # ------------------------------------------------------------------
    # 6. Structural Aggregation Test: Hessian vs Sample Weighting (Section 10)
    # ------------------------------------------------------------------
    def test_06_structural_aggregation_hessian_vs_sample_exact_math(self) -> None:
        base_parsed = parse_lgbm_model_string(self.baseline_booster.model_to_string())
        num_base_trees = len(base_parsed["trees"])

        # Case 1: Proportional Hessians (Both Hessian-weighted and Sample-weighted equal 5.0)
        # Client A: n_A = 100, leaf_value = 2.0, leaf_hessian = 20.0
        # Client B: n_B = 300, leaf_value = 6.0, leaf_hessian = 60.0
        trees_a1, trees_b1 = [], []
        for t in base_parsed["trees"]:
            n_l = len(t["leaf_value"])
            trees_a1.append(
                update_tree_leaves(
                    t,
                    np.full(n_l, 2.0),
                    np.full(n_l, 20.0),
                    np.full(n_l, 100, dtype=np.int64),
                )
            )
            trees_b1.append(
                update_tree_leaves(
                    t,
                    np.full(n_l, 6.0),
                    np.full(n_l, 60.0),
                    np.full(n_l, 300, dtype=np.int64),
                )
            )
        booster_a1, _ = assemble_lgbm_booster(base_parsed["header_lines"], trees_a1, base_parsed["footer_block"])
        booster_b1, _ = assemble_lgbm_booster(base_parsed["header_lines"], trees_b1, base_parsed["footer_block"])

        agg_hess_1, _ = aggregate_boosters_hybrid(
            base_booster=self.baseline_booster,
            client_boosters=[booster_a1, booster_b1],
            client_weights=[100.0, 300.0],
            df_val=None,
            leaf_aggregation_mode="hessian",
            beta_shared_fixed=1.0,
        )
        agg_samp_1, _ = aggregate_boosters_hybrid(
            base_booster=self.baseline_booster,
            client_boosters=[booster_a1, booster_b1],
            client_weights=[100.0, 300.0],
            df_val=None,
            leaf_aggregation_mode="sample",
            beta_shared_fixed=1.0,
        )
        p_hess_1 = parse_lgbm_model_string(agg_hess_1.model_to_string())
        p_samp_1 = parse_lgbm_model_string(agg_samp_1.model_to_string())
        np.testing.assert_allclose(p_hess_1["trees"][0]["leaf_value"], 5.0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p_samp_1["trees"][0]["leaf_value"], 5.0, rtol=1e-12, atol=1e-12)

        # Case 2: Disproportionate Hessians (Proves Hessian-weighted != Sample-weighted)
        # Client A: n_A = 100, leaf_value = 2.0, leaf_hessian = 80.0
        # Client B: n_B = 300, leaf_value = 6.0, leaf_hessian = 20.0
        # Expected Hessian-weighted = (80*2 + 20*6) / (80 + 20) = 2.8
        # Expected Sample-weighted  = (100*2 + 300*6) / (100 + 300) = 5.0
        # Also append 1 residual tree per client:
        # Client A residual leaf = 4.0 -> scaled by gamma_A (0.25) = 1.0
        # Client B residual leaf = 8.0 -> scaled by gamma_B (0.75) = 6.0
        trees_a2, trees_b2 = [], []
        for t in base_parsed["trees"]:
            n_l = len(t["leaf_value"])
            trees_a2.append(
                update_tree_leaves(
                    t,
                    np.full(n_l, 2.0),
                    np.full(n_l, 80.0),
                    np.full(n_l, 100, dtype=np.int64),
                )
            )
            trees_b2.append(
                update_tree_leaves(
                    t,
                    np.full(n_l, 6.0),
                    np.full(n_l, 20.0),
                    np.full(n_l, 300, dtype=np.int64),
                )
            )
        res_tree_template = base_parsed["trees"][0]
        n_l0 = len(res_tree_template["leaf_value"])
        trees_a2.append(
            update_tree_leaves(
                res_tree_template,
                np.full(n_l0, 4.0),
                np.full(n_l0, 10.0),
                np.full(n_l0, 100, dtype=np.int64),
            )
        )
        trees_b2.append(
            update_tree_leaves(
                res_tree_template,
                np.full(n_l0, 8.0),
                np.full(n_l0, 30.0),
                np.full(n_l0, 300, dtype=np.int64),
            )
        )
        booster_a2, _ = assemble_lgbm_booster(base_parsed["header_lines"], trees_a2, base_parsed["footer_block"])
        booster_b2, _ = assemble_lgbm_booster(base_parsed["header_lines"], trees_b2, base_parsed["footer_block"])

        agg_hess_2, meta_h2 = aggregate_boosters_hybrid(
            base_booster=self.baseline_booster,
            client_boosters=[booster_a2, booster_b2],
            client_weights=[100.0, 300.0],
            df_val=None,
            leaf_aggregation_mode="hessian",
            beta_shared_fixed=1.0,
            alpha_res_fixed=1.0,
        )
        agg_samp_2, meta_s2 = aggregate_boosters_hybrid(
            base_booster=self.baseline_booster,
            client_boosters=[booster_a2, booster_b2],
            client_weights=[100.0, 300.0],
            df_val=None,
            leaf_aggregation_mode="sample",
            beta_shared_fixed=1.0,
            alpha_res_fixed=1.0,
        )

        p_hess_2 = parse_lgbm_model_string(agg_hess_2.model_to_string())
        p_samp_2 = parse_lgbm_model_string(agg_samp_2.model_to_string())

        # Shared trees: 2.8 for Hessian-weighted vs 5.0 for Sample-weighted
        np.testing.assert_allclose(p_hess_2["trees"][0]["leaf_value"], 2.8, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p_samp_2["trees"][0]["leaf_value"], 5.0, rtol=1e-12, atol=1e-12)
        # Summed Hessian weight = 80 + 20 = 100.0
        np.testing.assert_allclose(p_hess_2["trees"][0]["leaf_weight"], 100.0, rtol=1e-12, atol=1e-12)

        # Residual trees (indices 4 and 5): scaled by gamma_A=0.25 (4*0.25=1.0) and gamma_B=0.75 (8*0.75=6.0)
        self.assertEqual(agg_hess_2.num_trees(), num_base_trees + 2)
        np.testing.assert_allclose(p_hess_2["trees"][num_base_trees]["leaf_value"], 1.0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p_hess_2["trees"][num_base_trees + 1]["leaf_value"], 6.0, rtol=1e-12, atol=1e-12)

        # Verify raw log-odds score: 4 shared trees * 2.8 + residual_A (1.0) + residual_B (6.0) = 11.2 + 7.0 = 18.2
        X_test = align_and_validate_features(self.synth_df.iloc[:10])
        raw_preds = agg_hess_2.predict(X_test, raw_score=True)
        np.testing.assert_allclose(raw_preds, 4 * 2.8 + 1.0 + 6.0, rtol=1e-12, atol=1e-12)

    # ------------------------------------------------------------------
    # 7. Zero-Hessian, Missing-Leaf, Single-Class & Single-Client Edge Cases (Section 11)
    # ------------------------------------------------------------------
    def test_07_zero_hessian_missing_leaf_and_single_class_edge_cases(self) -> None:
        base_parsed = parse_lgbm_model_string(self.baseline_booster.model_to_string())

        # A. Zero-Hessian leaf (leaf 0 has Hessian=0 on both clients; leaf 1 has normal Hessians)
        trees_z1, trees_z2 = [], []
        for t in base_parsed["trees"]:
            n_l = len(t["leaf_value"])
            w1 = np.full(n_l, 20.0)
            w2 = np.full(n_l, 60.0)
            w1[0] = 0.0
            w2[0] = 0.0
            trees_z1.append(update_tree_leaves(t, np.full(n_l, 2.0), w1, np.zeros(n_l, dtype=np.int64)))
            trees_z2.append(update_tree_leaves(t, np.full(n_l, 6.0), w2, np.zeros(n_l, dtype=np.int64)))

        b_z1, _ = assemble_lgbm_booster(base_parsed["header_lines"], trees_z1, base_parsed["footer_block"])
        b_z2, _ = assemble_lgbm_booster(base_parsed["header_lines"], trees_z2, base_parsed["footer_block"])

        # Also test zero client_weights fallback ([0.0, 0.0] -> uniform 0.5, 0.5)
        agg_zero, meta_z = aggregate_boosters_hybrid(
            base_booster=self.baseline_booster,
            client_boosters=[b_z1, b_z2],
            client_weights=[0.0, 0.0],
            df_val=None,
            leaf_aggregation_mode="hessian",
            beta_shared_fixed=1.0,
        )
        p_zero = parse_lgbm_model_string(agg_zero.model_to_string())
        # Leaf 0 had 0 Hessian -> fallback to uniform sample weight (0.5*2 + 0.5*6 = 4.0)
        self.assertAlmostEqual(float(p_zero["trees"][0]["leaf_value"][0]), 4.0, places=10)
        # Leaf 1 had Hessians 20 and 60 -> (20*2 + 60*6)/80 = 5.0
        self.assertAlmostEqual(float(p_zero["trees"][0]["leaf_value"][1]), 5.0, places=10)
        self.assertEqual(meta_z["zero_hessian_fallback_leaves"], 4)

        # B. Single participating client
        agg_single, meta_single = aggregate_boosters_hybrid(
            base_booster=self.baseline_booster,
            client_boosters=[b_z1],
            client_weights=[150.0],
            df_val=None,
            leaf_aggregation_mode="hessian",
            beta_shared_fixed=1.0,
        )
        self.assertEqual(meta_single["client_count"], 1)
        self.assertEqual(meta_single["normalized_client_weights"], [1.0])

        # C. Single-class clients (all-0 labels and all-1 labels)
        df_all_neg = self.synth_df.iloc[:60].copy()
        df_all_neg["app_fraud_label"] = 0
        df_all_pos = self.synth_df.iloc[:60].copy()
        df_all_pos["app_fraud_label"] = 1

        trainer = LocalLightGBMTrainer(site_id="edge_site", local_trees_per_round=2)
        booster_neg, _ = trainer.train_local_round(self.baseline_booster, df_all_neg, df_all_neg)
        booster_pos, _ = trainer.train_local_round(self.baseline_booster, df_all_pos, df_all_pos)

        X_check = align_and_validate_features(self.synth_df.iloc[:20])
        self.assertTrue(np.all(np.isfinite(booster_neg.predict(X_check))))
        self.assertTrue(np.all(np.isfinite(booster_pos.predict(X_check))))

    # ------------------------------------------------------------------
    # 8. Validation Split Separation, Versioning, Rollback & Reproducibility
    # ------------------------------------------------------------------
    def test_08_validation_split_separation_versioning_and_rollback(self) -> None:
        # Verify disjoint tuning and gate validation splits
        df_val_test = self.synth_df.copy()
        df_val_test["step"] = np.linspace(551, 650, len(df_val_test)).astype(int)
        df_tune, df_gate = split_validation_tune_and_gate(df_val_test)
        self.assertTrue((df_tune["step"] <= 600).all())
        self.assertTrue((df_gate["step"] > 600).all())
        self.assertEqual(len(df_tune) + len(df_gate), len(df_val_test))

        reg_root = os.path.join(self.temp_dir, "models", "app")
        registry = APPModelRegistry(models_root=reg_root)

        passed, val_report = validate_candidate_global_model(
            candidate_booster=self.baseline_booster,
            reference_booster=self.baseline_booster,
            df_val=df_gate,
        )
        self.assertTrue(passed)

        next_v = registry.get_next_available_version()
        fl_meta = registry.register_federated_model(
            version=next_v,
            booster=self.baseline_booster,
            training_round=1,
            client_count=3,
            training_sample_count=450,
            positive_sample_count=60,
            evaluation_metrics=val_report["candidate_val_metrics"],
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
            thresholds=val_report["candidate_thresholds"],
        )
        self.assertEqual(fl_meta.model_version, next_v)

        # Verify `.txt` and `.pkl` exact parity
        v_dir = registry.get_version_dir(next_v)
        booster_txt = lgb.Booster(model_file=os.path.join(v_dir, "model.txt"))
        with open(os.path.join(v_dir, "model.pkl"), "rb") as f:
            wrapper_pkl: BoosterWrapperClassifier = pickle.load(f)

        X_gate = align_and_validate_features(df_gate)
        np.testing.assert_allclose(
            booster_txt.predict(X_gate),
            wrapper_pkl.predict_proba(X_gate)[:, 1],
            rtol=1e-12,
            atol=1e-12,
        )

        # Simulate corrupted candidate failing validation -> verify rejection & rollback
        parsed = parse_lgbm_model_string(self.baseline_booster.model_to_string())
        inverted_trees = [update_tree_leaves(t, -t["leaf_value"]) for t in parsed["trees"]]
        corrupted_booster, _ = assemble_lgbm_booster(
            parsed["header_lines"], inverted_trees, parsed["footer_block"]
        )

        passed_bad, bad_report = validate_candidate_global_model(
            candidate_booster=corrupted_booster,
            reference_booster=self.baseline_booster,
            df_val=df_gate,
        )
        self.assertFalse(passed_bad)

        bad_meta = registry.register_federated_model(
            version="APP_FL_v2_bad",
            booster=corrupted_booster,
            training_round=2,
            client_count=3,
            training_sample_count=450,
            positive_sample_count=60,
            evaluation_metrics=bad_report["candidate_val_metrics"],
            parent_model_version=next_v,
            promotion_status=ModelPromotionStatus.REJECTED,
            thresholds=bad_report["candidate_thresholds"],
        )
        self.assertEqual(bad_meta.promotion_status, ModelPromotionStatus.REJECTED)
        with self.assertRaises(ValueError):
            registry.promote_model("APP_FL_v2_bad", ModelPromotionStatus.DEPLOYED)
        self.assertEqual(registry.list_versions()["index"]["deployed_inference_version"], "APP_B_v1")

    # ------------------------------------------------------------------
    # 9. End-to-End FastAPI Prediction, Feedback & Registry Test
    # ------------------------------------------------------------------
    def test_09_end_to_end_api_prediction_feedback_and_registry(self) -> None:
        c1_db_path = os.path.join(PROJECT_ROOT, "app_fl", "sites_data", "client_1", "feedback.db")
        c1_db_backup = None
        if os.path.exists(c1_db_path):
            with open(c1_db_path, "rb") as f:
                c1_db_backup = f.read()
        try:
            with TestClient(fastapi_app) as client:
                resp_health = client.get("/health")
                self.assertEqual(resp_health.status_code, 200)
                self.assertEqual(resp_health.json()["status"], "healthy")

                txn_payload = {
                    "transaction_id": "E2E_TEST_TXN_001",
                    "type": "TRANSFER",
                    "amount": 185000.0,
                    "isFlaggedFraud": 0,
                    "transaction_hour": 3,
                    "transaction_day": 14,
                    "is_weekend": 1,
                    "customer_transaction_count": 12,
                    "customer_avg_transaction": 1200.0,
                    "customer_std_transaction": 350.0,
                    "customer_max_transaction": 2500.0,
                    "customer_amount_zscore": 14.5,
                    "amount_vs_average_ratio": 154.1,
                    "days_since_first_transaction": 240,
                    "beneficiary_transaction_count": 1,
                    "beneficiary_total_received": 185000.0,
                    "beneficiary_avg_received": 185000.0,
                    "beneficiary_unique_senders": 9,
                    "is_new_beneficiary": 1,
                    "balance_change_ratio": -0.98,
                    "transfer_percentage_of_balance": 0.98,
                    "large_transfer_flag": 1,
                    "round_amount_flag": 1,
                    "high_risk_amount_flag": 1,
                    "transaction_velocity_1h": 3,
                    "transaction_velocity_24h": 6,
                    "customer_age": 68,
                    "account_age_days": 950,
                    "salary_band": "Medium",
                    "employment_status": "Retired",
                    "beneficiary_age_days": 2,
                    "beneficiary_risk_score": 0.92,
                    "cop_result": "FAIL",
                    "cop_override": 1,
                    "call_before_transaction": 1,
                    "sms_before_transaction": 1,
                    "victim_previous_fraud_count": 0,
                    "victim_risk_score": 0.85,
                    "beneficiary_known": 0,
                    "first_time_payee": 1,
                }
                resp_pred = client.post("/predict", json=txn_payload)
                self.assertEqual(resp_pred.status_code, 200)
                pred_data = resp_pred.json()
                self.assertEqual(pred_data["transaction_id"], "E2E_TEST_TXN_001")
                self.assertGreater(pred_data["fraud_probability"], 0.90)

                fb_payload = {
                    "transaction_id": "E2E_TEST_TXN_001",
                    "site_id": "client_1",
                    "model_name": pred_data["model"],
                    "model_version": pred_data.get("model_version", "APP_B_v1"),
                    "prediction": pred_data["prediction"],
                    "fraud_probability": pred_data["fraud_probability"],
                    "risk_level": pred_data["risk_level"],
                    "ground_truth": "CONFIRMED_FRAUD",
                    "reviewer_id": "ANALYST_E2E_01",
                    "reviewer_notes": "Confirmed impersonation APP fraud via customer call",
                    "step": 520,
                    "features": txn_payload,
                }
                resp_fb = client.post("/feedback", json=fb_payload)
                self.assertEqual(resp_fb.status_code, 200)
                fb_res = resp_fb.json()
                self.assertEqual(fb_res["ground_truth"], "CONFIRMED_FRAUD")
                self.assertTrue(fb_res["eligible_for_training"])

                resp_reg = client.get("/registry/models")
                self.assertEqual(resp_reg.status_code, 200)
                reg_data = resp_reg.json()
                self.assertIn("APP_B_v1", reg_data["models"])
        finally:
            if c1_db_backup is not None:
                with open(c1_db_path, "wb") as f:
                    f.write(c1_db_backup)

    # ------------------------------------------------------------------
    # 10. Gate-Validation Report Threshold Representation Verification
    # ------------------------------------------------------------------
    def test_10_gate_validation_report_threshold_representation(self) -> None:
        """
        Verifies that Section 2 of APP_FL_EVALUATION_REPORT.md explicitly distinguishes
        between:
        1. Federated metrics at fixed baseline thresholds (0.998786 / 0.001162)
        2. Federated metrics at gate-calibrated thresholds (0.997316 / 0.001087)
        and preserves Section 3 untouched test set evaluations without silent overwrites.
        """
        orchestrator = APPFederatedOrchestrator()
        report = orchestrator.regenerate_evaluation_report(target_version="APP_FL_v1")

        # Check dictionary structure
        val_comp = report["validation_split_comparison"]
        self.assertIn("baseline_APP_B_v1", val_comp)
        self.assertIn("federated_fixed_thresholds", val_comp)
        self.assertIn("federated_calibrated_thresholds", val_comp)
        self.assertIn("calibrated_thresholds", val_comp)

        # Check values
        fixed_recall = val_comp["federated_fixed_thresholds"]["at_01_fpr"]["recall"]
        cal_recall = val_comp["federated_calibrated_thresholds"]["at_01_fpr"]["recall"]
        self.assertAlmostEqual(fixed_recall, 0.901554, places=4)
        self.assertAlmostEqual(cal_recall, 0.991364, places=4)

        # Verify generated Markdown report file
        report_path = os.path.join(PROJECT_ROOT, "docs", "APP_FL_EVALUATION_REPORT.md")
        self.assertTrue(os.path.exists(report_path))
        with open(report_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Section 2 headers and content
        self.assertIn("## 2. Disjoint Gate Validation Set Comparison", content)
        self.assertIn("Baseline (`APP_B_v1` Fixed Threshold `0.998786`)", content)
        self.assertIn("Federated (`APP_FL_v1` Fixed Baseline Threshold `0.998786`)", content)
        self.assertIn("Federated (`APP_FL_v1` Gate-Calibrated Threshold", content)
        self.assertIn("90.16%", content)
        self.assertIn("99.14%", content)

        # Section 3 headers and content preserved
        self.assertIn("## 3. Untouched Final Test Set Comparison", content)
        self.assertIn("Federated (`APP_FL_v1` Fixed Threshold)", content)
        self.assertIn("Federated (`APP_FL_v1` Gate-Calibrated Threshold)", content)
        self.assertIn("90.37%", content)
        self.assertIn("99.22%", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
