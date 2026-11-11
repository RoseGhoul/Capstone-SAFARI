"""
tests/test_stage2a_model_threshold_consistency.py
=================================================
Phase 3B Stage 2A Regression Test Suite:
Comprehensive verification of model artifact equivalence (F-01),
safe pickle deserialization trust boundaries, and decision threshold
validity, ordering, consistency, and preservation (F-07).
"""

import hashlib
import io
import json
import math
import os
import pickle
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd
import lightgbm as lgb

from app_fl.client.model_manager import (
    BoosterWrapperClassifier,
    assemble_lgbm_booster,
    load_baseline_booster,
    parse_lgbm_model_string,
    save_booster_artifacts,
    update_tree_leaves,
)
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    CATEGORICAL_VOCABS,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.schemas import DPClassification, ModelPromotionStatus
from app_fl.server.model_registry import (
    APPModelRegistry,
    _SafeModelUnpickler,
    _generate_deterministic_verification_data,
    _verify_model_artifact_and_threshold_consistency,
)


class TestStage2AModelThresholdConsistency(unittest.TestCase):
    """
    Test suite for Phase 3B Stage 2A remediating F-01 and F-07.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_stage2a_")
        self.models_root = os.path.join(self.test_dir, "models", "app")
        self.baseline_dir = os.path.join(self.models_root, "baseline", "APP_B_v1")
        self.federated_dir = os.path.join(self.models_root, "federated")
        os.makedirs(self.baseline_dir, exist_ok=True)
        os.makedirs(self.federated_dir, exist_ok=True)

        self.index_path = os.path.join(self.models_root, "registry_index.json")
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "baseline_version": "APP_B_v1",
                    "active_fl_version": "APP_B_v1",
                    "deployed_inference_version": "APP_B_v1",
                    "versions": ["APP_B_v1"],
                },
                f,
                indent=2,
            )

        # Baseline booster (read-only reference)
        self.base_booster = load_baseline_booster()

        # Copy baseline artifacts into temporary baseline registry
        save_booster_artifacts(self.base_booster, self.baseline_dir, threshold=THRESHOLD_STRICT_01_FPR)
        with open(os.path.join(self.baseline_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_version": "APP_B_v1",
                    "model_type": "LightGBM_GBDT_39F",
                    "promotion_status": "deployed",
                    "num_trees": int(self.base_booster.num_trees()),
                    "thresholds": {
                        "strict_01_fpr": THRESHOLD_STRICT_01_FPR,
                        "standard_10_fpr": THRESHOLD_STANDARD_10_FPR,
                    },
                },
                f,
                indent=2,
            )

        self.registry = APPModelRegistry(
            models_root=self.models_root,
            require_performance_validation=False,
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Safe Deserialization & Pickle Trust Boundary Tests
    # -------------------------------------------------------------------------

    def test_01_safe_unpickler_allows_legitimate_classes(self):
        """Verify _SafeModelUnpickler successfully deserializes legitimate BoosterWrapperClassifier."""
        model_str = self.base_booster.model_to_string()
        wrapper = BoosterWrapperClassifier(booster_model_str=model_str, threshold=0.95)
        pickled_bytes = pickle.dumps(wrapper)

        loaded = _SafeModelUnpickler(io.BytesIO(pickled_bytes)).load()
        self.assertIsInstance(loaded, BoosterWrapperClassifier)
        self.assertEqual(loaded.threshold, 0.95)
        self.assertEqual(int(loaded.booster_.num_trees()), int(self.base_booster.num_trees()))

    def test_02_safe_unpickler_blocks_malicious_os_system(self):
        """Verify _SafeModelUnpickler rejects untrusted classes (e.g. os.system) without executing."""
        class MaliciousPayload:
            def __reduce__(self):
                import os
                return (os.system, ("echo COMPROMISED",))

        evil_bytes = pickle.dumps(MaliciousPayload())
        with self.assertRaises(pickle.UnpicklingError) as ctx:
            _SafeModelUnpickler(io.BytesIO(evil_bytes)).load()
        self.assertIn("Blocked untrusted class", str(ctx.exception))

    def test_03_safe_unpickler_blocks_subprocess_popen(self):
        """Verify _SafeModelUnpickler rejects subprocess execution attempts."""
        class MaliciousSubprocess:
            def __reduce__(self):
                import subprocess
                return (subprocess.Popen, (["dir"],))

        evil_bytes = pickle.dumps(MaliciousSubprocess())
        with self.assertRaises(pickle.UnpicklingError) as ctx:
            _SafeModelUnpickler(io.BytesIO(evil_bytes)).load()
        self.assertIn("Blocked untrusted class", str(ctx.exception))

    def test_04_safe_unpickler_blocks_arbitrary_eval(self):
        """Verify _SafeModelUnpickler rejects builtins.eval / exec."""
        class MaliciousEval:
            def __reduce__(self):
                return (eval, ("1 + 1",))

        evil_bytes = pickle.dumps(MaliciousEval())
        with self.assertRaises(pickle.UnpicklingError) as ctx:
            _SafeModelUnpickler(io.BytesIO(evil_bytes)).load()
        self.assertIn("Blocked untrusted class", str(ctx.exception))

    def test_05_corrupted_or_zero_byte_pickle_fails_closed(self):
        """Verify 0-byte or corrupted model.pkl fails verification cleanly."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={},
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        pkl_path = os.path.join(self.registry.get_version_dir(v2), "model.pkl")

        # Zero-byte model.pkl
        with open(pkl_path, "wb") as f:
            pass
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertIn("empty (0 bytes)", str(ctx.exception))

        # Corrupted bytes in model.pkl
        with open(pkl_path, "wb") as f:
            f.write(b"NOT_A_VALID_PICKLE_STREAM")
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertTrue(
            "Model pickle security verification failed" in str(ctx.exception)
            or "Corrupted or invalid model.pkl" in str(ctx.exception)
        )

    # -------------------------------------------------------------------------
    # 2. Model Equivalence & Deterministic Prediction Parity Tests (F-01)
    # -------------------------------------------------------------------------

    def test_06_matched_model_artifacts_pass_verification(self):
        """Verify a registered model with matching model.txt and model.pkl passes promotion verification."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={
                "validation_gate": {
                    "candidate_thresholds": {
                        "strict_01_fpr": 0.90,
                        "standard_10_fpr": 0.20,
                    }
                }
            },
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        report = self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertTrue(report["verified"])
        self.assertTrue(report["passed"])
        self.assertTrue(report["artifact_consistency"]["prediction_parity"])
        self.assertTrue(report["artifact_consistency"]["threshold_consistency"])

    def test_07_mismatched_tree_count_fails_closed(self):
        """Verify tree count discrepancy between model.txt and model.pkl fails verification."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={},
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        v_dir = self.registry.get_version_dir(v2)
        pkl_path = os.path.join(v_dir, "model.pkl")

        # Craft wrapper with a 2-tree booster using assemble_lgbm_booster while model.txt has 4 trees
        parsed = parse_lgbm_model_string(self.base_booster.model_to_string())
        sub_booster, sub_str = assemble_lgbm_booster(
            parsed["header_lines"], parsed["trees"][:2], parsed["footer_block"]
        )
        fake_wrapper = BoosterWrapperClassifier(booster_model_str=sub_str, threshold=THRESHOLD_STRICT_01_FPR)
        with open(pkl_path, "wb") as f:
            pickle.dump(fake_wrapper, f)

        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertIn("Model tree count mismatch", str(ctx.exception))

    def test_08_swapped_booster_prediction_divergence_fails_closed(self):
        """Verify model.pkl with different leaf weights (different predictions) fails prediction parity check."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={},
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        v_dir = self.registry.get_version_dir(v2)
        pkl_path = os.path.join(v_dir, "model.pkl")

        # Tamper with leaf weights cleanly using update_tree_leaves to cause prediction divergence
        parsed = parse_lgbm_model_string(self.base_booster.model_to_string())
        mod_trees = list(parsed["trees"])
        mod_trees[0] = update_tree_leaves(mod_trees[0], mod_trees[0]["leaf_value"] * 5.0)
        diff_booster, diff_str = assemble_lgbm_booster(
            parsed["header_lines"], mod_trees, parsed["footer_block"]
        )
        tampered_wrapper = BoosterWrapperClassifier(booster_model_str=diff_str, threshold=THRESHOLD_STRICT_01_FPR)
        with open(pkl_path, "wb") as f:
            pickle.dump(tampered_wrapper, f)

        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertTrue(
            "Prediction parity failure" in str(ctx.exception)
            or "Model leaf value mismatch" in str(ctx.exception)
        )

    def test_09_wrapper_missing_booster_attribute_fails_closed(self):
        """Verify a pickle containing a non-booster object fails verification."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={},
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        v_dir = self.registry.get_version_dir(v2)
        pkl_path = os.path.join(v_dir, "model.pkl")

        # Store an innocuous dict instead of a classifier wrapper
        with open(pkl_path, "wb") as f:
            pickle.dump({"dummy": "value"}, f)

        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertIn("Invalid model wrapper in 'model.pkl'", str(ctx.exception))

    def test_10_deterministic_verification_data_generation(self):
        """Verify deterministic verification fixture adheres strictly to the 39-feature schema."""
        synth_df = _generate_deterministic_verification_data()
        self.assertEqual(len(synth_df), 10)
        self.assertEqual(list(synth_df.columns), list(APP_MODEL_B_FEATURES))

        # Check categorical columns have valid categories
        for col, vocab in CATEGORICAL_VOCABS.items():
            self.assertIn(col, synth_df.columns)
            self.assertEqual(list(synth_df[col].cat.categories), vocab)

        # Confirm Booster and Wrapper produce identical predictions
        preds_booster = self.base_booster.predict(synth_df)
        wrapper = BoosterWrapperClassifier(self.base_booster.model_to_string(), threshold=0.998786)
        preds_wrapper_proba = wrapper.predict_proba(synth_df)

        self.assertEqual(preds_wrapper_proba.shape, (10, 2))
        np.testing.assert_allclose(preds_wrapper_proba[:, 0] + preds_wrapper_proba[:, 1], 1.0, atol=1e-6)
        np.testing.assert_allclose(preds_booster, preds_wrapper_proba[:, 1], atol=1e-5)

        # Confirm binary predict decisions align with threshold
        preds_class = wrapper.predict(synth_df)
        expected_class = (preds_booster >= 0.998786).astype(np.int32)
        np.testing.assert_array_equal(preds_class, expected_class)

    # -------------------------------------------------------------------------
    # 3. Decision Threshold Validity, Ordering & Consistency Tests (F-07)
    # -------------------------------------------------------------------------

    def test_11_threshold_ordering_violation_fails_closed(self):
        """Verify threshold ordering violation (standard >= strict) is rejected."""
        v2 = "APP_FL_v2"
        # Attempt to register with reversed thresholds: standard (0.95) > strict (0.10)
        with self.assertRaises(ValueError) as ctx:
            self.registry.register_federated_model(
                version=v2,
                booster=self.base_booster,
                training_round=1,
                client_count=3,
                training_sample_count=300,
                positive_sample_count=15,
                evaluation_metrics={},
                parent_model_version="APP_B_v1",
                promotion_status=ModelPromotionStatus.VALIDATED,
                thresholds={"strict_01_fpr": 0.10, "standard_10_fpr": 0.95},
            )
        self.assertIn("Threshold ordering violation", str(ctx.exception))

    def test_12_non_finite_or_out_of_bounds_thresholds_fail_closed(self):
        """Verify NaN, Inf, negative, or > 1.0 threshold values fail registration and promotion."""
        v2 = "APP_FL_v2"
        # Negative threshold
        with self.assertRaises(ValueError) as ctx:
            self.registry.register_federated_model(
                version=v2,
                booster=self.base_booster,
                training_round=1,
                client_count=3,
                training_sample_count=300,
                positive_sample_count=15,
                evaluation_metrics={},
                parent_model_version="APP_B_v1",
                promotion_status=ModelPromotionStatus.VALIDATED,
                thresholds={"strict_01_fpr": -0.5, "standard_10_fpr": 0.01},
            )
        self.assertIn("must be a finite float in (0.0, 1.0]", str(ctx.exception))

        # Threshold > 1.0
        with self.assertRaises(ValueError) as ctx:
            self.registry.register_federated_model(
                version=v2,
                booster=self.base_booster,
                training_round=1,
                client_count=3,
                training_sample_count=300,
                positive_sample_count=15,
                evaluation_metrics={},
                parent_model_version="APP_B_v1",
                promotion_status=ModelPromotionStatus.VALIDATED,
                thresholds={"strict_01_fpr": 1.5, "standard_10_fpr": 0.01},
            )
        self.assertIn("must be a finite float in (0.0, 1.0]", str(ctx.exception))

        # NaN threshold
        with self.assertRaises(ValueError) as ctx:
            self.registry.register_federated_model(
                version=v2,
                booster=self.base_booster,
                training_round=1,
                client_count=3,
                training_sample_count=300,
                positive_sample_count=15,
                evaluation_metrics={},
                parent_model_version="APP_B_v1",
                promotion_status=ModelPromotionStatus.VALIDATED,
                thresholds={"strict_01_fpr": float("nan"), "standard_10_fpr": 0.01},
            )
        self.assertIn("must be a finite float in (0.0, 1.0]", str(ctx.exception))

    def test_13_serialized_wrapper_threshold_mismatch_fails_closed(self):
        """Verify mismatch between metadata strict threshold and model.pkl wrapper threshold is caught."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={
                "validation_gate": {
                    "candidate_thresholds": {
                        "strict_01_fpr": 0.90,
                        "standard_10_fpr": 0.20,
                    }
                }
            },
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        v_dir = self.registry.get_version_dir(v2)
        pkl_path = os.path.join(v_dir, "model.pkl")

        # Tamper with model.pkl threshold: set to 0.50 while metadata has 0.90
        wrapper = BoosterWrapperClassifier(self.base_booster.model_to_string(), threshold=0.50)
        with open(pkl_path, "wb") as f:
            pickle.dump(wrapper, f)

        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertIn("Threshold mismatch between metadata and model.pkl", str(ctx.exception))

    def test_14_calibrated_threshold_baseline_overwrite_fails_closed(self):
        """Verify tampering that overwrites calibrated threshold with baseline threshold is rejected."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={},
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
            thresholds={
                "strict_01_fpr": 0.92,
                "standard_10_fpr": 0.10,
                "calibrated_strict_01_fpr": 0.92,
                "calibrated_standard_10_fpr": 0.10,
            },
        )
        v_dir = self.registry.get_version_dir(v2)
        meta_path = os.path.join(v_dir, "metadata.json")

        # Simulate adversarial tamper: overwrite strict_01_fpr with baseline constant 0.998786
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["thresholds"]["strict_01_fpr"] = THRESHOLD_STRICT_01_FPR  # 0.998786 != 0.92
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertIn("Baseline threshold must not overwrite calibrated threshold", str(ctx.exception))

    # -------------------------------------------------------------------------
    # 4. Post-Training Evaluation Synchronization Tests (F-07)
    # -------------------------------------------------------------------------

    def test_15_record_post_training_evaluation_synchronizes_wrapper_and_metadata(self):
        """Verify record_post_training_evaluation updates both metadata and model.pkl wrapper threshold."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={},
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )

        new_cal_strict = 0.8844
        new_cal_std = 0.0512

        # Record post-training evaluation with new calibrated thresholds
        updated_meta = self.registry.record_post_training_evaluation(
            version=v2,
            calibrated_thresholds={
                "strict_01_fpr": new_cal_strict,
                "standard_10_fpr": new_cal_std,
            },
        )
        self.assertEqual(updated_meta["thresholds"]["strict_01_fpr"], new_cal_strict)
        self.assertEqual(updated_meta["thresholds"]["calibrated_strict_01_fpr"], new_cal_strict)

        # Verify model.pkl was synchronized
        v_dir = self.registry.get_version_dir(v2)
        pkl_path = os.path.join(v_dir, "model.pkl")
        with open(pkl_path, "rb") as f:
            loaded_wrapper = _SafeModelUnpickler(f).load()
        self.assertAlmostEqual(loaded_wrapper.threshold, new_cal_strict, places=6)

        # Verify model now passes promotion verification with synchronized threshold
        report = self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertTrue(report["verified"])
        self.assertTrue(report["passed"])
        self.assertEqual(report["thresholds"]["strict_01_fpr"], new_cal_strict)

    def test_16_record_post_training_evaluation_rejects_ordering_violation(self):
        """Verify record_post_training_evaluation rejects calibrated threshold ordering violation."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={},
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )

        with self.assertRaises(ValueError) as ctx:
            self.registry.record_post_training_evaluation(
                version=v2,
                calibrated_thresholds={
                    "strict_01_fpr": 0.20,
                    "standard_10_fpr": 0.80,  # standard > strict
                },
            )
        self.assertIn("Threshold ordering violation in calibrated_thresholds", str(ctx.exception))

    def test_17_record_post_training_evaluation_on_baseline_raises_permission_error(self):
        """Verify immutable baseline model APP_B_v1 cannot have evaluation or thresholds modified."""
        with self.assertRaises(PermissionError):
            self.registry.record_post_training_evaluation(
                version="APP_B_v1",
                calibrated_thresholds={"strict_01_fpr": 0.90, "standard_10_fpr": 0.10},
            )

    # -------------------------------------------------------------------------
    # 5. Baseline Immutability & Rejection Failsafe Tests
    # -------------------------------------------------------------------------

    def test_18_baseline_model_cannot_be_promoted(self):
        """Verify APP_B_v1 cannot be promoted via verify_model_for_promotion."""
        with self.assertRaises(PermissionError):
            self.registry.verify_model_for_promotion("APP_B_v1")

    def test_19_rejected_model_cannot_be_promoted_even_if_artifacts_valid(self):
        """Verify a model with promotion_status='rejected' cannot be promoted."""
        v2 = "APP_FL_v2"
        self.registry.register_federated_model(
            version=v2,
            booster=self.base_booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={},
            parent_model_version="APP_B_v1",
            promotion_status=ModelPromotionStatus.REJECTED,
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(v2, require_accountant_state=False)
        self.assertIn("terminal state", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
