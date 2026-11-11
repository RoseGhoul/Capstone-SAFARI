"""
Isolated Unit and Regression Tests for Safe Model Versioning, Registration,
Lifecycle Separation, Cross-Session Parent Selection, and Promotion Guards.

All tests operate in strict isolation using tempfile.TemporaryDirectory.
They NEVER modify the real registry index, model artifacts, or serving state.
"""

import ast
import concurrent.futures
import hashlib
import inspect
import json
import os
import shutil
import tempfile
from typing import Optional
import unittest
from unittest.mock import patch, MagicMock

import flwr as fl
from flwr.common import FitRes, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
import lightgbm as lgb
import numpy as np
import pandas as pd

from app_fl.client.model_manager import (
    assemble_lgbm_booster,
    booster_to_ndarray,
    parse_lgbm_model_string,
    update_tree_leaves,
)
from app_fl.common.config import APP_MODEL_B_FEATURES, CATEGORICAL_VOCABS
from app_fl.common.dp_accountant import RDPPrivacyAccountant
from app_fl.common.schemas import DPClassification, ModelPromotionStatus
from app_fl.orchestrator import APPFederatedOrchestrator
from app_fl.server.model_registry import APPModelRegistry, classify_and_verify_dp_metadata
from app_fl.server.strategy import LightGBMHybridFedStrategy


def create_dummy_booster(num_trees: int = 2) -> lgb.Booster:
    """Creates a minimal in-memory LightGBM booster matching the 39 APP_MODEL_B_FEATURES and CATEGORICAL_VOCABS."""
    np.random.seed(42)
    num_rows = 30
    data = {}
    for col in APP_MODEL_B_FEATURES:
        if col in CATEGORICAL_VOCABS:
            vocab = CATEGORICAL_VOCABS[col]
            vals = [vocab[i % len(vocab)] for i in range(num_rows)]
            data[col] = pd.Series(
                vals, dtype=pd.CategoricalDtype(categories=vocab, ordered=False)
            )
        else:
            data[col] = np.random.randn(num_rows)
    df_x = pd.DataFrame(data)[APP_MODEL_B_FEATURES]
    y = np.random.randint(0, 2, num_rows)
    ds = lgb.Dataset(df_x, label=y)
    params = {
        "objective": "binary",
        "num_leaves": 4,
        "learning_rate": 0.1,
        "verbosity": -1,
        "min_child_samples": 2,
    }
    return lgb.train(params, ds, num_boost_round=num_trees)


def create_dp_sanitized_booster(num_trees: int = 2) -> lgb.Booster:
    """Creates a minimal LightGBM booster with all tree leaf_count arrays zeroed out for Record-Level DP."""
    booster = create_dummy_booster(num_trees=num_trees)
    parsed = parse_lgbm_model_string(booster.model_to_string())
    sanitized_trees = []
    for t in parsed["trees"]:
        zero_counts = np.zeros_like(t["leaf_count"], dtype=np.int64)
        sanitized_trees.append(
            update_tree_leaves(
                t,
                new_leaf_value=t["leaf_value"],
                new_leaf_weight=t["leaf_weight"],
                new_leaf_count=zero_counts,
            )
        )
    dp_booster, _ = assemble_lgbm_booster(
        parsed["header_lines"], sanitized_trees, parsed["footer_block"]
    )
    return dp_booster


def create_dummy_val_df(num_rows: int = 40) -> pd.DataFrame:
    """Creates a synthetic DataFrame matching the 39 model features with step column."""
    data = {col: np.random.randn(num_rows) for col in APP_MODEL_B_FEATURES}
    data["isFraud"] = np.random.randint(0, 2, num_rows)
    data["step"] = np.linspace(551, 650, num_rows).astype(int)
    return pd.DataFrame(data)


def make_valid_validation_gate(
    candidate_version: Optional[str] = None,
    strict_fpr: float = 0.90,
    standard_fpr: float = 0.20,
    roc_auc: float = 0.99,
    pr_auc: float = 0.85,
    pr_auc_delta: float = 0.0,
    recall_01_delta: float = -0.01,
) -> Dict[str, Any]:
    gate: Dict[str, Any] = {
        "passed": True,
        "candidate_val_metrics": {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "at_01_fpr": {"recall": 0.92},
        },
        "reference_val_metrics": {
            "pr_auc": pr_auc - pr_auc_delta,
            "roc_auc": roc_auc,
            "at_01_fpr": {"recall": 0.92 - recall_01_delta},
        },
        "candidate_thresholds": {
            "strict_01_fpr": strict_fpr,
            "standard_10_fpr": standard_fpr,
        },
        "pr_auc_delta": pr_auc_delta,
        "recall_01_delta": recall_01_delta,
    }
    if candidate_version is not None:
        gate["candidate_version"] = candidate_version
    return gate


def calculate_dir_file_hashes(dir_path: str) -> dict:
    """Calculates SHA-256 for all regular files directly inside a directory."""
    hashes = {}
    if not os.path.exists(dir_path):
        return hashes
    for fname in sorted(os.listdir(dir_path)):
        fpath = os.path.join(dir_path, fname)
        if os.path.isfile(fpath):
            with open(fpath, "rb") as f:
                hashes[fname] = hashlib.sha256(f.read()).hexdigest()
    return hashes


class TestVersionAllocation(unittest.TestCase):
    """Verifies dynamic version calculation and edge case handling."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.registry = APPModelRegistry(models_root=self.temp_dir)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_allocates_next_unused_version_from_registry_and_directory(self):
        next_v = self.registry.get_next_available_version()
        self.assertEqual(next_v, "APP_FL_v2")

    def test_does_not_reuse_version_existing_only_on_disk(self):
        v5_dir = os.path.join(self.registry.federated_dir, "APP_FL_v5")
        os.makedirs(v5_dir, exist_ok=True)

        next_v = self.registry.get_next_available_version()
        self.assertEqual(next_v, "APP_FL_v6")

    def test_does_not_reuse_version_existing_only_in_registry(self):
        idx = self.registry._load_index()
        idx["versions"].append("APP_FL_v8")
        self.registry._save_index(idx)

        next_v = self.registry.get_next_available_version()
        self.assertEqual(next_v, "APP_FL_v9")

    def test_ignores_unrelated_suffix_patterns(self):
        idx = self.registry._load_index()
        idx["versions"].extend(["APP_FL_SAMP_v1", "APP_FL_custom_experiment", "APP_FL_v2_bad"])
        self.registry._save_index(idx)

        samp_dir = os.path.join(self.registry.federated_dir, "APP_FL_SAMP_v1")
        os.makedirs(samp_dir, exist_ok=True)

        next_v = self.registry.get_next_available_version()
        self.assertEqual(next_v, "APP_FL_v2")

    def test_handles_empty_or_missing_registry_safely(self):
        empty_root = os.path.join(self.temp_dir, "empty_models")
        os.makedirs(empty_root, exist_ok=True)
        empty_reg = APPModelRegistry(models_root=empty_root)
        idx = {"versions": []}
        empty_reg._save_index(idx)
        shutil.rmtree(empty_reg.federated_dir, ignore_errors=True)
        os.makedirs(empty_reg.federated_dir, exist_ok=True)

        next_v = empty_reg.get_next_available_version()
        self.assertEqual(next_v, "APP_FL_v1")

    def test_round_number_decoupled_from_version(self):
        idx = self.registry._load_index()
        for i in range(2, 11):
            idx["versions"].append(f"APP_FL_v{i}")
        self.registry._save_index(idx)

        allocated_version = self.registry.get_next_available_version()
        self.assertEqual(allocated_version, "APP_FL_v11")
        self.assertNotEqual(allocated_version, "APP_FL_v1")

    def test_corrupted_json_in_index_raises_json_decode_error(self):
        with open(self.registry.index_path, "w", encoding="utf-8") as f:
            f.write("{ invalid json formatting")
        with self.assertRaises(json.JSONDecodeError):
            self.registry.get_next_available_version()

    def test_missing_versions_in_index_raises_value_error(self):
        with open(self.registry.index_path, "w", encoding="utf-8") as f:
            json.dump({"active_fl_version": "APP_FL_v1"}, f)
        with self.assertRaises(ValueError) as ctx:
            self.registry.get_next_available_version()
        self.assertIn("missing 'versions' list", str(ctx.exception))

    def test_filesystem_inspection_error_raises(self):
        with patch("os.listdir", side_effect=PermissionError("Filesystem read denied")):
            with self.assertRaises(PermissionError):
                self.registry.get_next_available_version()


class TestDuplicateAndBaselineProtection(unittest.TestCase):
    """Verifies that baseline and existing federated models cannot be overwritten."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.registry = APPModelRegistry(models_root=self.temp_dir)
        self.booster = create_dummy_booster()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_register_app_b_v1_rejected_with_permission_error(self):
        with self.assertRaises(PermissionError) as ctx:
            self.registry.register_federated_model(
                version="APP_B_v1",
                booster=self.booster,
                training_round=1,
                client_count=3,
                training_sample_count=100,
                positive_sample_count=10,
                evaluation_metrics={"val_roc_auc": 0.99},
                parent_model_version="APP_B_v1",
            )
        self.assertIn("immutable baseline", str(ctx.exception))

    def test_register_existing_fl_version_rejected_with_file_exists_error(self):
        with self.assertRaises(FileExistsError) as ctx:
            self.registry.register_federated_model(
                version="APP_FL_v1",
                booster=self.booster,
                training_round=1,
                client_count=3,
                training_sample_count=100,
                positive_sample_count=10,
                evaluation_metrics={"val_roc_auc": 0.99},
                parent_model_version="APP_B_v1",
            )
        self.assertIn("already exists", str(ctx.exception))

    def test_existing_model_artifact_unchanged_byte_for_byte_after_duplicate_attempt(self):
        v1_dir = self.registry.get_version_dir("APP_FL_v1")
        hashes_before = calculate_dir_file_hashes(v1_dir)
        self.assertTrue(len(hashes_before) > 0, "Seeded APP_FL_v1 must have artifact files")

        different_booster = create_dummy_booster(num_trees=4)
        with self.assertRaises(FileExistsError):
            self.registry.register_federated_model(
                version="APP_FL_v1",
                booster=different_booster,
                training_round=99,
                client_count=10,
                training_sample_count=9999,
                positive_sample_count=999,
                evaluation_metrics={"val_roc_auc": 0.50},
                parent_model_version="unknown",
            )

        hashes_after = calculate_dir_file_hashes(v1_dir)
        self.assertEqual(hashes_before, hashes_after, "Artifact files must remain byte-for-byte identical")

    def test_failed_registration_does_not_leave_misleading_registry_entry_or_corrupt_files(self):
        next_v = self.registry.get_next_available_version()
        target_dir = self.registry.get_version_dir(next_v)

        with patch("app_fl.server.model_registry.save_booster_artifacts", side_effect=IOError("Disk write failure")):
            with self.assertRaises(IOError):
                self.registry.register_federated_model(
                    version=next_v,
                    booster=self.booster,
                    training_round=1,
                    client_count=3,
                    training_sample_count=100,
                    positive_sample_count=10,
                    evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
                    parent_model_version="APP_FL_v1",
                )

        self.assertFalse(os.path.exists(target_dir))
        idx = self.registry._load_index()
        self.assertNotIn(next_v, idx["versions"])
        orphans = [d for d in os.listdir(self.registry.federated_dir) if d.startswith(".tmp_")]
        self.assertEqual(orphans, [])

    def test_index_write_failure_cleans_up_new_artifacts_and_preserves_existing(self):
        next_v = self.registry.get_next_available_version()
        target_dir = self.registry.get_version_dir(next_v)

        v1_hashes_before = calculate_dir_file_hashes(self.registry.get_version_dir("APP_FL_v1"))
        b1_hashes_before = calculate_dir_file_hashes(self.registry.get_version_dir("APP_B_v1"))
        idx_before = self.registry._load_index()

        with patch.object(self.registry, "_save_index", side_effect=IOError("Simulated index write failure")):
            with self.assertRaises(IOError):
                self.registry.register_federated_model(
                    version=next_v,
                    booster=self.booster,
                    training_round=1,
                    client_count=3,
                    training_sample_count=100,
                    positive_sample_count=10,
                    evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
                    parent_model_version="APP_FL_v1",
                )

        self.assertFalse(os.path.exists(target_dir), "Newly created target_dir must be rolled back on index failure")

        v1_hashes_after = calculate_dir_file_hashes(self.registry.get_version_dir("APP_FL_v1"))
        b1_hashes_after = calculate_dir_file_hashes(self.registry.get_version_dir("APP_B_v1"))
        self.assertEqual(v1_hashes_before, v1_hashes_after)
        self.assertEqual(b1_hashes_before, b1_hashes_after)

        idx_after = self.registry._load_index()
        self.assertEqual(idx_before, idx_after)

        meta_retry = self.registry.register_federated_model(
            version=next_v,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
        )
        self.assertEqual(meta_retry.model_version, next_v)
        self.assertTrue(os.path.exists(target_dir))

    def test_concurrent_registration_claims_version_exclusively(self):
        next_v = self.registry.get_next_available_version()
        results = []
        errors = []

        def attempt_register():
            try:
                m = self.registry.register_federated_model(
                    version=next_v,
                    booster=self.booster,
                    training_round=1,
                    client_count=3,
                    training_sample_count=100,
                    positive_sample_count=10,
                    evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
                    parent_model_version="APP_FL_v1",
                )
                results.append(m)
            except Exception as e:
                errors.append(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            f1 = executor.submit(attempt_register)
            f2 = executor.submit(attempt_register)
            concurrent.futures.wait([f1, f2])

        self.assertEqual(len(results), 1, "Exactly one registration attempt must succeed")
        self.assertEqual(len(errors), 1, "Exactly one registration attempt must fail")
        self.assertIsInstance(errors[0], FileExistsError)


class TestLifecycleSeparation(unittest.TestCase):
    """Verifies that registration, validation, activation, and deployment remain strictly decoupled."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.registry = APPModelRegistry(
            models_root=self.temp_dir,
            allow_non_dp_promotion=True,
        )
        self.booster = create_dummy_booster()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_registering_candidate_does_not_change_active_or_deployed_version(self):
        idx_initial = self.registry._load_index()
        self.assertEqual(idx_initial["active_fl_version"], "APP_FL_v1")
        self.assertEqual(idx_initial["deployed_inference_version"], "APP_B_v1")

        next_v = self.registry.get_next_available_version()
        meta = self.registry.register_federated_model(
            version=next_v,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={"val_roc_auc": 0.997},
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.assertEqual(meta.promotion_status, ModelPromotionStatus.VALIDATED)

        idx_after = self.registry._load_index()
        self.assertEqual(idx_after["active_fl_version"], "APP_FL_v1")
        self.assertEqual(idx_after["deployed_inference_version"], "APP_B_v1")
        self.assertIn(next_v, idx_after["versions"])

    def test_explicit_approved_changes_only_active_fl_version(self):
        next_v = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=next_v,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    candidate_version=next_v,
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )

        updated_meta = self.registry.promote_model(next_v, ModelPromotionStatus.APPROVED)
        self.assertEqual(updated_meta["promotion_status"], ModelPromotionStatus.APPROVED.value)

        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], next_v)
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

    def test_deployment_does_not_alter_active_training_pointer(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], v2)
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

        v3 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v3,
            booster=self.booster,
            training_round=2,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    candidate_version=v3,
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version=v2,
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v3, ModelPromotionStatus.APPROVED)
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], v3)
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED)
        idx = self.registry._load_index()
        self.assertEqual(idx["deployed_inference_version"], v2)
        self.assertEqual(idx["active_fl_version"], v3, "DEPLOYED must not alter active_fl_version")

    def test_candidate_validated_rejected_leave_version_pointers_untouched(self):
        idx_initial = self.registry._load_index()
        initial_active = idx_initial["active_fl_version"]
        initial_deployed = idx_initial["deployed_inference_version"]

        v = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.CANDIDATE,
        )
        idx1 = self.registry._load_index()
        self.assertEqual(idx1["active_fl_version"], initial_active)
        self.assertEqual(idx1["deployed_inference_version"], initial_deployed)

        self.registry.promote_model(v, ModelPromotionStatus.VALIDATED)
        idx2 = self.registry._load_index()
        self.assertEqual(idx2["active_fl_version"], initial_active)
        self.assertEqual(idx2["deployed_inference_version"], initial_deployed)

        self.registry.promote_model(v, ModelPromotionStatus.REJECTED)
        idx3 = self.registry._load_index()
        self.assertEqual(idx3["active_fl_version"], initial_active)
        self.assertEqual(idx3["deployed_inference_version"], initial_deployed)

    def test_invalid_lifecycle_transitions_rejected(self):
        v = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.CANDIDATE,
        )

        with self.assertRaises(ValueError):
            self.registry.promote_model(v, ModelPromotionStatus.DEPLOYED)

        with self.assertRaises(ValueError):
            self.registry.promote_model(v, ModelPromotionStatus.APPROVED)

        self.registry.promote_model(v, ModelPromotionStatus.VALIDATED)

        with self.assertRaises(ValueError):
            self.registry.promote_model(v, ModelPromotionStatus.DEPLOYED)

        self.registry.promote_model(v, ModelPromotionStatus.REJECTED)

        with self.assertRaises(ValueError):
            self.registry.promote_model(v, ModelPromotionStatus.APPROVED)
        with self.assertRaises(ValueError):
            self.registry.promote_model(v, ModelPromotionStatus.DEPLOYED)

        with self.assertRaises(PermissionError):
            self.registry.promote_model("APP_B_v1", ModelPromotionStatus.APPROVED)

    def test_cannot_reject_active_or_deployed_model(self):
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v1")

        # Attempting to reject currently active training model must fail
        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model("APP_FL_v1", ModelPromotionStatus.REJECTED)
        self.assertIn("Cannot reject active training model", str(ctx.exception))

        # Register v2, approve, deploy
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED)

        # Register v3, approve (active becomes v3, deployed remains v2)
        v3 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v3,
            booster=self.booster,
            training_round=2,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version=v2,
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v3, ModelPromotionStatus.APPROVED)

        # Attempting to reject v2 while it is still deployed_inference_version must fail
        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(v2, ModelPromotionStatus.REJECTED)
        self.assertIn("Cannot reject currently deployed inference model", str(ctx.exception))

        # Rolling back deployed_inference_version to APP_B_v1 frees v2 and steps v2 down to approved
        self.registry.rollback_deployed_model("APP_B_v1")
        idx_after_rollback = self.registry._load_index()
        self.assertEqual(idx_after_rollback["deployed_inference_version"], "APP_B_v1")

        # Now v2 can be safely rejected
        meta_rej = self.registry.promote_model(v2, ModelPromotionStatus.REJECTED)
        self.assertEqual(meta_rej["promotion_status"], ModelPromotionStatus.REJECTED.value)

    def test_promotion_persistence_failure_rolls_back_metadata(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )

        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            meta_before = json.load(f)
        self.assertEqual(meta_before["promotion_status"], "validated")

        # Inject failure into _save_index
        with patch.object(self.registry, "_save_index", side_effect=IOError("Simulated index write failure")):
            with self.assertRaises(IOError):
                self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)

        # Verify metadata.json was rolled back to validated
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            meta_after = json.load(f)
        self.assertEqual(meta_after["promotion_status"], "validated")

        # Verify registry index active_fl_version was not modified
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v1")

    def test_baseline_cannot_be_rejected_or_demoted(self):
        with self.assertRaises(PermissionError):
            self.registry.promote_model("APP_B_v1", ModelPromotionStatus.REJECTED)

        with self.assertRaises(PermissionError):
            self.registry.promote_model("APP_B_v1", ModelPromotionStatus.CANDIDATE)

        idx = self.registry._load_index()
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

    def test_promotion_failure_leaves_prior_versions_unchanged(self):
        next_v = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=next_v,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.REJECTED,
        )

        idx_before = self.registry._load_index()

        with self.assertRaises(ValueError):
            self.registry.promote_model(next_v, ModelPromotionStatus.DEPLOYED)

        idx_after = self.registry._load_index()
        self.assertEqual(idx_before, idx_after)

        with self.assertRaises(FileNotFoundError):
            self.registry.promote_model("APP_FL_v999", ModelPromotionStatus.APPROVED)

        idx_after2 = self.registry._load_index()
        self.assertEqual(idx_before, idx_after2)


class TestParentModelSelectionAndCrossSessionIntegrity(unittest.TestCase):
    """Verifies starting-model selection, cross-session continuity, and parent integrity."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.registry = APPModelRegistry(
            models_root=self.temp_dir,
            allow_non_dp_promotion=True,
        )
        self.booster = create_dummy_booster(num_trees=2)
        self.df_val = create_dummy_val_df(num_rows=40)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_orchestrator_default_starting_version_is_none(self):
        sig = inspect.signature(APPFederatedOrchestrator.run_federated_pipeline)
        self.assertIn("starting_version", sig.parameters)
        param = sig.parameters["starting_version"]
        self.assertIsNone(param.default)

    def test_starting_version_none_loads_approved_active_fl_model(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)

        strategy = LightGBMHybridFedStrategy(
            registry=self.registry,
            df_global_val=self.df_val,
            starting_version=None,
        )
        self.assertEqual(strategy.active_version, v2)
        self.assertEqual(strategy.active_booster.num_trees(), self.booster.num_trees())

    def test_explicit_starting_version_app_b_v1_loads_baseline(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)

        strategy = LightGBMHybridFedStrategy(
            registry=self.registry,
            df_global_val=self.df_val,
            starting_version="APP_B_v1",
        )
        self.assertEqual(strategy.active_version, "APP_B_v1")

    def test_explicit_missing_federated_version_fails_safely_without_fallback(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            self.registry.load_booster("APP_FL_v999_missing")
        self.assertIn("Silent fallback to baseline is disabled", str(ctx.exception))

        with self.assertRaises(FileNotFoundError) as ctx2:
            LightGBMHybridFedStrategy(
                registry=self.registry,
                df_global_val=self.df_val,
                starting_version="APP_FL_v999_missing",
            )
        self.assertIn("Silent fallback to baseline is disabled", str(ctx2.exception))

    def test_new_session_loads_same_approved_parent_after_candidate_registration(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        strategy = LightGBMHybridFedStrategy(
            registry=self.registry,
            df_global_val=self.df_val,
            starting_version=None,
        )
        self.assertEqual(strategy.active_version, "APP_FL_v1")

    def test_two_consecutive_rounds_preserve_and_extend_accepted_parent(self):
        strategy = LightGBMHybridFedStrategy(
            registry=self.registry,
            df_global_val=self.df_val,
            starting_version=None,
        )
        self.assertEqual(strategy.active_version, "APP_FL_v1")

        client_booster = create_dummy_booster(num_trees=4)
        ndarrays = booster_to_ndarray(client_booster)
        params = ndarrays_to_parameters(ndarrays)
        fit_res = FitRes(status=fl.common.Status(code=fl.common.Code.OK, message="Success"), parameters=params, num_examples=100, metrics={"train_positives": 10, "payload_bytes": 1024})
        client_proxy = MagicMock()
        results = [(client_proxy, fit_res)]

        cand_b1 = create_dummy_booster(num_trees=6)
        val_rep1 = {
            "candidate_val_metrics": {
                "roc_auc": 0.998,
                "pr_auc": 0.86,
                "at_01_fpr": {"recall": 0.94, "precision": 0.91, "fpr": 0.001, "f1": 0.92},
                "at_10_fpr": {"recall": 0.99, "precision": 0.85},
            },
            "candidate_thresholds": {"strict_01_fpr": 0.997, "standard_10_fpr": 0.002},
        }

        with patch("app_fl.server.strategy.aggregate_boosters_hybrid", return_value=(cand_b1, {"mode": "hessian"})):
            with patch("app_fl.server.strategy.validate_candidate_global_model", return_value=(True, val_rep1)):
                out_p1, out_m1 = strategy.aggregate_fit(server_round=1, results=results, failures=[])

        self.assertTrue(out_m1["accepted"])
        self.assertEqual(strategy.active_version, "APP_FL_v2")
        self.assertEqual(strategy.active_booster, cand_b1)

        cand_b2 = create_dummy_booster(num_trees=8)
        val_rep2 = dict(val_rep1)

        with patch("app_fl.server.strategy.aggregate_boosters_hybrid", return_value=(cand_b2, {"mode": "hessian"})) as mock_agg:
            with patch("app_fl.server.strategy.validate_candidate_global_model", return_value=(True, val_rep2)):
                out_p2, out_m2 = strategy.aggregate_fit(server_round=2, results=results, failures=[])
                call_base_booster = mock_agg.call_args.kwargs["base_booster"]
                self.assertEqual(call_base_booster, cand_b1)

        self.assertTrue(out_m2["accepted"])
        self.assertEqual(strategy.active_version, "APP_FL_v3")
        self.assertEqual(strategy.active_booster, cand_b2)

    def test_rejected_candidate_preserves_accepted_parent(self):
        strategy = LightGBMHybridFedStrategy(
            registry=self.registry,
            df_global_val=self.df_val,
            starting_version=None,
        )
        self.assertEqual(strategy.active_version, "APP_FL_v1")
        original_booster = strategy.active_booster

        client_booster = create_dummy_booster(num_trees=4)
        ndarrays = booster_to_ndarray(client_booster)
        params = ndarrays_to_parameters(ndarrays)
        fit_res = FitRes(status=fl.common.Status(code=fl.common.Code.OK, message="Success"), parameters=params, num_examples=100, metrics={"train_positives": 10, "payload_bytes": 1024})
        client_proxy = MagicMock()
        results = [(client_proxy, fit_res)]

        cand_bad = create_dummy_booster(num_trees=6)
        val_rep_bad = {
            "candidate_val_metrics": {
                "roc_auc": 0.50,
                "pr_auc": 0.10,
                "at_01_fpr": {"recall": 0.10, "precision": 0.10, "fpr": 0.05, "f1": 0.10},
                "at_10_fpr": {"recall": 0.20, "precision": 0.10},
            },
            "candidate_thresholds": {"strict_01_fpr": 0.5, "standard_10_fpr": 0.01},
        }

        with patch("app_fl.server.strategy.aggregate_boosters_hybrid", return_value=(cand_bad, {"mode": "hessian"})):
            with patch("app_fl.server.strategy.validate_candidate_global_model", return_value=(False, val_rep_bad)):
                out_p, out_m = strategy.aggregate_fit(server_round=1, results=results, failures=[])

        self.assertFalse(out_m["accepted"])
        self.assertEqual(strategy.active_version, "APP_FL_v1")
        self.assertEqual(strategy.active_booster, original_booster)

        v2_meta = self.registry.list_versions()["models"]["APP_FL_v2"]
        self.assertEqual(v2_meta["promotion_status"], "rejected")


class TestSimulationSafety(unittest.TestCase):
    """Verifies that simulation scripts are strictly read-only and consume dynamic gate outputs."""

    def test_simulation_scripts_do_not_call_registration_or_promotion(self):
        sim_files = [
            "app_fl/simulations/run_all_simulations.py",
            "app_fl/simulations/01_inspect_baseline.py",
            "app_fl/simulations/02_single_bank_train.py",
            "app_fl/simulations/03_multibank_aggregation.py",
            "app_fl/simulations/04_candidate_validation_gate.py",
        ]

        forbidden_tokens = [
            "register_federated_model",
            "promote_model",
            "switch_deployed_version",
            "_save_index",
        ]

        for rel_path in sim_files:
            abs_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), rel_path)
            self.assertTrue(os.path.exists(abs_path), f"File {rel_path} must exist")

            with open(abs_path, "r", encoding="utf-8") as f:
                content = f.read()

            tree = ast.parse(content, filename=rel_path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func_name = ""
                    if isinstance(node.func, ast.Name):
                        func_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        func_name = node.func.attr
                    self.assertNotIn(
                        func_name,
                        forbidden_tokens,
                        f"Forbidden mutating function call '{func_name}' found in simulation script {rel_path}",
                    )

    def test_master_runner_consumes_validation_result_and_live_threshold(self):
        runner_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "app_fl/simulations/run_all_simulations.py",
        )
        with open(runner_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("gate_result = run_candidate_validation_gate(", content)
        self.assertIn('"strict_01_threshold" in gate_result', content)
        self.assertIn('gate_result["strict_01_threshold"]', content)
        self.assertIn('gate_result.get("passed")', content)
        self.assertNotIn("0.997316", content)


class TestServingPromotionEndpointErrorHandling(unittest.TestCase):
    """Verifies that the /registry/promote API maps exceptions to appropriate HTTP status codes without leaking stack traces."""

    def test_invalid_target_status_returns_400(self):
        from fastapi import HTTPException
        from serving.main import promote_registry_model
        from serving.schema import ModelPromotionRequest

        with self.assertRaises(HTTPException) as ctx:
            promote_registry_model(
                ModelPromotionRequest(model_version="APP_FL_v2", target_status="non_existent_status")
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("not a valid ModelPromotionStatus", str(ctx.exception.detail))

    @patch("serving.main.APPModelRegistry")
    def test_permission_error_returns_403(self, mock_reg_cls):
        from fastapi import HTTPException
        from serving.main import promote_registry_model
        from serving.schema import ModelPromotionRequest

        mock_reg = mock_reg_cls.return_value
        mock_reg.promote_model.side_effect = PermissionError("Cannot modify immutable baseline APP_B_v1!")

        with self.assertRaises(HTTPException) as ctx:
            promote_registry_model(
                ModelPromotionRequest(model_version="APP_B_v1", target_status="rejected")
            )
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertIn("immutable baseline", ctx.exception.detail)

    @patch("serving.main.APPModelRegistry")
    def test_file_not_found_returns_404(self, mock_reg_cls):
        from fastapi import HTTPException
        from serving.main import promote_registry_model
        from serving.schema import ModelPromotionRequest

        mock_reg = mock_reg_cls.return_value
        mock_reg.promote_model.side_effect = FileNotFoundError("Model version APP_FL_v999 not found in registry.")

        with self.assertRaises(HTTPException) as ctx:
            promote_registry_model(
                ModelPromotionRequest(model_version="APP_FL_v999", target_status="approved")
            )
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertIn("not found in registry", ctx.exception.detail)

    @patch("serving.main.APPModelRegistry")
    def test_value_error_returns_400(self, mock_reg_cls):
        from fastapi import HTTPException
        from serving.main import promote_registry_model
        from serving.schema import ModelPromotionRequest

        mock_reg = mock_reg_cls.return_value
        mock_reg.promote_model.side_effect = ValueError("Cannot deploy rejected model APP_FL_v2!")

        with self.assertRaises(HTTPException) as ctx:
            promote_registry_model(
                ModelPromotionRequest(model_version="APP_FL_v2", target_status="deployed")
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Cannot deploy rejected model", ctx.exception.detail)

    @patch("serving.main.APPModelRegistry")
    def test_internal_server_error_returns_500_without_leaking_trace(self, mock_reg_cls):
        from fastapi import HTTPException
        from serving.main import promote_registry_model
        from serving.schema import ModelPromotionRequest

        mock_reg = mock_reg_cls.return_value
        mock_reg.promote_model.side_effect = RuntimeError("Internal DB locked at C:/secrets/db.sqlite")

        with self.assertRaises(HTTPException) as ctx:
            promote_registry_model(
                ModelPromotionRequest(model_version="APP_FL_v2", target_status="approved")
            )
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.detail, "Internal server error during model promotion.")
        self.assertNotIn("C:/secrets", ctx.exception.detail)


class TestPhase3BRegistryPromotionAndDPVerification(unittest.TestCase):
    """
    Phase 3B Registry Lifecycle, Pre-Promotion Verification, DP Classification,
    Supersede/Rollback Semantics, and Threshold Preservation Tests.
    All tests operate in isolated temporary directories.
    """

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.registry = APPModelRegistry(
            models_root=self.temp_dir,
            allow_non_dp_promotion=True,
            allow_client_level_dp_promotion=True,
        )
        self.booster = create_dummy_booster(num_trees=2)
        self.dp_booster = create_dp_sanitized_booster(num_trees=2)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _register_valid_dp_candidate(
        self,
        dp_mode: str = "record_level",
        adjacency: str = "add_remove",
        noise_multiplier: float = 2.0,
        delta: float = 1e-5,
        max_epsilon: float = 10.0,
        server_round: int = 1,
        use_sanitized_booster: bool = True,
        training_sample_count: Optional[int] = None,
        positive_sample_count: Optional[int] = None,
        parent_model_version: str = "APP_FL_v1",
    ):
        version = self.registry.get_next_available_version()
        state_path = os.path.join(self.temp_dir, f"dp_accountant_{dp_mode}_{version}.json")
        accountant = RDPPrivacyAccountant(
            dp_mode=dp_mode,
            adjacency=adjacency,
            delta=delta,
            max_epsilon=max_epsilon,
            default_noise_multiplier=noise_multiplier,
            default_clip_norm_g=1.0,
            default_clip_norm_h=0.25,
            state_path=state_path,
            prior_model_version="APP_B_v1",
            privacy_reference_version="APP_B_v1",
        )
        round_entry = accountant.precommit_round(
            server_round=server_round,
            num_trees=2,
            noise_multiplier=noise_multiplier,
            clip_norm_g=1.0,
            clip_norm_h=0.25 if dp_mode == "record_level" else None,
            participating_clients=3,
            parent_model_version=parent_model_version,
            privacy_reference_version="APP_B_v1",
        )
        round_entry = accountant.finalize_round(
            server_round=server_round,
            candidate_version=version,
            accepted=True,
            status="completed",
        )
        dp_meta = accountant.get_detailed_accounting()
        dp_meta["round_accounting"] = round_entry

        t_samples = (
            training_sample_count
            if training_sample_count is not None
            else (0 if dp_mode == "record_level" else 300)
        )
        p_samples = (
            positive_sample_count
            if positive_sample_count is not None
            else (0 if dp_mode == "record_level" else 15)
        )
        chosen_booster = (
            self.dp_booster
            if (dp_mode == "record_level" and use_sanitized_booster)
            else self.booster
        )
        self.registry.register_federated_model(
            version=version,
            booster=chosen_booster,
            training_round=server_round,
            client_count=3,
            training_sample_count=t_samples,
            positive_sample_count=p_samples,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    candidate_version=version,
                    strict_fpr=0.85,
                    standard_fpr=0.15,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
            differential_privacy=dp_meta,
        )
        return version, state_path, accountant

    def test_01_valid_non_dp_candidate_classification_and_promotion(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=300,
            positive_sample_count=15,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        classification, report = self.registry.classify_and_verify_dp(v2)
        self.assertEqual(classification, DPClassification.NON_DP.value)
        self.assertTrue(report["valid"])
        self.assertEqual(report["reasons"], [])

        report_app = self.registry.verify_model_for_promotion(
            v2, ModelPromotionStatus.APPROVED
        )
        self.assertTrue(report_app["passed"])
        self.assertEqual(report_app["dp_classification"], DPClassification.NON_DP.value)

        meta_app = self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.assertEqual(meta_app["promotion_status"], "approved")

        meta_dep = self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED)
        self.assertEqual(meta_dep["promotion_status"], "deployed")
        self.assertEqual(
            self.registry._load_index()["deployed_inference_version"], v2
        )

    def test_02_valid_record_level_dp_candidate_classification_and_promotion(self):
        v2, state_path, _ = self._register_valid_dp_candidate(
            dp_mode="record_level", adjacency="add_remove"
        )
        classification, report = self.registry.classify_and_verify_dp(
            v2, accountant_state_path=state_path
        )
        self.assertEqual(classification, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(report["valid"])
        self.assertEqual(report["reasons"], [])

        meta_app = self.registry.promote_model(
            v2, ModelPromotionStatus.APPROVED, accountant_state_path=state_path
        )
        self.assertEqual(meta_app["promotion_status"], "approved")
        self.assertEqual(
            meta_app["last_promotion_verification"]["dp_classification"],
            DPClassification.RECORD_LEVEL_DP.value,
        )

        meta_dep = self.registry.promote_model(
            v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=state_path
        )
        self.assertEqual(meta_dep["promotion_status"], "deployed")

    def test_03_valid_client_level_dp_candidate_classification_and_promotion(self):
        v2, state_path, _ = self._register_valid_dp_candidate(
            dp_mode="client_level", adjacency="add_remove"
        )
        classification, report = self.registry.classify_and_verify_dp(
            v2, accountant_state_path=state_path
        )
        self.assertEqual(classification, DPClassification.CLIENT_LEVEL_DP.value)
        self.assertTrue(report["valid"])
        self.assertEqual(report["reasons"], [])

        meta_app = self.registry.promote_model(
            v2, ModelPromotionStatus.APPROVED, accountant_state_path=state_path
        )
        self.assertEqual(meta_app["promotion_status"], "approved")
        self.assertEqual(
            meta_app["last_promotion_verification"]["dp_classification"],
            DPClassification.CLIENT_LEVEL_DP.value,
        )

        meta_dep = self.registry.promote_model(
            v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=state_path
        )
        self.assertEqual(meta_dep["promotion_status"], "deployed")

    def test_04_invalid_or_incomplete_dp_metadata(self):
        # Case A: dp_enabled=True alone rejected at registration and pre-promotion verification
        v2 = self.registry.get_next_available_version()
        with self.assertRaises(ValueError):
            self.registry.register_federated_model(
                version=v2,
                booster=self.dp_booster,
                training_round=1,
                client_count=3,
                training_sample_count=0,
                positive_sample_count=0,
                evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
                parent_model_version="APP_FL_v1",
                promotion_status=ModelPromotionStatus.VALIDATED,
                dp_metadata={"dp_enabled": True, "dp_mode": "record_level"},
            )

        # Register v2 then overwrite metadata.json with incomplete dp_metadata={"dp_enabled": True, "dp_mode": "record_level"}
        self.registry.register_federated_model(
            version=v2,
            booster=self.dp_booster,
            training_round=1,
            client_count=3,
            training_sample_count=0,
            positive_sample_count=0,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            v2_meta = json.load(f)
        v2_meta["dp_metadata"] = {"dp_enabled": True, "dp_mode": "record_level"}
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(v2_meta, f)

        classification, report = self.registry.classify_and_verify_dp(v2)
        self.assertEqual(classification, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(report["valid"])
        self.assertIn("Missing required DP metadata field", "; ".join(report["reasons"]))

        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.assertIn("INVALID_DP_METADATA", str(ctx.exception))

        # Case B: dp_enabled=False but dp_mode="record_level"
        cls_inconsistent, rep_inc = classify_and_verify_dp_metadata(
            {"dp_metadata": {"dp_enabled": False, "dp_mode": "record_level"}}
        )
        self.assertEqual(cls_inconsistent, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("Inconsistent dp_metadata", "; ".join(rep_inc["reasons"]))

        # Case C: Missing APP_B_v1 conditional scope statement
        v3, state_path, _ = self._register_valid_dp_candidate(dp_mode="record_level")
        meta_path = os.path.join(self.registry.get_version_dir(v3), "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["dp_metadata"]["prior_privacy_scope"] = "Unconditional DP guarantee"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        cls_scope, rep_scope = self.registry.classify_and_verify_dp(
            v3, accountant_state_path=state_path
        )
        self.assertEqual(cls_scope, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("prior_privacy_scope", "; ".join(rep_scope["reasons"]))

    def test_05_accountant_model_metadata_mismatch(self):
        v2, state_path, _ = self._register_valid_dp_candidate(dp_mode="record_level")
        meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # Tamper with cumulative_epsilon in metadata.json so it disagrees with accountant state
        meta["dp_metadata"]["cumulative_epsilon"] = 0.123456
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        cls_eps, rep_eps = self.registry.classify_and_verify_dp(
            v2, accountant_state_path=state_path
        )
        self.assertEqual(cls_eps, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("cumulative_epsilon", "; ".join(rep_eps["reasons"]))

        with self.assertRaises(ValueError):
            self.registry.promote_model(
                v2, ModelPromotionStatus.APPROVED, accountant_state_path=state_path
            )

        # Tamper with accountant dp_mode (record_level model verified against client_level ledger)
        v3, state_path_v3, _ = self._register_valid_dp_candidate(dp_mode="record_level")
        with open(state_path_v3, "r", encoding="utf-8") as f:
            acc_state = json.load(f)
        acc_state["dp_mode"] = "client_level"
        with open(state_path_v3, "w", encoding="utf-8") as f:
            json.dump(acc_state, f)

        cls_mode, rep_mode = self.registry.classify_and_verify_dp(
            v3, accountant_state_path=state_path_v3
        )
        self.assertEqual(cls_mode, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("dp_mode", "; ".join(rep_mode["reasons"]))

    def test_06_exhausted_privacy_budget(self):
        v2, state_path, _ = self._register_valid_dp_candidate(dp_mode="record_level")
        meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # Set cumulative_epsilon > max_epsilon
        meta["dp_metadata"]["max_epsilon"] = 1.0
        meta["dp_metadata"]["max_epsilon_budget"] = 1.0
        meta["dp_metadata"]["cumulative_epsilon"] = 2.5
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        cls_ex, rep_ex = self.registry.classify_and_verify_dp(
            v2, accountant_state_path=state_path
        )
        self.assertEqual(cls_ex, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("Privacy budget exceeded", "; ".join(rep_ex["reasons"]))

        with self.assertRaises(ValueError):
            self.registry.promote_model(
                v2, ModelPromotionStatus.APPROVED, accountant_state_path=state_path
            )

        # Also test budget_exhausted=True flag directly
        v3, state_path_v3, _ = self._register_valid_dp_candidate(dp_mode="record_level")
        meta_path_v3 = os.path.join(self.registry.get_version_dir(v3), "metadata.json")
        with open(meta_path_v3, "r", encoding="utf-8") as f:
            meta3 = json.load(f)
        meta3["dp_metadata"]["budget_exhausted"] = True
        with open(meta_path_v3, "w", encoding="utf-8") as f:
            json.dump(meta3, f)

        cls_flag, rep_flag = self.registry.classify_and_verify_dp(
            v3, accountant_state_path=state_path_v3
        )
        self.assertEqual(cls_flag, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("budget_exhausted", "; ".join(rep_flag["reasons"]))

    def test_07_missing_accountant_evidence(self):
        v2, state_path, _ = self._register_valid_dp_candidate(dp_mode="record_level")

        # Case A: Missing accountant state file
        os.remove(state_path)
        cls_missing, rep_missing = self.registry.classify_and_verify_dp(
            v2, accountant_state_path=state_path
        )
        self.assertEqual(cls_missing, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("not found", "; ".join(rep_missing["reasons"]))

        with self.assertRaises(ValueError):
            self.registry.promote_model(
                v2, ModelPromotionStatus.APPROVED, accountant_state_path=state_path
            )

        # Case B: Accountant state file exists, but candidate version is missing from round_ledger
        v3, state_path_v3, _ = self._register_valid_dp_candidate(dp_mode="record_level")
        with open(state_path_v3, "r", encoding="utf-8") as f:
            acc_state = json.load(f)
        acc_state["round_ledger"][0]["candidate_version"] = "APP_FL_v999_other"
        with open(state_path_v3, "w", encoding="utf-8") as f:
            json.dump(acc_state, f)

        cls_unmatched, rep_unmatched = self.registry.classify_and_verify_dp(
            v3, accountant_state_path=state_path_v3
        )
        self.assertEqual(cls_unmatched, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("not found in accountant state round_ledger", "; ".join(rep_unmatched["reasons"]))

    def test_08_nonzero_private_leaf_counts_in_record_level_dp(self):
        # Register record-level DP model with unsanitized booster (non-zero leaf_count in model.txt)
        v2, state_path, _ = self._register_valid_dp_candidate(
            dp_mode="record_level", use_sanitized_booster=False
        )
        cls_leaf, rep_leaf = self.registry.classify_and_verify_dp(
            v2, accountant_state_path=state_path
        )
        self.assertEqual(cls_leaf, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("non-zero or missing leaf_count", "; ".join(rep_leaf["reasons"]))

        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(
                v2, ModelPromotionStatus.APPROVED, accountant_state_path=state_path
            )
        self.assertIn("non-zero or missing leaf_count", str(ctx.exception))

        # Also test non-zero training_sample_count in metadata.json
        v3, state_path_v3, _ = self._register_valid_dp_candidate(
            dp_mode="record_level",
            use_sanitized_booster=True,
            training_sample_count=500,
        )
        cls_cnt, rep_cnt = self.registry.classify_and_verify_dp(
            v3, accountant_state_path=state_path_v3
        )
        self.assertEqual(cls_cnt, DPClassification.INVALID_DP_METADATA.value)
        self.assertIn("training_sample_count", "; ".join(rep_cnt["reasons"]))

    def test_09_incorrect_feature_count_or_ordering(self):
        # Train a booster with only 38 features
        sub_features = APP_MODEL_B_FEATURES[:-1]
        data = {col: np.random.randn(25) for col in sub_features}
        for col in sub_features:
            if col in CATEGORICAL_VOCABS:
                vocab = CATEGORICAL_VOCABS[col]
                data[col] = pd.Series(
                    [vocab[i % len(vocab)] for i in range(25)],
                    dtype=pd.CategoricalDtype(categories=vocab, ordered=False),
                )
        df_38 = pd.DataFrame(data)[sub_features]
        ds_38 = lgb.Dataset(df_38, label=np.random.randint(0, 2, 25))
        bad_booster = lgb.train(
            {"objective": "binary", "num_leaves": 4, "verbosity": -1, "min_child_samples": 2},
            ds_38,
            num_boost_round=2,
        )

        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=bad_booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.assertIn("Feature count mismatch", str(ctx.exception))

    def test_10_incorrect_categorical_vocabulary(self):
        # Train a 39-feature booster with modified categorical vocabulary
        data = {}
        for col in APP_MODEL_B_FEATURES:
            if col in CATEGORICAL_VOCABS:
                vocab = ["WRONG_CAT_A", "WRONG_CAT_B"]
                data[col] = pd.Series(
                    [vocab[i % 2] for i in range(25)],
                    dtype=pd.CategoricalDtype(categories=vocab, ordered=False),
                )
            else:
                data[col] = np.random.randn(25)
        df_bad_cat = pd.DataFrame(data)[APP_MODEL_B_FEATURES]
        ds_bad_cat = lgb.Dataset(df_bad_cat, label=np.random.randint(0, 2, 25))
        bad_cat_booster = lgb.train(
            {"objective": "binary", "num_leaves": 4, "verbosity": -1, "min_child_samples": 2},
            ds_bad_cat,
            num_boost_round=2,
        )

        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=bad_cat_booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.assertIn("Categorical vocabulary mismatch", str(ctx.exception))

    def test_11_missing_or_corrupted_model_artifact(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        v2_dir = self.registry.get_version_dir(v2)
        pkl_path = os.path.join(v2_dir, "model.pkl")
        os.remove(pkl_path)

        with self.assertRaises(FileNotFoundError) as ctx:
            self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.assertIn("model.pkl", str(ctx.exception))

        # Restore model.pkl and corrupt model.txt
        v3 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v3,
            booster=self.booster,
            training_round=2,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        txt_path = os.path.join(self.registry.get_version_dir(v3), "model.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("CORRUPTED_NOT_A_LIGHTGBM_MODEL")

        with self.assertRaises(ValueError):
            self.registry.promote_model(v3, ModelPromotionStatus.APPROVED)

    def test_12_invalid_threshold_metadata(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # Case A: standard_10_fpr > strict_01_fpr
        meta["thresholds"]["strict_01_fpr"] = 0.20
        meta["thresholds"]["calibrated_strict_01_fpr"] = 0.20
        meta["thresholds"]["standard_10_fpr"] = 0.80
        meta["thresholds"]["calibrated_standard_10_fpr"] = 0.80
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.assertIn("Threshold ordering violation", str(ctx.exception))

        # Case B: strict_01_fpr != calibrated_strict_01_fpr (overwritten by baseline threshold)
        meta["thresholds"]["strict_01_fpr"] = 0.997316
        meta["thresholds"]["calibrated_strict_01_fpr"] = 0.812345
        meta["thresholds"]["standard_10_fpr"] = 0.10
        meta["thresholds"]["calibrated_standard_10_fpr"] = 0.10
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        with self.assertRaises(ValueError) as ctx2:
            self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.assertIn("strict_01_fpr", str(ctx2.exception))
        self.assertIn("calibrated_strict_01_fpr", str(ctx2.exception))

    def test_13_successful_superseding_deployment_lifecycle(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED)

        idx_v2 = self.registry._load_index()
        self.assertEqual(idx_v2["deployed_inference_version"], v2)
        self.assertEqual(idx_v2["previous_deployed_inference_version"], "APP_B_v1")
        self.assertEqual(self.registry.get_model_metadata(v2)["promotion_status"], "deployed")

        # Register and approve v3 (active_fl_version advances to v3, deployed stays v2)
        v3 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v3,
            booster=self.booster,
            training_round=2,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    candidate_version=v3,
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version=v2,
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v3, ModelPromotionStatus.APPROVED)
        idx_v3_app = self.registry._load_index()
        self.assertEqual(idx_v3_app["active_fl_version"], v3)
        self.assertEqual(idx_v3_app["deployed_inference_version"], v2)
        self.assertEqual(self.registry.get_model_metadata(v2)["promotion_status"], "deployed")

        # Deploy v3 -> v2 automatically steps down to approved
        self.registry.promote_model(v3, ModelPromotionStatus.DEPLOYED)
        idx_v3_dep = self.registry._load_index()
        self.assertEqual(idx_v3_dep["deployed_inference_version"], v3)
        self.assertEqual(idx_v3_dep["previous_deployed_inference_version"], v2)
        self.assertEqual(self.registry.get_model_metadata(v3)["promotion_status"], "deployed")
        self.assertEqual(self.registry.get_model_metadata(v2)["promotion_status"], "approved")

        # Verify v2 metadata.json on disk also stepped down to approved with superseded_by
        v2_meta = self.registry.get_model_metadata(v2)
        self.assertEqual(v2_meta["promotion_status"], "approved")
        self.assertEqual(v2_meta["superseded_by"], v3)
        self.assertGreaterEqual(len(idx_v3_dep["deployment_history"]), 2)

    def test_14_rollback_to_previous_deployed_model(self):
        v2, state_path_v2, _ = self._register_valid_dp_candidate(
            dp_mode="record_level", server_round=1
        )
        self.registry.promote_model(
            v2, ModelPromotionStatus.APPROVED, accountant_state_path=state_path_v2
        )
        self.registry.promote_model(
            v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=state_path_v2
        )

        v3, state_path_v3, _ = self._register_valid_dp_candidate(
            dp_mode="record_level", server_round=2
        )
        self.registry.promote_model(
            v3, ModelPromotionStatus.APPROVED, accountant_state_path=state_path_v3
        )
        self.registry.promote_model(
            v3, ModelPromotionStatus.DEPLOYED, accountant_state_path=state_path_v3
        )

        # Rollback v3 -> v2
        rb_res = self.registry.rollback_deployed_model(
            v2, accountant_state_path=state_path_v2
        )
        self.assertTrue(rb_res["rolled_back"])
        self.assertEqual(rb_res["deployed_inference_version"], v2)
        self.assertEqual(rb_res["previous_deployed_inference_version"], v3)
        self.assertEqual(rb_res["active_fl_version"], v3)

        v2_meta = self.registry.get_model_metadata(v2)
        v3_meta = self.registry.get_model_metadata(v3)
        self.assertEqual(v2_meta["promotion_status"], "deployed")
        self.assertEqual(v3_meta["promotion_status"], "approved")
        self.assertTrue(v2_meta["dp_metadata"]["dp_enabled"])

        # Idempotent rollback check (rolling back to already-deployed v2)
        rb_noop = self.registry.rollback_deployed_model(
            v2, accountant_state_path=state_path_v2
        )
        self.assertFalse(rb_noop["rolled_back"])
        self.assertEqual(rb_noop["deployed_inference_version"], v2)

        # Rollback v2 -> APP_B_v1
        rb_base = self.registry.rollback_deployed_model("APP_B_v1")
        self.assertTrue(rb_base["rolled_back"])
        self.assertEqual(rb_base["deployed_inference_version"], "APP_B_v1")
        self.assertEqual(rb_base["previous_deployed_inference_version"], v2)
        self.assertEqual(self.registry.get_model_metadata(v2)["promotion_status"], "approved")

    def test_15_rollback_to_missing_unapproved_or_rejected_model_fails_safely(self):
        with self.assertRaises(FileNotFoundError):
            self.registry.rollback_deployed_model("APP_FL_v999")

        # Register candidate, validated, and rejected versions
        v_cand = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v_cand,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.CANDIDATE,
        )
        v_val = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v_val,
            booster=self.booster,
            training_round=2,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        v_rej = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v_rej,
            booster=self.booster,
            training_round=3,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.REJECTED,
        )

        for disallowed_ver in (v_cand, v_val, v_rej):
            with self.assertRaises(ValueError):
                self.registry.rollback_deployed_model(disallowed_ver)

        self.assertEqual(
            self.registry._load_index()["deployed_inference_version"], "APP_B_v1"
        )

    def test_16_app_b_v1_immutability(self):
        base_meta_path = os.path.join(
            self.registry.get_version_dir("APP_B_v1"), "metadata.json"
        )
        with open(base_meta_path, "rb") as f:
            hash_before = hashlib.sha256(f.read()).hexdigest()

        with self.assertRaises(PermissionError):
            self.registry.verify_model_for_promotion(
                "APP_B_v1", ModelPromotionStatus.APPROVED
            )
        with self.assertRaises(PermissionError):
            self.registry.promote_model("APP_B_v1", ModelPromotionStatus.DEPLOYED)
        with self.assertRaises(PermissionError):
            self.registry.record_post_training_evaluation(
                "APP_B_v1", candidate_test_metrics={}, baseline_test_metrics={}
            )

        # Deploy v2 then rollback to APP_B_v1 -> APP_B_v1 metadata.json must remain byte-for-byte untouched
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.90,
                    standard_fpr=0.20,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED)
        self.registry.rollback_deployed_model("APP_B_v1")

        with open(base_meta_path, "rb") as f:
            hash_after = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(hash_before, hash_after)

    def test_17_threshold_preservation_after_post_training_evaluation(self):
        v2 = self.registry.get_next_available_version()
        self.registry.register_federated_model(
            version=v2,
            booster=self.booster,
            training_round=1,
            client_count=3,
            training_sample_count=100,
            positive_sample_count=10,
            evaluation_metrics={
                "validation_gate": make_valid_validation_gate(
                    strict_fpr=0.812345,
                    standard_fpr=0.234567,
                )
            },
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
        )

        updated_meta = self.registry.record_post_training_evaluation(
            version=v2,
            candidate_test_metrics={"pr_auc": 0.87, "roc_auc": 0.995},
            baseline_test_metrics={"pr_auc": 0.84, "roc_auc": 0.992},
            baseline_thresholds={
                "strict_01_fpr": 0.997316,
                "standard_10_fpr": 0.001386,
            },
        )
        thresholds = updated_meta["thresholds"]
        # Operational thresholds must preserve gate-calibrated values, never overwritten by baseline
        self.assertAlmostEqual(thresholds["strict_01_fpr"], 0.812345)
        self.assertAlmostEqual(thresholds["standard_10_fpr"], 0.234567)
        self.assertAlmostEqual(thresholds["calibrated_strict_01_fpr"], 0.812345)
        self.assertAlmostEqual(thresholds["calibrated_standard_10_fpr"], 0.234567)
        # Baseline reference thresholds stored in dedicated reference keys
        self.assertAlmostEqual(thresholds["baseline_strict_01_fpr"], 0.997316)
        self.assertAlmostEqual(thresholds["baseline_standard_10_fpr"], 0.001386)

        # Model must still verify and promote cleanly
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED)

    def test_18_concurrent_registry_updates(self):
        def worker(worker_idx: int) -> str:
            ver = f"APP_FL_v{10 + worker_idx}"
            self.registry.register_federated_model(
                version=ver,
                booster=self.booster,
                training_round=worker_idx,
                client_count=3,
                training_sample_count=100,
                positive_sample_count=10,
                evaluation_metrics={
                    "validation_gate": make_valid_validation_gate(
                        candidate_version=ver,
                        strict_fpr=0.85,
                        standard_fpr=0.15,
                    )
                },
                parent_model_version="APP_FL_v1",
                promotion_status=ModelPromotionStatus.VALIDATED,
            )
            self.registry.record_post_training_evaluation(
                version=ver,
                candidate_test_metrics={"pr_auc": 0.85},
                baseline_test_metrics={"pr_auc": 0.82},
                baseline_thresholds={
                    "strict_01_fpr": 0.997316,
                    "standard_10_fpr": 0.001386,
                },
            )
            self.registry.promote_model(ver, ModelPromotionStatus.APPROVED)
            return ver

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(worker, i) for i in range(1, 7)]
            versions = [f.result() for f in futs]

        idx = self.registry._load_index()
        for ver in versions:
            self.assertIn(ver, idx["versions"])
            self.assertEqual(self.registry.get_model_metadata(ver)["promotion_status"], "approved")


if __name__ == "__main__":
    unittest.main()
