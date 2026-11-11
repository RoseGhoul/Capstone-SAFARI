"""
tests/test_stage3_registry_transactions.py
==========================================
Phase 3B Stage 3: Crash-Consistent Registry Transactions and Safe Rollback Test Suite.
Validates:
1. Two-phase commit (2PC) write-ahead logging (WAL) over local filesystem for APP model registry.
2. Crash consistency and deterministic recovery for promote_model, rollback_deployed_model,
   and record_post_training_evaluation.
3. Pre-image backups, explicit commit-point semantics, and idempotent recovery.
4. Defense-in-depth immutability for APP_B_v1 baseline artifacts.
5. Strict path traversal and journal schema validation (fails closed).
6. Non-duplication of deployment audit events during recovery.
7. Independent maintenance of active_fl_version vs deployed_inference_version.
8. Preservation of all Stage 2 pre-promotion verification gates.
"""

import hashlib
import json
import os
import pickle
import shutil
import tempfile
import unittest
from typing import Any, Dict, Optional, Tuple

import lightgbm as lgb
import numpy as np

from app_fl.client.model_manager import (
    BoosterWrapperClassifier,
    assemble_lgbm_booster,
    load_baseline_booster,
    parse_lgbm_model_string,
    save_booster_artifacts,
    update_tree_leaves,
)
from app_fl.common.config import (
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.dp_accountant import RDPPrivacyAccountant
from app_fl.common.schemas import DPClassification, ModelPromotionStatus
from app_fl.server.model_registry import (
    APPModelRegistry,
    RegistryCrashSimulationError,
    RegistryTransactionAction,
    RegistryTransactionStatus,
    _SafeModelUnpickler,
)


def _compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class TestStage3RegistryTransactions(unittest.TestCase):
    """
    Complete Stage 3 test suite covering all 18 transaction and recovery scenarios.
    All state-changing operations run in strictly isolated temporary registries.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_stage3_tx_")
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

        self.base_booster = load_baseline_booster()
        # Build a record-level DP sanitized booster (zero leaf counts)
        parsed_base = parse_lgbm_model_string(self.base_booster.model_to_string())
        sanitized_trees = []
        for t in parsed_base["trees"]:
            zero_counts = np.zeros_like(t["leaf_count"], dtype=np.int64)
            sanitized_trees.append(
                update_tree_leaves(
                    t,
                    new_leaf_value=t["leaf_value"],
                    new_leaf_weight=t["leaf_weight"],
                    new_leaf_count=zero_counts,
                )
            )
        self.dp_booster, _ = assemble_lgbm_booster(
            parsed_base["header_lines"], sanitized_trees, parsed_base["footer_block"]
        )

        save_booster_artifacts(
            self.base_booster, self.baseline_dir, threshold=THRESHOLD_STRICT_01_FPR
        )
        with open(
            os.path.join(self.baseline_dir, "metadata.json"), "w", encoding="utf-8"
        ) as f:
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
                    "evaluation_metrics": {
                        "roc_auc": 0.9966,
                        "pr_auc": 0.8566,
                    },
                },
                f,
                indent=2,
            )

        self.registry = APPModelRegistry(models_root=self.models_root)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _register_candidate(
        self,
        version: str = "APP_FL_v2",
        booster: Optional[lgb.Booster] = None,
        dp_mode: str = "record_level",
        roc_auc: float = 0.9920,
        pr_auc: Optional[float] = None,
        pr_auc_delta: float = 0.0034,
        recall_01_delta: float = -0.0050,
        gate_passed: bool = True,
        strict_th: float = 0.8800,
        std_th: float = 0.1800,
        promotion_status: ModelPromotionStatus = ModelPromotionStatus.VALIDATED,
    ) -> Tuple[str, Optional[str]]:
        default_booster = self.dp_booster if dp_mode == "record_level" else self.base_booster
        cand_booster = booster if booster is not None else default_booster
        accountant_path = None
        dp_metadata = None

        if dp_mode == "record_level":
            accountant_path = os.path.join(self.test_dir, f"accountant_{version}.json")
            accountant = RDPPrivacyAccountant(
                dp_mode="record_level",
                adjacency="add_remove",
                delta=1e-5,
                max_epsilon=10.0,
                default_noise_multiplier=2.5,
                default_clip_norm_g=1.0,
                default_clip_norm_h=0.25,
                state_path=accountant_path,
                prior_model_version="APP_B_v1",
                privacy_reference_version="APP_B_v1",
            )
            round_id = f"sess1_{version}"
            round_entry = accountant.precommit_round(
                server_round=1,
                num_trees=int(cand_booster.num_trees()),
                noise_multiplier=2.5,
                clip_norm_g=1.0,
                clip_norm_h=0.25,
                participating_clients=3,
                parent_model_version="APP_B_v1",
                privacy_reference_version="APP_B_v1",
                session_id="sess1",
                round_id=round_id,
            )
            round_entry = accountant.finalize_round(
                server_round=1,
                candidate_version=version,
                accepted=True,
                status="completed",
                session_id="sess1",
                round_id=round_id,
            )
            dp_metadata = {
                **accountant.get_detailed_accounting(),
                "session_id": "sess1",
                "round_id": round_id,
                "privacy_reference_version": "APP_B_v1",
                "round_accounting": round_entry,
            }
        else:
            dp_metadata = {
                "dp_enabled": False,
                "dp_mode": "off",
                "formal_dp_guarantee": False,
                "cumulative_epsilon": 0.0,
            }

        ref_pr_auc = 0.8566
        ref_rec_01 = 0.9300
        cand_pr_auc = round(ref_pr_auc + pr_auc_delta, 6) if pr_auc is None else pr_auc
        cand_rec_01 = round(ref_rec_01 + recall_01_delta, 6)
        gate_block = {
            "passed": gate_passed,
            "reasons": [] if gate_passed else ["Gate failed"],
            "candidate_version": version,
            "candidate_thresholds": {
                "strict_01_fpr": strict_th,
                "standard_10_fpr": std_th,
            },
            "candidate_val_metrics": {
                "roc_auc": roc_auc,
                "pr_auc": cand_pr_auc,
                "at_01_fpr": {"recall": cand_rec_01, "fpr": 0.0009, "threshold": strict_th},
                "at_10_fpr": {"recall": 0.99, "fpr": 0.0095, "threshold": std_th},
            },
            "reference_val_metrics": {
                "roc_auc": 0.9966,
                "pr_auc": ref_pr_auc,
                "at_01_fpr": {"recall": ref_rec_01, "fpr": 0.0011, "threshold": THRESHOLD_STRICT_01_FPR},
            },
            "pr_auc_delta": pr_auc_delta,
            "recall_01_delta": recall_01_delta,
        }

        meta = self.registry.register_federated_model(
            version=version,
            booster=cand_booster,
            training_round=1,
            client_count=3,
            training_sample_count=0 if dp_mode == "record_level" else 1000,
            positive_sample_count=0 if dp_mode == "record_level" else 10,
            evaluation_metrics={"validation_gate": gate_block},
            parent_model_version="APP_B_v1",
            promotion_status=promotion_status,
            thresholds={
                "strict_01_fpr": strict_th,
                "standard_10_fpr": std_th,
                "calibrated_strict_01_fpr": strict_th,
                "calibrated_standard_10_fpr": std_th,
            },
            dp_metadata=dp_metadata,
        )
        return version, accountant_path

    # =========================================================================
    # Test 01: Successful explicit promotion with consistent status and index
    # =========================================================================
    def test_01_successful_explicit_promotion_with_consistent_status_and_index(self):
        v2, acct_path = self._register_candidate("APP_FL_v2")

        # 1. Promote validated -> approved
        meta_app = self.registry.promote_model(
            v2, ModelPromotionStatus.APPROVED, accountant_state_path=acct_path
        )
        self.assertEqual(meta_app["promotion_status"], "approved")

        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v2")
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

        # 2. Promote approved -> deployed
        meta_dep = self.registry.promote_model(
            v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=acct_path
        )
        self.assertEqual(meta_dep["promotion_status"], "deployed")

        idx_dep = self.registry._load_index()
        self.assertEqual(idx_dep["active_fl_version"], "APP_FL_v2")
        self.assertEqual(idx_dep["deployed_inference_version"], "APP_FL_v2")
        self.assertEqual(idx_dep["previous_deployed_inference_version"], "APP_B_v1")

        history = idx_dep.get("deployment_history", [])
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["action"], "deploy")
        self.assertEqual(history[0]["from_version"], "APP_B_v1")
        self.assertEqual(history[0]["to_version"], "APP_FL_v2")

        # Journal must be cleaned up
        self.assertFalse(os.path.exists(self.registry.journal_path))

    # =========================================================================
    # Test 02: Failure before any promotion file replacement
    # =========================================================================
    def test_02_failure_before_any_promotion_file_replacement(self):
        v2, acct_path = self._register_candidate("APP_FL_v2")
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        meta_sha_before = _compute_file_sha256(v2_meta_path)
        index_sha_before = _compute_file_sha256(self.index_path)

        self.registry.set_fault_injection("before_prepare")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.promote_model(
                v2, ModelPromotionStatus.APPROVED, accountant_state_path=acct_path
            )

        # Confirm registry files are untouched
        self.assertEqual(_compute_file_sha256(v2_meta_path), meta_sha_before)
        self.assertEqual(_compute_file_sha256(self.index_path), index_sha_before)
        self.assertFalse(os.path.exists(self.registry.journal_path))

    # =========================================================================
    # Test 03: Failure after metadata replacement but before index replacement
    # =========================================================================
    def test_03_failure_after_metadata_replacement_but_before_index_replacement(self):
        v2, acct_path = self._register_candidate("APP_FL_v2")
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")

        self.registry.set_fault_injection("mid_apply")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.promote_model(
                v2, ModelPromotionStatus.APPROVED, accountant_state_path=acct_path
            )

        # At crash time: metadata.json was replaced to approved, but index was not yet replaced!
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            meta_mid = json.load(f)
        self.assertEqual(meta_mid["promotion_status"], "approved")

        idx_mid = self.registry._load_index()
        self.assertEqual(idx_mid["active_fl_version"], "APP_B_v1")  # Stale pointer!

        # Transaction journal must be durable in COMMITTED state
        self.assertTrue(os.path.exists(self.registry.journal_path))
        with open(self.registry.journal_path, "r", encoding="utf-8") as f:
            j = json.load(f)
        self.assertEqual(j["status"], "committed")

        # Run recovery
        rec = self.registry.recover_pending_transactions()
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["outcome"], "rolled_forward")

        # Verify mutually consistent state
        idx_after = self.registry._load_index()
        self.assertEqual(idx_after["active_fl_version"], "APP_FL_v2")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            meta_after = json.load(f)
        self.assertEqual(meta_after["promotion_status"], "approved")
        self.assertFalse(os.path.exists(self.registry.journal_path))

    # =========================================================================
    # Test 04: Failure after the transaction commit point
    # =========================================================================
    def test_04_failure_after_the_transaction_commit_point(self):
        v2, acct_path = self._register_candidate("APP_FL_v2")
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")

        self.registry.set_fault_injection("after_commit")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.promote_model(
                v2, ModelPromotionStatus.APPROVED, accountant_state_path=acct_path
            )

        # Journal is committed, but none of the file replacements have been applied yet
        self.assertTrue(os.path.exists(self.registry.journal_path))
        with open(self.registry.journal_path, "r", encoding="utf-8") as f:
            j = json.load(f)
        self.assertEqual(j["status"], "committed")

        # Startup recovery must apply all operations to completion
        fresh_registry = APPModelRegistry(models_root=self.models_root)
        idx_recovered = fresh_registry._load_index()
        self.assertEqual(idx_recovered["active_fl_version"], "APP_FL_v2")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            meta_rec = json.load(f)
        self.assertEqual(meta_rec["promotion_status"], "approved")
        self.assertFalse(os.path.exists(self.registry.journal_path))

    # =========================================================================
    # Test 05: Repeated recovery attempts are idempotent
    # =========================================================================
    def test_05_repeated_recovery_attempts_are_idempotent(self):
        v2, acct_path = self._register_candidate("APP_FL_v2")

        self.registry.set_fault_injection("after_commit")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.promote_model(
                v2, ModelPromotionStatus.APPROVED, accountant_state_path=acct_path
            )

        # First recovery rolls forward
        r1 = self.registry.recover_pending_transactions()
        self.assertTrue(r1["recovered"])
        self.assertEqual(r1["outcome"], "rolled_forward")

        # Second recovery is a clean no-op
        r2 = self.registry.recover_pending_transactions()
        self.assertFalse(r2["recovered"])
        self.assertEqual(r2["reason"], "no_pending_transactions")

        # Third recovery is also a clean no-op
        r3 = self.registry.recover_pending_transactions()
        self.assertFalse(r3["recovered"])

        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v2")

    # =========================================================================
    # Test 06: Corrupt or incomplete transaction journal
    # =========================================================================
    def test_06_corrupt_or_incomplete_transaction_journal(self):
        # 1. Unparseable JSON
        with open(self.registry.journal_path, "w", encoding="utf-8") as f:
            f.write("{ invalid json corrupted ")
        with self.assertRaises(ValueError) as ctx:
            self.registry.recover_pending_transactions()
        self.assertIn("Corrupted or unreadable", str(ctx.exception))

        # 2. Empty journal file
        with open(self.registry.journal_path, "w", encoding="utf-8") as f:
            f.write("   \n")
        with self.assertRaises(ValueError) as ctx:
            self.registry.recover_pending_transactions()
        self.assertIn("empty", str(ctx.exception).lower())

        # 3. Missing mandatory keys
        with open(self.registry.journal_path, "w", encoding="utf-8") as f:
            json.dump({"tx_id": "tx_bad", "status": "committed"}, f)
        with self.assertRaises(ValueError) as ctx:
            self.registry.recover_pending_transactions()
        self.assertIn("Incomplete transaction journal", str(ctx.exception))

        # Cleanup test corrupt journal
        os.remove(self.registry.journal_path)

    # =========================================================================
    # Test 07: Journal path traversal or out-of-root file reference
    # =========================================================================
    def test_07_journal_path_traversal_or_out_of_root_file_reference(self):
        evil_path = os.path.abspath(os.path.join(self.test_dir, "..", "escaped.json"))
        bad_journal = {
            "tx_id": "tx_evil",
            "action": "promote",
            "target_version": "APP_FL_v2",
            "status": "committed",
            "operations": [
                {
                    "target_path": evil_path,
                    "staged_path": os.path.join(self.models_root, "dummy.txt"),
                }
            ],
        }
        with open(self.registry.journal_path, "w", encoding="utf-8") as f:
            json.dump(bad_journal, f, indent=2)

        with self.assertRaises(ValueError) as ctx:
            self.registry.recover_pending_transactions()
        self.assertIn("Path traversal detected", str(ctx.exception))
        self.assertFalse(os.path.exists(evil_path))

        os.remove(self.registry.journal_path)

    # =========================================================================
    # Test 08: Successful threshold synchronization across model.pkl and metadata.json
    # =========================================================================
    def test_08_successful_threshold_synchronization_across_model_pkl_and_metadata_json(self):
        v2, acct_path = self._register_candidate(
            "APP_FL_v2", strict_th=0.8800, std_th=0.1800
        )
        new_calibrated = {
            "strict_01_fpr": 0.8650,
            "standard_10_fpr": 0.1750,
        }
        self.registry.record_post_training_evaluation(
            v2, calibrated_thresholds=new_calibrated
        )

        v2_dir = self.registry.get_version_dir(v2)
        meta_path = os.path.join(v2_dir, "metadata.json")
        pkl_path = os.path.join(v2_dir, "model.pkl")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["thresholds"]["strict_01_fpr"], 0.8650)
        self.assertEqual(meta["thresholds"]["calibrated_strict_01_fpr"], 0.8650)

        with open(pkl_path, "rb") as f:
            wrapper = _SafeModelUnpickler(f).load()
        self.assertEqual(wrapper.threshold, 0.8650)

    # =========================================================================
    # Test 09: Threshold update crash between two file replacements
    # =========================================================================
    def test_09_threshold_update_crash_between_two_file_replacements(self):
        v2, acct_path = self._register_candidate(
            "APP_FL_v2", strict_th=0.8800, std_th=0.1800
        )
        new_calibrated = {
            "strict_01_fpr": 0.8450,
            "standard_10_fpr": 0.1650,
        }

        self.registry.set_fault_injection("mid_apply")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.record_post_training_evaluation(
                v2, calibrated_thresholds=new_calibrated
            )

        # Mid-apply: model.pkl has new threshold 0.8450, but metadata.json still has 0.8800!
        v2_dir = self.registry.get_version_dir(v2)
        meta_path = os.path.join(v2_dir, "metadata.json")
        pkl_path = os.path.join(v2_dir, "model.pkl")

        with open(pkl_path, "rb") as f:
            wrapper_mid = _SafeModelUnpickler(f).load()
        self.assertEqual(wrapper_mid.threshold, 0.8450)

        with open(meta_path, "r", encoding="utf-8") as f:
            meta_mid = json.load(f)
        self.assertEqual(meta_mid["thresholds"]["strict_01_fpr"], 0.8800)

        # Recover committed transaction
        rec = self.registry.recover_pending_transactions()
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["outcome"], "rolled_forward")

        # After recovery: both must agree on 0.8450!
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_after = json.load(f)
        self.assertEqual(meta_after["thresholds"]["strict_01_fpr"], 0.8450)
        with open(pkl_path, "rb") as f:
            wrapper_after = _SafeModelUnpickler(f).load()
        self.assertEqual(wrapper_after.threshold, 0.8450)

    # =========================================================================
    # Test 10: Failed threshold update followed by recovery
    # =========================================================================
    def test_10_failed_threshold_update_followed_by_recovery(self):
        v2, acct_path = self._register_candidate(
            "APP_FL_v2", strict_th=0.8800, std_th=0.1800
        )
        v2_dir = self.registry.get_version_dir(v2)
        meta_path = os.path.join(v2_dir, "metadata.json")
        pkl_path = os.path.join(v2_dir, "model.pkl")

        self.registry.set_fault_injection("before_commit")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.record_post_training_evaluation(
                v2, calibrated_thresholds={"strict_01_fpr": 0.8100, "standard_10_fpr": 0.1500}
            )

        # Journal is in PREPARED state (uncommitted)
        self.assertTrue(os.path.exists(self.registry.journal_path))
        with open(self.registry.journal_path, "r", encoding="utf-8") as f:
            j = json.load(f)
        self.assertEqual(j["status"], "prepared")

        # Recovery on prepared journal must roll back to original thresholds
        rec = self.registry.recover_pending_transactions()
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["outcome"], "rolled_back")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["thresholds"]["strict_01_fpr"], 0.8800)
        with open(pkl_path, "rb") as f:
            wrapper = _SafeModelUnpickler(f).load()
        self.assertEqual(wrapper.threshold, 0.8800)

    # =========================================================================
    # Test 11: Successful rollback to previously approved federated model
    # =========================================================================
    def test_11_successful_rollback_to_previously_approved_federated_model(self):
        v2, a2 = self._register_candidate("APP_FL_v2")
        v3, a3 = self._register_candidate("APP_FL_v3")

        # Deploy v2
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED, accountant_state_path=a2)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=a2)

        # Deploy v3 (v2 automatically stepped down to approved)
        self.registry.promote_model(v3, ModelPromotionStatus.APPROVED, accountant_state_path=a3)
        self.registry.promote_model(v3, ModelPromotionStatus.DEPLOYED, accountant_state_path=a3)

        idx = self.registry._load_index()
        self.assertEqual(idx["deployed_inference_version"], "APP_FL_v3")
        self.assertEqual(idx["active_fl_version"], "APP_FL_v3")

        # Roll back deployed model to v2
        res = self.registry.rollback_deployed_model(
            target_version="APP_FL_v2", reason="v3_drift_detected", accountant_state_path=a2
        )
        self.assertTrue(res["rolled_back"])
        self.assertEqual(res["deployed_inference_version"], "APP_FL_v2")

        # active_fl_version must be completely untouched!
        self.assertEqual(res["active_fl_version"], "APP_FL_v3")
        idx_after = self.registry._load_index()
        self.assertEqual(idx_after["deployed_inference_version"], "APP_FL_v2")
        self.assertEqual(idx_after["active_fl_version"], "APP_FL_v3")

        # v3 stepped down to approved
        v3_meta = self.registry.get_model_metadata("APP_FL_v3")
        self.assertEqual(v3_meta["promotion_status"], "approved")

    # =========================================================================
    # Test 12: Safe rollback to APP_B_v1
    # =========================================================================
    def test_12_safe_rollback_to_app_b_v1(self):
        v2, a2 = self._register_candidate("APP_FL_v2")
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED, accountant_state_path=a2)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=a2)

        # Record SHA-256 hashes of all APP_B_v1 files
        b_txt = os.path.join(self.baseline_dir, "model.txt")
        b_pkl = os.path.join(self.baseline_dir, "model.pkl")
        b_meta = os.path.join(self.baseline_dir, "metadata.json")
        txt_hash_before = _compute_file_sha256(b_txt)
        pkl_hash_before = _compute_file_sha256(b_pkl)
        meta_hash_before = _compute_file_sha256(b_meta)

        res = self.registry.rollback_deployed_model(
            target_version="APP_B_v1", reason="federated_anomaly"
        )
        self.assertTrue(res["rolled_back"])
        self.assertEqual(res["deployed_inference_version"], "APP_B_v1")

        idx = self.registry._load_index()
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

        # APP_B_v1 files MUST remain 100% byte-for-byte identical!
        self.assertEqual(_compute_file_sha256(b_txt), txt_hash_before)
        self.assertEqual(_compute_file_sha256(b_pkl), pkl_hash_before)
        self.assertEqual(_compute_file_sha256(b_meta), meta_hash_before)

    # =========================================================================
    # Test 13: Rejection of rollback to rejected or corrupted model
    # =========================================================================
    def test_13_rejection_of_rollback_to_rejected_or_corrupted_model(self):
        v2, a2 = self._register_candidate("APP_FL_v2")
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED, accountant_state_path=a2)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=a2)

        # Candidate rejected
        v3_rej, _ = self._register_candidate(
            "APP_FL_v3", promotion_status=ModelPromotionStatus.REJECTED
        )

        with self.assertRaises(ValueError) as ctx:
            self.registry.rollback_deployed_model("APP_FL_v3")
        self.assertIn("rejected", str(ctx.exception).lower())

        # Non-existent version
        with self.assertRaises(FileNotFoundError):
            self.registry.rollback_deployed_model("APP_FL_v99")

        # Missing booster artifact
        v4_dir = os.path.join(self.federated_dir, "APP_FL_v4")
        os.makedirs(v4_dir, exist_ok=True)
        with open(os.path.join(v4_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({"model_version": "APP_FL_v4", "promotion_status": "approved"}, f)
        idx = self.registry._load_index()
        idx["versions"].append("APP_FL_v4")
        self.registry._save_index(idx)

        with self.assertRaises(FileNotFoundError):
            self.registry.rollback_deployed_model("APP_FL_v4")

        # Deployed model remains v2
        idx_final = self.registry._load_index()
        self.assertEqual(idx_final["deployed_inference_version"], "APP_FL_v2")

    # =========================================================================
    # Test 14: Interruption during rollback
    # =========================================================================
    def test_14_interruption_during_rollback(self):
        v2, a2 = self._register_candidate("APP_FL_v2")
        v3, a3 = self._register_candidate("APP_FL_v3")

        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED, accountant_state_path=a2)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=a2)
        self.registry.promote_model(v3, ModelPromotionStatus.APPROVED, accountant_state_path=a3)
        self.registry.promote_model(v3, ModelPromotionStatus.DEPLOYED, accountant_state_path=a3)

        # Inject crash right after commit of rollback transaction
        self.registry.set_fault_injection("after_commit")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.rollback_deployed_model(
                target_version="APP_FL_v2", reason="simulated_crash_test", accountant_state_path=a2
            )

        # Run recovery
        rec = self.registry.recover_pending_transactions()
        self.assertTrue(rec["recovered"])
        self.assertEqual(rec["outcome"], "rolled_forward")

        idx = self.registry._load_index()
        self.assertEqual(idx["deployed_inference_version"], "APP_FL_v2")
        self.assertFalse(os.path.exists(self.registry.journal_path))

    # =========================================================================
    # Test 15: Preservation of active_fl_version versus deployed_inference_version
    # =========================================================================
    def test_15_preservation_of_active_fl_version_versus_deployed_inference_version(self):
        v2, a2 = self._register_candidate("APP_FL_v2")
        v3, a3 = self._register_candidate("APP_FL_v3")

        # 1. APPROVED updates active_fl_version ONLY
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED, accountant_state_path=a2)
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v2")
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

        # 2. DEPLOYED updates deployed_inference_version ONLY (NEVER active_fl_version)
        self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=a2)
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v2")
        self.assertEqual(idx["deployed_inference_version"], "APP_FL_v2")

        # 3. APPROVED v3 changes active_fl_version, leaves deployed at v2
        self.registry.promote_model(v3, ModelPromotionStatus.APPROVED, accountant_state_path=a3)
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v3")
        self.assertEqual(idx["deployed_inference_version"], "APP_FL_v2")

        # 4. Rollback deployed to APP_B_v1 leaves active_fl_version at v3
        self.registry.rollback_deployed_model("APP_B_v1")
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v3")
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

    # =========================================================================
    # Test 16: Recovery must not promote candidate automatically
    # =========================================================================
    def test_16_recovery_must_not_promote_candidate_automatically(self):
        v_cand, _ = self._register_candidate("APP_FL_v2", promotion_status=ModelPromotionStatus.CANDIDATE)
        v3, a3 = self._register_candidate("APP_FL_v3")

        self.registry.set_fault_injection("before_commit")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.promote_model(v3, ModelPromotionStatus.APPROVED, accountant_state_path=a3)

        self.registry.recover_pending_transactions()

        # Both models must remain in their pre-transaction states
        meta_cand = self.registry.get_model_metadata(v_cand)
        self.assertEqual(meta_cand["promotion_status"], "candidate")

        meta_v3 = self.registry.get_model_metadata(v3)
        self.assertEqual(meta_v3["promotion_status"], "validated")

        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_B_v1")
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

    # =========================================================================
    # Test 17: Recovery must not duplicate transaction audit entries
    # =========================================================================
    def test_17_recovery_must_not_duplicate_transaction_audit_entries(self):
        v2, a2 = self._register_candidate("APP_FL_v2")
        self.registry.promote_model(v2, ModelPromotionStatus.APPROVED, accountant_state_path=a2)

        self.registry.set_fault_injection("after_commit")
        with self.assertRaises(RegistryCrashSimulationError):
            self.registry.promote_model(v2, ModelPromotionStatus.DEPLOYED, accountant_state_path=a2)

        # First recovery rolls forward
        self.registry.recover_pending_transactions()
        idx_1 = self.registry._load_index()
        hist_1 = idx_1.get("deployment_history", [])
        self.assertEqual(len(hist_1), 1)

        # Second recovery run
        self.registry.recover_pending_transactions()
        idx_2 = self.registry._load_index()
        hist_2 = idx_2.get("deployment_history", [])
        self.assertEqual(len(hist_2), 1)  # No duplicate audit entry!

    # =========================================================================
    # Test 18: Stage 2 promotion checks still reject failing candidates
    # =========================================================================
    def test_18_stage2_promotion_checks_still_reject_failing_candidates(self):
        # 1. Performance gate failure (ROC-AUC < 0.9800)
        v_low_auc, a_low = self._register_candidate("APP_FL_v2", roc_auc=0.9750)
        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(
                v_low_auc, ModelPromotionStatus.APPROVED, accountant_state_path=a_low
            )
        self.assertIn("minimum", str(ctx.exception).lower())
        self.assertFalse(os.path.exists(self.registry.journal_path))

        # 2. PR-AUC degradation failure (> 0.015)
        v_pr_deg, a_pr = self._register_candidate("APP_FL_v3", pr_auc_delta=-0.0200)
        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(
                v_pr_deg, ModelPromotionStatus.APPROVED, accountant_state_path=a_pr
            )
        self.assertIn("degradation", str(ctx.exception).lower())
        self.assertFalse(os.path.exists(self.registry.journal_path))

        # 3. Recall degradation failure (> 0.020)
        v_rec_deg, a_rec = self._register_candidate("APP_FL_v4", recall_01_delta=-0.0250)
        with self.assertRaises(ValueError) as ctx:
            self.registry.promote_model(
                v_rec_deg, ModelPromotionStatus.APPROVED, accountant_state_path=a_rec
            )
        self.assertIn("degradation", str(ctx.exception).lower())
        self.assertFalse(os.path.exists(self.registry.journal_path))


if __name__ == "__main__":
    unittest.main()
