import copy
import hashlib
import json
import math
import os
import shutil
import tempfile
import unittest
from typing import Any, Dict, Optional

import lightgbm as lgb
import numpy as np

from app_fl.client.model_manager import parse_lgbm_model_string
from app_fl.common.config import APP_MODEL_B_FEATURES, CATEGORICAL_VOCABS
from app_fl.common.dp_accountant import (
    DEFAULT_RDP_ORDERS,
    RDPPrivacyAccountant,
    compute_single_gaussian_rdp,
    compute_two_release_gaussian_rdp,
    rdp_to_epsilon,
)
from app_fl.common.schemas import DPClassification, ModelPromotionStatus
from app_fl.server.model_registry import (
    APPModelRegistry,
    classify_and_verify_dp_metadata,
    _validate_safe_model_version,
)


from tests.test_model_registry_lifecycle import (
    create_dummy_booster,
    create_dp_sanitized_booster,
)


class TestPhase3BStage1SessionLineageRDP(unittest.TestCase):
    """
    Comprehensive regression tests for Phase 3B Remediation Stage 1:
      - Unique FL session identity (session_id) and round identity (round_id)
      - Interrupted rounds and persistent RDP accounting across restarts
      - Exact round identity matching in precommit, fit, and finalize
      - Separation of training parent lineage from fixed privacy reference (APP_B_v1)
      - Recursive model ancestry verification back to APP_B_v1
      - Detection of cyclic, missing, disconnected, or mismatched ancestry
      - Mathematical parameter recalculation and analytical RDP consistency checks
      - Rejection of mixed-mode histories and duplicate candidate/round associations
      - Legacy ledger compatibility without mutating historical records
    """

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.registry = APPModelRegistry(models_root=self.temp_dir)
        self.dp_booster = create_dp_sanitized_booster(num_trees=2)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_helper_candidate(
        self,
        accountant: RDPPrivacyAccountant,
        version: str,
        server_round: int,
        parent_model_version: str,
        session_id: Optional[str] = None,
        round_id: Optional[str] = None,
        dp_mode: str = "record_level",
        num_trees: int = 2,
    ) -> str:
        """Helper to register a completed DP candidate into self.registry."""
        r_entry = accountant.precommit_round(
            server_round=server_round,
            num_trees=num_trees,
            noise_multiplier=2.0,
            clip_norm_g=1.0,
            clip_norm_h=0.25 if dp_mode == "record_level" else None,
            participating_clients=3,
            session_id=session_id,
            round_id=round_id,
            parent_model_version=parent_model_version,
            privacy_reference_version="APP_B_v1",
        )
        fin_entry = accountant.finalize_round(
            server_round=server_round,
            candidate_version=version,
            accepted=True,
            status="completed",
            session_id=session_id,
            round_id=round_id,
        )
        dp_meta = accountant.get_detailed_accounting()
        dp_meta["round_accounting"] = fin_entry

        self.registry.register_federated_model(
            version=version,
            booster=self.dp_booster,
            training_round=server_round,
            client_count=3,
            training_sample_count=0 if dp_mode == "record_level" else 300,
            positive_sample_count=0 if dp_mode == "record_level" else 15,
            evaluation_metrics={
                "validation_gate": {
                    "candidate_val_metrics": {"pr_auc": 0.85, "roc_auc": 0.99},
                    "candidate_thresholds": {
                        "strict_01_fpr": 0.85,
                        "standard_10_fpr": 0.15,
                    },
                }
            },
            parent_model_version=parent_model_version,
            promotion_status=ModelPromotionStatus.VALIDATED,
            differential_privacy=dp_meta,
        )
        return version

    # -------------------------------------------------------------------------
    # Test 1: Two independent FL sessions reusing server_round=1
    # -------------------------------------------------------------------------
    def test_01_two_sessions_reusing_server_round_one(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_two_sessions.json")

        # Session 1
        acct_1 = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_001",
        )
        v2 = self._create_helper_candidate(
            accountant=acct_1,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_001",
            round_id="fl_sess_001_r1",
        )
        eps_1 = acct_1.cumulative_epsilon

        # Session 2 resumes from the saved ledger file
        acct_2 = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_002",
        )
        # Verify previous round preserved
        self.assertEqual(len(acct_2.round_ledger), 1)
        self.assertEqual(acct_2.round_ledger[0]["round_id"], "fl_sess_001_r1")

        # Session 2 runs server_round=1 again under its new session identity
        v3 = self._create_helper_candidate(
            accountant=acct_2,
            version="APP_FL_v3",
            server_round=1,
            parent_model_version="APP_FL_v2",
            session_id="fl_sess_002",
            round_id="fl_sess_002_r1",
        )

        # Verify ledger has both entries with distinct round_ids
        self.assertEqual(len(acct_2.round_ledger), 2)
        self.assertEqual(acct_2.round_ledger[0]["round_id"], "fl_sess_001_r1")
        self.assertEqual(acct_2.round_ledger[0]["session_id"], "fl_sess_001")
        self.assertEqual(acct_2.round_ledger[0]["candidate_version"], "APP_FL_v2")

        self.assertEqual(acct_2.round_ledger[1]["round_id"], "fl_sess_002_r1")
        self.assertEqual(acct_2.round_ledger[1]["session_id"], "fl_sess_002")
        self.assertEqual(acct_2.round_ledger[1]["candidate_version"], "APP_FL_v3")

        # Cumulative epsilon must strictly compose both rounds
        self.assertGreater(acct_2.cumulative_epsilon, eps_1)

        # Both models verify cleanly in the registry
        cls2, rep2 = self.registry.classify_and_verify_dp("APP_FL_v2", dp_state_path=state_path)
        self.assertEqual(cls2, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep2["valid"])

        cls3, rep3 = self.registry.classify_and_verify_dp("APP_FL_v3", dp_state_path=state_path)
        self.assertEqual(cls3, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep3["valid"])

    # -------------------------------------------------------------------------
    # Test 2: Interrupted round followed by a new session
    # -------------------------------------------------------------------------
    def test_02_interrupted_round_followed_by_new_session(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_interrupted.json")

        # Session 1 starts and precommits round 1 (accesses private data), then crashes
        acct_1 = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_abort",
        )
        acct_1.precommit_round(
            server_round=1,
            num_trees=2,
            noise_multiplier=2.0,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            session_id="fl_sess_abort",
            round_id="fl_sess_abort_r1",
            parent_model_version="APP_FL_v1",
        )
        eps_after_abort = acct_1.cumulative_epsilon

        # Session 2 starts fresh
        acct_2 = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_recovered",
        )
        self.assertEqual(len(acct_2.round_ledger), 1)
        self.assertEqual(acct_2.round_ledger[0]["status"], "dispatched_private_data_accessed")

        # Session 2 attempts to finalize Session 1's round with mismatched round_id -> must fail
        with self.assertRaises(RuntimeError):
            acct_2.finalize_round(
                server_round=1,
                round_id="fl_sess_recovered_r1",
                candidate_version="APP_FL_v2",
                accepted=True,
            )

        # Session 2 correctly precommits and finalizes round 1 with its own identity
        v2 = self._create_helper_candidate(
            accountant=acct_2,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_recovered",
            round_id="fl_sess_recovered_r1",
        )

        # Interrupted round's RDP expenditure remains permanently accounted
        self.assertEqual(len(acct_2.round_ledger), 2)
        self.assertEqual(acct_2.round_ledger[0]["status"], "dispatched_private_data_accessed")
        self.assertEqual(acct_2.round_ledger[1]["status"], "completed")
        self.assertGreater(acct_2.cumulative_epsilon, eps_after_abort)

    # -------------------------------------------------------------------------
    # Test 3: Session persistence across restart
    # -------------------------------------------------------------------------
    def test_03_session_persistence_across_restart(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_persist.json")
        acct_init = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_persistent_123",
            privacy_reference_version="APP_B_v1",
        )
        acct_init.precommit_round(
            server_round=1,
            num_trees=2,
            noise_multiplier=2.0,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            session_id="fl_sess_persistent_123",
            round_id="fl_sess_persistent_123_r1",
            parent_model_version="APP_FL_v1",
        )
        acct_init.finalize_round(
            server_round=1,
            candidate_version="APP_FL_v2",
            accepted=True,
            round_id="fl_sess_persistent_123_r1",
        )
        orig_eps = acct_init.cumulative_epsilon

        # Restore in new process/instance with explicit session resumption
        acct_restored = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            resume_session=True,
        )
        self.assertEqual(acct_restored.active_session_id, "fl_sess_persistent_123")
        self.assertEqual(acct_restored.privacy_reference_version, "APP_B_v1")
        self.assertEqual(len(acct_restored.round_ledger), 1)
        self.assertEqual(acct_restored.round_ledger[0]["round_id"], "fl_sess_persistent_123_r1")
        self.assertEqual(acct_restored.round_ledger[0]["parent_model_version"], "APP_FL_v1")
        self.assertEqual(acct_restored.round_ledger[0]["privacy_reference_version"], "APP_B_v1")
        self.assertAlmostEqual(acct_restored.cumulative_epsilon, orig_eps, places=6)

        # Fresh session loading existing state without resumption must generate a new unique session_id (Fix F-08.1)
        acct_fresh = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            resume_session=False,
        )
        self.assertNotEqual(acct_fresh.active_session_id, "fl_sess_persistent_123")
        self.assertTrue(acct_fresh.active_session_id.startswith("fl_sess_"))
        self.assertEqual(len(acct_fresh.round_ledger), 1)

    # -------------------------------------------------------------------------
    # Test 4: Exact round ID matching in finalize_round
    # -------------------------------------------------------------------------
    def test_04_exact_round_id_matching_in_finalize(self):
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            session_id="fl_sess_match",
        )
        acct.precommit_round(
            server_round=1,
            num_trees=2,
            noise_multiplier=2.0,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            session_id="fl_sess_match",
            round_id="fl_sess_match_r1",
            parent_model_version="APP_FL_v1",
        )

        # Mismatched round_id -> must fail
        with self.assertRaises(RuntimeError) as ctx:
            acct.finalize_round(
                server_round=1,
                round_id="wrong_round_id",
                candidate_version="APP_FL_v2",
            )
        self.assertIn("was not pre-committed", str(ctx.exception))

        # Matching round_id -> succeeds
        fin = acct.finalize_round(
            server_round=1,
            round_id="fl_sess_match_r1",
            candidate_version="APP_FL_v2",
            accepted=True,
        )
        self.assertEqual(fin["status"], "completed")
        self.assertEqual(fin["candidate_version"], "APP_FL_v2")

    # -------------------------------------------------------------------------
    # Test 5: Recursive valid ancestry (v3 -> v2 -> v1 -> APP_B_v1)
    # -------------------------------------------------------------------------
    def test_05_recursive_valid_ancestry(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_ancestry.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_ancestry",
        )
        # Register v2 with parent APP_FL_v1
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_ancestry",
            round_id="fl_sess_ancestry_r1",
        )
        # Register v3 with parent APP_FL_v2
        v3 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v3",
            server_round=2,
            parent_model_version="APP_FL_v2",
            session_id="fl_sess_ancestry",
            round_id="fl_sess_ancestry_r2",
        )

        cls_v3, rep_v3 = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_v3, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_v3["valid"])
        self.assertEqual(rep_v3["reasons"], [])

    # -------------------------------------------------------------------------
    # Test 6: Missing ancestor rejection
    # -------------------------------------------------------------------------
    def test_06_missing_ancestor_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_missing.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_missing",
        )
        # Register v3 claiming non-existent parent APP_FL_v99
        v3 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v3",
            server_round=1,
            parent_model_version="APP_FL_v99",
            session_id="fl_sess_missing",
            round_id="fl_sess_missing_r1",
        )

        cls_v3, rep_v3 = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_v3, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v3["valid"])
        self.assertTrue(any("metadata not found in registry" in r for r in rep_v3["reasons"]))

    # -------------------------------------------------------------------------
    # Test 7: Cyclic ancestry rejection
    # -------------------------------------------------------------------------
    def test_07_cyclic_ancestry_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_cycle.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_cycle",
        )
        # Register v2 with parent APP_FL_v1
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_cycle",
            round_id="fl_sess_cycle_r1",
        )
        # Register v3 with parent APP_FL_v2
        v3 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v3",
            server_round=2,
            parent_model_version="APP_FL_v2",
            session_id="fl_sess_cycle",
            round_id="fl_sess_cycle_r2",
        )
        # Tamper v2's parent_model_version to point to v3 (creating cycle v3 -> v2 -> v3)
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            v2_meta = json.load(f)
        v2_meta["parent_model_version"] = "APP_FL_v3"
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(v2_meta, f)

        cls_v3, rep_v3 = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_v3, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v3["valid"])
        self.assertTrue(any("Cyclic model ancestry" in r for r in rep_v3["reasons"]))

    # -------------------------------------------------------------------------
    # Test 8: Parent-child ledger mismatch rejection
    # -------------------------------------------------------------------------
    def test_08_parent_child_ledger_mismatch_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_mismatch.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_mismatch",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_mismatch",
            round_id="fl_sess_mismatch_r1",
        )
        # Tamper accountant state ledger entry to claim parent is APP_B_v1
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0]["parent_model_version"] = "APP_B_v1"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v2["valid"])
        self.assertTrue(
            any("parent_model_version" in r and "mismatches" in r for r in rep_v2["reasons"])
        )

    # -------------------------------------------------------------------------
    # Test 9: Duplicate candidate association rejection
    # -------------------------------------------------------------------------
    def test_09_duplicate_candidate_association_rejection(self):
        acct = RDPPrivacyAccountant(dp_mode="record_level")
        acct.precommit_round(server_round=1, num_trees=2, noise_multiplier=2.0, clip_norm_g=1.0, clip_norm_h=0.25)
        acct.finalize_round(server_round=1, candidate_version="APP_FL_v2", accepted=True)

        # Attempt to finalize round 2 with the same candidate_version -> must raise ValueError
        acct.precommit_round(server_round=2, num_trees=2, noise_multiplier=2.0, clip_norm_g=1.0, clip_norm_h=0.25)
        with self.assertRaises(ValueError) as ctx:
            acct.finalize_round(server_round=2, candidate_version="APP_FL_v2", accepted=True)
        self.assertIn("already been finalized", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Test 10: Duplicate round_id rejection in verifier
    # -------------------------------------------------------------------------
    def test_10_duplicate_round_id_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_dup_round.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_dup",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_dup",
            round_id="duplicate_round_id_123",
        )
        # Manually inject a second entry with identical round_id into the ledger file
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        dup_entry = copy.deepcopy(st["round_ledger"][0])
        dup_entry["ledger_entry_index"] = 2
        dup_entry["candidate_version"] = "APP_FL_v3"
        st["round_ledger"].append(dup_entry)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v2["valid"])
        self.assertTrue(any("Duplicate round_id" in r for r in rep_v2["reasons"]))

    # -------------------------------------------------------------------------
    # Test 11: Mixed DP-mode history rejection
    # -------------------------------------------------------------------------
    def test_11_mixed_dp_mode_history_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_mixed.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_mixed",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_mixed",
            round_id="fl_sess_mixed_r1",
        )
        # Tamper ledger entry 0 to claim dp_mode="client_level"
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0]["dp_mode"] = "client_level"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v2["valid"])
        self.assertTrue(any("mixed privacy mode" in r for r in rep_v2["reasons"]))

    # -------------------------------------------------------------------------
    # Test 12: RDP recomputation against independent reference values
    # -------------------------------------------------------------------------
    def test_12_rdp_recomputation_against_independent_reference_values(self):
        orders = DEFAULT_RDP_ORDERS
        nm = 2.0
        cg = 1.0
        ch = 0.25
        n_trees = 2
        delta = 1e-5

        # Independent theoretical derivation
        # delta_2_g = 1.0 * sqrt(2)
        # delta_2_h = 0.25 * sqrt(2)
        # sigma_g = sigma_h = 2.0 * sqrt(2)
        # rho_g(alpha) = alpha / (2 * (2.0 * sqrt(2))^2) = alpha / 16
        # rho_h(alpha) = alpha / (2 * (2.0 * sqrt(2))^2) = alpha / 16
        # rho_round(alpha) = alpha / 8
        expected_rdp = orders / 8.0
        expected_eps, opt_alpha = rdp_to_epsilon(orders, expected_rdp, delta, method="analytical")

        state_path = os.path.join(self.temp_dir, "dp_accountant_recompute.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            adjacency="add_remove",
            delta=delta,
            state_path=state_path,
            session_id="fl_sess_recompute",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_recompute",
            round_id="fl_sess_recompute_r1",
        )

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_v2["valid"])
        self.assertAlmostEqual(rep_v2["cumulative_epsilon"], expected_eps, places=4)

    # -------------------------------------------------------------------------
    # Test 13: Inconsistent sigma rejection
    # -------------------------------------------------------------------------
    def test_13_inconsistent_sigma_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_bad_sigma.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_bad_sigma",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_bad_sigma",
            round_id="fl_sess_bad_sigma_r1",
        )
        # Tamper sigma_g in ledger to 1.0 (should be 2.0 * sqrt(2) ≈ 2.828427)
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0]["sigma_g"] = 1.0
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v2["valid"])
        self.assertTrue(any("recorded sigma_g" in r and "mismatches" in r for r in rep_v2["reasons"]))

    # -------------------------------------------------------------------------
    # Test 14: Inconsistent sensitivity rejection
    # -------------------------------------------------------------------------
    def test_14_inconsistent_sensitivity_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_bad_sens.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_bad_sens",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_bad_sens",
            round_id="fl_sess_bad_sens_r1",
        )
        # Tamper delta_2_g in ledger to 9.99 (should be 1.0 * sqrt(2) ≈ 1.414214)
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0]["delta_2_g"] = 9.99
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v2["valid"])
        self.assertTrue(any("recorded delta_2_g" in r and "mismatches" in r for r in rep_v2["reasons"]))

    # -------------------------------------------------------------------------
    # Test 15: Missing and non-finite accounting parameter rejection
    # -------------------------------------------------------------------------
    def test_15_missing_and_non_finite_accounting_parameter_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_nan.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_nan",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_nan",
            round_id="fl_sess_nan_r1",
        )
        # Set clip_norm_g to None in ledger
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0]["clip_norm_g"] = None
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v2["valid"])
        self.assertTrue(any("invalid clip_norm_g" in r for r in rep_v2["reasons"]))

    # -------------------------------------------------------------------------
    # Test 16: Legacy ledger compatibility without historical mutation
    # -------------------------------------------------------------------------
    def test_16_legacy_ledger_compatibility_without_historical_mutation(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_legacy.json")
        # Write a legacy ledger format without session_id, round_id, or parent_model_version
        legacy_state = {
            "dp_mode": "record_level",
            "adjacency": "add_remove",
            "delta": 1e-5,
            "max_epsilon": 10.0,
            "prior_model_version": "APP_B_v1",
            "round_ledger": [
                {
                    "ledger_entry_index": 1,
                    "server_round": 1,
                    "candidate_version": "APP_FL_v2",
                    "status": "completed",
                    "accepted": True,
                    "dp_mode": "record_level",
                    "adjacency_type": "add_remove",
                    "num_shared_trees": 2,
                    "noise_multiplier": 2.5,
                    "clip_norm_g": 1.0,
                    "clip_norm_h": 0.25,
                    "delta_2_g": round(1.0 * math.sqrt(2), 6),
                    "delta_2_h": round(0.25 * math.sqrt(2), 6),
                    "sigma_g": round(2.5 * math.sqrt(2), 6),
                    "sigma_h": round(2.5 * math.sqrt(2), 6),
                    "round_epsilon": 1.6937,
                    "cumulative_epsilon": 1.6937,
                }
            ],
        }
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(legacy_state, f, indent=2)

        # Create model metadata for APP_FL_v2
        dp_meta = {
            "dp_enabled": True,
            "dp_mode": "record_level",
            "adjacency_model": "record_level_add_remove",
            "adjacency_type": "add_remove",
            "prior_model_version": "APP_B_v1",
            "prior_privacy_scope": RDPPrivacyAccountant.PRIOR_SCOPE_STATEMENT,
            "rounds_accounted": 1,
            "noise_multiplier": 2.5,
            "delta": 1e-5,
            "max_epsilon": 10.0,
            "cumulative_epsilon": 1.6937,
            "clip_norm_g": 1.0,
            "clip_norm_h": 0.25,
            "delta_2_g": round(1.0 * math.sqrt(2), 6),
            "delta_2_h": round(0.25 * math.sqrt(2), 6),
            "sigma_g": round(2.5 * math.sqrt(2), 6),
            "sigma_h": round(2.5 * math.sqrt(2), 6),
            "budget_exhausted": False,
            "round_accounting": {
                "dp_enabled": True,
                "dp_mode": "record_level",
                "adjacency_model": "record_level_add_remove",
                "adjacency_type": "add_remove",
                "prior_model_version": "APP_B_v1",
                "server_round": 1,
                "candidate_version": "APP_FL_v2",
                "status": "completed",
                "accepted": True,
                "noise_multiplier": 2.5,
                "delta": 1e-5,
                "cumulative_epsilon": 1.6937,
                "round_epsilon": 1.6937,
                "num_shared_trees": 2,
            },
        }

        self.registry.register_federated_model(
            version="APP_FL_v2",
            booster=self.dp_booster,
            training_round=1,
            client_count=3,
            training_sample_count=0,
            positive_sample_count=0,
            evaluation_metrics={"val_pr_auc": 0.85},
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
            differential_privacy=dp_meta,
        )

        # Read legacy file before verification to record bytes
        with open(state_path, "rb") as f:
            bytes_before = f.read()

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp("APP_FL_v2", dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_v2["valid"])

        # Historical state must not be mutated
        with open(state_path, "rb") as f:
            bytes_after = f.read()
        self.assertEqual(bytes_before, bytes_after)

    # -------------------------------------------------------------------------
    # Test 17: Privacy reference model not APP_B_v1 rejection
    # -------------------------------------------------------------------------
    def test_17_privacy_reference_version_not_app_b_v1_rejected(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_ref.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_ref",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_ref",
            round_id="fl_sess_ref_r1",
        )
        # Tamper candidate metadata to claim privacy_reference_version="APP_FL_v1"
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            v2_meta = json.load(f)
        v2_meta["dp_metadata"]["privacy_reference_version"] = "APP_FL_v1"
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(v2_meta, f)

        cls_v2, rep_v2 = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_v2, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_v2["valid"])
        self.assertTrue(any("privacy_reference_version" in r for r in rep_v2["reasons"]))

    # -------------------------------------------------------------------------
    # Test 18: Fresh session does not clobber explicit or generated session_id (F-08.1)
    # -------------------------------------------------------------------------
    def test_18_fresh_session_does_not_clobber_explicit_or_generated_session_id(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_session_clobber.json")
        acct_1 = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="session_ONE",
        )
        acct_1.precommit_round(
            server_round=1,
            num_trees=2,
            noise_multiplier=2.0,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            session_id="session_ONE",
            round_id="session_ONE_r1",
            parent_model_version="APP_FL_v1",
        )
        acct_1.finalize_round(
            server_round=1,
            candidate_version="APP_FL_v2",
            accepted=True,
            round_id="session_ONE_r1",
        )

        # Case A: Explicit session ID supplied -> MUST NOT be overwritten by "session_ONE"
        acct_explicit = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="session_TWO",
        )
        self.assertEqual(acct_explicit.session_id, "session_TWO")
        self.assertEqual(acct_explicit.active_session_id, "session_TWO")
        self.assertEqual(acct_explicit.get_detailed_accounting()["session_id"], "session_TWO")

        # Precommit with acct_explicit uses session_TWO and does NOT collide
        entry = acct_explicit.precommit_round(
            server_round=1,
            num_trees=2,
            noise_multiplier=2.0,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            parent_model_version="APP_FL_v2",
        )
        self.assertEqual(entry["session_id"], "session_TWO")
        self.assertEqual(entry["round_id"], "session_TWO_r1")

        # Case B: Fresh session (resume_session=False, default) -> MUST generate fresh unique ID
        acct_fresh = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            resume_session=False,
        )
        self.assertNotEqual(acct_fresh.session_id, "session_ONE")
        self.assertTrue(acct_fresh.session_id.startswith("fl_sess_"))
        self.assertEqual(acct_fresh.get_detailed_accounting()["session_id"], acct_fresh.session_id)

        # Case C: Explicit resumption requested (resume_session=True) -> resumes active_session_id
        acct_resumed = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            resume_session=True,
        )
        self.assertEqual(acct_resumed.session_id, "session_TWO")

    # -------------------------------------------------------------------------
    # Test 19: Intermediate ancestor tampering and non-DP rejection (F-02.1)
    # -------------------------------------------------------------------------
    def test_19_intermediate_ancestor_tampering_and_non_dp_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_ancestor_tamper.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_tamper",
        )
        # Register v2 (parent APP_FL_v1)
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_tamper",
            round_id="fl_sess_tamper_r1",
        )
        # Register v3 (parent APP_FL_v2)
        v3 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v3",
            server_round=2,
            parent_model_version="APP_FL_v2",
            session_id="fl_sess_tamper",
            round_id="fl_sess_tamper_r2",
        )

        # Baseline check: v3 is valid
        cls_v3, rep_v3 = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_v3, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_v3["valid"])

        # Case A: Tamper intermediate v2 in ledger to status='dispatched_private_data_accessed'
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        saved_ledger = copy.deepcopy(st["round_ledger"])
        st["round_ledger"][0]["status"] = "dispatched_private_data_accessed"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_a, rep_a = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_a, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_a["valid"])
        self.assertTrue(any("not marked completed and accepted" in r for r in rep_a["reasons"]))

        # Restore ledger
        st["round_ledger"] = copy.deepcopy(saved_ledger)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        # Case B: Tamper intermediate v2 in ledger to accepted=False
        st["round_ledger"][0]["accepted"] = False
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_b, rep_b = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_b, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_b["valid"])
        self.assertTrue(any("not marked completed and accepted" in r for r in rep_b["reasons"]))

        # Restore ledger
        st["round_ledger"] = copy.deepcopy(saved_ledger)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        # Case C: Tamper intermediate v2 in registry to promotion_status='rejected'
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            v2_meta = json.load(f)
        saved_v2_meta = copy.deepcopy(v2_meta)
        v2_meta["promotion_status"] = "rejected"
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(v2_meta, f)

        cls_c, rep_c = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_c, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_c["valid"])
        self.assertTrue(any("has promotion_status='rejected'" in r for r in rep_c["reasons"]))

        # Case D: Tamper intermediate v2 in registry to have dp_metadata=None (non-DP laundering)
        v2_meta = copy.deepcopy(saved_v2_meta)
        v2_meta["dp_metadata"] = None
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(v2_meta, f)

        cls_d, rep_d = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_d, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_d["valid"])
        self.assertTrue(any("does not have valid differential privacy metadata" in r for r in rep_d["reasons"]))

    # -------------------------------------------------------------------------
    # Test 20: Real historical APP_FL_v1 vs baseline seed verification (F-02.1)
    # -------------------------------------------------------------------------
    def test_20_real_historical_app_fl_v1_vs_baseline_seed(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_v1_prov.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=state_path,
            session_id="fl_sess_v1_prov",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_v1_prov",
            round_id="fl_sess_v1_prov_r1",
        )

        v1_meta_path = os.path.join(self.registry.get_version_dir("APP_FL_v1"), "metadata.json")
        with open(v1_meta_path, "r", encoding="utf-8") as f:
            orig_v1_meta = json.load(f)

        # Case A: Real historical non-DP APP_FL_v1 on disk (trained on private client data without DP)
        historical_non_dp_v1 = {
            "model_version": "APP_FL_v1",
            "model_type": "federated",
            "parent_model_version": "APP_B_v1",
            "training_round": 1,
            "training_method": "FedGBDT-Hybrid (Hessian Leaf Refit + Weighted Residual Trees)",
            "training_sample_count": 159567,
            "positive_sample_count": 876,
            "dp_metadata": None,
            "promotion_status": "validated",
        }
        with open(v1_meta_path, "w", encoding="utf-8") as f:
            json.dump(historical_non_dp_v1, f)

        cls_fail, rep_fail = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_fail, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_fail["valid"])
        self.assertTrue(any("does not have valid differential privacy metadata" in r for r in rep_fail["reasons"]))

        # Case B: Restore verified round 0 baseline seed -> verification succeeds
        with open(v1_meta_path, "w", encoding="utf-8") as f:
            json.dump(orig_v1_meta, f)

        cls_ok, rep_ok = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_ok, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_ok["valid"])

    # -------------------------------------------------------------------------
    # Test 21: Historical privacy budget change stability (F-02.2)
    # -------------------------------------------------------------------------
    def test_21_historical_privacy_budget_change_stability(self):
        state_path = os.path.join(self.temp_dir, "dp_accountant_budget_change.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            max_epsilon=8.0,
            delta=1e-5,
            state_path=state_path,
            session_id="fl_sess_budget",
        )
        v2 = self._create_helper_candidate(
            accountant=acct,
            version="APP_FL_v2",
            server_round=1,
            parent_model_version="APP_FL_v1",
            session_id="fl_sess_budget",
            round_id="fl_sess_budget_r1",
        )

        # Baseline: candidate has max_epsilon=8.0 in both metadata and ledger entry
        cls_orig, rep_orig = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_orig, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_orig["valid"])

        # Simulate subsequent configuration update: top-level max_epsilon in accountant state file
        # is increased to 12.0 for future training sessions, while ledger entry retains max_epsilon=8.0
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["max_epsilon"] = 12.0
        st["summary"]["max_epsilon"] = 12.0
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        # Historical candidate APP_FL_v2 must still verify successfully against its ledger parameters!
        cls_after, rep_after = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_after, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_after["valid"])

    # -------------------------------------------------------------------------
    # Test 22: Legacy state RDP reconstruction and contradictory rejection (F-05.3)
    # -------------------------------------------------------------------------
    def test_22_legacy_state_rdp_reconstruction_and_contradictory_rejection(self):
        legacy_path = os.path.join(self.temp_dir, "dp_accountant_legacy_reconstruct.json")
        legacy_payload = {
            "dp_mode": "record_level",
            "adjacency": "add_remove",
            "delta": 1e-5,
            "max_epsilon": 10.0,
            "privacy_reference_version": "APP_B_v1",
            "prior_model_version": "APP_B_v1",
            "round_ledger": [
                {
                    "ledger_entry_index": 1,
                    "server_round": 1,
                    "status": "completed",
                    "accepted": True,
                    "dp_mode": "record_level",
                    "adjacency_type": "add_remove",
                    "num_shared_trees": 2,
                    "noise_multiplier": 2.0,
                    "sigma_g": round(2.0 * math.sqrt(2), 6),
                    "sigma_h": round(2.0 * math.sqrt(2), 6),
                    "clip_norm_g": 1.0,
                    "clip_norm_h": 0.25,
                    "delta_2_g": round(1.0 * math.sqrt(2), 6),
                    "delta_2_h": round(0.25 * math.sqrt(2), 6),
                    "round_epsilon": 2.1659,
                    "cumulative_epsilon": 2.1659,
                }
            ],
        }
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump(legacy_payload, f, indent=2)

        with open(legacy_path, "rb") as f:
            bytes_before = f.read()

        # Case A: Legacy loading reconstructs RDP in memory without touching file
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            state_path=legacy_path,
        )
        self.assertGreater(acct.cumulative_epsilon, 0.0)
        self.assertAlmostEqual(acct.cumulative_epsilon, 2.1659, places=2)

        with open(legacy_path, "rb") as f:
            bytes_after = f.read()
        self.assertEqual(bytes_before, bytes_after)

        # Case B: Contradictory stored cumulative RDP vector -> must raise ValueError
        bad_path = os.path.join(self.temp_dir, "dp_accountant_bad_cumulative.json")
        bad_payload = copy.deepcopy(legacy_payload)
        bad_payload["orders"] = DEFAULT_RDP_ORDERS.tolist()
        bad_payload["cumulative_rdp_add_remove"] = np.zeros_like(DEFAULT_RDP_ORDERS).tolist()
        with open(bad_path, "w", encoding="utf-8") as f:
            json.dump(bad_payload, f, indent=2)

        with self.assertRaises(ValueError) as ctx:
            RDPPrivacyAccountant(dp_mode="record_level", state_path=bad_path)
        self.assertIn("contradicts round ledger recomputed RDP", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Test 23: Independent analytical reference calculation for 5 rounds
    # -------------------------------------------------------------------------
    def test_23_independent_analytical_reference_calculation_5_rounds(self):
        """
        Independent theoretical reference calculation for 5 rounds:
          - sigma = 2.5
          - delta = 1e-5
          - orders = DEFAULT_RDP_ORDERS
          - Sequential composition of 5 rounds:
              rho_total(alpha) = 5 * (alpha / (2 * 2.5^2)) = 0.4 * alpha
          - Analytical RDP conversion (Balle et al. 2020) at delta=1e-5 yields:
              optimal alpha* = 6.0
              epsilon ~ 4.161912
        """
        orders = DEFAULT_RDP_ORDERS
        sigma = 2.5
        delta = 1e-5
        rdp_5_rounds = 5.0 * (orders / (2.0 * (sigma ** 2)))
        analytical_eps, analytical_alpha = rdp_to_epsilon(orders, rdp_5_rounds, delta, method="analytical")

        self.assertAlmostEqual(analytical_eps, 4.161912, places=5)
        self.assertEqual(analytical_alpha, 6.0)

        state_path = os.path.join(self.temp_dir, "dp_accountant_5_rounds.json")
        acct = RDPPrivacyAccountant(
            dp_mode="record_level",
            delta=delta,
            state_path=state_path,
            session_id="fl_sess_5_rounds",
        )

        curr_parent = "APP_FL_v1"
        for r in range(1, 6):
            v_name = f"APP_FL_v{r + 1}"
            r_entry = acct.precommit_round(
                server_round=r,
                num_trees=2,
                noise_multiplier=sigma,
                clip_norm_g=1.0,
                clip_norm_h=0.25,
                participating_clients=3,
                session_id="fl_sess_5_rounds",
                round_id=f"fl_sess_5_rounds_r{r}",
                parent_model_version=curr_parent,
                privacy_reference_version="APP_B_v1",
            )
            fin_entry = acct.finalize_round(
                server_round=r,
                candidate_version=v_name,
                accepted=True,
                status="completed",
                session_id="fl_sess_5_rounds",
                round_id=f"fl_sess_5_rounds_r{r}",
            )
            dp_meta = acct.get_detailed_accounting()
            dp_meta["round_accounting"] = fin_entry

            self.registry.register_federated_model(
                version=v_name,
                booster=self.dp_booster,
                training_round=r,
                client_count=3,
                training_sample_count=0,
                positive_sample_count=0,
                evaluation_metrics={"val_pr_auc": 0.85},
                parent_model_version=curr_parent,
                promotion_status=ModelPromotionStatus.VALIDATED,
                differential_privacy=dp_meta,
            )
            curr_parent = v_name

        cls_v6, rep_v6 = self.registry.classify_and_verify_dp("APP_FL_v6", dp_state_path=state_path)
        self.assertEqual(cls_v6, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_v6["valid"])
        self.assertAlmostEqual(rep_v6["cumulative_epsilon"], 4.161912, places=4)
        self.assertEqual(acct.get_detailed_accounting()["optimal_rdp_order_alpha"], 6.0)

    # -------------------------------------------------------------------------
    # Test 24: Adversarial missing baseline seed model.txt (F-02.1)
    # -------------------------------------------------------------------------
    def test_24_adversarial_missing_baseline_seed_model_txt(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_24.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_24")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_24", round_id="sess_adv_24_r1",
        )
        # Delete APP_FL_v1/model.txt
        seed_txt = os.path.join(self.registry.get_version_dir("APP_FL_v1"), "model.txt")
        if os.path.exists(seed_txt):
            os.remove(seed_txt)
        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("model.txt missing" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 25: Adversarial missing baseline seed model.pkl (F-02.1)
    # -------------------------------------------------------------------------
    def test_25_adversarial_missing_baseline_seed_model_pkl(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_25.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_25")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_25", round_id="sess_adv_25_r1",
        )
        # Delete APP_FL_v1/model.pkl
        seed_pkl = os.path.join(self.registry.get_version_dir("APP_FL_v1"), "model.pkl")
        if os.path.exists(seed_pkl):
            os.remove(seed_pkl)
        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("model.pkl missing" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 26: Adversarial seed model.txt mismatch (F-02.1)
    # -------------------------------------------------------------------------
    def test_26_adversarial_seed_model_txt_mismatch(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_26.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_26")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_26", round_id="sess_adv_26_r1",
        )
        # Tamper APP_FL_v1/model.txt
        seed_txt = os.path.join(self.registry.get_version_dir("APP_FL_v1"), "model.txt")
        with open(seed_txt, "wb") as f:
            f.write(b"tampered_model_txt_bytes_for_testing")
        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("model.txt SHA-256 does not match" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 27: Adversarial seed model.pkl mismatch (F-02.1)
    # -------------------------------------------------------------------------
    def test_27_adversarial_seed_model_pkl_mismatch(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_27.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_27")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_27", round_id="sess_adv_27_r1",
        )
        # Tamper APP_FL_v1/model.pkl
        seed_pkl = os.path.join(self.registry.get_version_dir("APP_FL_v1"), "model.pkl")
        with open(seed_pkl, "wb") as f:
            f.write(b"tampered_model_pkl_pickle_payload")
        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("model.pkl SHA-256 does not match" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 28: Adversarial historical non-DP APP_FL_v1 masquerading as seed (F-02.1)
    # -------------------------------------------------------------------------
    def test_28_adversarial_historical_non_dp_v1_masquerading_as_seed(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_28.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_28")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_28", round_id="sess_adv_28_r1",
        )
        v1_meta_path = os.path.join(self.registry.get_version_dir("APP_FL_v1"), "metadata.json")
        # Overwrite with historical non-DP v1 trained on private client data
        with open(v1_meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "model_version": "APP_FL_v1",
                "training_round": 1,
                "training_method": "FedGBDT-Hybrid (Hessian Leaf Refit)",
                "parent_model_version": "APP_B_v1",
                "dp_metadata": None,
                "promotion_status": "validated",
            }, f)
        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("does not have valid differential privacy metadata" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 29: Adversarial intermediate metadata/ledger parent mismatch (F-02.1)
    # -------------------------------------------------------------------------
    def test_29_adversarial_intermediate_metadata_ledger_parent_mismatch(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_29.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_29")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_29", round_id="sess_adv_29_r1",
        )
        v3 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v3", server_round=2, parent_model_version="APP_FL_v2",
            session_id="sess_adv_29", round_id="sess_adv_29_r2",
        )
        # Tamper v2's ledger entry to claim a rogue parent, while v2's metadata.json points to APP_FL_v1
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0]["parent_model_version"] = "APP_FL_ROGUE"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=2)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("mismatches ledger parent" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 30: Adversarial root termination bypassing unverified parent (F-02.1)
    # -------------------------------------------------------------------------
    def test_30_adversarial_root_termination_bypassing_unverified_parent(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_30.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_30")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_30", round_id="sess_adv_30_r1",
        )
        # Tamper v2's metadata to claim APP_B_v1 directly while ledger has APP_FL_v1
        v2_meta_path = os.path.join(self.registry.get_version_dir("APP_FL_v2"), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        m["parent_model_version"] = "APP_B_v1"
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(m, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("mismatches ledger parent_model_version" in r or "root federated round" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 31: Adversarial rejected or incomplete intermediate ancestor (F-02.1)
    # -------------------------------------------------------------------------
    def test_31_adversarial_rejected_or_incomplete_intermediate_ancestor(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_31.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_31")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_31", round_id="sess_adv_31_r1",
        )
        v3 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v3", server_round=2, parent_model_version="APP_FL_v2",
            session_id="sess_adv_31", round_id="sess_adv_31_r2",
        )
        # Mark intermediate ancestor v2 as rejected in metadata
        v2_meta_path = os.path.join(self.registry.get_version_dir("APP_FL_v2"), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        m["promotion_status"] = "rejected"
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(m, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("promotion_status='rejected'" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 32: Adversarial contradictory top-level and nested session IDs (F-08.1)
    # -------------------------------------------------------------------------
    def test_32_adversarial_contradictory_top_level_and_nested_session_ids(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_32.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_32")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_32", round_id="sess_adv_32_r1",
        )
        # Contradictory session_id in top-level dp_metadata vs round_accounting
        v2_meta_path = os.path.join(self.registry.get_version_dir("APP_FL_v2"), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        m["dp_metadata"]["session_id"] = "CONTRADICTORY_SESSION_ID"
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(m, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("mismatches ledger session_id" in r or "mismatches dp_metadata session_id" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 33: Adversarial contradictory top-level and nested round IDs (F-08.1)
    # -------------------------------------------------------------------------
    def test_33_adversarial_contradictory_top_level_and_nested_round_ids(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_33.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_33")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_33", round_id="sess_adv_33_r1",
        )
        # Contradictory round_id in top-level dp_metadata
        v2_meta_path = os.path.join(self.registry.get_version_dir("APP_FL_v2"), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        m["dp_metadata"]["round_id"] = "CONTRADICTORY_ROUND_ID"
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(m, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("mismatches ledger round_id" in r or "mismatches dp_metadata round_id" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 34: Adversarial missing modern session or round IDs (F-08.1)
    # -------------------------------------------------------------------------
    def test_34_adversarial_missing_modern_session_or_round_ids(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_34.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_34")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_34", round_id="sess_adv_34_r1",
        )
        # Strip session_id from candidate dp_metadata
        v2_meta_path = os.path.join(self.registry.get_version_dir("APP_FL_v2"), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        m["dp_metadata"].pop("session_id", None)
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(m, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("missing non-empty session_id" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 35: Adversarial missing modern historical budget parameters (F-02.2)
    # -------------------------------------------------------------------------
    def test_35_adversarial_missing_modern_historical_budget_parameters(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_35.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_35")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_35", round_id="sess_adv_35_r1",
        )
        # Strip delta from modern ledger entry
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0].pop("delta", None)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=2)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("missing valid recorded historical delta" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 36: Adversarial mixed adjacency types across rounds (F-05.2)
    # -------------------------------------------------------------------------
    def test_36_adversarial_mixed_adjacency_types(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_36.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_36")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_36", round_id="sess_adv_36_r1",
        )
        v3 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v3", server_round=2, parent_model_version="APP_FL_v2",
            session_id="sess_adv_36", round_id="sess_adv_36_r2",
        )
        # Tamper round 1 to claim replacement while round 2 claims add_remove
        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0]["adjacency_type"] = "replacement"
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f, indent=2)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("mixed adjacency entry" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 37: Adversarial invalid or inconsistent RDP order grids (F-05.2)
    # -------------------------------------------------------------------------
    def test_37_adversarial_invalid_or_inconsistent_rdp_orders(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_37.json")
        # Tampered orders containing orders <= 1.0
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "adjacency": "add_remove",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "orders": [1.0, 0.5, -2.0],
                "round_ledger": [],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

    # -------------------------------------------------------------------------
    # Test 38: Adversarial non-dictionary ledger entry (F-05.3)
    # -------------------------------------------------------------------------
    def test_38_adversarial_non_dictionary_ledger_entry(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_38.json")
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "adjacency": "add_remove",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "round_ledger": ["MALFORMED_NON_DICT_STRING"],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

    # -------------------------------------------------------------------------
    # Test 39: Adversarial unsupported round status (F-05.3)
    # -------------------------------------------------------------------------
    def test_39_adversarial_unsupported_round_status(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_39.json")
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "adjacency": "add_remove",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "round_ledger": [{
                    "ledger_entry_index": 1,
                    "server_round": 1,
                    "status": "CORRUPTED_UNKNOWN_STATUS",
                    "noise_multiplier": 2.5,
                }],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

    # -------------------------------------------------------------------------
    # Test 40: Adversarial missing historical noise multiplier (F-05.3)
    # -------------------------------------------------------------------------
    def test_40_adversarial_missing_historical_noise_multiplier(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_40.json")
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "adjacency": "add_remove",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "round_ledger": [{
                    "ledger_entry_index": 1,
                    "server_round": 1,
                    "status": "completed",
                    # noise_multiplier intentionally omitted
                }],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, default_noise_multiplier=99.0)

    # -------------------------------------------------------------------------
    # Test 41: Adversarial interrupted round privacy expenditure (F-08.1/F-05.2)
    # -------------------------------------------------------------------------
    def test_41_adversarial_interrupted_round_privacy_expenditure(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_41.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_41")
        # Precommit round 1 (dispatched private data accessed)
        r1_entry = acct.precommit_round(
            server_round=1, num_trees=2, noise_multiplier=2.5, clip_norm_g=1.0, clip_norm_h=0.25,
            participating_clients=3, session_id="sess_adv_41", round_id="sess_adv_41_r1",
            parent_model_version="APP_FL_v1", privacy_reference_version="APP_B_v1",
        )
        self.assertEqual(r1_entry["status"], "dispatched_private_data_accessed")
        # Simulate round crash without finalize_round()
        # Recover accountant in new session; expenditure must be preserved
        acct_recovered = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_41_b")
        self.assertAlmostEqual(acct_recovered.get_epsilon(), acct.get_epsilon(), places=4)
        self.assertEqual(len(acct_recovered.round_ledger), 1)
        self.assertEqual(acct_recovered.round_ledger[0]["status"], "dispatched_private_data_accessed")

    # -------------------------------------------------------------------------
    # Test 42: Positive valid DP lineage using genuinely verified baseline seed
    # -------------------------------------------------------------------------
    def test_42_positive_valid_dp_lineage_verified_baseline_seed(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_42.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_42")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_42", round_id="sess_adv_42_r1",
        )
        v3 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v3", server_round=2, parent_model_version="APP_FL_v2",
            session_id="sess_adv_42", round_id="sess_adv_42_r2",
        )
        cls_res, rep_res = self.registry.classify_and_verify_dp(v3, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_res["valid"])
        self.assertEqual(len(rep_res["reasons"]), 0)

    # -------------------------------------------------------------------------
    # Test 43: Unchanged historical artifact and ledger bytes after verification
    # -------------------------------------------------------------------------
    def test_43_adversarial_historical_artifact_and_ledger_bytes_unchanged(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_43.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_43")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_43", round_id="sess_adv_43_r1",
        )
        # Collect SHA-256 of all files in self.temp_dir
        hashes_before = {}
        for root, _, files in os.walk(self.temp_dir):
            for file in files:
                fpath = os.path.join(root, file)
                with open(fpath, "rb") as f:
                    hashes_before[fpath] = hashlib.sha256(f.read()).hexdigest()

        # Run verification 5 times
        for _ in range(5):
            cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
            self.assertEqual(cls_res, DPClassification.RECORD_LEVEL_DP.value)
            self.assertTrue(rep_res["valid"])

        # Check every file is byte-for-byte identical
        for fpath, orig_h in hashes_before.items():
            self.assertTrue(os.path.exists(fpath), f"File {fpath} disappeared!")
            with open(fpath, "rb") as f:
                curr_h = hashlib.sha256(f.read()).hexdigest()
            self.assertEqual(orig_h, curr_h, f"File {fpath} was mutated during read-only verification!")

    # -------------------------------------------------------------------------
    # Test 44: Adversarial coordinated modern-to-legacy downgrade attempt (L-01)
    # -------------------------------------------------------------------------
    def test_44_adversarial_coordinated_modern_to_legacy_downgrade(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_44.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_44")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_44", round_id="sess_adv_44_r1",
        )
        # Attacker strips session_id/round_id from candidate top-level dp_metadata
        # and terminal round_ledger entry, BUT leaves session_id in round_accounting
        # (or accountant active_session_id remains in acct_state)
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            v2_meta = json.load(f)
        v2_meta["dp_metadata"].pop("session_id", None)
        v2_meta["dp_metadata"].pop("round_id", None)
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(v2_meta, f)

        with open(state_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["round_ledger"][0].pop("session_id", None)
        st["round_ledger"][0].pop("round_id", None)
        # Note: st["active_session_id"] and v2_meta["dp_metadata"]["round_accounting"]["session_id"] still exist
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(st, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v2, dp_state_path=state_path)
        # MUST fail closed under modern rules, not downgrade to legacy!
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("session_id" in r or "round_id" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 45: Adversarial corrupted intermediate ancestor epsilon (L-02)
    # -------------------------------------------------------------------------
    def test_45_adversarial_corrupted_intermediate_ancestor_epsilon(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_45.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_45")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_45", round_id="sess_adv_45_r1",
        )
        v3 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v3", server_round=2, parent_model_version="APP_FL_v2",
            session_id="sess_adv_45", round_id="sess_adv_45_r2",
        )
        v4 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v4", server_round=3, parent_model_version="APP_FL_v3",
            session_id="sess_adv_45", round_id="sess_adv_45_r3",
        )
        # Tamper intermediate ancestor v3 metadata.json cumulative_epsilon
        v3_meta_path = os.path.join(self.registry.get_version_dir(v3), "metadata.json")
        with open(v3_meta_path, "r", encoding="utf-8") as f:
            v3_meta = json.load(f)
        v3_meta["dp_metadata"]["cumulative_epsilon"] = 0.123456
        with open(v3_meta_path, "w", encoding="utf-8") as f:
            json.dump(v3_meta, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v4, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("cumulative_epsilon" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 46: Adversarial corrupted intermediate ancestor session identity (L-02)
    # -------------------------------------------------------------------------
    def test_46_adversarial_corrupted_intermediate_ancestor_session_id(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_46.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_46")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_46", round_id="sess_adv_46_r1",
        )
        v3 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v3", server_round=2, parent_model_version="APP_FL_v2",
            session_id="sess_adv_46", round_id="sess_adv_46_r2",
        )
        v4 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v4", server_round=3, parent_model_version="APP_FL_v3",
            session_id="sess_adv_46", round_id="sess_adv_46_r3",
        )
        # Tamper intermediate ancestor v2 session_id
        v2_meta_path = os.path.join(self.registry.get_version_dir(v2), "metadata.json")
        with open(v2_meta_path, "r", encoding="utf-8") as f:
            v2_meta = json.load(f)
        v2_meta["dp_metadata"]["session_id"] = "forged_session_id"
        with open(v2_meta_path, "w", encoding="utf-8") as f:
            json.dump(v2_meta, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v4, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("session_id" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 47: Adversarial corrupted intermediate ancestor noise multiplier (L-02)
    # -------------------------------------------------------------------------
    def test_47_adversarial_corrupted_intermediate_ancestor_noise_multiplier(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_47.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_47")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_47", round_id="sess_adv_47_r1",
        )
        v3 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v3", server_round=2, parent_model_version="APP_FL_v2",
            session_id="sess_adv_47", round_id="sess_adv_47_r2",
        )
        v4 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v4", server_round=3, parent_model_version="APP_FL_v3",
            session_id="sess_adv_47", round_id="sess_adv_47_r3",
        )
        # Tamper intermediate ancestor v3 noise_multiplier
        v3_meta_path = os.path.join(self.registry.get_version_dir(v3), "metadata.json")
        with open(v3_meta_path, "r", encoding="utf-8") as f:
            v3_meta = json.load(f)
        v3_meta["dp_metadata"]["noise_multiplier"] = 99.0
        with open(v3_meta_path, "w", encoding="utf-8") as f:
            json.dump(v3_meta, f)

        cls_res, rep_res = self.registry.classify_and_verify_dp(v4, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])
        self.assertTrue(any("noise_multiplier" in r for r in rep_res["reasons"]))

    # -------------------------------------------------------------------------
    # Test 48: Adversarial boolean noise multiplier & clip norm rejection (L-03)
    # -------------------------------------------------------------------------
    def test_48_adversarial_boolean_noise_multiplier_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_48.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_48")

        # 1. precommit_round rejecting boolean noise_multiplier
        with self.assertRaises(ValueError):
            acct.precommit_round(server_round=1, num_trees=2, noise_multiplier=True, clip_norm_g=1.0, clip_norm_h=0.25)

        # 2. precommit_round rejecting boolean clip_norm_g
        with self.assertRaises(ValueError):
            acct.precommit_round(server_round=1, num_trees=2, noise_multiplier=2.5, clip_norm_g=False, clip_norm_h=0.25)

        # 3. precommit_round rejecting boolean clip_norm_h
        with self.assertRaises(ValueError):
            acct.precommit_round(server_round=1, num_trees=2, noise_multiplier=2.5, clip_norm_g=1.0, clip_norm_h=True)

        # 4. _load_state_from_disk rejecting boolean noise_multiplier in round_ledger
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "round_ledger": [{
                    "ledger_entry_index": 1,
                    "server_round": 1,
                    "status": "completed",
                    "noise_multiplier": True,
                    "clip_norm_g": 1.0,
                    "clip_norm_h": 0.25,
                }],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

        # 5. _load_state_from_disk rejecting boolean delta
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "delta": True,
                "max_epsilon": 8.0,
                "round_ledger": [],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

    # -------------------------------------------------------------------------
    # Test 49: Adversarial non-finite and boolean RDP orders rejection (L-03)
    # -------------------------------------------------------------------------
    def test_49_adversarial_non_finite_rdp_orders_rejection(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_49.json")

        # 1. Orders containing boolean
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "orders": [True, 2.0, 3.0],
                "round_ledger": [],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

        # 2. Orders containing NaN (parsed via json as null or nan string or direct float)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "orders": [float("nan"), 2.0],
                "round_ledger": [],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

        # 3. Orders containing Inf
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "orders": [float("inf"), 2.0],
                "round_ledger": [],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

        # 4. Empty orders list
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "dp_mode": "record_level",
                "delta": 1e-5,
                "max_epsilon": 8.0,
                "orders": [],
                "round_ledger": [],
            }, f)
        with self.assertRaises(ValueError):
            RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path)

    # -------------------------------------------------------------------------
    # Test 50: Adversarial model version path traversal and separator injection (L-04)
    # -------------------------------------------------------------------------
    def test_50_adversarial_model_version_path_traversal_and_separator_injection(self):
        # 1. _validate_safe_model_version rejects path separators and traversal
        invalid_versions = [
            "../escape",
            "..\\escape",
            "/etc/passwd",
            "C:\\windows",
            "APP_FL_v2/child",
            "APP_FL_v2\x00",
            "",
            ".",
            "..",
            "APP_FL_v2?query=1",
            "APP_FL_v2*wildcard",
        ]
        for bad_v in invalid_versions:
            with self.assertRaises(ValueError):
                _validate_safe_model_version(bad_v)

        # 2. get_version_dir fails closed with ValueError
        with self.assertRaises(ValueError):
            self.registry.get_version_dir("../escape")
        with self.assertRaises(ValueError):
            self.registry.get_version_dir("..\\escape")

        # 3. classify_and_verify_dp fails closed with INVALID_DP_METADATA
        cls_res, rep_res = self.registry.classify_and_verify_dp("../escape")
        self.assertEqual(cls_res, DPClassification.INVALID_DP_METADATA.value)
        self.assertFalse(rep_res["valid"])

        # 4. verify_model_for_promotion fails closed with ValueError
        with self.assertRaises(ValueError):
            self.registry.verify_model_for_promotion("../escape")

    # -------------------------------------------------------------------------
    # Test 51: Valid historical legacy behavior without false positives (L-01)
    # -------------------------------------------------------------------------
    def test_51_valid_historical_legacy_behavior(self):
        state_path = os.path.join(self.temp_dir, "dp_legacy_51.json")
        legacy_state = {
            "dp_mode": "record_level",
            "adjacency": "add_remove",
            "delta": 1e-5,
            "max_epsilon": 10.0,
            "prior_model_version": "APP_B_v1",
            "round_ledger": [
                {
                    "ledger_entry_index": 1,
                    "server_round": 1,
                    "candidate_version": "APP_FL_v2",
                    "status": "completed",
                    "accepted": True,
                    "dp_mode": "record_level",
                    "adjacency_type": "add_remove",
                    "parent_model_version": "APP_FL_v1",
                    "num_shared_trees": 2,
                    "noise_multiplier": 2.5,
                    "clip_norm_g": 1.0,
                    "clip_norm_h": 0.25,
                    "delta_2_g": round(1.0 * math.sqrt(2), 6),
                    "delta_2_h": round(0.25 * math.sqrt(2), 6),
                    "sigma_g": round(2.5 * math.sqrt(2), 6),
                    "sigma_h": round(2.5 * math.sqrt(2), 6),
                    "round_epsilon": 1.6937,
                    "cumulative_epsilon": 1.6937,
                }
            ],
        }
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(legacy_state, f, indent=2)

        dp_meta = {
            "dp_enabled": True,
            "dp_mode": "record_level",
            "adjacency_model": "record_level_add_remove",
            "adjacency_type": "add_remove",
            "prior_model_version": "APP_B_v1",
            "prior_privacy_scope": RDPPrivacyAccountant.PRIOR_SCOPE_STATEMENT,
            "rounds_accounted": 1,
            "noise_multiplier": 2.5,
            "delta": 1e-5,
            "max_epsilon": 10.0,
            "cumulative_epsilon": 1.6937,
            "clip_norm_g": 1.0,
            "clip_norm_h": 0.25,
            "delta_2_g": round(1.0 * math.sqrt(2), 6),
            "delta_2_h": round(0.25 * math.sqrt(2), 6),
            "sigma_g": round(2.5 * math.sqrt(2), 6),
            "sigma_h": round(2.5 * math.sqrt(2), 6),
            "budget_exhausted": False,
            "round_accounting": {
                "dp_enabled": True,
                "dp_mode": "record_level",
                "adjacency_model": "record_level_add_remove",
                "adjacency_type": "add_remove",
                "prior_model_version": "APP_B_v1",
                "server_round": 1,
                "candidate_version": "APP_FL_v2",
                "status": "completed",
                "accepted": True,
                "noise_multiplier": 2.5,
                "delta": 1e-5,
                "cumulative_epsilon": 1.6937,
                "round_epsilon": 1.6937,
                "num_shared_trees": 2,
            },
        }

        self.registry.register_federated_model(
            version="APP_FL_v2",
            booster=self.dp_booster,
            training_round=1,
            client_count=3,
            training_sample_count=0,
            positive_sample_count=0,
            evaluation_metrics={"val_pr_auc": 0.85},
            parent_model_version="APP_FL_v1",
            promotion_status=ModelPromotionStatus.VALIDATED,
            differential_privacy=dp_meta,
        )

        cls_res, rep_res = self.registry.classify_and_verify_dp("APP_FL_v2", dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_res["valid"])
        self.assertEqual(len(rep_res["reasons"]), 0)

    # -------------------------------------------------------------------------
    # Test 52: Valid multi-round DP ancestry after hardening (L-02)
    # -------------------------------------------------------------------------
    def test_52_valid_multi_round_dp_ancestry_after_hardening(self):
        state_path = os.path.join(self.temp_dir, "dp_adv_52.json")
        acct = RDPPrivacyAccountant(dp_mode="record_level", state_path=state_path, session_id="sess_adv_52")
        v2 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v2", server_round=1, parent_model_version="APP_FL_v1",
            session_id="sess_adv_52", round_id="sess_adv_52_r1",
        )
        v3 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v3", server_round=2, parent_model_version="APP_FL_v2",
            session_id="sess_adv_52", round_id="sess_adv_52_r2",
        )
        v4 = self._create_helper_candidate(
            accountant=acct, version="APP_FL_v4", server_round=3, parent_model_version="APP_FL_v3",
            session_id="sess_adv_52", round_id="sess_adv_52_r3",
        )

        cls_res, rep_res = self.registry.classify_and_verify_dp(v4, dp_state_path=state_path)
        self.assertEqual(cls_res, DPClassification.RECORD_LEVEL_DP.value)
        self.assertTrue(rep_res["valid"])
        self.assertEqual(len(rep_res["reasons"]), 0)
        self.assertEqual(rep_res["rounds_accounted"], 3)


if __name__ == "__main__":
    unittest.main()
