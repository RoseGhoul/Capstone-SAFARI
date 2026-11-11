"""
tests/test_stage2b_promotion_policy.py
======================================
Phase 3B Stage 2B Comprehensive Promotion Policy & DP Eligibility Test Suite:
Validates performance-based promotion gates, DP eligibility classification,
explicit non-DP promotion policy (F-10), full LightGBM artifact equivalence,
and safe-unpickler capability restrictions.
"""

import hashlib
import io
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
    MODELS_ROOT,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.dp_accountant import RDPPrivacyAccountant
from app_fl.common.schemas import DPClassification, ModelPromotionStatus
from app_fl.server.model_registry import (
    APPModelRegistry,
    _SafeModelUnpickler,
    _generate_deterministic_verification_data,
)


class TestStage2BPromotionPolicy(unittest.TestCase):
    """
    Stage 2B regression and security suite covering all 18 promotion scenarios.
    All state-changing operations run in isolated temporary registries.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_stage2b_")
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
        gate_reasons: Optional[list] = None,
        strict_th: float = 0.8800,
        std_th: float = 0.1800,
        mismatch_gate_version: Optional[str] = None,
        mismatch_gate_thresholds: Optional[Dict[str, float]] = None,
        custom_eval_metrics: Optional[Dict[str, Any]] = None,
        promotion_status: ModelPromotionStatus = ModelPromotionStatus.VALIDATED,
        corrupt_dp: bool = False,
    ) -> Tuple[str, Optional[str]]:
        """Helper to register a candidate model with configurable validation and DP metadata."""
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
            round_id = f"sess1_r1"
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
            if corrupt_dp:
                dp_metadata["noise_multiplier"] = -1.0
        else:
            dp_metadata = {"dp_enabled": False, "dp_mode": "off"}

        if custom_eval_metrics is not None:
            eval_metrics = custom_eval_metrics
        else:
            ref_pr_auc = 0.8566
            ref_rec_01 = 0.9300
            cand_pr_auc = round(ref_pr_auc + pr_auc_delta, 6) if pr_auc is None else pr_auc
            cand_rec_01 = round(ref_rec_01 + recall_01_delta, 6)
            gate_dict = {
                "passed": gate_passed,
                "reasons": gate_reasons or (["All checks passed"] if gate_passed else ["Gate failed"]),
                "candidate_version": mismatch_gate_version if mismatch_gate_version else version,
                "candidate_thresholds": mismatch_gate_thresholds or {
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
            eval_metrics = {"validation_gate": gate_dict}

        th_dict = {
            "strict_01_fpr": strict_th,
            "standard_10_fpr": std_th,
            "calibrated_strict_01_fpr": strict_th,
            "calibrated_standard_10_fpr": std_th,
        }

        self.registry.register_federated_model(
            version=version,
            booster=cand_booster,
            training_round=1,
            client_count=3,
            training_sample_count=0 if dp_mode == "record_level" else 300,
            positive_sample_count=0 if dp_mode == "record_level" else 15,
            evaluation_metrics=eval_metrics,
            parent_model_version="APP_B_v1",
            promotion_status=promotion_status,
            thresholds=th_dict,
            dp_metadata=dp_metadata,
        )
        return version, accountant_path

    # -------------------------------------------------------------------------
    # Scenario 1: Valid DP candidate with valid performance evidence is eligible
    # -------------------------------------------------------------------------
    def test_01_valid_dp_candidate_eligible_for_approval(self):
        v, acc_path = self._register_candidate("APP_FL_v2", dp_mode="record_level")
        rep = self.registry.verify_model_for_promotion(
            version=v,
            target_status=ModelPromotionStatus.APPROVED,
            accountant_state_path=acc_path,
        )
        self.assertTrue(rep["verified"])
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["dp_classification"], DPClassification.RECORD_LEVEL_DP.value)
        self.assertIsNotNone(rep["performance_report"])
        self.assertEqual(rep["performance_report"]["roc_auc"], 0.9920)

        meta = self.registry.promote_model(
            version=v,
            new_status=ModelPromotionStatus.APPROVED,
            accountant_state_path=acc_path,
        )
        self.assertEqual(meta["promotion_status"], ModelPromotionStatus.APPROVED.value)
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], v)

    # -------------------------------------------------------------------------
    # Scenario 2: Valid DP candidate failing ROC-AUC is rejected
    # -------------------------------------------------------------------------
    def test_02_valid_dp_candidate_failing_roc_auc_is_rejected(self):
        v, acc_path = self._register_candidate("APP_FL_v2", roc_auc=0.9750)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("below minimum required threshold of 0.9800", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 3: Valid DP candidate failing PR-AUC criteria is rejected
    # -------------------------------------------------------------------------
    def test_03_valid_dp_candidate_failing_pr_auc_criteria_is_rejected(self):
        v, acc_path = self._register_candidate("APP_FL_v2", pr_auc_delta=-0.0250)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Candidate PR-AUC degradation (-0.0250) exceeds maximum allowable drop", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 4: Valid DP candidate failing strict operating-point recall is rejected
    # -------------------------------------------------------------------------
    def test_04_valid_dp_candidate_failing_strict_recall_is_rejected(self):
        v, acc_path = self._register_candidate("APP_FL_v2", recall_01_delta=-0.0350)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Candidate Recall@0.1%FPR degradation (-0.0350) exceeds maximum allowable drop", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 5: Missing required validation results blocks approval
    # -------------------------------------------------------------------------
    def test_05_missing_required_validation_results_blocks_approval(self):
        v, acc_path = self._register_candidate("APP_FL_v2", custom_eval_metrics={})
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Missing required performance validation evidence", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 6: Mismatched candidate version or artifact binding blocks approval
    # -------------------------------------------------------------------------
    def test_06_mismatched_candidate_version_or_binding_blocks_approval(self):
        v, acc_path = self._register_candidate(
            "APP_FL_v2", mismatch_gate_version="APP_FL_vDifferent"
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Validation gate evidence misassociated", str(ctx.exception))

        # Threshold mismatch binding
        v2, acc_path2 = self._register_candidate(
            "APP_FL_v3",
            mismatch_gate_thresholds={"strict_01_fpr": 0.555, "standard_10_fpr": 0.180},
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v2,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path2,
            )
        self.assertIn("Validation gate threshold mismatch", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 7: Invalid DP metadata blocks approval
    # -------------------------------------------------------------------------
    def test_07_invalid_dp_metadata_blocks_approval(self):
        v, acc_path = self._register_candidate("APP_FL_v2", corrupt_dp=True)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertTrue(
            "categorically ineligible for promotion" in str(ctx.exception)
            or "INVALID_DP_METADATA" in str(ctx.exception)
        )

    # -------------------------------------------------------------------------
    # Scenario 8: NON_DP candidate is denied by default
    # -------------------------------------------------------------------------
    def test_08_non_dp_candidate_denied_by_default(self):
        v, _ = self._register_candidate("APP_FL_v2", dp_mode="off")
        # Default allow_non_dp_promotion is False
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v, target_status=ModelPromotionStatus.APPROVED
            )
        self.assertIn("Non-DP model promotion to 'approved' is prohibited by policy", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 9: Explicitly permitted NON_DP candidate approved only when all gates pass
    # -------------------------------------------------------------------------
    def test_09_explicitly_permitted_non_dp_approved_when_all_gates_pass(self):
        # 1. Successful with explicit override when performance passes
        v, _ = self._register_candidate("APP_FL_v2", dp_mode="off", roc_auc=0.9950)
        rep = self.registry.verify_model_for_promotion(
            version=v,
            target_status=ModelPromotionStatus.APPROVED,
            allow_non_dp_promotion=True,
        )
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["dp_classification"], DPClassification.NON_DP.value)

        # 2. Override CANNOT bypass failing performance validation
        v_fail, _ = self._register_candidate(
            "APP_FL_v3", dp_mode="off", roc_auc=0.9700
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v_fail,
                target_status=ModelPromotionStatus.APPROVED,
                allow_non_dp_promotion=True,
            )
        self.assertIn("below minimum required threshold of 0.9800", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 10: Rejected candidates remain ineligible
    # -------------------------------------------------------------------------
    def test_10_rejected_candidates_remain_ineligible(self):
        v, acc_path = self._register_candidate(
            "APP_FL_v2", promotion_status=ModelPromotionStatus.REJECTED
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("terminal state", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 11: Invalid calibrated thresholds block approval
    # -------------------------------------------------------------------------
    def test_11_invalid_calibrated_thresholds_block_approval(self):
        v, acc_path = self._register_candidate("APP_FL_v2")
        # Tamper with metadata to induce threshold ordering violation
        v_dir = self.registry.get_version_dir(v)
        meta_path = os.path.join(v_dir, "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["thresholds"]["standard_10_fpr"] = 0.95
        meta["thresholds"]["strict_01_fpr"] = 0.85
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Threshold ordering violation", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 12: Swapped or modified model artifacts block approval
    # -------------------------------------------------------------------------
    def test_12_swapped_or_modified_model_artifacts_block_approval(self):
        v, acc_path = self._register_candidate("APP_FL_v2")
        v_dir = self.registry.get_version_dir(v)
        pkl_path = os.path.join(v_dir, "model.pkl")

        # Overwrite model.pkl with a 2-tree booster instead of 4-tree
        mod_trees = parse_lgbm_model_string(self.base_booster.model_to_string())
        reduced_booster, reduced_str = assemble_lgbm_booster(
            mod_trees["header_lines"], mod_trees["trees"][:2], mod_trees["footer_block"]
        )
        with open(pkl_path, "wb") as f:
            pickle.dump(
                BoosterWrapperClassifier(reduced_str, threshold=0.88), f
            )

        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Model tree count mismatch", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 13: Modification of a previously unvisited LightGBM leaf is detected
    # -------------------------------------------------------------------------
    def test_13_modification_of_unvisited_leaf_detected(self):
        v, acc_path = self._register_candidate("APP_FL_v2")
        v_dir = self.registry.get_version_dir(v)
        pkl_path = os.path.join(v_dir, "model.pkl")

        # Determine which leaves on Tree 0 are NOT visited by the 10-row synthetic fixture
        synth_df = _generate_deterministic_verification_data()
        leaf_indices = self.base_booster.predict(synth_df, pred_leaf=True)
        visited_t0 = set(leaf_indices[:, 0].tolist())
        parsed = parse_lgbm_model_string(self.base_booster.model_to_string())
        total_leaves_t0 = len(parsed["trees"][0]["leaf_value"])
        unvisited_t0 = set(range(total_leaves_t0)) - visited_t0
        self.assertTrue(len(unvisited_t0) > 0, "Expected unvisited leaves in Tree 0")

        # Perturb only one unvisited leaf in model.pkl
        u_leaf = sorted(unvisited_t0)[0]
        new_leaves = parsed["trees"][0]["leaf_value"].copy()
        new_leaves[u_leaf] += 10.0
        mod_trees = list(parsed["trees"])
        mod_trees[0] = update_tree_leaves(mod_trees[0], new_leaves)
        tampered_booster, tampered_str = assemble_lgbm_booster(
            parsed["header_lines"], mod_trees, parsed["footer_block"]
        )

        with open(pkl_path, "wb") as f:
            pickle.dump(
                BoosterWrapperClassifier(tampered_str, threshold=0.88), f
            )

        # Verification MUST reject this tampered model even though synthetic 10 rows don't visit the leaf
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Model leaf value mismatch between model.txt and model.pkl for 'APP_FL_v2' at Tree 0", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 14: Crafted getattr pickle payload is rejected
    # -------------------------------------------------------------------------
    def test_14_crafted_getattr_pickle_payload_rejected(self):
        # Pickle payload attempting to access builtins.getattr
        payload = b"cbuiltins\ngetattr\n(cbuiltins\ndict\nS__init__\ntR."
        with self.assertRaises(pickle.UnpicklingError) as ctx:
            _SafeModelUnpickler(io.BytesIO(payload)).load()
        self.assertIn("Blocked untrusted class 'builtins.getattr'", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 15: Existing trusted wrapper still deserializes successfully
    # -------------------------------------------------------------------------
    def test_15_existing_trusted_wrapper_deserializes_successfully(self):
        model_str = self.base_booster.model_to_string()
        wrapper = BoosterWrapperClassifier(booster_model_str=model_str, threshold=0.912)
        pickled_bytes = pickle.dumps(wrapper)

        loaded = _SafeModelUnpickler(io.BytesIO(pickled_bytes)).load()
        self.assertIsInstance(loaded, BoosterWrapperClassifier)
        self.assertEqual(loaded.threshold, 0.912)
        self.assertEqual(int(loaded.booster_.num_trees()), int(self.base_booster.num_trees()))

    # -------------------------------------------------------------------------
    # Scenario 16: Existing baseline remains deployed and unchanged
    # -------------------------------------------------------------------------
    def test_16_existing_baseline_remains_deployed_and_unchanged(self):
        base_meta_path = os.path.join(self.baseline_dir, "metadata.json")
        with open(base_meta_path, "rb") as f:
            hash_before = hashlib.sha256(f.read()).hexdigest()

        with self.assertRaises(PermissionError):
            self.registry.verify_model_for_promotion("APP_B_v1")

        with self.assertRaises(PermissionError):
            self.registry.promote_model("APP_B_v1", ModelPromotionStatus.DEPLOYED)

        with open(base_meta_path, "rb") as f:
            hash_after = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(hash_before, hash_after)

    # -------------------------------------------------------------------------
    # Scenario 17: Failed private training rounds retain privacy expenditure
    # -------------------------------------------------------------------------
    def test_17_failed_private_training_rounds_retain_privacy_expenditure(self):
        accountant_path = os.path.join(self.test_dir, "accountant_failed_round.json")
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
        accountant.precommit_round(
            server_round=1,
            num_trees=4,
            noise_multiplier=2.5,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            participating_clients=3,
            parent_model_version="APP_B_v1",
            privacy_reference_version="APP_B_v1",
            session_id="sess_fail",
            round_id="sess_fail_r1",
        )
        # Finalize as rejected/failed round
        accountant.finalize_round(
            server_round=1,
            candidate_version="APP_FL_v2",
            accepted=False,
            status="completed",
            session_id="sess_fail",
            round_id="sess_fail_r1",
        )
        details = accountant.get_detailed_accounting()
        self.assertEqual(details["rounds_accounted"], 1)
        self.assertTrue(details["cumulative_epsilon"] > 0.0)
        self.assertEqual(len(accountant.round_ledger), 1)
        self.assertFalse(accountant.round_ledger[0]["accepted"])

    # -------------------------------------------------------------------------
    # Scenario 18: No model promoted outside temporary synthetic registries
    # -------------------------------------------------------------------------
    def test_18_no_model_promoted_outside_temporary_registries(self):
        live_index_path = os.path.join(MODELS_ROOT, "registry_index.json")
        if os.path.exists(live_index_path):
            with open(live_index_path, "r", encoding="utf-8") as f:
                live_idx = json.load(f)
            self.assertEqual(live_idx.get("baseline_version"), "APP_B_v1")
            self.assertEqual(live_idx.get("deployed_inference_version"), "APP_B_v1")
            self.assertEqual(live_idx.get("active_fl_version"), "APP_FL_v1")

    # -------------------------------------------------------------------------
    # Stage 2B.1 Remediation Tests (B-2B.1 through B-2B.5)
    # -------------------------------------------------------------------------

    # 1. Missing PR-AUC delta and missing reference metrics fails (B-2B.1)
    def test_19_missing_pr_auc_delta_and_missing_reference_metrics_fails(self):
        eval_metrics = {
            "validation_gate": {
                "passed": True,
                "candidate_version": "APP_FL_v2",
                "candidate_val_metrics": {
                    "roc_auc": 0.9950,
                    "at_01_fpr": {"recall": 0.92},
                },
                "recall_01_delta": -0.0050,
            }
        }
        v, acc_path = self._register_candidate("APP_FL_v2", custom_eval_metrics=eval_metrics)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Missing mandatory PR-AUC degradation evidence", str(ctx.exception))

    # 2. Missing recall degradation evidence fails (B-2B.1)
    def test_20_missing_recall_01_delta_and_missing_reference_metrics_fails(self):
        eval_metrics = {
            "validation_gate": {
                "passed": True,
                "candidate_version": "APP_FL_v2",
                "candidate_val_metrics": {
                    "roc_auc": 0.9950,
                    "pr_auc": 0.8600,
                },
                "pr_auc_delta": 0.0034,
            }
        }
        v, acc_path = self._register_candidate("APP_FL_v2", custom_eval_metrics=eval_metrics)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Missing mandatory Recall@0.1%FPR degradation evidence", str(ctx.exception))

    # 3. Low PR-AUC degradation (Delta < -0.0150) with high ROC-AUC fails (B-2B.1)
    def test_21_pr_auc_degradation_exceeding_threshold_rejected_despite_high_roc_auc(self):
        v, acc_path = self._register_candidate(
            "APP_FL_v2",
            roc_auc=0.9995,
            pr_auc_delta=-0.0151,
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Candidate PR-AUC degradation (-0.0151) exceeds maximum allowable drop of 0.0150", str(ctx.exception))

    # 4. Low recall degradation (Delta < -0.0200) with high ROC-AUC fails (B-2B.1)
    def test_22_recall_degradation_exceeding_threshold_rejected_despite_high_roc_auc(self):
        v, acc_path = self._register_candidate(
            "APP_FL_v2",
            roc_auc=0.9995,
            recall_01_delta=-0.0201,
        )
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Candidate Recall@0.1%FPR degradation (-0.0201) exceeds maximum allowable drop of 0.0200", str(ctx.exception))

    # 5. Contradictory raw metrics vs reported deltas fails (B-2B.2)
    def test_23_contradictory_raw_metrics_vs_reported_deltas_fails(self):
        eval_metrics_pr = {
            "validation_gate": {
                "passed": True,
                "candidate_version": "APP_FL_v2",
                "candidate_val_metrics": {"roc_auc": 0.9950, "pr_auc": 0.8500, "at_01_fpr": {"recall": 0.9200}},
                "reference_val_metrics": {"roc_auc": 0.9950, "pr_auc": 0.8600, "at_01_fpr": {"recall": 0.9250}},
                "pr_auc_delta": 0.0500,
                "recall_01_delta": -0.0050,
            }
        }
        v, acc_path = self._register_candidate("APP_FL_v2", custom_eval_metrics=eval_metrics_pr)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Contradictory PR-AUC metrics", str(ctx.exception))

        eval_metrics_rec = {
            "validation_gate": {
                "passed": True,
                "candidate_version": "APP_FL_v3",
                "candidate_val_metrics": {"roc_auc": 0.9950, "pr_auc": 0.8600, "at_01_fpr": {"recall": 0.9000}},
                "reference_val_metrics": {"roc_auc": 0.9950, "pr_auc": 0.8600, "at_01_fpr": {"recall": 0.9300}},
                "pr_auc_delta": 0.0000,
                "recall_01_delta": 0.0100,
            }
        }
        v3, acc_path3 = self._register_candidate("APP_FL_v3", custom_eval_metrics=eval_metrics_rec)
        with self.assertRaises(ValueError) as ctx2:
            self.registry.verify_model_for_promotion(
                version=v3,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path3,
            )
        self.assertIn("Contradictory Recall@0.1%FPR metrics", str(ctx2.exception))

    # 6. validation_gate.passed=True cannot override failing underlying metrics (B-2B.2)
    def test_24_passed_flag_true_cannot_override_failing_underlying_metrics(self):
        eval_metrics = {
            "validation_gate": {
                "passed": True,
                "candidate_version": "APP_FL_v2",
                "candidate_val_metrics": {"roc_auc": 0.9500, "pr_auc": 0.8000, "at_01_fpr": {"recall": 0.8500}},
                "reference_val_metrics": {"roc_auc": 0.9950, "pr_auc": 0.8500, "at_01_fpr": {"recall": 0.9300}},
                "pr_auc_delta": -0.0500,
                "recall_01_delta": -0.0800,
            }
        }
        v, acc_path = self._register_candidate("APP_FL_v2", custom_eval_metrics=eval_metrics)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("below minimum required threshold of 0.9800", str(ctx.exception))

    # 7. Non-boolean validation_gate.passed fails closed (B-2B.2)
    def test_25_non_boolean_validation_gate_passed_fails_closed(self):
        for i, invalid_passed in enumerate([None, "true", 1, 0, [], {}]):
            v_name = f"APP_FL_v{10 + i}"
            eval_metrics = {
                "validation_gate": {
                    "passed": invalid_passed,
                    "candidate_version": v_name,
                    "candidate_val_metrics": {"roc_auc": 0.9950, "pr_auc": 0.8600, "at_01_fpr": {"recall": 0.9200}},
                    "reference_val_metrics": {"roc_auc": 0.9950, "pr_auc": 0.8600, "at_01_fpr": {"recall": 0.9200}},
                    "pr_auc_delta": 0.0,
                    "recall_01_delta": 0.0,
                }
            }
            v, acc_path = self._register_candidate(v_name, custom_eval_metrics=eval_metrics)
            with self.assertRaises(ValueError) as ctx:
                self.registry.verify_model_for_promotion(
                    version=v,
                    target_status=ModelPromotionStatus.APPROVED,
                    accountant_state_path=acc_path,
                )
            self.assertIn("failed server validation gate", str(ctx.exception))

    # 8. Test-only metrics with no validation evidence fails closed (B-2B.3)
    def test_26_held_out_test_metrics_cannot_substitute_validation_evidence(self):
        eval_metrics = {
            "final_test_evaluation": {
                "candidate": {
                    "roc_auc": 0.9990,
                    "pr_auc": 0.8800,
                    "at_01_fpr": {"recall": 0.9500},
                },
                "baseline": {
                    "roc_auc": 0.9966,
                    "pr_auc": 0.8566,
                    "at_01_fpr": {"recall": 0.9300},
                },
            }
        }
        v, acc_path = self._register_candidate("APP_FL_v2", custom_eval_metrics=eval_metrics)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
            )
        self.assertIn("Missing required 'validation_gate' dictionary", str(ctx.exception))

    # 9. Default verify_model_for_promotion() without target_status enforces performance gate (B-2B.4)
    def test_27_default_verify_without_target_status_enforces_performance_gate(self):
        v, acc_path = self._register_candidate("APP_FL_v2", roc_auc=0.9700)
        with self.assertRaises(ValueError) as ctx:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=None,
                accountant_state_path=acc_path,
            )
        self.assertIn("below minimum required threshold of 0.9800", str(ctx.exception))

    # 10. Read-only structural check distinguishes structural validity from promotion eligibility (B-2B.4)
    def test_28_read_only_structural_check_distinguishes_validity_from_eligibility(self):
        v, acc_path = self._register_candidate("APP_FL_v2", custom_eval_metrics={})
        rep = self.registry.verify_model_for_promotion(
            version=v,
            target_status=None,
            accountant_state_path=acc_path,
            require_performance_validation=False,
        )
        self.assertTrue(rep["verified"])
        self.assertTrue(rep["structural_validity"])
        self.assertFalse(rep["promotion_eligible"])
        self.assertIsNone(rep["performance_report"])

    # 11. require_performance_validation=False cannot bypass APPROVED or DEPLOYED (B-2B.4)
    def test_29_require_performance_validation_false_cannot_bypass_approved_or_deployed(self):
        v, acc_path = self._register_candidate("APP_FL_v2", custom_eval_metrics={})
        with self.assertRaises(ValueError) as ctx_verify:
            self.registry.verify_model_for_promotion(
                version=v,
                target_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
                require_performance_validation=False,
            )
        self.assertIn("Performance validation is mandatory and cannot be bypassed when target status is 'approved'", str(ctx_verify.exception))

        with self.assertRaises(ValueError) as ctx_promote:
            self.registry.promote_model(
                version=v,
                new_status=ModelPromotionStatus.APPROVED,
                accountant_state_path=acc_path,
                require_performance_validation=False,
            )
        self.assertIn("Performance validation is mandatory and cannot be bypassed when promoting to 'approved'", str(ctx_promote.exception))

    # 12. Direct register_federated_model(..., promotion_status=APPROVED) fails (B-2B.5)
    def test_30_direct_register_federated_model_as_approved_fails(self):
        with self.assertRaises(ValueError) as ctx:
            self.registry.register_federated_model(
                version="APP_FL_vDirectApp",
                booster=self.dp_booster,
                training_round=1,
                client_count=3,
                training_sample_count=0,
                positive_sample_count=0,
                evaluation_metrics={"validation_gate": {"passed": True}},
                parent_model_version="APP_B_v1",
                promotion_status=ModelPromotionStatus.APPROVED,
            )
        self.assertIn("Direct registration of model 'APP_FL_vDirectApp' with status 'approved' is prohibited", str(ctx.exception))

    # 13. Direct register_federated_model(..., promotion_status=DEPLOYED) fails (B-2B.5)
    def test_31_direct_register_federated_model_as_deployed_fails(self):
        with self.assertRaises(ValueError) as ctx:
            self.registry.register_federated_model(
                version="APP_FL_vDirectDep",
                booster=self.dp_booster,
                training_round=1,
                client_count=3,
                training_sample_count=0,
                positive_sample_count=0,
                evaluation_metrics={"validation_gate": {"passed": True}},
                parent_model_version="APP_B_v1",
                promotion_status=ModelPromotionStatus.DEPLOYED,
            )
        self.assertIn("Direct registration of model 'APP_FL_vDirectDep' with status 'deployed' is prohibited", str(ctx.exception))

    # 14. Valid candidate with complete consistent validation evidence passes and promotes
    def test_32_valid_candidate_with_consistent_evidence_promotes_successfully(self):
        v, acc_path = self._register_candidate(
            "APP_FL_v2",
            dp_mode="record_level",
            roc_auc=0.9950,
            pr_auc_delta=0.0050,
            recall_01_delta=-0.0050,
        )
        rep = self.registry.verify_model_for_promotion(
            version=v,
            target_status=ModelPromotionStatus.APPROVED,
            accountant_state_path=acc_path,
        )
        self.assertTrue(rep["verified"])
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["structural_validity"])
        self.assertTrue(rep["promotion_eligible"])
        self.assertEqual(rep["performance_report"]["roc_auc"], 0.9950)

        meta = self.registry.promote_model(
            version=v,
            new_status=ModelPromotionStatus.APPROVED,
            accountant_state_path=acc_path,
        )
        self.assertEqual(meta["promotion_status"], "approved")
        self.assertEqual(self.registry._load_index()["active_fl_version"], v)

    # 15. Strategy-produced validation report structure consumed cleanly by registry
    def test_33_strategy_produced_validation_report_consumed_cleanly(self):
        from app_fl.server.validation import validate_candidate_global_model
        synth_df = _generate_deterministic_verification_data()
        preds = self.base_booster.predict(synth_df.drop(columns=["isFraud"], errors="ignore"))
        synth_df["app_fraud_label"] = (preds >= np.median(preds)).astype(int)
        synth_df["step"] = 600
        passed, report = validate_candidate_global_model(
            candidate_booster=self.base_booster,
            reference_booster=self.base_booster,
            df_val=synth_df,
        )
        self.assertTrue(passed)
        report["candidate_version"] = "APP_FL_v2"
        # Calibrated thresholds on 10-row fixture collapse to 1.0; supply distinct canonical operating thresholds
        report["candidate_thresholds"] = {
            "strict_01_fpr": 0.85,
            "standard_10_fpr": 0.75,
        }
        v, acc_path = self._register_candidate(
            "APP_FL_v2",
            custom_eval_metrics={"validation_gate": report},
            strict_th=0.85,
            std_th=0.75,
        )
        rep = self.registry.verify_model_for_promotion(
            version=v,
            target_status=ModelPromotionStatus.APPROVED,
            accountant_state_path=acc_path,
        )
        self.assertTrue(rep["verified"])
        self.assertTrue(rep["promotion_eligible"])

    # 16. Non-finite (NaN, inf) metrics in validation_gate fail closed
    def test_34_non_finite_metrics_in_validation_gate_fail_closed(self):
        for i, bad_val in enumerate([float("nan"), float("inf"), float("-inf")]):
            v_name = f"APP_FL_v{20 + i}"
            eval_metrics = {
                "validation_gate": {
                    "passed": True,
                    "candidate_version": v_name,
                    "candidate_val_metrics": {"roc_auc": bad_val, "pr_auc": 0.8600, "at_01_fpr": {"recall": 0.9200}},
                    "reference_val_metrics": {"roc_auc": 0.9950, "pr_auc": 0.8600, "at_01_fpr": {"recall": 0.9200}},
                    "pr_auc_delta": 0.0,
                    "recall_01_delta": 0.0,
                }
            }
            v, acc_path = self._register_candidate(v_name, custom_eval_metrics=eval_metrics)
            with self.assertRaises(ValueError) as ctx:
                self.registry.verify_model_for_promotion(
                    version=v,
                    target_status=ModelPromotionStatus.APPROVED,
                    accountant_state_path=acc_path,
                )
            self.assertIn("Invalid non-finite", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
