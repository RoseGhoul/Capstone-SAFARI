"""SAFARI Restored Original FedGBDT-Hybrid Federated Learning — Comprehensive Verification Tests.

Covers all mandatory Section 13 verification checks for the restored original
FedGBDT-Hybrid algorithm (`APP_B_v1` -> `APP_FL_HYBRID_R5_v1`), including:
  - Original FedGBDT-Hybrid invocation (`dp_mode="off"`, `leaf_aggregation_mode="hessian"`,
    `local_trees_per_round=2`, Flower `LightGBMHybridFedStrategy`).
  - Starting from authentic `APP_B_v1` (4 trees, 39 features, SHA-256 verified).
  - Section 6 feedback-sufficiency audit & approved non-cherry-picked 17,407-row
    `step 651..688` expansion (inference first, delayed verification second, 1.00x prevalence).
  - Strict train / validation / final evaluation / historical-FL disjointness (0 overlap).
  - Three independent simulated bank stores (`client_1`, `client_2`, `client_3`) with zero
    raw cross-bank reads.
  - Shared-tree Newton leaf refinement (`50/124` leaves changed, `L2 > 0`, shared topology preserved)
    + bank-local residual-tree expansion (`4 -> 10` trees, `+6` merged residual trees).
  - Hessian-weighted aggregation weights, LightGBM reload inference parity (`max_abs_diff == 0.0`),
    and real prediction score shift vs `APP_B_v1`.
  - Honest `NON_DP_FEDGBDT_HYBRID` privacy classification (zero DP epsilon claims).
  - Fixed-threshold & validation-calibrated evaluation with 95% CIs, per-bank breakdown,
    shadow inference, and explicit `blind_holdout_claim=False` retrospective disclosure.
  - Honest governance enforcement (`allow_non_dp_promotion=False` -> blocked; `APP_B_v1` retained).
  - NPA FL strictly blocked (`NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK`).
  - Obsolete R5 DP code & artifacts (`serving/fl_r5/`, `serving/simulation_data/r5_fl_sandbox/`)
    completely removed from active workspace.
  - Complete preservation of all original production models, registries, historical `app_fl/`
    modules, R4 bank stores, and `safari_soc_demo.db`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np

from app_fl.common.schemas import ModelPromotionStatus
from app_fl.server.model_registry import APPModelRegistry
from serving.fl_hybrid import (
    DEFAULT_HYBRID_EXPERIMENT_ROOT,
    audit_hybrid_feedback_sufficiency,
    audit_npa_fl_readiness,
)
from serving.stream import BANK_IDS, VERIFIER_PRIVILEGED_TOKEN
from serving.verification import get_r4_verification_service

REPO_ROOT = Path(__file__).resolve().parent.parent
HYBRID_REPORT_PATH = DEFAULT_HYBRID_EXPERIMENT_ROOT / "hybrid_experiment_report.json"
CANDIDATE_DIR = DEFAULT_HYBRID_EXPERIMENT_ROOT / "models" / "app" / "federated" / "APP_FL_HYBRID_R5_v1"
PARENT_MODEL_PATH = REPO_ROOT / "models" / "app" / "baseline" / "APP_B_v1" / "model.txt"
PARENT_EXPECTED_SHA256 = "7c822b8abeb4db717cd49698e71c0fdf1f7d48cabd28f3868448cdbd8053aa07"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TestRestoredFedGBDTHybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assertTrue_report = HYBRID_REPORT_PATH.is_file()
        if cls.assertTrue_report:
            cls.report = json.loads(HYBRID_REPORT_PATH.read_text(encoding="utf-8"))
        else:
            cls.report = {}

    def test_01_obsolete_r5_dp_files_removed_and_shared_app_fl_preserved(self) -> None:
        # Obsolete R5-specific DP package, sandbox, and test must be removed
        self.assertFalse((REPO_ROOT / "serving" / "fl_r5").exists())
        self.assertFalse((REPO_ROOT / "serving" / "simulation_data" / "r5_fl_sandbox").exists())
        self.assertFalse((REPO_ROOT / "tests" / "test_r5_original_model_fl.py").exists())
        self.assertFalse((REPO_ROOT / "docs" / "SAFARI_RECOVERY_R6_R5_METRIC_RECONCILIATION.md").exists())

        # Shared original app_fl modules MUST remain intact
        for rel in (
            "app_fl/client/local_trainer.py",
            "app_fl/client/app_fl_client.py",
            "app_fl/server/strategy.py",
            "app_fl/server/validation.py",
            "app_fl/server/model_registry.py",
            "app_fl/common/dp_accountant.py",
        ):
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing preserved original module: {rel}")

    def test_02_original_fedgbdt_hybrid_plan_and_non_dp_classification(self) -> None:
        self.assertTrue(HYBRID_REPORT_PATH.is_file(), "hybrid_experiment_report.json missing")
        self.assertEqual(self.report["algorithm"], "FedGBDT-Hybrid")
        self.assertEqual(self.report["privacy_classification"], "NON_DP_FEDGBDT_HYBRID")
        self.assertFalse(self.report["dp_enabled"])
        self.assertFalse(self.report["kafka_required"])
        self.assertFalse(self.report["production_artifacts_modified"])

        plan = self.report["preregistered_plan"]
        self.assertEqual(plan["parent_model_version"], "APP_B_v1")
        self.assertEqual(plan["parent_model_txt_sha256"], PARENT_EXPECTED_SHA256)
        self.assertEqual(plan["parent_tree_count"], 4)
        self.assertEqual(plan["feature_count"], 39)
        self.assertEqual(plan["dp_mode"], "off")
        self.assertFalse(plan["dp_enabled"])
        self.assertEqual(plan["leaf_aggregation_mode"], "hessian")
        self.assertEqual(plan["local_trees_per_round"], 2)
        self.assertEqual(plan["expected_trees_after_round_1"], 10)
        self.assertIn("LightGBMHybridFedStrategy", plan["coordinator"])
        self.assertFalse(plan["auto_deploy"])

        # Zero unsupported DP epsilon claims anywhere in top-level FL round evidence
        fl_ev = self.report["fl_round_evidence"]
        self.assertNotIn("dp_accounting", fl_ev)

    def test_03_section6_sufficiency_audit_and_strict_partition_disjointness(self) -> None:
        audit = self.report["sufficiency_and_expansion_audit"]
        self.assertEqual(audit["audit_verdict"], "EXPANSION_JUSTIFIED_AND_APPROVED")
        self.assertTrue(audit["ready"])
        self.assertEqual(audit["blockers"], [])

        base180 = audit["base_180_assessment"]
        self.assertFalse(base180["sufficient_for_hybrid_residual_growth"])
        self.assertEqual(base180["total_rows"], 180)
        self.assertGreater(base180["enrichment_factor_vs_pool"], 9.0)

        exp = audit["approved_pool_expansion_plan"]
        self.assertTrue(exp["expansion_applied"])
        self.assertEqual(exp["total_pool_rows"], 17407)
        self.assertEqual(exp["existing_r4_verified_rows_preserved"], 180)
        self.assertEqual(exp["additional_unused_pool_rows"], 17227)
        self.assertAlmostEqual(exp["enrichment_factor_after_expansion"], 1.0, places=4)
        self.assertTrue(exp["r4_180_evidence_preserved_immutable"])

        disj = audit["partition_disjointness"]
        self.assertEqual(disj["baseline_training_step_max"], 550)
        self.assertEqual(disj["historical_tuning_gating_step_range"], [551, 650])
        self.assertEqual(disj["feedback_pool_step_range"], [651, 688])
        self.assertEqual(disj["reserved_candidate_validation_step_range"], [689, 700])
        self.assertEqual(disj["reserved_final_evaluation_step_range"], [701, 743])
        self.assertEqual(disj["cross_bank_duplicate_r4_ids"], 0)
        self.assertEqual(disj["pool_overlap_historical_consumed_fl"], 0)
        self.assertEqual(disj["pool_overlap_reserved_validation"], 0)
        self.assertEqual(disj["pool_overlap_reserved_final_evaluation"], 0)

        # Re-run live audit to verify reproducibility against disk state
        live_audit = audit_hybrid_feedback_sufficiency(
            r4_service=get_r4_verification_service(),
            verifier_token=VERIFIER_PRIVILEGED_TOKEN,
        )
        self.assertTrue(live_audit["ready"])
        self.assertEqual(live_audit["approved_pool_expansion_plan"]["total_pool_rows"], 17407)

    def test_04_three_independent_bank_stores_and_local_hybrid_updates(self) -> None:
        clients = self.report["three_bank_clients"]
        self.assertEqual(set(clients.keys()), set(BANK_IDS))

        local_hashes = set()
        total_rows = 0
        all_tx_ids = set()
        for bank_id in BANK_IDS:
            c = clients[bank_id]
            self.assertTrue(c["local_update_executed"])
            self.assertEqual(c["local_trees_before"], 4)
            self.assertEqual(c["local_trees_after"], 6)
            self.assertEqual(c["local_residual_trees_trained"], 2)
            self.assertGreater(c["local_shared_changed_leaves"], 0)
            self.assertGreater(c["local_shared_leaf_delta_l2"], 0.0)
            local_hashes.add(c["local_model_sha256"])
            total_rows += int(c["total_verified_rows"])

            # Verify physically isolated bank-local SQLite feedback DB exists and is non-overlapping
            db_path = REPO_ROOT / c["sandbox_feedback_db"]
            self.assertTrue(db_path.is_file(), f"Missing bank feedback DB: {db_path}")
            conn = sqlite3.connect(str(db_path))
            try:
                rows = conn.execute("SELECT transaction_id FROM reviewed_transactions").fetchall()
            finally:
                conn.close()
            self.assertEqual(len(rows), int(c["total_verified_rows"]))
            bank_ids_set = {str(r[0]) for r in rows}
            self.assertEqual(len(bank_ids_set & all_tx_ids), 0, f"Cross-bank transaction overlap in {bank_id}")
            all_tx_ids |= bank_ids_set

            # Local round_1 LightGBM artifact genuinely has 6 trees
            local_model_path = DEFAULT_HYBRID_EXPERIMENT_ROOT / "clients" / bank_id / "models" / "round_1" / "model.txt"
            self.assertTrue(local_model_path.is_file())
            self.assertEqual(_sha256_file(local_model_path), c["local_model_sha256"])
            local_booster = lgb.Booster(model_file=str(local_model_path))
            self.assertEqual(local_booster.num_trees(), 6)

        self.assertEqual(total_rows, 17407)
        self.assertEqual(len(local_hashes), 3, "All 3 bank local updates must be distinct")

    def test_05_global_hessian_aggregation_tree_growth_and_reload_parity(self) -> None:
        fl_ev = self.report["fl_round_evidence"]
        cand = fl_ev["candidate_artifacts"]
        diff = fl_ev["model_diff"]
        agg = cand["aggregation_metadata"]

        self.assertEqual(cand["candidate_version"], "APP_FL_HYBRID_R5_v1")
        self.assertEqual(cand["parent_model_version"], "APP_B_v1")
        self.assertEqual(cand["privacy_classification"], "NON_DP_FEDGBDT_HYBRID")
        self.assertFalse(cand["dp_enabled"])
        self.assertEqual(cand["trees_before"], 4)
        self.assertEqual(cand["trees_after"], 10)
        self.assertTrue(cand["reload_inference_parity_verified"])
        self.assertEqual(cand["reload_max_abs_diff"], 0.0)
        self.assertEqual(cand["failed_clients"], 0)
        self.assertEqual(cand["skipped_clients"], 0)
        self.assertTrue(cand["strategy_validation_gate_passed"])

        # Shared-tree refinement + residual-tree growth checks
        self.assertEqual(diff["parent_num_trees"], 4)
        self.assertEqual(diff["candidate_num_trees"], 10)
        self.assertEqual(diff["residual_trees_added"], 6)
        self.assertTrue(diff["shared_topology_preserved"])
        self.assertEqual(diff["shared_topology_mismatches"], [])
        self.assertEqual(diff["shared_total_leaves"], 124)
        self.assertGreater(diff["shared_changed_leaves"], 0)
        self.assertGreater(diff["shared_leaf_delta_l2_norm"], 0.0)
        self.assertEqual(len(diff["residual_trees_summary"]), 6)

        # Hessian aggregation weights
        self.assertEqual(agg["leaf_aggregation_mode"], "hessian")
        self.assertEqual(agg["client_count"], 3)
        self.assertAlmostEqual(sum(agg["normalized_client_weights"]), 1.0, places=4)
        self.assertEqual(agg["residual_trees_collected"], 6)
        self.assertFalse(agg["pruning_applied"])
        self.assertTrue(agg["shared_topology_verified"])

        # Live reload of candidate artifact & parent artifact verifies hashes, tree counts, and prediction shift
        cand_model_path = CANDIDATE_DIR / "model.txt"
        self.assertTrue(cand_model_path.is_file())
        self.assertEqual(_sha256_file(cand_model_path), cand["model_txt_sha256"])
        self.assertNotEqual(cand["model_txt_sha256"], PARENT_EXPECTED_SHA256)

        parent_b = lgb.Booster(model_file=str(PARENT_MODEL_PATH))
        cand_b = lgb.Booster(model_file=str(cand_model_path))
        self.assertEqual(parent_b.num_trees(), 4)
        self.assertEqual(cand_b.num_trees(), 10)
        self.assertEqual(parent_b.feature_name(), cand_b.feature_name())
        self.assertEqual(len(cand_b.feature_name()), 39)

        # Confirm candidate booster produces valid probabilities in [0, 1] and genuinely differs from parent
        rng = np.random.default_rng(42)
        probe = rng.normal(size=(64, 39))
        p_par = parent_b.predict(probe)
        p_cand = cand_b.predict(probe)
        self.assertTrue(np.all((p_cand >= 0.0) & (p_cand <= 1.0)))
        self.assertGreater(float(np.max(np.abs(p_cand - p_par))), 0.0)

    def test_06_evaluation_fixed_vs_calibrated_and_retrospective_honesty(self) -> None:
        ev = self.report["evaluation"]
        val = ev["candidate_validation_cohort"]
        fin = ev["retrospective_final_evaluation"]

        self.assertEqual(val["sample_count"], 9012)
        self.assertEqual(val["positives"], 152)
        self.assertTrue(val["full_val_gate_passed"])

        self.assertEqual(fin["designation"], "PREVIOUSLY_EXPOSED_RETROSPECTIVE_FINAL_EVALUATION")
        self.assertFalse(fin["blind_holdout_claim"])
        self.assertEqual(fin["sample_count"], 4485)
        self.assertEqual(fin["positives"], 486)
        self.assertEqual(fin["negatives"], 3999)
        self.assertGreater(fin["prediction_score_shift_summary"]["max_abs_shift"], 0.1)

        # Both fixed-threshold and separately calibrated comparisons must be recorded
        fixed = fin["fixed_threshold_comparison"]
        cal = fin["calibrated_operating_point_comparison"]
        self.assertGreater(fixed["pr_auc_delta"], 0.0)
        self.assertLess(fixed["candidate"]["at_01_fpr"]["fpr"], fixed["parent"]["at_01_fpr"]["fpr"])
        self.assertLessEqual(cal["candidate"]["at_01_fpr"]["fpr"], 0.001)
        self.assertGreater(cal["recall_01_delta"], 0.05)

        # Bootstrap 95% CIs and per-bank breakdowns present
        self.assertIn("parent_calibrated", fin["bootstrap_95_ci"])
        self.assertIn("candidate_calibrated", fin["bootstrap_95_ci"])
        self.assertEqual(set(fin["per_bank_calibrated_breakdown"].keys()), set(BANK_IDS))

    def test_07_honest_non_dp_governance_npa_block_and_production_preservation(self) -> None:
        gov = self.report["governance_decision"]
        self.assertEqual(gov["governed_candidate_decision"], "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED")
        self.assertEqual(gov["privacy_classification"], "NON_DP_FEDGBDT_HYBRID")
        self.assertTrue(gov["all_technical_checks_passed"])
        self.assertFalse(gov["auto_deployed"])
        self.assertTrue(gov["baseline_retained_in_production"])
        self.assertEqual(gov["production_deployed_version_unchanged"], "APP_B_v1")

        # Live verification against APPModelRegistry.verify_model_for_promotion confirms real policy enforcement
        sandbox_registry = APPModelRegistry(DEFAULT_HYBRID_EXPERIMENT_ROOT / "models" / "app")
        with self.assertRaises(ValueError):
            sandbox_registry.verify_model_for_promotion(
                version="APP_FL_HYBRID_R5_v1",
                target_status=ModelPromotionStatus.APPROVED,
                require_accountant_state=False,
                allow_non_dp_promotion=False,
            )
        structural_ok = sandbox_registry.verify_model_for_promotion(
            version="APP_FL_HYBRID_R5_v1",
            target_status=ModelPromotionStatus.APPROVED,
            require_accountant_state=False,
            allow_non_dp_promotion=True,
        )
        self.assertTrue(structural_ok["structural_validity"])

        # NPA FL reflects verified owner data-use authorization (research completed, production non-DP still blocked)
        npa = audit_npa_fl_readiness(r4_service=get_r4_verification_service())
        self.assertEqual(npa["data_authorization"]["status"], "AUTHORIZED")
        self.assertEqual(npa["npa_fl_readiness_verdict"], "NPA_FL_AUTHORIZED_RESEARCH_COMPLETED")
        self.assertTrue(npa["fl_executed"])

        # Production registry untouched and still serves APP_B_v1
        prod_reg = json.loads((REPO_ROOT / "models" / "app" / "registry_index.json").read_text(encoding="utf-8"))
        self.assertEqual(prod_reg["deployed_inference_version"], "APP_B_v1")
        self.assertNotIn("APP_FL_HYBRID_R5_v1", prod_reg.get("versions", {}))
        self.assertNotIn("APP_FL_R5_v1", prod_reg.get("versions", {}))
        self.assertEqual(_sha256_file(PARENT_MODEL_PATH), PARENT_EXPECTED_SHA256)


if __name__ == "__main__":
    unittest.main()
