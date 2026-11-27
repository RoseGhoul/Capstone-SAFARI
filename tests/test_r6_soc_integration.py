"""SAFARI Recovery Phase R6 — Comprehensive Backend Integration & Integrity Tests (FedGBDT-Hybrid).

Covers all mandatory verification checks for the restored original APP/NPA & FedGBDT-Hybrid
SOC dashboard API (/api/v1/recovery/*), isolated interactive demo sandbox, label-isolation &
privileged authorization boundaries, honest NON_DP_FEDGBDT_HYBRID governance & evaluation
reporting, complete absence of obsolete R5 DP artifacts, and bit-for-bit preservation of all
R0–R4 & Hybrid models, registries, and databases.
"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Any, Set

from serving import main as serving_main
from serving.fl_hybrid import DEFAULT_HYBRID_EXPERIMENT_ROOT
from serving.routing.stream_runner import DEFAULT_R3_STORE_PATH
from serving.soc.recovery_api import configure_r6_demo_dir, get_r6_demo_dir
from serving.stream import (
    BANK_IDS,
    PROHIBITED_STREAM_LABEL_KEYS,
    VERIFIER_PRIVILEGED_TOKEN,
)
from serving.verification import DEFAULT_R4_ROOT
from tests.test_r1_agentds_retirement import _InProcessASGIClient
from tests.test_r4_verification_and_feedback import _HeaderAwareASGIClient

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_keys(obj: Any, out: Set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            _collect_keys(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_keys(item, out)


class TestR6SocIntegrationAndIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_predictor = serving_main.predictor
        cls._orig_demo_dir = get_r6_demo_dir()
        cls._tmp = tempfile.TemporaryDirectory(prefix="safari_r6_demo_test_")
        configure_r6_demo_dir(Path(cls._tmp.name) / "r6_interactive_demo")

        cls.client = _InProcessASGIClient(serving_main.app)
        cls.hdr_client = _HeaderAwareASGIClient(serving_main.app)

        # Snapshot key immutable R0–R4 + FedGBDT-Hybrid files BEFORE exercising all R6 endpoints & demo resets
        cls.immutable_targets = [
            REPO_ROOT / "models" / "app" / "registry_index.json",
            REPO_ROOT / "models" / "app" / "dp_accountant_state.json",
            REPO_ROOT / "models" / "app" / "baseline" / "APP_B_v1" / "model.txt",
            REPO_ROOT / "serving" / "npa_model" / "NPA_REF_LGBM_50.txt",
            REPO_ROOT / "serving" / "soc_data" / "safari_soc_demo.db",
            REPO_ROOT / "app_fl" / "sites_data" / "client_1" / "feedback.db",
            REPO_ROOT / "app_fl" / "sites_data" / "client_2" / "feedback.db",
            REPO_ROOT / "app_fl" / "sites_data" / "client_3" / "feedback.db",
            DEFAULT_R3_STORE_PATH,
            DEFAULT_R4_ROOT / "client_1" / "bank_verification_feedback.db",
            DEFAULT_R4_ROOT / "client_2" / "bank_verification_feedback.db",
            DEFAULT_R4_ROOT / "client_3" / "bank_verification_feedback.db",
            DEFAULT_HYBRID_EXPERIMENT_ROOT / "hybrid_experiment_report.json",
            DEFAULT_HYBRID_EXPERIMENT_ROOT / "models" / "app" / "federated" / "APP_FL_HYBRID_R5_v1" / "model.txt",
        ]
        cls.hashes_before = {p: _sha256_file(p) for p in cls.immutable_targets if p.is_file()}

    @classmethod
    def tearDownClass(cls) -> None:
        configure_r6_demo_dir(cls._orig_demo_dir)
        serving_main.predictor = cls._orig_predictor
        cls._tmp.cleanup()

    def test_01_to_05_overview_stream_and_routing_fidelity(self) -> None:
        # Confirm obsolete R5 DP directories are absent while dashboard operates cleanly
        self.assertFalse((REPO_ROOT / "serving" / "fl_r5").exists())
        self.assertFalse((REPO_ROOT / "serving" / "simulation_data" / "r5_fl_sandbox").exists())

        ov_resp = self.client.request("GET", "/api/v1/recovery/overview")
        self.assertEqual(ov_resp.status_code, 200)
        self.assertNotIn("APP_FL_R5_v1", ov_resp.text)
        ov = ov_resp.json()

        self.assertFalse(ov["retired_agentds_active"])
        self.assertFalse(ov["obsolete_r5_dp_active"])
        self.assertFalse(ov["kafka_active"])
        self.assertEqual(ov["ato_mule_status"], "OFFLINE_NOT_INTEGRATED")

        st = ov["stream_summary"]
        self.assertEqual(st["total_events"], 232)
        self.assertEqual(st["app_test_origin_events"], 180)
        self.assertEqual(st["npa_synthetic_fixtures"], 45)
        self.assertEqual(st["negative_controls"], 7)

        rt = ov["routing_inference_summary"]
        self.assertEqual(rt["total_persisted_records"], 232)
        self.assertEqual(rt["app_original_inferences"], 181)
        self.assertEqual(rt["npa_fixture_only_inferences"], 45)
        self.assertEqual(rt["abstained_negative_controls"], 6)
        self.assertEqual(rt["deployed_app_model"], "APP_B_v1")

        # Stream endpoint: strictly label-free
        s_resp = self.client.request("GET", "/api/v1/recovery/stream/events", params={"page": 1, "page_size": 50})
        self.assertEqual(s_resp.status_code, 200)
        s_body = s_resp.json()
        self.assertTrue(s_body["labels_stripped"])
        self.assertEqual(s_body["total"], 232)
        s_keys: Set[str] = set()
        _collect_keys(s_body, s_keys)
        self.assertEqual(s_keys & PROHIBITED_STREAM_LABEL_KEYS, set())

        # Routing endpoint: differentiates categories, keeps APP & NPA scores segregated, zero labels used
        r_resp = self.client.request("GET", "/api/v1/recovery/routing/records", params={"page": 1, "page_size": 50})
        self.assertEqual(r_resp.status_code, 200)
        r_body = r_resp.json()
        self.assertFalse(r_body["labels_used_in_routing"])
        self.assertEqual(r_body["summary_counts"]["ORIGINAL_APP_INFERENCE"], 181)
        self.assertEqual(r_body["summary_counts"]["NPA_FIXTURE_ONLY_INFERENCE"], 45)
        self.assertEqual(r_body["summary_counts"]["INCOMPATIBLE_INPUTS_ABSTAINED"], 6)
        for item in r_body["items"]:
            if item["execution_category"] == "ORIGINAL_APP_INFERENCE":
                self.assertIsNotNone(item["app_fraud_probability"])
                self.assertIsNone(item["npa_fixture_score_uncalibrated"])
            elif item["execution_category"] == "NPA_FIXTURE_ONLY_INFERENCE":
                self.assertIsNone(item["app_fraud_probability"])
                self.assertIsNotNone(item["npa_fixture_score_uncalibrated"])
                self.assertEqual(item["provenance_badge"], "SYNTHETIC CONTRACT FIXTURE")

    def test_06_to_09_verification_boundaries_and_three_false_negatives(self) -> None:
        pub_resp = self.client.request("GET", "/api/v1/recovery/verification/public", params={"page": 1, "page_size": 25})
        self.assertEqual(pub_resp.status_code, 200)
        self.assertNotIn("APP_FL_R5_v1", pub_resp.text)
        pub = pub_resp.json()
        self.assertFalse(pub["labels_exposed"])
        self.assertTrue(pub["privileged_audit_required_for_outcomes"])

        pb = pub["per_bank_summary"]
        self.assertEqual(pb["client_1"]["app_eligible_feedback"], 81)
        self.assertEqual(pb["client_2"]["app_eligible_feedback"], 54)
        self.assertEqual(pb["client_3"]["app_eligible_feedback"], 45)
        self.assertEqual(pb["client_1"]["hybrid_fl_total_verified_rows"], 5453)
        self.assertEqual(pb["client_2"]["hybrid_fl_total_verified_rows"], 7077)
        self.assertEqual(pb["client_3"]["hybrid_fl_total_verified_rows"], 4877)
        self.assertEqual(pb["client_1"]["npa_synthetic_fixtures"], 9)
        self.assertEqual(pb["client_2"]["npa_synthetic_fixtures"], 12)
        self.assertEqual(pb["client_3"]["npa_synthetic_fixtures"], 24)
        for b in BANK_IDS:
            self.assertEqual(pb[b]["npa_ground_truth_status"], "AUTHORIZED_BANK_LOCAL_VERIFIED")
            self.assertEqual(pb[b]["npa_eligible_feedback"], pb[b]["npa_c2_3_sim_applicants"])
            self.assertEqual(pb[b]["hybrid_local_residual_trees"], 2)
            self.assertGreater(pb[b]["npa_c2_3_sim_applicants"], 0)

        npa_sim_pub = pub["npa_c2_3_simulation_summary"]
        self.assertTrue(npa_sim_pub["available"])
        self.assertTrue(npa_sim_pub["authorized"])
        self.assertTrue(npa_sim_pub["isolated_from_r4_live"])
        self.assertEqual(npa_sim_pub["total_applicants"], 155810)
        self.assertEqual(npa_sim_pub["rounds_completed"], 5)
        self.assertFalse(npa_sim_pub["protected_pilot_b_executed"])

        pub_keys: Set[str] = set()
        _collect_keys(pub, pub_keys)
        self.assertEqual(pub_keys & PROHIBITED_STREAM_LABEL_KEYS, set())

        # Token-gated endpoint MUST fail closed with 403 without valid token
        unauth = self.hdr_client.request("GET", "/api/v1/recovery/verification/privileged-results")
        self.assertEqual(unauth.status_code, 403)
        bad_tok = self.hdr_client.request(
            "GET",
            "/api/v1/recovery/verification/privileged-results",
            headers={"X-Safari-Verifier-Token": "wrong-token"},
        )
        self.assertEqual(bad_tok.status_code, 403)

        # Authorized token returns exact R4 confusion matrix + 3 genuine strict FNs + authorized NPA bank-local audit
        auth = self.hdr_client.request(
            "GET",
            "/api/v1/recovery/verification/privileged-results",
            headers={"X-Safari-Verifier-Token": VERIFIER_PRIVILEGED_TOKEN},
        )
        self.assertEqual(auth.status_code, 200)
        self.assertNotIn("APP_FL_R5_v1", auth.text)
        body = auth.json()
        self.assertEqual(body["overall_strict_confusion"], {"TP": 34, "TN": 143, "FP": 0, "FN": 3})
        self.assertEqual(body["strict_false_negatives_count"], 3)
        fn_ids = {f["event_id"] for f in body["strict_false_negatives"]}
        self.assertEqual(fn_ids, {"EVT_0002_BABEE011", "EVT_0185_02682537", "EVT_0014_A1B0E4EB"})
        self.assertTrue(body["npa_verified_audit"]["available"])
        self.assertEqual(body["npa_verified_audit"]["models"]["NPA_REF_LGBM_50"]["total_verified_applicants"], 155810)

    def test_10_to_17_fedgbdt_hybrid_showcase_governance_and_npa_block(self) -> None:
        fl_resp = self.client.request("GET", "/api/v1/recovery/fl/showcase")
        gov_resp = self.client.request("GET", "/api/v1/recovery/governance")
        ov_resp = self.client.request("GET", "/api/v1/recovery/overview")
        self.assertEqual(fl_resp.status_code, 200)
        self.assertEqual(gov_resp.status_code, 200)

        # Zero obsolete R5 DP strings in any active dashboard payload
        for resp in (fl_resp, gov_resp, ov_resp):
            self.assertNotIn("APP_FL_R5_v1", resp.text)
            self.assertNotIn("fl_r5", resp.text)
            self.assertNotIn("r5_fl_sandbox", resp.text)

        fl = fl_resp.json()
        gov = gov_resp.json()
        ov = ov_resp.json()

        self.assertEqual(fl["algorithm"], "FedGBDT-Hybrid")
        self.assertEqual(fl["privacy_classification"], "NON_DP_FEDGBDT_HYBRID")
        self.assertFalse(fl["dp_enabled"])
        self.assertEqual(fl["deployed_inference_version"], "APP_B_v1")
        self.assertEqual(gov["deployed_inference_version"], "APP_B_v1")
        self.assertEqual(ov["fl_and_governance_summary"]["deployed_app_version"], "APP_B_v1")
        self.assertFalse(fl["training_executed_by_this_request"])
        self.assertFalse(gov["auto_promotion_enabled"])
        self.assertFalse(gov["bypass_promote_button_allowed"])

        # Lineage includes preserved APP_B_v1, APP_FL_v1..APP_FL_v12, and restored APP_FL_HYBRID_R5_v1 separately
        hist_names = {v["model_version"] for v in fl["original_app_lineage"]["historical_versions"]}
        self.assertIn("APP_B_v1", hist_names)
        self.assertIn("APP_FL_v1", hist_names)
        self.assertIn("APP_FL_v12", hist_names)
        cand_entry = fl["original_app_lineage"]["hybrid_experiment_candidate"]
        self.assertEqual(cand_entry["model_version"], "APP_FL_HYBRID_R5_v1")
        self.assertEqual(cand_entry["trees_before"], 4)
        self.assertEqual(cand_entry["trees_after"], 10)
        self.assertEqual(cand_entry["residual_trees_added"], 6)
        self.assertFalse(cand_entry["is_deployed"])

        # Honest FedGBDT-Hybrid evaluation summary
        summary = fl["hybrid_evaluation_summary"]
        self.assertTrue(summary["available"])
        self.assertEqual(summary["privacy_classification"], "NON_DP_FEDGBDT_HYBRID")
        self.assertFalse(summary["dp_enabled"])
        self.assertEqual(summary["governed_decision"], "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED")
        self.assertEqual(summary["trees_before"], 4)
        self.assertEqual(summary["trees_after"], 10)
        self.assertEqual(summary["final_candidate_calibrated_confusion"], {"tp": 476, "fp": 3, "tn": 3996, "fn": 10})
        self.assertEqual(summary["final_candidate_fixed_confusion"], {"tp": 437, "fp": 3, "tn": 3996, "fn": 49})
        self.assertAlmostEqual(summary["final_candidate_measured_fpr"], 3 / 3999, places=5)
        self.assertFalse(summary["blind_holdout_claim"])
        self.assertEqual(summary["evaluation_designation"], "PREVIOUSLY_EXPOSED_RETROSPECTIVE_FINAL_EVALUATION")

        # NPA owner data-use authorization is active, completed C2.3 rounds + per-bank analysis exposed, non-DP production promotion still blocked
        npa = fl["npa_fl_readiness"]
        self.assertEqual(npa["data_authorization"]["status"], "AUTHORIZED")
        self.assertEqual(npa["npa_fl_readiness_verdict"], "NPA_FL_AUTHORIZED_RESEARCH_COMPLETED")
        self.assertTrue(npa["fl_executed"])

        npa_rounds = fl["npa_fl_rounds"]
        self.assertTrue(npa_rounds["available"])
        self.assertTrue(npa_rounds["authorized"])
        self.assertEqual(npa_rounds["privacy_classification"], "NON_PRIVATE_EXPERIMENTAL_SIMULATION")
        self.assertFalse(npa_rounds["protected_pilot_b_executed"])
        self.assertFalse(npa_rounds["protected_test_accessed"])
        self.assertEqual(npa_rounds["total_bank_local_samples"], 155810)
        self.assertIn("NPA_REF_LGBM_50", npa_rounds["models"])
        self.assertIn("NPA_REF_LGBM_100", npa_rounds["models"])
        m50 = npa_rounds["models"]["NPA_REF_LGBM_50"]
        m100 = npa_rounds["models"]["NPA_REF_LGBM_100"]
        self.assertEqual(m50["rounds_completed"], 5)
        self.assertEqual(m50["rounds_accepted"], 5)
        self.assertEqual(len(m50["rounds"]), 6)
        self.assertEqual(m50["total_clipped_leaves"], 0)
        self.assertAlmostEqual(m50["summary_deltas"]["final_roc_auc"], 0.741323, places=5)
        self.assertAlmostEqual(m100["summary_deltas"]["final_roc_auc"], 0.744247, places=5)
        self.assertEqual(set(m50["per_bank_validation"].keys()), set(BANK_IDS))
        self.assertEqual(set(m100["per_bank_validation"].keys()), set(BANK_IDS))
        self.assertEqual(len(npa_rounds["pilot_a_synthetic_dp"]["runs"]), 4)
        self.assertTrue(gov["npa_governance"]["authorized"])
        self.assertTrue(gov["npa_governance"]["npa_evaluation_summary"]["available"])

        # APP historical multi-round FedGBDT-Hybrid progression & NPA 4-stage governance separation
        app_hist = fl["app_historical_multi_round"]
        self.assertTrue(app_hist["available"])
        self.assertEqual(app_hist["rounds_completed"], 6)
        self.assertEqual(app_hist["rounds"][-1]["num_trees"], 40)

        npa_gov = gov["npa_governance"]
        self.assertEqual(len(npa_gov["npa_four_stage_separation"]), 4)
        self.assertTrue(npa_gov["historical_c2_3_simulation"]["available"])
        self.assertEqual(len(npa_gov["historical_c2_3_simulation"]["pilot_a_runs"]), 4)

    def test_18_to_20_research_alerts_idempotency_and_soc_separation(self) -> None:
        r1 = self.client.request("GET", "/api/v1/recovery/alerts/research", params={"page": 1, "page_size": 100}).json()
        r2 = self.client.request("GET", "/api/v1/recovery/alerts/research", params={"page": 1, "page_size": 100}).json()
        self.assertEqual(r1["total"], r2["total"])
        self.assertEqual(r1["total"], 38)
        self.assertEqual(r1["critical_count"], 34)
        self.assertEqual(r1["high_count"], 4)
        self.assertFalse(r1["labels_exposed"])

        keys1 = [a["dedup_key"] for a in r1["items"]]
        keys2 = [a["dedup_key"] for a in r2["items"]]
        self.assertEqual(keys1, keys2)
        self.assertEqual(len(set(keys1)), len(keys1))

        al_keys: Set[str] = set()
        _collect_keys(r1, al_keys)
        self.assertEqual(al_keys & PROHIBITED_STREAM_LABEL_KEYS, set())

        inc = self.client.request("GET", "/api/v1/soc/incidents").json()
        cases = self.client.request("GET", "/api/v1/soc/cases").json()
        self.assertGreater(inc["total"], 0)
        self.assertGreater(cases["total"], 0)

    def test_21_to_28_demo_isolation_security_and_artifact_preservation(self) -> None:
        s0_resp = self.client.request("GET", "/api/v1/recovery/demo/state")
        self.assertNotIn("APP_FL_R5_v1", s0_resp.text)
        s0 = s0_resp.json()
        self.assertTrue(s0["sandbox_isolated"])
        self.assertFalse(s0["modifies_r2_r5_artifacts"])
        self.assertFalse(s0["triggers_new_fl_training"])
        self.assertEqual(s0["completed_hybrid_fl_reference"]["candidate_version"], "APP_FL_HYBRID_R5_v1")
        self.assertEqual(s0["completed_hybrid_fl_reference"]["trees_before"], 4)
        self.assertEqual(s0["completed_hybrid_fl_reference"]["trees_after"], 10)
        self.assertEqual(s0["visible_summary"]["sandbox_outcomes_strict"], {"TP": 0, "TN": 0, "FP": 0, "FN": 0})

        self.client.request("POST", "/api/v1/recovery/demo/step", json_body={"action": "replay_stream"})
        self.client.request("POST", "/api/v1/recovery/demo/step", json_body={"action": "replay_stream"})
        s_adv = self.client.request(
            "POST", "/api/v1/recovery/demo/step", json_body={"action": "advance_clock", "advance_days": 8}
        ).json()
        self.assertGreater(s_adv["visible_summary"]["verification_due"], 0)

        s_ver = self.client.request(
            "POST", "/api/v1/recovery/demo/step", json_body={"action": "verify_due_sandbox"}
        ).json()
        self.assertTrue(s_ver["sandbox_verification_executed"])
        self.assertEqual(s_ver["visible_summary"]["sandbox_outcomes_strict"]["FN"], 3)

        s_rst = self.client.request(
            "POST", "/api/v1/recovery/demo/step", json_body={"action": "reset_sandbox", "bank_id": "ALL"}
        ).json()
        self.assertEqual(s_rst["visible_summary"]["sandbox_outcomes_strict"], {"TP": 0, "TN": 0, "FP": 0, "FN": 0})
        self.assertEqual(s_rst["reset_count"], 1)

        # Retired AgentDS endpoints still return 404
        self.assertEqual(self.client.request("GET", "/api/v1/soc/research/status").status_code, 404)

        # Security check: verifier secret MUST NOT appear anywhere inside frontend/src/**
        frontend_src = REPO_ROOT / "frontend" / "src"
        for src_file in frontend_src.rglob("*"):
            if src_file.is_file() and src_file.suffix in (".ts", ".tsx", ".js", ".jsx", ".css"):
                content = src_file.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn(
                    VERIFIER_PRIVILEGED_TOKEN,
                    content,
                    f"Verifier secret leaked in frontend file: {src_file}",
                )

        # Every single R0–R4 + Hybrid immutable artifact is bit-for-bit unchanged
        for path, before_hash in self.hashes_before.items():
            self.assertEqual(
                _sha256_file(path),
                before_hash,
                f"Immutable artifact modified during R6 execution: {path}",
            )


if __name__ == "__main__":
    unittest.main()
