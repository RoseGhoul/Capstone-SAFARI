"""SAFARI Post-Phase 7: Automated Backend Tests for ATO/Mule Exclusion, Alert Idempotency,
Incident Grouping, Investigation Reuse, Safe DB Cleanup, and Research Artifact Preservation.

Covers Section 18 checks:
  A. ATO/Mule exclusion (1-8)
  B. Alert deduplication & concurrency idempotency (9-16)
  C. Incident grouping & case reuse (17-22)
  E. Research artifact & sealed evidence preservation (32-40)
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

import serving.main as serving_main
from scripts.cleanup_soc_demo_data import apply_cleanup, verify_database
from serving.soc.database import SOCDatabase
from serving.soc.demo_generator import generate_scenario_records, seed_demo_dataset
from serving.soc.router import configure_soc_runtime
from serving.soc.schemas import (
    AlertSeverity,
    AlertStatus,
    EvaluationStatus,
    EventDomain,
    ModelPrediction,
    SOCAlert,
    SOCEvent,
)
from tests.test_phase2_bidirectional_routing import _InProcessASGIClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_RESEARCH_ROOT = PROJECT_ROOT / "archive" / "retired_agentds_synsepa"
FROZEN_PATHS = {
    "phase3_fraud_baseline": ARCHIVED_RESEARCH_ROOT / "models" / "research" / "agentds" / "AGENTDS_TXN_FRAUD_v1" / "model.txt",
    "phase3_credit_baseline": ARCHIVED_RESEARCH_ROOT / "models" / "research" / "agentds" / "AGENTDS_CREDIT_DEFAULT_v1" / "model.txt",
    "phase5_fl_r05": ARCHIVED_RESEARCH_ROOT / "models" / "research" / "agentds" / "fl_runs" / "FRAUD_W18_R05" / "candidate_model.txt",
    "phase5_credit_retro": ARCHIVED_RESEARCH_ROOT / "models" / "research" / "agentds" / "fl_runs" / "CREDIT_RETRO_R01" / "candidate_model.txt",
    "phase6_lockbox": ARCHIVED_RESEARCH_ROOT / "models" / "research" / "agentds" / "phase6" / "phase6_final_test_evaluation.json",
    "phase6_gates": ARCHIVED_RESEARCH_ROOT / "models" / "research" / "agentds" / "phase6" / "phase6_promotion_gate_report.json",
    "phase5_bank1_db": ARCHIVED_RESEARCH_ROOT / "serving" / "research_data" / "agentds_phase5" / "banks" / "client_1" / "feedback.db",
    "synsepa_audit": ARCHIVED_RESEARCH_ROOT / "models" / "research" / "synsepa" / "compatibility_audit.json",
    "research_serving_registry": ARCHIVED_RESEARCH_ROOT / "models" / "research" / "agentds" / "research_serving_registry.json",
    "app_registry_index": PROJECT_ROOT / "models" / "app" / "registry_index.json",
    "ato_offline_artifact": PROJECT_ROOT / "New_ATO_Dataset" / "New_ATO_Dataset" / "trained_models_v2" / "xgboost_improved_fraud_model.json",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestSOCCleanupDedupAndGrouping(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_soc_cleanup.db"
        self.db = SOCDatabase(db_path=self.db_path)
        configure_soc_runtime(db=self.db)
        self.client = _InProcessASGIClient(serving_main.app)

    def tearDown(self) -> None:
        configure_soc_runtime(db=SOCDatabase())
        self._tmp.cleanup()

    # Section 18A: ATO / Mule Exclusion (Checks 1-8)
    def test_01_ato_mule_excluded_from_seeding_alerts_kpis_charts_and_replay_rejected(self) -> None:
        # 6. Default demo seeding does not recreate ATO/Mule alerts
        r_seed = self.client.request("POST", "/api/v1/soc/demo/seed", json_body={"reset_first": True, "seed": 42})
        self.assertEqual(r_seed.status_code, 200)
        body = r_seed.json()
        self.assertNotIn("ato_session_anomaly", body["scenarios_covered"])
        self.assertNotIn("mule_network_cluster", body["scenarios_covered"])

        # 1 & 2. ATO/Mule do not appear in active Alert Center results or incidents
        r_alerts = self.client.request("GET", "/api/v1/soc/alerts", params={"page": "1", "page_size": "100"})
        self.assertEqual(r_alerts.status_code, 200)
        models_in_alerts = {a["source_model"] for a in r_alerts.json()["items"]}
        self.assertNotIn("ATO", models_in_alerts)
        self.assertNotIn("MULE", models_in_alerts)

        r_inc = self.client.request("GET", "/api/v1/soc/incidents", params={"page": "1", "page_size": "100"})
        self.assertEqual(r_inc.status_code, 200)
        models_in_inc = {i["source_model"] for i in r_inc.json()["items"]}
        self.assertNotIn("ATO", models_in_inc)
        self.assertNotIn("MULE", models_in_inc)

        # 3 & 4. ATO/Mule excluded from Overview KPI counts and distribution charts
        r_ov = self.client.request("GET", "/api/v1/soc/overview")
        self.assertEqual(r_ov.status_code, 200)
        ov = r_ov.json()
        chart_models = {m["model"] for m in ov["events_by_model"]}
        self.assertNotIn("ATO", chart_models)
        self.assertNotIn("MULE", chart_models)
        recent_models = {a["source_model"] for a in ov["recent_alerts"]}
        self.assertNotIn("ATO", recent_models)
        self.assertNotIn("MULE", recent_models)

        # 7. Unsupported replay requests fail clearly with HTTP 400
        for bad_sc in ("ato_session_anomaly", "mule_network_cluster"):
            r_bad = self.client.request("POST", "/api/v1/soc/demo/replay", json_body={"scenario_key": bad_sc})
            self.assertEqual(r_bad.status_code, 400)
            self.assertIn("NOT_INTEGRATED", r_bad.json()["detail"])

        # Scenarios catalog does not list ATO/Mule
        r_cat = self.client.request("GET", "/api/v1/soc/demo/scenarios")
        cat_keys = {s["scenario_key"] for s in r_cat.json()["scenarios"]}
        self.assertNotIn("ato_session_anomaly", cat_keys)
        self.assertNotIn("mule_network_cluster", cat_keys)

    # Section 18B: Alert Deduplication & Idempotency (Checks 9-16)
    def test_02_alert_idempotency_repeated_seed_distinct_events_and_concurrency(self) -> None:
        # 11. Repeated seed with reset_first=False does NOT accumulate duplicate alerts
        s1 = self.client.request("POST", "/api/v1/soc/demo/seed", json_body={"reset_first": True, "seed": 42}).json()
        alerts_after_1 = self.client.request("GET", "/api/v1/soc/alerts", params={"page_size": "100"}).json()["total"]
        s2 = self.client.request("POST", "/api/v1/soc/demo/seed", json_body={"reset_first": False, "seed": 42}).json()
        alerts_after_2 = self.client.request("GET", "/api/v1/soc/alerts", params={"page_size": "100"}).json()["total"]
        self.assertEqual(alerts_after_1, alerts_after_2)
        self.assertEqual(s2["events_created"], 0)
        self.assertEqual(s2["alerts_created"], 0)
        self.assertEqual(s2["cases_created"], 0)
        self.assertEqual(s2["deduplicated_skipped"], s1["events_created"])

        # 9 & 10. Repeated exact replay_run_id produces ONE alert and returns the original alert_id
        rep1 = self.client.request(
            "POST",
            "/api/v1/soc/demo/replay",
            json_body={"scenario_key": "suspicious_app_transfer", "bank_id": "client_2", "replay_run_id": "RETRY-RUN-001", "customer_ref": "CUST_RETRY_1"},
        ).json()
        rep2 = self.client.request(
            "POST",
            "/api/v1/soc/demo/replay",
            json_body={"scenario_key": "suspicious_app_transfer", "bank_id": "client_2", "replay_run_id": "RETRY-RUN-001", "customer_ref": "CUST_RETRY_1"},
        ).json()
        self.assertFalse(rep1["deduplicated"])
        self.assertTrue(rep2["deduplicated"])
        self.assertEqual(rep1["alert"]["alert_id"], rep2["alert"]["alert_id"])
        self.assertEqual(rep1["event"]["event_id"], rep2["event"]["event_id"])

        # 12. Two genuinely distinct source events (different replay_run_id) are NOT collapsed
        rep3 = self.client.request(
            "POST",
            "/api/v1/soc/demo/replay",
            json_body={"scenario_key": "suspicious_app_transfer", "bank_id": "client_2", "replay_run_id": "RETRY-RUN-002", "customer_ref": "CUST_RETRY_1"},
        ).json()
        self.assertFalse(rep3["deduplicated"])
        self.assertNotEqual(rep1["alert"]["alert_id"], rep3["alert"]["alert_id"])
        # Same customer + bank + model + policy + day => grouped into same incident!
        self.assertEqual(rep1["alert"]["incident_id"], rep3["alert"]["incident_id"])

        # 13. Different policy_id on same source event remains distinguishable
        ev_id = rep1["event"]["event_id"]
        alt_diff_policy, created_diff = self.db.insert_alert_idempotent(
            SOCAlert(
                alert_id="ALT-DIFFPOL1",
                event_id=ev_id,
                source_model="APP",
                timestamp=rep1["alert"]["timestamp"],
                severity=AlertSeverity.MEDIUM,
                reason="Secondary rule check on same source event",
                policy_id="DEMO_SECONDARY_RULE_v2",
                policy_label="DEMONSTRATION_POLICY",
                model_score=0.88,
                status=AlertStatus.NEW,
                bank_id="client_2",
                demo_mode=True,
                updated_at=rep1["alert"]["timestamp"],
                source_namespace=rep1["alert"]["source_namespace"],
                source_event_id=rep1["alert"]["source_event_id"],
                model_version=rep1["alert"]["model_version"],
            )
        )
        self.assertTrue(created_diff)
        self.assertNotEqual(alt_diff_policy.alert_id, rep1["alert"]["alert_id"])

        # 14. Concurrent duplicate insert attempts remain idempotent
        def _attempt_insert(idx: int) -> str:
            al, _ = self.db.insert_alert_idempotent(
                SOCAlert(
                    alert_id=f"ALT-CONC{idx:04d}",
                    event_id=ev_id,
                    source_model="APP",
                    timestamp=rep1["alert"]["timestamp"],
                    severity=AlertSeverity.HIGH,
                    reason="Concurrent duplicate attempt",
                    policy_id="DEMO_CONCURRENCY_POLICY_v1",
                    policy_label="DEMONSTRATION_POLICY",
                    model_score=0.95,
                    status=AlertStatus.NEW,
                    bank_id="client_2",
                    demo_mode=True,
                    updated_at=rep1["alert"]["timestamp"],
                    source_namespace="concurrency_test",
                    source_event_id="CONC-SRC-001",
                    model_version="APP_B_v1",
                )
            )
            return al.alert_id

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            returned_ids = list(ex.map(_attempt_insert, range(12)))
        self.assertEqual(len(set(returned_ids)), 1)

        # 15. Alert pagination does not repeat rows across pages
        p1 = self.client.request("GET", "/api/v1/soc/alerts", params={"page": "1", "page_size": "5"}).json()["items"]
        p2 = self.client.request("GET", "/api/v1/soc/alerts", params={"page": "2", "page_size": "5"}).json()["items"]
        ids_p1 = {a["alert_id"] for a in p1}
        ids_p2 = {a["alert_id"] for a in p2}
        self.assertEqual(len(ids_p1 & ids_p2), 0)

    # Section 18C: Incident Grouping, Case Reuse & Notes/History Survival (Checks 17-22)
    def test_03_incident_grouping_case_reuse_and_cleanup_idempotency(self) -> None:
        self.client.request("POST", "/api/v1/soc/demo/seed", json_body={"reset_first": True, "seed": 42})

        # Create 2 distinct suspicious transfers for the SAME customer on client_1 -> grouped into 1 incident
        r1 = self.client.request(
            "POST",
            "/api/v1/soc/demo/replay",
            json_body={"scenario_key": "suspicious_app_transfer", "bank_id": "client_1", "replay_run_id": "GRP-A1", "customer_ref": "CUST_GROUP_ALPHA"},
        ).json()
        r2 = self.client.request(
            "POST",
            "/api/v1/soc/demo/replay",
            json_body={"scenario_key": "suspicious_app_transfer", "bank_id": "client_1", "replay_run_id": "GRP-A2", "customer_ref": "CUST_GROUP_ALPHA"},
        ).json()
        # Unrelated customer on client_1 -> separate incident!
        r3 = self.client.request(
            "POST",
            "/api/v1/soc/demo/replay",
            json_body={"scenario_key": "suspicious_app_transfer", "bank_id": "client_1", "replay_run_id": "GRP-B1", "customer_ref": "CUST_GROUP_BETA"},
        ).json()

        inc_alpha = r1["alert"]["incident_id"]
        self.assertEqual(inc_alpha, r2["alert"]["incident_id"])
        self.assertNotEqual(inc_alpha, r3["alert"]["incident_id"])

        # 17 & 18. Incident exposes both underlying legitimate alerts
        inc_detail = self.client.request("GET", f"/api/v1/soc/incidents/{inc_alpha}").json()
        self.assertEqual(inc_detail["occurrence_count"], 2)
        self.assertEqual({a["alert_id"] for a in inc_detail["underlying_alerts"]}, {r1["alert"]["alert_id"], r2["alert"]["alert_id"]})

        # 20. Opening a case on the 2nd alert in the same incident REUSES the 1st alert's case (no duplicate case!)
        c1 = self.client.request(
            "POST",
            "/api/v1/soc/cases",
            json_body={"alert_id": r1["alert"]["alert_id"], "initial_note": "Analyst triage note preserved"},
        ).json()
        c2 = self.client.request(
            "POST",
            "/api/v1/soc/cases",
            json_body={"alert_id": r2["alert"]["alert_id"], "initial_note": "Second click should reuse case"},
        ).json()
        self.assertEqual(c1["case_id"], c2["case_id"])

        # 16, 21, 22. Running cleanup script TWICE is idempotent and preserves analyst notes & status history
        res1 = apply_cleanup(self.db_path, create_backup=False)
        res2 = apply_cleanup(self.db_path, create_backup=False)
        self.assertEqual(res2["changes"]["ato_alerts_archived"], 0)
        self.assertEqual(res2["changes"]["exact_duplicate_alerts_archived"], 0)
        v = verify_database(self.db_path)
        self.assertTrue(v["verified"], f"Verification failed: {v['issues']}")

        case_after = self.client.request("GET", f"/api/v1/soc/cases/{c1['case_id']}").json()
        self.assertEqual(len(case_after["case"]["notes"]), 1)
        self.assertEqual(case_after["case"]["notes"][0]["content"], "Analyst triage note preserved")
        self.assertGreaterEqual(len(case_after["case"]["status_history"]), 1)
        self.assertEqual(len(case_after["related_alerts"]), 2)

    # Section 18E: Research Preservation & Original ATO/Mule Artifacts Untouched (Checks 8, 32-39)
    def test_04_frozen_research_artifacts_and_ato_offline_model_untouched(self) -> None:
        before = {k: _sha256(p) for k, p in FROZEN_PATHS.items() if p.is_file()}
        self.assertIn("phase3_fraud_baseline", before)
        self.assertIn("phase5_fl_r05", before)
        self.assertIn("phase6_lockbox", before)
        self.assertIn("phase6_gates", before)
        self.assertIn("phase5_bank1_db", before)
        self.assertIn("synsepa_audit", before)
        self.assertIn("ato_offline_artifact", before)

        # Exercise SOC demo seed, replay, cleanup, and reset
        self.client.request("POST", "/api/v1/soc/demo/seed", json_body={"reset_first": True, "seed": 42})
        apply_cleanup(self.db_path, create_backup=False)
        self.client.request("POST", "/api/v1/soc/demo/reset")

        after = {k: _sha256(p) for k, p in FROZEN_PATHS.items() if p.is_file()}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
