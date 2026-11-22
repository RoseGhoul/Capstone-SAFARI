"""
SAFARI Stage D1-L — Comprehensive Backend Automated Test Suite (20 Verification Areas).

Covers:
1. SOC event schema                    11. Synthetic event seeding & 8-scenario replay
2. Alert schema                        12. Demo reset isolation
3. SQLite persistence                  13. Model status reporting
4. Case creation                       14. APP deployed vs candidate version reporting
5. Case status transitions             15. NPA synthetic provenance & banner
6. Notes persistence                   16. ATO/Mule unavailable states
7. Alert filtering                     17. APP service failure isolation
8. Alert search                        18. No protected applicant-data access
9. Pagination                          19. No privacy-ledger access
10. KPI calculation consistency        20. No unauthorized model promotion
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import serving.main as serving_main
from serving.soc.database import SOCDatabase
from serving.soc.demo_generator import DEMO_SCENARIO_CATALOG, SYNTHETIC_APP_PRESETS, SYNTHETIC_NPA_PRESETS
from serving.soc.router import configure_soc_runtime
from serving.soc.schemas import AlertSeverity, AlertStatus, EventDomain


class _Resp:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self.content = body
        self.text = body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)


def _step_asgi(coro: Any) -> Any:
    import fastapi.routing
    import starlette.concurrency

    async def _direct_run(func, *args, **kwargs):
        return func(*args, **kwargs)

    orig_s = getattr(starlette.concurrency, "run_in_threadpool", None)
    orig_f = getattr(fastapi.routing, "run_in_threadpool", None)
    starlette.concurrency.run_in_threadpool = _direct_run
    fastapi.routing.run_in_threadpool = _direct_run
    try:
        stack = [coro]
        val = None
        while stack:
            top = stack[-1]
            try:
                nxt = top.send(val)
                val = None
                if inspect.isawaitable(nxt):
                    stack.append(nxt)
            except StopIteration as exc:
                stack.pop()
                val = exc.value
        return val
    finally:
        if orig_s is not None:
            starlette.concurrency.run_in_threadpool = orig_s
        if orig_f is not None:
            fastapi.routing.run_in_threadpool = orig_f


class _InProcessASGIClient:
    """Zero-socket in-process ASGI client exercising full FastAPI routing & Pydantic validation."""

    def __init__(self, asgi_app: Any) -> None:
        self.app = asgi_app

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> _Resp:
        body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
        query_bytes = urlencode({k: v for k, v in (params or {}).items() if v is not None}).encode("utf-8")
        headers: List[Tuple[bytes, bytes]] = []
        if body_bytes:
            headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
            headers.append((b"content-type", b"application/json"))

        sent = False
        meta: Dict[str, Any] = {}
        chunks: List[bytes] = []

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg):
            if msg["type"] == "http.response.start":
                meta.update(msg)
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query_bytes,
            "headers": headers,
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 8000),
        }
        _step_asgi(self.app(scope, receive, send))
        return _Resp(meta.get("status", 500), b"".join(chunks))

    def get(self, path: str, *, params: Optional[Dict[str, Any]] = None) -> _Resp:
        return self.request("GET", path, params=params)

    def post(self, path: str, *, json: Optional[Dict[str, Any]] = None) -> _Resp:
        return self.request("POST", path, json_body=json)

    def patch(self, path: str, *, json: Optional[Dict[str, Any]] = None) -> _Resp:
        return self.request("PATCH", path, json_body=json)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestStageD1SOCBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="safari_soc_test_")
        self.db_path = Path(self._tmp.name) / "safari_soc_demo.db"
        self.db = SOCDatabase(db_path=self.db_path)
        self.registry_index_path = REPO_ROOT / "models" / "app" / "registry_index.json"
        self.registry_hash_before = (
            _sha256_file(self.registry_index_path) if self.registry_index_path.is_file() else None
        )
        configure_soc_runtime(
            app_predictor_getter=serving_main.get_or_init_predictor,
            npa_health_getter=serving_main.get_npa_health,
            db=self.db,
        )
        self.client = _InProcessASGIClient(serving_main.app)

    def tearDown(self) -> None:
        configure_soc_runtime(
            app_predictor_getter=serving_main.get_or_init_predictor,
            npa_health_getter=serving_main.get_npa_health,
            db=None,
        )
        self._tmp.cleanup()

    def test_01_and_02_event_and_alert_schemas_across_all_8_scenarios(self) -> None:
        seen_domains = set()
        for item in DEMO_SCENARIO_CATALOG:
            sc = item["scenario_key"]
            resp = self.client.post("/api/v1/soc/demo/replay", json={"scenario_key": sc})
            self.assertEqual(resp.status_code, 200, f"Scenario {sc} failed: {resp.text}")
            body = resp.json()
            ev = body["event"]
            self.assertTrue(ev["demo_mode"])
            self.assertEqual(ev["contract_version"], "safari-soc-v1")
            self.assertIn(ev["event_type"], {e.value for e in EventDomain})
            seen_domains.add(ev["event_type"])
            # Ensure prediction contract is valid and separate per domain
            pred = ev["prediction"]
            self.assertIn("model_id", pred)
            self.assertIn("score_semantics", pred)
            self.assertIn("explainability_status", pred)

            if body["alert"] is not None:
                al = body["alert"]
                self.assertTrue(al["demo_mode"])
                self.assertIn(al["severity"], {s.value for s in AlertSeverity})
                self.assertIn(al["status"], {s.value for s in AlertStatus})
                self.assertTrue(al["policy_id"])
                self.assertTrue(al["policy_label"])

        self.assertEqual(seen_domains, {"APP_TRANSACTION", "NPA_APPLICATION", "SYSTEM_EVENT"})
        self.assertNotIn("ATO_SESSION", seen_domains)
        self.assertNotIn("MULE_NETWORK", seen_domains)

    def test_03_sqlite_persistence_survives_reconnect(self) -> None:
        seed_resp = self.client.post("/api/v1/soc/demo/seed", json={"reset_first": True, "seed": 42})
        self.assertEqual(seed_resp.status_code, 200)
        seeded = seed_resp.json()
        self.assertGreaterEqual(seeded["events_created"], 15)

        # Open a brand-new SQLite connection pointing at the same DB file
        reopened = SOCDatabase(db_path=self.db_path)
        events, total_ev = reopened.list_events(page=1, page_size=100)
        alerts, total_al = reopened.list_alerts(page=1, page_size=100)
        self.assertEqual(total_ev, seeded["events_created"])
        self.assertGreater(total_al, 0)
        self.assertTrue(all(e.demo_mode for e in events))
        self.assertTrue(all(a.demo_mode for a in alerts))

    def test_04_05_06_case_lifecycle_status_transitions_and_notes_persistence(self) -> None:
        rep = self.client.post("/api/v1/soc/demo/replay", json={"scenario_key": "suspicious_app_transfer"})
        self.assertEqual(rep.status_code, 200)
        alert_id = rep.json()["alert"]["alert_id"]

        # Create case
        c_resp = self.client.post(
            "/api/v1/soc/cases",
            json={
                "alert_id": alert_id,
                "assigned_to": "analyst_a1",
                "initial_note": "Opened synthetic triage case.",
                "created_by": "analyst_a1",
            },
        )
        self.assertEqual(c_resp.status_code, 201)
        case_data = c_resp.json()
        case_id = case_data["case_id"]
        self.assertEqual(case_data["status"], "INVESTIGATING")
        self.assertEqual(len(case_data["notes"]), 1)
        self.assertGreaterEqual(len(case_data["status_history"]), 1)

        # Escalate -> Resolve -> False Positive transitions
        for next_status, disp in [
            ("ESCALATED", "HOLD_PAYMENT_TIER2"),
            ("RESOLVED", "BLOCKED_CONFIRMED_SCAM"),
            ("FALSE_POSITIVE", "RECLASSIFIED_LEGITIMATE"),
        ]:
            p_resp = self.client.patch(
                f"/api/v1/soc/cases/{case_id}",
                json={
                    "status": next_status,
                    "assigned_to": "lead_ops",
                    "disposition": disp,
                    "reason": f"Transition to {next_status}",
                    "changed_by": "lead_ops",
                },
            )
            self.assertEqual(p_resp.status_code, 200)
            self.assertEqual(p_resp.json()["status"], next_status)
            self.assertEqual(p_resp.json()["disposition"], disp)

        # Persist note with special HTML characters (stored raw, safely rendered by React)
        xss_like = "<script>alert('test')</script> Verified callback ref #442"
        n_resp = self.client.post(
            f"/api/v1/soc/cases/{case_id}/notes",
            json={"author": "lead_ops", "content": xss_like},
        )
        self.assertEqual(n_resp.status_code, 201)

        detail = self.client.get(f"/api/v1/soc/cases/{case_id}").json()
        self.assertEqual(detail["case"]["status"], "FALSE_POSITIVE")
        self.assertEqual(detail["alert"]["status"], "FALSE_POSITIVE")
        self.assertEqual(len(detail["case"]["notes"]), 2)
        self.assertEqual(detail["case"]["notes"][1]["content"], xss_like)
        self.assertGreaterEqual(len(detail["case"]["status_history"]), 4)

    def test_07_08_09_alert_filtering_search_sorting_and_pagination(self) -> None:
        self.client.post("/api/v1/soc/demo/seed", json={"reset_first": True, "seed": 42})

        # Model + severity filtering
        f_resp = self.client.get("/api/v1/soc/alerts", params={"model": "APP", "severity": "CRITICAL"})
        self.assertEqual(f_resp.status_code, 200)
        f_body = f_resp.json()
        self.assertGreater(f_body["total"], 0)
        for item in f_body["items"]:
            self.assertEqual(item["source_model"], "APP")
            self.assertEqual(item["severity"], "CRITICAL")

        # Search by alert_id
        sample_id = f_body["items"][0]["alert_id"]
        s_resp = self.client.get("/api/v1/soc/alerts", params={"search": sample_id})
        self.assertEqual(s_resp.status_code, 200)
        self.assertEqual(s_resp.json()["total"], 1)
        self.assertEqual(s_resp.json()["items"][0]["alert_id"], sample_id)

        # Pagination + sorting
        p1 = self.client.get("/api/v1/soc/alerts", params={"page": 1, "page_size": 4, "sort_by": "severity", "sort_dir": "desc"}).json()
        p2 = self.client.get("/api/v1/soc/alerts", params={"page": 2, "page_size": 4, "sort_by": "severity", "sort_dir": "desc"}).json()
        self.assertEqual(len(p1["items"]), 4)
        self.assertGreater(p1["total_pages"], 1)
        ids_p1 = {x["alert_id"] for x in p1["items"]}
        ids_p2 = {x["alert_id"] for x in p2["items"]}
        self.assertEqual(ids_p1.intersection(ids_p2), set())

    def test_10_kpi_calculation_consistency(self) -> None:
        self.client.post("/api/v1/soc/demo/seed", json={"reset_first": True, "seed": 42})
        ov = self.client.get("/api/v1/soc/overview").json()
        ev_all = self.client.get("/api/v1/soc/events", params={"page": 1, "page_size": 100}).json()
        al_all = self.client.get("/api/v1/soc/alerts", params={"page": 1, "page_size": 100}).json()
        cs_all = self.client.get("/api/v1/soc/cases", params={"page": 1, "page_size": 100}).json()

        kpis = ov["kpis"]
        self.assertEqual(kpis["total_analyzed_events"], ev_all["total"])
        self.assertEqual(kpis["total_generated_alerts"], al_all["total"])
        self.assertEqual(
            kpis["open_alerts"],
            sum(1 for a in al_all["items"] if a["status"] in ("NEW", "INVESTIGATING", "ESCALATED")),
        )
        self.assertEqual(
            kpis["high_critical_alerts"],
            sum(1 for a in al_all["items"] if a["severity"] in ("CRITICAL", "HIGH")),
        )
        self.assertEqual(
            kpis["active_investigations"],
            sum(1 for c in cs_all["items"] if c["status"] in ("NEW", "INVESTIGATING", "ESCALATED")),
        )
        self.assertEqual(
            kpis["resolved_cases"],
            sum(1 for c in cs_all["items"] if c["status"] in ("RESOLVED", "FALSE_POSITIVE")),
        )
        self.assertEqual(
            sum(x["count"] for x in ov["severity_distribution"]),
            kpis["total_generated_alerts"],
        )
        self.assertEqual(
            sum(x["events"] for x in ov["events_by_model"]),
            kpis["total_analyzed_events"],
        )

    def test_11_and_12_demo_seed_and_isolated_reset(self) -> None:
        self.client.post("/api/v1/soc/demo/seed", json={"reset_first": True, "seed": 42})
        before_reset = self.client.get("/api/v1/soc/overview").json()["kpis"]
        self.assertGreater(before_reset["total_analyzed_events"], 0)

        # Snapshot APP client_1 feedback DB if present to ensure reset never touches it
        app_fb_db = REPO_ROOT / "app_fl" / "sites_data" / "client_1" / "feedback.db"
        fb_hash_before = _sha256_file(app_fb_db) if app_fb_db.is_file() else None

        reset_resp = self.client.post("/api/v1/soc/demo/reset")
        self.assertEqual(reset_resp.status_code, 200)
        self.assertEqual(reset_resp.json()["scope"], "isolated_soc_demo_sqlite_only")

        after_reset = self.client.get("/api/v1/soc/overview").json()["kpis"]
        self.assertEqual(after_reset["total_analyzed_events"], 0)
        self.assertEqual(after_reset["total_generated_alerts"], 0)
        self.assertEqual(after_reset["active_investigations"], 0)

        if fb_hash_before is not None:
            self.assertEqual(_sha256_file(app_fb_db), fb_hash_before)

    def test_13_14_15_16_model_status_app_versions_npa_synthetic_and_ato_mule_unavailable(self) -> None:
        resp = self.client.get("/api/v1/soc/models")
        self.assertEqual(resp.status_code, 200)
        models = {m["model_id"]: m for m in resp.json()["models"]}
        self.assertEqual(set(models.keys()), {"APP", "NPA", "ATO", "MULE"})

        # 14. APP version separation: APP_B_v1 deployed vs APP_FL_v1 registered candidate
        app = models["APP"]
        self.assertEqual(app["deployed_inference_version"], "APP_B_v1")
        self.assertEqual(app["available_fl_candidate"], "APP_FL_v1")
        self.assertFalse(app["fl_candidate_deployed"])
        self.assertTrue(app["serving_ready"])

        # 15. NPA synthetic provenance & non-deployed DP-FL
        npa = models["NPA"]
        self.assertEqual(npa["model_version"], "NPA_REF_LGBM_50")
        self.assertIn("NON_PRIVATE_REFERENCE", npa["provenance"])
        self.assertIn("SYNTHETIC_DEMONSTRATION_ONLY", npa["provenance"])
        self.assertFalse(npa["fl_candidate_deployed"])
        self.assertIn("PENDING", npa["available_fl_candidate"])

        npa_wb = self.client.post(
            "/api/v1/soc/workbench/npa-demo",
            json={
                "preset_id": "npa_high_leverage_elevated",
                "bank_id": "client_3",
                "threshold": 0.50,
                "record_to_soc": True,
                "features": SYNTHETIC_NPA_PRESETS["npa_high_leverage_elevated"]["features"],
            },
        )
        self.assertEqual(npa_wb.status_code, 200)
        npa_body = npa_wb.json()
        self.assertEqual(npa_body["banner"], "SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE")
        self.assertEqual(npa_body["provenance"], "SYNTHETIC_DEMONSTRATION_ONLY")
        self.assertTrue(npa_body["demo_mode"])
        self.assertFalse(npa_body["calibrated"])
        self.assertEqual(npa_body["explainability_status"], "SYNTHETIC_DEMO_DRIVERS_NOT_SHAP")

        # 16. ATO and Mule unavailable / unintegrated states
        for mid in ("ATO", "MULE"):
            self.assertIn(models[mid]["integration_status"], ("OFFLINE_ARTIFACT_ONLY", "PENDING_INTEGRATION"))
            self.assertFalse(models[mid]["serving_ready"])
            self.assertIsNone(models[mid]["last_successful_inference"])

        # Governance panel keeps projected epsilon clearly as projection only
        gov = self.client.get("/api/v1/soc/governance").json()
        self.assertTrue(gov["npa_federation"]["projected_privacy_expenditure_not_spent"]["is_projection_only"])
        self.assertEqual(gov["npa_federation"]["projected_privacy_expenditure_not_spent"]["actual_privacy_spent"], 0.0)
        self.assertEqual(gov["app_federation"]["deployed_inference_version"], "APP_B_v1")
        self.assertFalse(gov["app_federation"]["fl_candidate_deployed"])

    def test_17_app_workbench_live_and_service_failure_isolation(self) -> None:
        # Live APP inference on synthetic payload
        ok_resp = self.client.post(
            "/api/v1/soc/workbench/app",
            json={
                "preset_id": "app_coached_scam_critical",
                "bank_id": "client_2",
                "record_to_soc": True,
                "transaction": SYNTHETIC_APP_PRESETS["app_coached_scam_critical"]["transaction"],
            },
        )
        self.assertEqual(ok_resp.status_code, 200)
        ok_body = ok_resp.json()
        self.assertTrue(ok_body["live_api_invoked"])
        self.assertEqual(ok_body["model_version"], "APP_B_v1")
        self.assertEqual(ok_body["explainability_status"], "RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP")
        self.assertIsNotNone(ok_body["fraud_score"])

        # Simulate APP predictor crash -> isolated cleanly without HTTP 500
        def _broken_predictor():
            raise RuntimeError("Simulated APP predictor crash")

        configure_soc_runtime(app_predictor_getter=_broken_predictor, db=self.db)
        fail_resp = self.client.post(
            "/api/v1/soc/workbench/app",
            json={
                "bank_id": "client_1",
                "record_to_soc": True,
                "transaction": SYNTHETIC_APP_PRESETS["app_normal_retail"]["transaction"],
            },
        )
        self.assertEqual(fail_resp.status_code, 200)
        fail_body = fail_resp.json()
        self.assertFalse(fail_body["live_api_invoked"])
        self.assertEqual(fail_body["service_status"], "SERVICE_DEGRADED")
        self.assertIn("Simulated APP predictor crash", fail_body["error"])
        self.assertIsNotNone(fail_body["recorded_alert_id"])

    def test_18_19_20_no_protected_data_no_privacy_ledger_no_unauthorized_promotion(self) -> None:
        # 18. Verify SOC codebase contains zero references opening protected data files or PHASE_B_TEST
        soc_dir = REPO_ROOT / "serving" / "soc"
        for pyfile in soc_dir.glob("*.py"):
            src = pyfile.read_text(encoding="utf-8")
            self.assertNotIn("X_client_1.joblib", src)
            self.assertNotIn("application_train.csv", src)
            self.assertNotIn("bureau.csv", src)
            self.assertNotIn("load_server_validation_data", src)
            self.assertNotIn("execute_pilot_b_campaign", src)
            self.assertNotIn("NPAClientPrivacyLedger", src)
            self.assertNotIn("/registry/promote", src)
            self.assertNotIn("/registry/rollback", src)

        # 19. Verify protected host ledger root was never created
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            self.assertFalse((Path(local_app_data) / "SAFARI_NPA").exists())

        # 20. Verify registry_index.json was never modified by SOC routes
        if self.registry_hash_before is not None:
            self.assertEqual(_sha256_file(self.registry_index_path), self.registry_hash_before)


if __name__ == "__main__":
    unittest.main()
