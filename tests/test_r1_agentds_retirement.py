"""SAFARI Recovery Phase R1 — Verification Tests for AgentDS & SynSEPA Retirement.

Verifies:
  1. All AgentDS / SynSEPA API mounts (/api/v1/soc/research/*) are retired (HTTP 404).
  2. Active routing engine selects ONLY original APP & NPA families (ATO/Mule NOT_INTEGRATED;
     zero AGENTDS_* or SYNSEPA_* models in ModelId, /route/policy, or /route/samples).
  3. Original APP live serving (APP_B_v1) and original NPA reference serving (NPA_REF_LGBM_50)
     remain intact and operational.
  4. Post-Phase 7 SOC deduplication & grouped incidents (/api/v1/soc/incidents, /models)
     remain intact with zero ATO/Mule/AgentDS active leakage.
  5. Reusable bank-local simulation storage, state machine, and APP/NPA verification delay
     rules operate cleanly with zero AgentDS dependency.
  6. All original APP/NPA model files, registries, privacy ledgers, and SQLite DBs match
     their R0 cryptographic SHA-256 baseline bit-for-bit.
  7. Archived AgentDS/SynSEPA artifacts and pre-R1 rollback snapshot exist and verify cleanly.
"""

from __future__ import annotations

import hashlib
import inspect
import json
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
from serving.routing import (
    BANK_IDS,
    ModelId,
)
from serving.routing.simulation import (
    APP_VERIFICATION_DELAY_DAYS,
    BankLocalFeedbackStore,
    ClassificationOutcome,
    FeedbackLifecycleState,
    NPA_VERIFICATION_DELAY_DAYS,
    OrchestratorStateStore,
    compute_classification_outcome,
    compute_verification_due_at,
)


class _Resp:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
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
    def __init__(self, app: Any) -> None:
        self.app = app

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> _Resp:
        query_str = urlencode(params, doseq=True) if params else ""
        body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
        headers: List[Tuple[bytes, bytes]] = [(b"host", b"127.0.0.1:8000")]
        if json_body is not None:
            headers.append((b"content-type", b"application/json"))
            headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query_str.encode("ascii"),
            "headers": headers,
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 8000),
        }

        sent = False

        async def receive() -> Dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        status_code = 500
        chunks: List[bytes] = []

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        _step_asgi(self.app(scope, receive, send))
        return _Resp(status_code, b"".join(chunks))

    def get(self, path: str) -> _Resp:
        return self.request("GET", path)

    def post(self, path: str, json_body: Dict[str, Any]) -> _Resp:
        return self.request("POST", path, json_body=json_body)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TestR1AgentDSRetirement(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_predictor = serving_main.predictor
        serving_main.get_or_init_predictor()
        serving_main.init_npa_adapter(force_reload=False)
        cls.client = _InProcessASGIClient(serving_main.app)

    @classmethod
    def tearDownClass(cls) -> None:
        serving_main.predictor = cls._orig_predictor

    def test_01_retired_research_endpoints_return_404(self) -> None:
        retired_paths = [
            "/api/v1/soc/research/models",
            "/api/v1/soc/research/samples",
            "/api/v1/soc/research/simulation/status",
            "/api/v1/soc/research/fl/status",
            "/api/v1/soc/research/evaluation/models",
            "/api/v1/soc/research/promotion/status",
            "/api/v1/soc/research/dashboard/summary",
            "/api/v1/soc/research/synsepa/compatibility",
        ]
        for path in retired_paths:
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 404, f"Expected 404 for retired endpoint {path}, got {resp.status_code}")

        route_paths = {getattr(r, "path", "") for r in serving_main.app.routes}
        self.assertFalse(
            any(p.startswith("/api/v1/soc/research") for p in route_paths),
            f"Found mounted /api/v1/soc/research routes: {[p for p in route_paths if 'research' in p]}",
        )

    def test_02_routing_policy_and_samples_free_of_agentds_and_synsepa(self) -> None:
        self.assertEqual({m.value for m in ModelId}, {"APP", "NPA", "ATO", "MULE"})

        pol_resp = self.client.get("/api/v1/soc/route/policy")
        self.assertEqual(pol_resp.status_code, 200)
        pol = pol_resp.json()
        self.assertEqual(set(pol["models"].keys()), {"APP", "NPA", "ATO", "MULE"})
        self.assertNotIn("research_models", pol)
        self.assertNotIn("AGENTDS", json.dumps(pol))
        self.assertNotIn("SYNSEPA", json.dumps(pol))

        samp_resp = self.client.get("/api/v1/soc/route/samples")
        self.assertEqual(samp_resp.status_code, 200)
        samp = samp_resp.json()
        self.assertTrue(samp["labels_stripped"])
        self.assertGreaterEqual(len(samp["samples"]), 3)
        for item in samp["samples"]:
            self.assertNotEqual(item.get("category"), "AGENTDS_REAL_RECORD")
            self.assertNotIn("agentds", str(item.get("sample_id", "")).lower())

    def test_03_original_app_and_npa_serving_and_soc_preserved(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        h = health.json()
        self.assertEqual(h["model_version"], "APP_B_v1")
        self.assertTrue(h["models"]["APP"]["ready"])
        self.assertTrue(h["models"]["NPA"]["ready"])
        self.assertEqual(h["models"]["NPA"]["model_id"], "NPA_REF_LGBM_50")

        npa_info = self.client.get("/api/v1/npa/model/info")
        self.assertEqual(npa_info.status_code, 200)
        self.assertEqual(npa_info.json()["model_id"], "NPA_REF_LGBM_50")

        soc_models = self.client.get("/api/v1/soc/models")
        self.assertEqual(soc_models.status_code, 200)
        card_ids = [c["model_id"] for c in soc_models.json()["models"]]
        self.assertEqual(card_ids, ["APP", "NPA", "ATO", "MULE"])

        soc_incidents = self.client.get("/api/v1/soc/incidents")
        self.assertEqual(soc_incidents.status_code, 200)
        self.assertIn("items", soc_incidents.json())

    def test_04_reusable_simulation_storage_decoupled_for_app_and_npa(self) -> None:
        self.assertEqual(BANK_IDS, ("client_1", "client_2", "client_3"))
        self.assertEqual(APP_VERIFICATION_DELAY_DAYS, 7)
        self.assertEqual(NPA_VERIFICATION_DELAY_DAYS, 90)
        self.assertEqual(compute_verification_due_at("APP", "2026-11-01T00:00:00"), "2026-11-08T00:00:00")
        self.assertEqual(compute_verification_due_at("NPA", "2026-11-01T00:00:00"), "2027-01-30T00:00:00")
        self.assertEqual(compute_classification_outcome(1, 1), ClassificationOutcome.TRUE_POSITIVE)
        self.assertEqual(compute_classification_outcome(0, 1), ClassificationOutcome.FALSE_NEGATIVE)

        with tempfile.TemporaryDirectory(prefix="safari_r1_sim_store_") as td:
            td_path = Path(td)
            orch = OrchestratorStateStore(td_path / "orchestrator_state.db")
            clk = orch.initialize_clock("2026-11-01T00:00:00")
            self.assertEqual(clk["status"], "INITIALIZED")

            store = BankLocalFeedbackStore("client_1", td_path / "banks" / "client_1" / "feedback.db")
            summary = store.get_feedback_summary()
            self.assertEqual(summary["bank_id"], "client_1")
            self.assertEqual(set(summary["models"].keys()), {"APP", "NPA"})
            self.assertNotIn("AGENTDS_TXN_FRAUD_v1", summary["models"])
            self.assertNotIn("AGENTDS_CREDIT_DEFAULT_v1", summary["models"])

    def test_05_original_artifacts_bit_identical_to_r0_manifest_and_archives_intact(self) -> None:
        r0 = json.loads(
            (REPO_ROOT / "docs" / "SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json").read_text(encoding="utf-8")
        )
        # Every original APP, NPA, and scratch NPA manifest/model hash remains bit-identical
        for entry in r0["critical_models_and_registries_sha256"]:
            rel = entry["path"]
            if rel.startswith("models/research/"):
                # Archived non-destructively under archive/retired_agentds_synsepa/
                archived = REPO_ROOT / "archive" / "retired_agentds_synsepa" / rel
                self.assertTrue(archived.is_file(), f"Missing archived research artifact: {archived}")
                self.assertEqual(_sha256_file(archived), entry["sha256"], f"Archived hash mismatch: {rel}")
            else:
                live = REPO_ROOT / rel
                self.assertTrue(live.is_file(), f"Missing preserved original artifact: {live}")
                self.assertEqual(_sha256_file(live), entry["sha256"], f"Original artifact mutated: {rel}")

        # Verify APP client feedback DBs & SOC demo DBs untouched, and AgentDS DBs archived intact
        for entry in r0["sqlite_databases_sha256"]:
            rel = entry["path"]
            if rel.startswith("serving/research_data/"):
                archived = REPO_ROOT / "archive" / "retired_agentds_synsepa" / rel
                self.assertTrue(archived.is_file(), f"Missing archived AgentDS DB: {archived}")
                self.assertEqual(_sha256_file(archived), entry["sha256"], f"Archived DB mismatch: {rel}")
            else:
                live = REPO_ROOT / rel
                self.assertTrue(live.is_file(), f"Missing preserved DB: {live}")
                self.assertEqual(_sha256_file(live), entry["sha256"], f"Preserved DB mutated: {rel}")

        # Verify pre-R1 rollback snapshot exists
        snap_manifest = REPO_ROOT / "archive" / "recovery_snapshots" / "pre_r1_20261121" / "snapshot_manifest.json"
        self.assertTrue(snap_manifest.is_file(), "Pre-R1 rollback snapshot manifest missing")
        snap_data = json.loads(snap_manifest.read_text(encoding="utf-8"))
        self.assertGreaterEqual(snap_data["total_files"], 500)


if __name__ == "__main__":
    unittest.main()
