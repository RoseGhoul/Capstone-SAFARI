"""SAFARI Recovery Phase R4 — Comprehensive Verification & Feedback Regression Test Suite.

Covers all Section 15 mandatory checks:
  - Three-bank physical SQLite separation (client_1, client_2, client_3)
  - Prediction-first workflow & enforced lifecycle state machine
  - Label secrecy before simulated verification & across all public APIs/logs
  - Fail-closed verifier authorization (HTTP 403 / VerifierAccessDeniedError)
  - Simulated 7-day verification timing, monotonic clock, safe repeated advancement
  - Genuine TP/TN/FP/FN reconstruction from persisted R3 predictions (strict & standard thresholds)
  - Model threshold provenance & unmodified 39-feature APP vector preservation
  - Original label integrity & retrospective exposure / source partition isolation
  - NPA synthetic fixture exclusion (NO_AUTHORIZED_GROUND_TRUTH even after 180-day clock advance)
  - Cross-bank access isolation (BankIsolationViolationError)
  - Atomic transaction rollback & crash-consistent retry
  - Idempotent ingestion, verification, and clock advancement (zero duplicate feedback)
  - Read-only app_fl FeedbackDatabase / HumanFeedbackSubmission / align_and_validate_features compatibility
  - Historical app_fl/sites_data/client_*/feedback.db & 62/62 R0 artifact SHA-256 preservation
  - AgentDS retired (404), SOC intact, zero Kafka dependencies
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import serving.main as serving_main
from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.validation import align_and_validate_features, validate_labels
from serving.npa_router import get_npa_adapter, get_npa_health, init_npa_adapter
from serving.predictor import APPFraudPredictor
from serving.routing import (
    R3RoutingPredictionStore,
    R3StreamRoutingService,
    configure_r3_routing_service,
    get_r3_routing_service,
)
from serving.stream import (
    BANK_IDS,
    MixedEventStreamService,
    PROHIBITED_STREAM_LABEL_KEYS,
    StreamConfig,
    VERIFIER_PRIVILEGED_TOKEN,
    VerifierAccessDeniedError,
    VerifierLabelStore,
    audit_historical_app_fl_feedback,
    configure_stream_service,
    get_stream_service,
)
from serving.verification import (
    BankIsolationViolationError,
    InvalidLifecycleTransitionError,
    R4VerificationPipelineService,
    VerificationLifecycleStatus,
    assert_valid_transition,
    configure_r4_verification_service,
    get_r4_verification_service,
)
from tests.test_r1_agentds_retirement import _Resp, _step_asgi


class _HeaderAwareASGIClient:
    """Zero-socket in-process ASGI client supporting custom headers (e.g., X-Safari-Verifier-Token)."""

    def __init__(self, app: Any) -> None:
        self.app = app

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> _Resp:
        query_str = urlencode(params, doseq=True) if params else ""
        body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
        asgi_headers: List[Tuple[bytes, bytes]] = [(b"host", b"127.0.0.1:8000")]
        if json_body is not None:
            asgi_headers.append((b"content-type", b"application/json"))
            asgi_headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
        if headers:
            for k, v in headers.items():
                asgi_headers.append((k.lower().encode("ascii"), v.encode("ascii")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query_str.encode("ascii"),
            "headers": asgi_headers,
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 8000),
        }
        body_sent = False
        status_code = 500
        chunks: List[bytes] = []

        async def receive() -> Dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg: Dict[str, Any]) -> None:
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = int(msg["status"])
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        _step_asgi(self.app(scope, receive, send))
        return _Resp(status_code, b"".join(chunks))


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


class TestR4VerificationAndFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_stream_svc = get_stream_service()
        cls._orig_r3_svc = get_r3_routing_service()
        cls._orig_r4_svc = get_r4_verification_service()
        cls._orig_predictor = serving_main.predictor

        cls._tmp = tempfile.TemporaryDirectory(prefix="safari_r4_verify_test_")
        cls.tmp_root = Path(cls._tmp.name)

        # Build isolated R2.1 stream -> R3 predictions -> R4 3-bank verification stores
        cls.stream_cfg = StreamConfig(
            seed=42,
            stream_mode="test_origin_r2_1",
            app_count=180,
            npa_contract_fixture_count=45,
            include_negative_controls=True,
            app_to_npa_ratio=(3, 1),
        )
        cls.stream_svc = MixedEventStreamService(stream_dir=cls.tmp_root / "r2_1_stream", config=cls.stream_cfg)
        cls.stream_svc.build_stream(cls.stream_cfg, persist=True)
        configure_stream_service(cls.stream_svc)

        cls.predictor = APPFraudPredictor(model_dir=str(REPO_ROOT / "serving" / "model"))
        serving_main.predictor = cls.predictor
        init_npa_adapter(force_reload=True)

        cls.r3_store = R3RoutingPredictionStore(db_path=cls.tmp_root / "r3_routing_predictions.db")
        cls.r3_svc = R3StreamRoutingService(
            stream_service=cls.stream_svc,
            store=cls.r3_store,
            app_predictor_getter=lambda: cls.predictor,
            npa_health_getter=get_npa_health,
            npa_adapter_getter=get_npa_adapter,
        )
        configure_r3_routing_service(cls.r3_svc)
        cls.r3_svc.process_stream(allow_npa_fixture_inference=True)

        cls.r4_root = cls.tmp_root / "r4_feedback"
        cls.r4_svc = R4VerificationPipelineService(
            r4_root=cls.r4_root,
            stream_service=cls.stream_svc,
            r3_store=cls.r3_store,
            verifier_db_path=cls.stream_svc.verifier_db_path,
        )
        configure_r4_verification_service(cls.r4_svc)
        cls.client = _HeaderAwareASGIClient(serving_main.app)

    @classmethod
    def tearDownClass(cls) -> None:
        configure_stream_service(cls._orig_stream_svc)
        configure_r3_routing_service(cls._orig_r3_svc)
        configure_r4_verification_service(cls._orig_r4_svc)
        serving_main.predictor = cls._orig_predictor
        cls._tmp.cleanup()

    def test_01_three_bank_isolation_state_machine_and_prediction_first_ingestion(self) -> None:
        # Three physically distinct per-bank SQLite databases exist
        for bank_id in BANK_IDS:
            db_path = self.r4_root / bank_id / "bank_verification_feedback.db"
            self.assertTrue(db_path.is_file())

        # Illegal state-machine transitions rejected
        with self.assertRaises(InvalidLifecycleTransitionError):
            assert_valid_transition(
                VerificationLifecycleStatus.AWAITING_VERIFICATION,
                VerificationLifecycleStatus.VERIFIED,
                event_id="EVT_TEST",
            )
        with self.assertRaises(InvalidLifecycleTransitionError):
            assert_valid_transition(
                VerificationLifecycleStatus.NO_AUTHORIZED_GROUND_TRUTH,
                VerificationLifecycleStatus.VERIFIED,
                event_id="EVT_NPA",
            )

        # Prediction-first ingestion via API
        resp = self.client.request("POST", "/api/v1/verification/r4/ingest")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["labels_accessed"])
        self.assertEqual(body["app_newly_recorded_pending"], 180)
        self.assertEqual(body["app_newly_recorded_ineligible"], 1)  # denominator control
        self.assertEqual(body["npa_newly_recorded_no_gt"], 45)

        # Re-ingesting is 100% idempotent (0 new rows!)
        replay = self.client.request("POST", "/api/v1/verification/r4/ingest")
        self.assertEqual(replay.status_code, 200)
        r_body = replay.json()
        self.assertEqual(r_body["app_newly_recorded_pending"], 0)
        self.assertEqual(r_body["npa_newly_recorded_no_gt"], 0)
        self.assertEqual(r_body["app_idempotent_skipped"], 181)
        self.assertEqual(r_body["npa_idempotent_skipped"], 45)

    def test_02_label_secrecy_before_due_time_and_verifier_auth_gate(self) -> None:
        # Ensure ingested
        self.r4_svc.ingest_r3_predictions()

        # Public summary & pending endpoints strictly label-free
        for path in (
            "/api/v1/verification/r4/clock",
            "/api/v1/verification/r4/summary",
            "/api/v1/verification/r4/pending",
            "/api/v1/verification/r4/banks/client_1/summary",
        ):
            r = self.client.request("GET", path)
            self.assertEqual(r.status_code, 200, f"{path} failed")
            keys: Set[str] = set()
            _collect_keys(r.json(), keys)
            self.assertEqual(keys.intersection(PROHIBITED_STREAM_LABEL_KEYS), set(), f"Leak in {path}")

        # Privileged endpoints fail closed with HTTP 403 without valid verifier token
        self.assertEqual(self.client.request("POST", "/api/v1/verification/r4/verify").status_code, 403)
        self.assertEqual(
            self.client.request(
                "POST", "/api/v1/verification/r4/verify", headers={"X-Safari-Verifier-Token": "BAD"}
            ).status_code,
            403,
        )
        self.assertEqual(self.client.request("GET", "/api/v1/verification/r4/results").status_code, 403)
        self.assertEqual(
            self.client.request("GET", "/api/v1/verification/r4/banks/client_1/feedback/export-readiness").status_code,
            403,
        )

        # Before advancing the simulated clock 7 days, calling verify releases ZERO labels (no early release!)
        early_verify = self.client.request(
            "POST",
            "/api/v1/verification/r4/verify",
            headers={"X-Safari-Verifier-Token": VERIFIER_PRIVILEGED_TOKEN},
        )
        self.assertEqual(early_verify.status_code, 200)
        self.assertEqual(early_verify.json()["newly_verified_app_events"], 0)

        # Confirm verified_label is still NULL across all 3 banks
        for b_id in BANK_IDS:
            rows = self.r4_svc.bank_stores[b_id].list_app_events(include_labels=True)
            self.assertTrue(all(r["verified_label"] is None for r in rows))

    def test_03_clock_advancement_crash_rollback_delayed_verification_and_outcomes(self) -> None:
        self.r4_svc.ingest_r3_predictions()

        # Backwards clock jump rejected
        with self.assertRaises(ValueError):
            self.r4_svc.clock.advance_to("2026-10-01T00:00:00Z")

        # Advance simulated clock by 8 days (past 7-day APP verification delay for all 180 events)
        adv = self.client.request(
            "POST",
            "/api/v1/verification/r4/clock/advance",
            json_body={"days": 8, "note": "Advance past 7-day simulated APP confirmation delay"},
        )
        self.assertEqual(adv.status_code, 200)
        self.assertEqual(adv.json()["total_newly_marked_due"], 180)
        self.assertEqual(adv.json()["npa_fixtures_verified"], 0)

        # Safe repeated zero-delta clock advance does not break state
        adv_again = self.client.request(
            "POST",
            "/api/v1/verification/r4/clock/advance",
            json_body={"days": 0},
        )
        self.assertEqual(adv_again.status_code, 200)
        self.assertEqual(adv_again.json()["total_newly_marked_due"], 0)

        # Crash-consistency rollback test: fail mid-transaction on first due event -> stays VERIFICATION_DUE!
        first_due_c1 = self.r4_svc.bank_stores["client_1"].list_due_app_events()[0]

        def _boom(eid: str) -> None:
            if eid == first_due_c1["event_id"]:
                raise RuntimeError("Simulated crash before commit")

        with self.assertRaises(RuntimeError):
            self.r4_svc.verify_due_events(
                verifier_token=VERIFIER_PRIVILEGED_TOKEN,
                bank_id="client_1",
                fail_before_commit_hook=_boom,
            )
        # Rolled back cleanly: record is STILL VERIFICATION_DUE with verified_label=None!
        c1_after_crash = {
            r["event_id"]: r for r in self.r4_svc.bank_stores["client_1"].list_app_events(include_labels=True)
        }[first_due_c1["event_id"]]
        self.assertEqual(c1_after_crash["lifecycle_status"], VerificationLifecycleStatus.VERIFICATION_DUE.value)
        self.assertIsNone(c1_after_crash["verified_label"])

        # Retry succeeds cleanly for ALL 3 banks
        v_resp = self.client.request(
            "POST",
            "/api/v1/verification/r4/verify",
            headers={"X-Safari-Verifier-Token": VERIFIER_PRIVILEGED_TOKEN},
        )
        self.assertEqual(v_resp.status_code, 200)
        v_body = v_resp.json()
        self.assertEqual(v_body["newly_verified_app_events"], 180)
        self.assertEqual(v_body["newly_marked_feedback_candidates"], 180)
        self.assertEqual(v_body["npa_verified_events"], 0)
        self.assertFalse(v_body["fl_training_triggered"])

        # Replaying verification is 100% idempotent (0 newly verified, 0 duplicate rows!)
        v_replay = self.client.request(
            "POST",
            "/api/v1/verification/r4/verify",
            headers={"X-Safari-Verifier-Token": VERIFIER_PRIVILEGED_TOKEN},
        )
        self.assertEqual(v_replay.status_code, 200)
        self.assertEqual(v_replay.json()["newly_verified_app_events"], 0)

        # Verify genuine APP TP/TN/FP/FN reconstruction matches isolated VerifierLabelStore + persisted thresholds
        res = self.client.request(
            "GET",
            "/api/v1/verification/r4/results",
            headers={"X-Safari-Verifier-Token": VERIFIER_PRIVILEGED_TOKEN},
        )
        self.assertEqual(res.status_code, 200)
        report = res.json()
        strict = report["APP_overall_strict_01_fpr"]
        std = report["APP_overall_standard_10_fpr"]
        self.assertEqual(strict["verified_count"], 180)
        self.assertEqual(strict["tp"] + strict["tn"] + strict["fp"] + strict["fn"], 180)
        self.assertGreater(strict["fn"], 0)  # genuine FNs reconstructed from persisted predictions
        self.assertGreater(std["fp"], 0)     # genuine FP reconstructed at standard threshold
        self.assertEqual(report["NPA"]["status"], "NO_AUTHORIZED_GROUND_TRUTH")
        self.assertEqual(report["NPA"]["verified_events"], 0)
        self.assertEqual(report["cross_task_combined_metrics"], "FORBIDDEN_SEPARATE_TASK_SEMANTICS")

        # Verify original label integrity & exact unmodified 39-feature preservation against VerifierLabelStore
        v_store = VerifierLabelStore(self.stream_svc.verifier_db_path)
        for b_id in BANK_IDS:
            for row in self.r4_svc.bank_stores[b_id].list_app_events(include_labels=True):
                if row["lifecycle_status"] == VerificationLifecycleStatus.FEEDBACK_CANDIDATE.value:
                    lbl = v_store.get_label_by_source_ref(
                        row["source_record_reference"], access_token=VERIFIER_PRIVILEGED_TOKEN
                    )
                    assert lbl is not None
                    self.assertEqual(row["verified_label"], lbl.ground_truth_label)
                    self.assertEqual(len(row["features"]), 39)
                    self.assertEqual(row["threshold_strict"], 0.998786)
                    self.assertEqual(row["threshold_standard"], 0.001162)

    def test_04_npa_exclusion_even_after_180_days_and_cross_bank_isolation(self) -> None:
        self.r4_svc.ingest_r3_predictions()
        # Advance clock an additional 180 days (well past simulated 90-day NPA maturity!)
        self.r4_svc.advance_clock_and_refresh_due(days=180, note="Verify NPA synthetic fixtures NEVER verify")

        for b_id in BANK_IDS:
            npa_rows = self.r4_svc.bank_stores[b_id].list_npa_events()
            self.assertGreater(len(npa_rows), 0)
            for nr in npa_rows:
                self.assertEqual(nr["lifecycle_status"], VerificationLifecycleStatus.NO_AUTHORIZED_GROUND_TRUTH.value)
                self.assertIsNone(nr["verified_label"])
                self.assertIsNone(nr["classification_outcome"])
                self.assertFalse(nr["feedback_training_eligible"])

            # DB-level CHECK constraint rejects writing any non-null verified_label or eligible=1 on bank_npa_events
            conn = sqlite3.connect(str(self.r4_svc.bank_stores[b_id].db_path))
            try:
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute("UPDATE bank_npa_events SET verified_label = 1")
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute("UPDATE bank_npa_events SET feedback_training_eligible = 1")
            finally:
                conn.close()

        # Cross-bank isolation checks
        c1_svc = self.r4_svc.get_bank_service("client_1")
        with self.assertRaises(BankIsolationViolationError):
            c1_svc.list_app_events_label_free(target_bank_id="client_2")
        with self.assertRaises(BankIsolationViolationError):
            c1_svc.list_verified_app_results(verifier_token=VERIFIER_PRIVILEGED_TOKEN, target_bank_id="client_3")
        with self.assertRaises(BankIsolationViolationError):
            c1_svc.export_readonly_app_fl_feedback(verifier_token=VERIFIER_PRIVILEGED_TOKEN, target_bank_id="client_2")

        # Bank store refuses inserting another bank's record
        with self.assertRaises(BankIsolationViolationError):
            self.r4_svc.bank_stores["client_1"].record_app_prediction_idempotent(
                {"event_id": "EVT_CROSS", "simulated_bank_id": "client_2"},
                simulated_clock_utc=self.r4_svc.clock.current_time_iso(),
                initial_post_record_status=VerificationLifecycleStatus.AWAITING_VERIFICATION,
            )

    def test_05_readonly_app_fl_feedback_loader_compatibility_and_preservation(self) -> None:
        self.r4_svc.ingest_r3_predictions()
        self.r4_svc.advance_clock_and_refresh_due(days=8)
        self.r4_svc.verify_due_events(verifier_token=VERIFIER_PRIVILEGED_TOKEN)

        total_exported = 0
        for b_id in BANK_IDS:
            # Verify via privileged API endpoint
            api_res = self.client.request(
                "GET",
                f"/api/v1/verification/r4/banks/{b_id}/feedback/export-readiness",
                headers={"X-Safari-Verifier-Token": VERIFIER_PRIVILEGED_TOKEN},
            )
            self.assertEqual(api_res.status_code, 200)
            meta_api = api_res.json()
            self.assertTrue(meta_api["readonly_export"])
            self.assertFalse(meta_api["historical_feedback_db_modified"])
            self.assertFalse(meta_api["marked_consumed_by_fl"])
            self.assertTrue(meta_api["app_fl_validation_passed"])
            self.assertEqual(meta_api["npa_rows_included"], 0)
            self.assertEqual(meta_api["reserved_val_or_eval_rows_included"], 0)

            # Full round-trip test into an isolated temporary FeedbackDatabase (NEVER historical sites_data!)
            subs, df_exp, meta = self.r4_svc.export_readonly_app_fl_feedback(
                b_id, verifier_token=VERIFIER_PRIVILEGED_TOKEN
            )
            total_exported += len(subs)
            self.assertGreater(len(subs), 0)
            X_aligned = align_and_validate_features(df_exp)
            y_valid = validate_labels(df_exp["app_fraud_label"])
            self.assertEqual(len(X_aligned), len(subs))
            self.assertEqual(len(y_valid), len(subs))

            tmp_fb_db = FeedbackDatabase(site_id=b_id, db_path=str(self.tmp_root / f"tmp_fl_compat_{b_id}.db"))
            tmp_fb_db.add_reviews_batch(subs)
            df_loaded = tmp_fb_db.export_labelled_dataframe(only_untrained=True)
            self.assertEqual(len(df_loaded), len(subs))
            # Both correct (TP/TN) and positive/negative labels preserved
            self.assertGreater(int((df_loaded["app_fraud_label"] == 1).sum()), 0)
            self.assertGreater(int((df_loaded["app_fraud_label"] == 0).sum()), 0)

        self.assertEqual(total_exported, 180)

        # Historical APP FL DBs untouched (391 total, 361 consumed, max step 550)
        fl_audit = audit_historical_app_fl_feedback()
        self.assertEqual(fl_audit["total_reviewed_rows"], 391)
        self.assertEqual(fl_audit["total_historically_consumed_fl_rows"], 361)
        self.assertEqual(fl_audit["max_consumed_step"], 550)

        # All 62 non-research R0 original model & registry artifacts unchanged
        r0 = json.loads(
            (REPO_ROOT / "docs" / "SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json").read_text(encoding="utf-8")
        )
        for entry in r0["critical_models_and_registries_sha256"]:
            rel = entry["path"]
            if rel.startswith("models/research/"):
                continue
            self.assertEqual(_sha256_file(REPO_ROOT / rel), entry["sha256"], f"Modified artifact: {rel}")

        # AgentDS retired (404), SOC intact, zero Kafka
        self.assertEqual(self.client.request("GET", "/api/v1/soc/research/phase4/summary").status_code, 404)
        self.assertEqual(self.client.request("GET", "/api/v1/soc/overview").status_code, 200)
        self.assertNotIn("kafka", sys.modules)
        self.assertNotIn("confluent_kafka", sys.modules)


if __name__ == "__main__":
    unittest.main()
