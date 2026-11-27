"""SAFARI Recovery Phase R2 — Comprehensive Tests for the Mixed APP/NPA Banking Event Stream.

Verifies all 15 Section 9 requirements:
  1. Original APP models & registries unchanged (SHA-256 parity vs R0).
  2. Original NPA reference model unchanged (SHA-256 parity vs R0).
  3. Every genuine APP record satisfies the original 39-feature contract (0 nulls, 0 invented defaults).
  4. Every permitted NPA contract fixture satisfies the original 35-feature contract (0 fake labels).
  5. Mixed-stream ordering is 100% deterministic for a given seed.
  6. Replaying/rebuilding preserves immutable source_record_reference identity & blocks duplicates.
  7. APP and NPA feature dicts are never mixed and zero customer links are fabricated.
  8. Ground-truth labels are strictly inaccessible from all /api/v1/stream/* APIs & envelopes,
     and VerifierLabelStore enforces privileged token access.
  9. Original timestamps / PaySim steps are preserved separately from simulated_arrival_time.
 10. All 7 negative-control fixtures are explicitly classified and carry zero fake predictions/labels.
 11. Previously consumed APP FL feedback records cannot be silently reassigned as new feedback.
 12. Historical evaluation records (step > 650) retain PREVIOUSLY_INSPECTED_EVALUATION provenance.
 13. Home Credit NPA dataset-use restrictions fail closed when authorization is unconfirmed.
 14. AgentDS / SynSEPA endpoints remain retired (HTTP 404).
 15. Stream API endpoints (/config, /summary, /preview, /events, /events/{id}, /provenance)
     operate cleanly alongside unchanged APP/NPA/SOC/Routing endpoints.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Set

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import serving.main as serving_main
from serving.stream import (
    APP_FEATURE_SCHEMA_VERSION,
    EventDomain,
    MixedEventStreamService,
    NPADatasetAuthorizationError,
    NPAStreamAdapter,
    NPA_FEATURE_SCHEMA_VERSION,
    PROHIBITED_STREAM_LABEL_KEYS,
    PartitionRole,
    StreamConfig,
    UnifiedEventEnvelope,
    VERIFIER_PRIVILEGED_TOKEN,
    VerificationStatus,
    VerifierAccessDeniedError,
    VerifierLabelStore,
    audit_historical_app_fl_feedback,
    classify_app_record_partition,
    configure_stream_service,
    get_npa_dataset_authorization_status,
    get_stream_service,
    load_app_feature_contract,
    load_npa_feature_contract,
    validate_app_features,
    validate_npa_features,
)
from tests.test_r1_agentds_retirement import _InProcessASGIClient


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_all_keys(obj: Any, out: Set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            _collect_all_keys(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_all_keys(item, out)


class TestR2MixedEventStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_predictor = serving_main.predictor
        cls._orig_stream_svc = get_stream_service()
        cls._tmp = tempfile.TemporaryDirectory(prefix="safari_r2_stream_test_")
        cls.tmp_stream_dir = Path(cls._tmp.name) / "r2_stream"

        cls.cfg = StreamConfig(
            seed=42,
            stream_mode="legacy_post_baseline_r2",
            app_count=30,
            app_step_min=551,
            app_step_max=600,
            include_historical_eval_sample=True,
            historical_eval_count=6,
            include_npa_real_records=False,
            npa_contract_fixture_count=12,
            include_negative_controls=True,
            app_to_npa_ratio=(3, 1),
        )
        cls.service = MixedEventStreamService(stream_dir=cls.tmp_stream_dir, config=cls.cfg)
        cls.manifest = cls.service.build_stream(cls.cfg, persist=True)
        configure_stream_service(cls.service)
        cls.client = _InProcessASGIClient(serving_main.app)

    @classmethod
    def tearDownClass(cls) -> None:
        configure_stream_service(cls._orig_stream_svc)
        serving_main.predictor = cls._orig_predictor
        cls._tmp.cleanup()

    # Checks 1 & 2: Original APP and NPA model artifacts unchanged vs R0 manifest
    def test_01_02_original_app_and_npa_artifacts_unchanged(self) -> None:
        r0 = json.loads(
            (REPO_ROOT / "docs" / "SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json").read_text(encoding="utf-8")
        )
        for entry in r0["critical_models_and_registries_sha256"]:
            rel = entry["path"]
            if rel.startswith("models/research/"):
                continue
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing original artifact: {rel}")
            self.assertEqual(_sha256_file(p), entry["sha256"], f"Original artifact modified: {rel}")

    # Checks 3 & 4: APP 39-feature and permitted NPA 35-feature contracts strictly satisfied
    def test_03_04_app_39_and_npa_35_feature_contracts_strictly_satisfied(self) -> None:
        app_contract = load_app_feature_contract()
        npa_contract = load_npa_feature_contract()
        self.assertEqual(app_contract["feature_count"], 39)
        self.assertEqual(npa_contract["feature_count"], 35)

        res = self.service.list_events(page=1, page_size=100, include_negative_controls=False)
        events = res["items"]
        self.assertEqual(len(events), 30 + 6 + 12)

        app_events = [e for e in events if e.event_domain == EventDomain.PAYMENT_TRANSACTION]
        npa_events = [e for e in events if e.event_domain == EventDomain.CREDIT_RISK_APPLICATION]
        self.assertEqual(len(app_events), 36)
        self.assertEqual(len(npa_events), 12)

        expected_app_keys = set(app_contract["features"])
        expected_npa_keys = set(npa_contract["features"])

        import pandas as pd
        from app_fl.client.validation import align_and_validate_features

        for ev in app_events:
            self.assertEqual(ev.feature_schema_version, APP_FEATURE_SCHEMA_VERSION)
            self.assertEqual(set(ev.features.keys()), expected_app_keys)
            self.assertFalse(any(v is None for v in ev.features.values()))
            st, errs = validate_app_features(ev.features)
            self.assertEqual(st, "VALID_COMPLETE", f"{ev.event_id} failed APP validation: {errs}")
            # Must validate directly against the authoritative original APP LightGBM 39-feature contract
            aligned = align_and_validate_features(pd.DataFrame([ev.features]))
            self.assertEqual(list(aligned.columns), app_contract["features"])
            self.assertEqual(int(aligned.isna().sum().sum()), 0)
            self.assertFalse(ev.data_provenance.is_synthetic_fixture)

        for ev in npa_events:
            self.assertEqual(ev.feature_schema_version, NPA_FEATURE_SCHEMA_VERSION)
            self.assertEqual(set(ev.features.keys()), expected_npa_keys)
            self.assertFalse(any(v is None for v in ev.features.values()))
            st, errs = validate_npa_features(ev.features)
            self.assertEqual(st, "VALID_COMPLETE", f"{ev.event_id} failed NPA validation: {errs}")
            self.assertTrue(ev.data_provenance.is_synthetic_fixture)
            self.assertEqual(ev.partition_role, PartitionRole.SYNTHETIC_CONTRACT_FIXTURE)
            self.assertEqual(ev.verification_status, VerificationStatus.NOT_APPLICABLE_CONTRACT_FIXTURE)

    # Checks 5 & 6: Deterministic interleaving & replay source-identity preservation
    def test_05_06_deterministic_ordering_and_source_identity_preservation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="safari_r2_det_") as td:
            svc_a = MixedEventStreamService(stream_dir=Path(td) / "a", config=self.cfg)
            m_a = svc_a.build_stream(self.cfg, persist=True)
            svc_b = MixedEventStreamService(stream_dir=Path(td) / "b", config=self.cfg)
            m_b = svc_b.build_stream(self.cfg, persist=True)

            self.assertEqual(m_a["stream_order_sha256"], m_b["stream_order_sha256"])
            self.assertEqual(m_a["stream_id"], m_b["stream_id"])

            ev_a = svc_a.list_events(page=1, page_size=100)["items"]
            ev_b = svc_b.list_events(page=1, page_size=100)["items"]
            self.assertEqual(
                [(e.sequence_index, e.event_id, e.source_record_reference) for e in ev_a],
                [(e.sequence_index, e.event_id, e.source_record_reference) for e in ev_b],
            )
            # Zero duplicate source_record_reference in stream
            refs = [e.source_record_reference for e in ev_a]
            self.assertEqual(len(refs), len(set(refs)))

            # Verify stream genuinely interleaves APP and NPA rather than concatenating blocks
            first_12_domains = [e.event_domain for e in ev_a[:12]]
            self.assertIn(EventDomain.PAYMENT_TRANSACTION, first_12_domains)
            self.assertIn(EventDomain.CREDIT_RISK_APPLICATION, first_12_domains)

            # Different seed produces different deterministic selection
            cfg_alt = self.cfg.model_copy(update={"seed": 99})
            svc_c = MixedEventStreamService(stream_dir=Path(td) / "c", config=cfg_alt)
            m_c = svc_c.build_stream(cfg_alt, persist=False)
            self.assertNotEqual(m_a["stream_order_sha256"], m_c["stream_order_sha256"])

    # Check 7: APP and NPA features are never mixed & zero fabricated customer links
    def test_07_app_and_npa_features_never_mixed_and_no_fabricated_links(self) -> None:
        app_keys = set(load_app_feature_contract()["features"])
        npa_keys = set(load_npa_feature_contract()["features"])
        self.assertTrue(app_keys.isdisjoint(npa_keys))

        events = self.service.list_events(page=1, page_size=100, include_negative_controls=False)["items"]
        app_refs = set()
        npa_refs = set()
        for ev in events:
            if ev.event_domain == EventDomain.PAYMENT_TRANSACTION:
                self.assertTrue(set(ev.features.keys()).isdisjoint(npa_keys))
                app_refs.add(ev.source_record_reference)
            elif ev.event_domain == EventDomain.CREDIT_RISK_APPLICATION:
                self.assertTrue(set(ev.features.keys()).isdisjoint(app_keys))
                npa_refs.add(ev.source_record_reference)
            self.assertNotIn("linked_customer_id", ev.features)
            self.assertNotIn("linked_npa_event_id", ev.extra_fields)
            self.assertNotIn("linked_app_event_id", ev.extra_fields)
        self.assertTrue(app_refs.isdisjoint(npa_refs))

    # Check 8: Label isolation across APIs, envelopes, and privileged VerifierLabelStore
    def test_08_label_isolation_in_apis_envelopes_and_verifier_store(self) -> None:
        # 1. Public API endpoints never leak prohibited label keys
        api_calls = [
            ("/api/v1/stream/config", None),
            ("/api/v1/stream/summary", None),
            ("/api/v1/stream/preview", {"limit": 25}),
            ("/api/v1/stream/events", {"page": 1, "page_size": 100}),
        ]
        first_event_id = None
        first_app_ref = None
        for path, params in api_calls:
            resp = self.client.request("GET", path, params=params)
            self.assertEqual(resp.status_code, 200, f"GET {path} failed: {resp.text}")
            body = resp.json()
            all_keys: Set[str] = set()
            _collect_all_keys(body, all_keys)
            leaked = all_keys.intersection(PROHIBITED_STREAM_LABEL_KEYS)
            self.assertEqual(leaked, set(), f"Label key(s) leaked in {path}: {leaked}")
            if path == "/api/v1/stream/events":
                for item in body["items"]:
                    if item["source_namespace"] == "paysim_app_original":
                        first_event_id = item["event_id"]
                        first_app_ref = item["source_record_reference"]
                        break

        self.assertIsNotNone(first_event_id)
        for detail_path in (f"/api/v1/stream/events/{first_event_id}", f"/api/v1/stream/events/{first_event_id}/provenance"):
            r = self.client.get(detail_path)
            self.assertEqual(r.status_code, 200)
            keys: Set[str] = set()
            _collect_all_keys(r.json(), keys)
            self.assertEqual(keys.intersection(PROHIBITED_STREAM_LABEL_KEYS), set())

        # 2. Envelope validator blocks injected label keys
        base_ev = self.service.get_event(first_event_id).model_dump()
        base_ev["features"]["app_fraud_label"] = 1
        with self.assertRaises(ValueError):
            UnifiedEventEnvelope(**base_ev)

        # 3. VerifierLabelStore blocks unauthorized access & retrieves exact APP label with privileged token
        store = VerifierLabelStore(self.service.verifier_db_path)
        with self.assertRaises(VerifierAccessDeniedError):
            store.get_label_by_source_ref(first_app_ref, access_token="INVALID_PUBLIC_CALLER")

        rec = store.get_label_by_source_ref(first_app_ref, access_token=VERIFIER_PRIVILEGED_TOKEN)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.model_family, "APP")
        self.assertEqual(rec.target_name, "app_fraud_label")
        self.assertIn(rec.ground_truth_label, (0, 1))
        self.assertIn("isFraud", rec.aux_target_components)
        self.assertIn("app_fraud_suspected", rec.aux_target_components)

        # 4. Synthetic NPA contract fixtures & negative controls have ZERO rows in VerifierLabelStore
        counts = store.get_non_sensitive_counts()
        self.assertEqual(counts["total_ground_truth_records"], 36)  # 30 post-baseline + 6 historical eval APP only!
        self.assertNotIn("NPA", counts["by_model_family"])

    # Check 9: Original timestamps/steps preserved separately from simulated_arrival_time
    def test_09_original_timestamps_and_steps_preserved(self) -> None:
        events = self.service.list_events(page=1, page_size=100, include_negative_controls=False)["items"]
        prev_arrival = ""
        for ev in events:
            self.assertGreater(ev.simulated_arrival_time, prev_arrival)
            prev_arrival = ev.simulated_arrival_time
            if ev.event_domain == EventDomain.PAYMENT_TRANSACTION:
                self.assertIsInstance(ev.original_event_time_or_step, int)
                if ev.partition_role == PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION:
                    self.assertGreater(ev.original_event_time_or_step, 650)
                else:
                    self.assertGreaterEqual(ev.original_event_time_or_step, 551)
                    self.assertLessEqual(ev.original_event_time_or_step, 600)
            elif ev.event_domain == EventDomain.CREDIT_RISK_APPLICATION:
                self.assertEqual(ev.original_event_time_or_step, "STATIC_ORIGINATION_SNAPSHOT")

    # Check 10: All 7 negative controls explicitly marked incomplete/invalid with zero fake labels
    def test_10_negative_controls_explicitly_classified_and_label_free(self) -> None:
        events = self.service.list_events(
            page=1,
            page_size=100,
            partition_role=PartitionRole.NEGATIVE_CONTROL_FIXTURE.value,
        )["items"]
        self.assertEqual(len(events), 7)

        by_kind = {e.data_provenance.negative_control_kind: e for e in events}
        self.assertEqual(
            set(by_kind.keys()),
            {
                "MISSING_MANDATORY_APP_FEATURE",
                "MISSING_MANDATORY_NPA_FEATURE",
                "INVALID_CATEGORICAL_FEATURE",
                "UNSUPPORTED_EVENT_DOMAIN",
                "UNKNOWN_OR_INCOMPLETE_SCHEMA",
                "MALFORMED_EVENT",
                "IRRELEVANT_EXTRA_FIELDS",
            },
        )
        self.assertEqual(by_kind["MISSING_MANDATORY_APP_FEATURE"].schema_validation_status, "INCOMPLETE_MISSING_MANDATORY")
        self.assertEqual(by_kind["MISSING_MANDATORY_NPA_FEATURE"].schema_validation_status, "INCOMPLETE_MISSING_MANDATORY")
        self.assertEqual(by_kind["INVALID_CATEGORICAL_FEATURE"].schema_validation_status, "INVALID_CATEGORICAL")
        self.assertEqual(by_kind["UNSUPPORTED_EVENT_DOMAIN"].schema_validation_status, "UNSUPPORTED_DOMAIN")
        self.assertEqual(by_kind["UNKNOWN_OR_INCOMPLETE_SCHEMA"].schema_validation_status, "UNKNOWN_SCHEMA")
        self.assertEqual(by_kind["MALFORMED_EVENT"].schema_validation_status, "MALFORMED")
        self.assertEqual(by_kind["IRRELEVANT_EXTRA_FIELDS"].schema_validation_status, "VALID_COMPLETE")
        self.assertGreaterEqual(len(by_kind["IRRELEVANT_EXTRA_FIELDS"].extra_fields), 5)

        store = VerifierLabelStore(self.service.verifier_db_path)
        for ev in events:
            self.assertEqual(ev.verification_status, VerificationStatus.NOT_APPLICABLE_NEGATIVE_CONTROL)
            self.assertFalse(ev.data_provenance.eligible_for_new_fl_feedback)
            self.assertIsNone(
                store.get_label_by_source_ref(ev.source_record_reference, access_token=VERIFIER_PRIVILEGED_TOKEN)
            )

    # Check 11: Previously consumed APP FL feedback records cannot be silently assigned as new feedback
    def test_11_historically_consumed_fl_records_blocked_from_new_feedback(self) -> None:
        audit = audit_historical_app_fl_feedback()
        self.assertEqual(audit["total_historically_consumed_fl_rows"], 361)
        self.assertEqual(audit["total_uncertain_excluded_rows"], 30)
        self.assertTrue(audit["all_consumed_within_baseline_step_550"])

        sample_consumed_id = audit["consumed_transaction_ids"][0]
        role, note, uses, fl_elig = classify_app_record_partition(step=120, transaction_id=sample_consumed_id)
        self.assertEqual(role, PartitionRole.HISTORICALLY_CONSUMED_FL_FEEDBACK)
        self.assertFalse(fl_elig)
        self.assertEqual(uses, ["HISTORICAL_AUDIT_ONLY"])
        self.assertIn("Blocked", note)

        # Baseline step <= 550 cannot be requested in post-baseline stream loader
        with self.assertRaises(ValueError):
            self.service.build_stream(
                self.cfg.model_copy(update={"app_step_min": 100, "app_step_max": 550}),
                persist=False,
            )

    # Check 12: Historical evaluation records (step > 650) retain prior-exposure designation
    def test_12_historical_evaluation_records_retain_prior_exposure_designation(self) -> None:
        eval_events = self.service.list_events(
            page=1,
            page_size=100,
            partition_role=PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION.value,
        )["items"]
        self.assertEqual(len(eval_events), 6)
        for ev in eval_events:
            self.assertGreater(ev.original_event_time_or_step, 650)
            self.assertFalse(ev.data_provenance.eligible_for_new_fl_feedback)
            self.assertEqual(ev.data_provenance.permitted_future_use, ["HISTORICAL_BENCHMARK_DEMO_ONLY_NO_NEW_FL"])
            self.assertIn("retrospective benchmark", ev.data_provenance.prior_exposure_note.lower())

    # Check 13: Home Credit NPA dataset restrictions enforced fail-closed when attestation absent, authorized when verified
    def test_13_npa_dataset_restrictions_enforced_fail_closed(self) -> None:
        from unittest.mock import patch

        live_auth = get_npa_dataset_authorization_status()
        self.assertTrue(live_auth["authorized_for_real_data_ingestion"])
        self.assertEqual(live_auth["status"], "AUTHORIZED")

        with patch("serving.stream.contracts.NPA_ATTESTATION_PATH", Path(self._tmp.name) / "missing_npa_auth.json"):
            auth = get_npa_dataset_authorization_status()
            self.assertFalse(auth["authorized_for_real_data_ingestion"])
            self.assertEqual(auth["status"], "BLOCKED_PENDING_OWNER_AUTHORIZATION")

            npa_adapter = NPAStreamAdapter()
            with self.assertRaises(NPADatasetAuthorizationError):
                npa_adapter.load_authorized_real_npa_events(count=5)

            sample_npa_feats = npa_adapter.build_permitted_contract_fixtures(count=1)[0]["features"]
            with self.assertRaises(NPADatasetAuthorizationError):
                npa_adapter.build_authorized_event_from_record(
                    record_features=sample_npa_feats,
                    source_record_id="TEST_SK_100001",
                    simulated_bank_id="client_1",
                    partition_role=PartitionRole.RESERVED_FEEDBACK_ELIGIBLE,
                    original_split_name="test",
                )

            with self.assertRaises(PermissionError):
                self.service.build_stream(
                    self.cfg.model_copy(update={"include_npa_real_records": True}),
                    persist=False,
                )

    # Check 14: AgentDS / SynSEPA remain retired (HTTP 404)
    def test_14_agentds_and_synsepa_remain_retired(self) -> None:
        for retired in (
            "/api/v1/soc/research/models",
            "/api/v1/soc/research/simulation/status",
            "/api/v1/soc/research/dashboard/summary",
            "/api/v1/soc/research/synsepa/compatibility",
        ):
            self.assertEqual(self.client.get(retired).status_code, 404)

    # Check 15: Stream API endpoints return clean metadata, pagination, filtering, and 404 on unknown ID
    def test_15_stream_api_endpoints_and_filtering(self) -> None:
        r_cfg = self.client.get("/api/v1/stream/config")
        self.assertEqual(r_cfg.status_code, 200)
        self.assertFalse(r_cfg.json()["npa_real_ingestion_blocked"])

        r_sum = self.client.get("/api/v1/stream/summary")
        self.assertEqual(r_sum.status_code, 200)
        counts = r_sum.json()["counts"]
        self.assertEqual(counts["total_events"], 30 + 6 + 12 + 7)
        self.assertEqual(counts["genuine_app_events"], 36)
        self.assertEqual(counts["genuine_npa_events"], 0)
        self.assertEqual(counts["npa_synthetic_contract_fixtures"], 12)
        self.assertEqual(counts["negative_control_fixtures"], 7)

        r_prev = self.client.request("GET", "/api/v1/stream/preview", params={"limit": 10})
        self.assertEqual(r_prev.status_code, 200)
        self.assertEqual(r_prev.json()["preview_count"], 10)

        r_page = self.client.request(
            "GET",
            "/api/v1/stream/events",
            params={"page": 2, "page_size": 10, "domain": "PAYMENT_TRANSACTION"},
        )
        self.assertEqual(r_page.status_code, 200)
        self.assertEqual(r_page.json()["page"], 2)
        self.assertTrue(all(i["event_domain"] == "PAYMENT_TRANSACTION" for i in r_page.json()["items"]))

        r_404 = self.client.get("/api/v1/stream/events/NON_EXISTENT_EVENT")
        self.assertEqual(r_404.status_code, 404)


if __name__ == "__main__":
    unittest.main()
