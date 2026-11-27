"""SAFARI Recovery Phase R2.1 — 20-Point Verification Suite for Test-Origin Mixed Event Stream.

Covers all 20 mandatory Section 10 checks:
  1. Original model artifact integrity (SHA-256 parity vs R0 manifest).
  2. Original APP 39-feature contract (no nulls, no invented defaults, exact align_and_validate_features).
  3. Original NPA 35-feature contract (exact vocab/types, zero fake labels).
  4. APP test-origin record selection (step > 650, outside baseline <= 550 & tuning/gating 551..650).
  5. NPA test-origin adapter interface ready when authorized (and fails closed when unauthorized).
  6. Home Credit authorization guard enforced fail-closed.
  7. Three-bank mixed record assignment (client_1, client_2, client_3 ALL receive BOTH APP and NPA).
  8. Non-IID partition integrity across the three banks (distinct volumes, demographics, and class rates).
  9. Zero source-record duplication globally and across banks.
 10. Zero train/feedback/candidate-val/final-eval role overlap within the experiment.
 11. Correct historical-exposure flags & prior_evaluation_role_retired tracking.
 12. Label isolation across all public envelopes, manifest, JSON, and /api/v1/stream/* APIs + privileged token gate.
 13. Reproducible mixed-stream replay (identical event IDs, ordering, and SHA-256 across rebuilds + configurable counts/ratios).
 14. Original timestamps / PaySim steps preserved separately from simulated_arrival_time.
 15. No invented ground truth (only real APP labels in verifier store; 0 labels for NPA fixtures & negative controls).
 16. Negative control integrity (all 7 fixtures explicitly classified and label-free).
 17. No AgentDS / SynSEPA runtime dependencies (endpoints remain HTTP 404).
 18. No modifications to original model registries (APP deployed_inference_version still APP_B_v1).
 19. No FL execution triggered (feedback.db files unchanged).
 20. No Kafka infrastructure required or imported.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Set

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import serving.main as serving_main
from app_fl.client.validation import align_and_validate_features
from serving.stream import (
    APP_FEATURE_SCHEMA_VERSION,
    BANK_IDS,
    EventDomain,
    ExperimentPartitionRole,
    MixedEventStreamService,
    NPADatasetAuthorizationError,
    NPAStreamAdapter,
    NPA_FEATURE_SCHEMA_VERSION,
    PROHIBITED_STREAM_LABEL_KEYS,
    PartitionRole,
    StreamConfig,
    VERIFIER_PRIVILEGED_TOKEN,
    VerificationStatus,
    VerifierAccessDeniedError,
    VerifierLabelStore,
    audit_historical_app_fl_feedback,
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


def _collect_keys(obj: Any, out: Set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            _collect_keys(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_keys(item, out)


class TestR21TestOriginMixedStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_stream_svc = get_stream_service()
        cls._tmp = tempfile.TemporaryDirectory(prefix="safari_r2_1_stream_test_")
        cls.tmp_stream_dir = Path(cls._tmp.name) / "r2_1_stream"
        cls.cfg = StreamConfig(
            seed=42,
            stream_mode="test_origin_r2_1",
            app_count=180,
            npa_contract_fixture_count=45,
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
        cls._tmp.cleanup()

    # Check 1, 18, 19: Original model artifacts, registries, and feedback DBs untouched
    def test_01_18_19_original_artifacts_registries_and_feedback_untouched(self) -> None:
        r0 = json.loads(
            (REPO_ROOT / "docs" / "SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json").read_text(encoding="utf-8")
        )
        checked = 0
        for entry in r0["critical_models_and_registries_sha256"]:
            rel = entry["path"]
            if rel.startswith("models/research/"):
                continue
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing original artifact: {rel}")
            self.assertEqual(_sha256_file(p), entry["sha256"], f"Modified original artifact: {rel}")
            checked += 1
        self.assertGreaterEqual(checked, 60)

        # Deployed APP version remains APP_B_v1 (no FL promotion or training executed)
        reg = json.loads((REPO_ROOT / "models" / "app" / "registry_index.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["deployed_inference_version"], "APP_B_v1")

        # Historical FL feedback DBs untouched (still 391 total, 361 consumed, max step 550)
        fl_audit = audit_historical_app_fl_feedback()
        self.assertEqual(fl_audit["total_reviewed_rows"], 391)
        self.assertEqual(fl_audit["total_historically_consumed_fl_rows"], 361)
        self.assertEqual(fl_audit["max_consumed_step"], 550)

    # Check 2 & 3: Original APP 39-feature and NPA 35-feature contracts strictly satisfied
    def test_02_03_app_39_and_npa_35_contracts_strictly_satisfied(self) -> None:
        app_c = load_app_feature_contract()
        npa_c = load_npa_feature_contract()
        self.assertEqual(app_c["feature_count"], 39)
        self.assertEqual(npa_c["feature_count"], 35)

        events = self.service.get_all_events()
        app_evs = [
            e
            for e in events
            if e.event_domain == EventDomain.PAYMENT_TRANSACTION and not e.data_provenance.is_negative_control
        ]
        npa_evs = [
            e
            for e in events
            if e.event_domain == EventDomain.CREDIT_RISK_APPLICATION and not e.data_provenance.is_negative_control
        ]
        self.assertEqual(len(app_evs), 180)
        self.assertEqual(len(npa_evs), 45)

        for ev in app_evs:
            self.assertEqual(ev.feature_schema_version, APP_FEATURE_SCHEMA_VERSION)
            self.assertEqual(set(ev.features.keys()), set(app_c["features"]))
            st, errs = validate_app_features(ev.features)
            self.assertEqual(st, "VALID_COMPLETE", f"{ev.event_id}: {errs}")
            df_one = align_and_validate_features(pd.DataFrame([ev.features]))
            self.assertEqual(list(df_one.columns), app_c["features"])

        for ev in npa_evs:
            self.assertEqual(ev.feature_schema_version, NPA_FEATURE_SCHEMA_VERSION)
            self.assertEqual(set(ev.features.keys()), set(npa_c["features"]))
            st, errs = validate_npa_features(ev.features)
            self.assertEqual(st, "VALID_COMPLETE", f"{ev.event_id}: {errs}")

    # Check 4, 10, 11: APP test-origin selection, disjoint cohorts, and honest historical-exposure flags
    def test_04_10_11_test_origin_selection_disjoint_cohorts_and_exposure_flags(self) -> None:
        events = self.service.get_all_events()
        app_evs = [
            e
            for e in events
            if e.event_domain == EventDomain.PAYMENT_TRANSACTION and not e.data_provenance.is_negative_control
        ]
        for ev in app_evs:
            self.assertIsInstance(ev.original_event_time_or_step, int)
            self.assertGreater(ev.original_event_time_or_step, 650)
            self.assertLessEqual(ev.original_event_time_or_step, 688)
            self.assertEqual(ev.original_partition_role, PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION)
            self.assertEqual(ev.experiment_partition_role, ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE)
            self.assertEqual(ev.historical_exposure_status, "RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST")
            self.assertTrue(ev.data_provenance.prior_evaluation_role_retired)
            self.assertTrue(ev.feedback_training_eligible)

        part = self.manifest["experiment_partitions"]["APP"]
        self.assertTrue(part["disjoint_cohorts_verified"])
        self.assertEqual(part["overlap_with_baseline_or_tuning_or_consumed_fl"], 0)
        self.assertEqual(part["overlap_between_feedback_val_eval"], 0)
        self.assertEqual(part["cross_bank_overlap"], 0)

        cohorts = part["cohorts"]
        self.assertEqual(cohorts["TEST_ORIGIN_FEEDBACK_CANDIDATE"]["step_range"], [651, 688])
        self.assertEqual(cohorts["RESERVED_CANDIDATE_VALIDATION"]["step_range"], [689, 700])
        self.assertEqual(cohorts["RESERVED_FINAL_EVALUATION"]["step_range"], [701, 743])
        self.assertEqual(cohorts["RESERVED_CANDIDATE_VALIDATION"]["selected_into_stream_rows"], 0)
        self.assertEqual(cohorts["RESERVED_FINAL_EVALUATION"]["selected_into_stream_rows"], 0)
        self.assertEqual(cohorts["HISTORICAL_EXPOSURE_ONLY"]["selected_into_stream_rows"], 0)

        # Reject overlapping or baseline-overlapping cohort configuration
        bad_cfg = StreamConfig(app_feedback_step_range=(651, 695), app_candidate_val_step_range=(690, 700))
        with self.assertRaises(ValueError):
            MixedEventStreamService(stream_dir=self.tmp_stream_dir / "bad", config=bad_cfg).build_stream(
                bad_cfg, persist=False
            )

    # Check 5 & 6: Home Credit NPA authorization guard enforced fail-closed when attestation absent, authorized when verified
    def test_05_06_npa_authorization_guard_fail_closed(self) -> None:
        from unittest.mock import patch

        live_auth = get_npa_dataset_authorization_status()
        self.assertTrue(live_auth["authorized_for_real_data_ingestion"])
        self.assertEqual(live_auth["status"], "AUTHORIZED")

        with patch("serving.stream.contracts.NPA_ATTESTATION_PATH", self.tmp_stream_dir / "missing_npa_auth.json"):
            auth = get_npa_dataset_authorization_status()
            self.assertFalse(auth["authorized_for_real_data_ingestion"])
            self.assertEqual(auth["status"], "BLOCKED_PENDING_OWNER_AUTHORIZATION")

            npa_adapter = NPAStreamAdapter()
            with self.assertRaises(NPADatasetAuthorizationError):
                npa_adapter.load_authorized_real_npa_events(count=5, seed=42)

            bad_cfg = StreamConfig(include_npa_real_records=True, app_count=6, npa_contract_fixture_count=3)
            with self.assertRaises(PermissionError):
                MixedEventStreamService(stream_dir=self.tmp_stream_dir / "npa_fail", config=bad_cfg).build_stream(
                    bad_cfg, persist=False
                )

    # Check 7, 8, 9: Three-bank mixed distribution, non-IID integrity, zero cross-bank duplication
    def test_07_08_09_three_bank_mixed_non_iid_and_zero_duplication(self) -> None:
        bank_summary = self.manifest["counts"]["per_bank_summary"]
        self.assertEqual(set(bank_summary.keys()), set(BANK_IDS))

        app_counts = []
        npa_counts = []
        for bank_id in BANK_IDS:
            b = bank_summary[bank_id]
            self.assertGreater(b["genuine_app_events"], 0, f"{bank_id} missing APP events")
            self.assertGreater(b["npa_synthetic_contract_fixtures"], 0, f"{bank_id} missing NPA events")
            app_counts.append(b["genuine_app_events"])
            npa_counts.append(b["npa_synthetic_contract_fixtures"])

        # Non-IID volume distribution across banks (not identical)
        self.assertGreater(len(set(app_counts)), 1, f"APP counts should be non-IID across banks, got {app_counts}")
        self.assertGreater(len(set(npa_counts)), 1, f"NPA counts should be non-IID across banks, got {npa_counts}")

        # Verify distinct bank demographics (client_2 older than client_1 on average)
        events = self.service.get_all_events()
        ages_by_bank = {
            b: [
                float(e.features["customer_age"])
                for e in events
                if e.simulated_bank_id == b
                and e.event_domain == EventDomain.PAYMENT_TRANSACTION
                and not e.data_provenance.is_negative_control
            ]
            for b in BANK_IDS
        }
        self.assertGreater(
            sum(ages_by_bank["client_2"]) / len(ages_by_bank["client_2"]),
            sum(ages_by_bank["client_1"]) / len(ages_by_bank["client_1"]),
        )

        # Zero duplication globally and across banks
        refs = [e.source_record_reference for e in events]
        self.assertEqual(len(refs), len(set(refs)))
        # Also verify raw TXN IDs are unique across banks
        txn_ids = [r.split("::")[-1] for r in refs if r.startswith("paysim_app_test_origin::")]
        self.assertEqual(len(txn_ids), len(set(txn_ids)))

    # Check 12 & 15: Strict label isolation + no invented ground truth
    def test_12_15_label_isolation_and_no_invented_ground_truth(self) -> None:
        endpoints = [
            ("/api/v1/stream/config", {}),
            ("/api/v1/stream/summary", {}),
            ("/api/v1/stream/banks", {}),
            ("/api/v1/stream/partitions", {}),
            ("/api/v1/stream/preview", {"limit": "25"}),
            ("/api/v1/stream/events", {"page": "1", "page_size": "250"}),
            ("/api/v1/stream/banks/client_1/events", {"page": "1", "page_size": "250"}),
        ]
        for path, params in endpoints:
            resp = self.client.request("GET", path, params=params)
            self.assertEqual(resp.status_code, 200, f"{path} failed: {resp.status_code}")
            keys: Set[str] = set()
            _collect_keys(resp.json(), keys)
            leaked = keys.intersection(PROHIBITED_STREAM_LABEL_KEYS)
            self.assertEqual(leaked, set(), f"Prohibited label keys leaked in {path}: {leaked}")

        # Verify persisted public JSON files are strictly label-free
        for fname in ("mixed_event_stream.json", "stream_manifest.json"):
            keys = set()
            _collect_keys(json.loads((self.tmp_stream_dir / fname).read_text(encoding="utf-8")), keys)
            self.assertEqual(keys.intersection(PROHIBITED_STREAM_LABEL_KEYS), set())

        # Privileged verifier store enforces token access & stores ONLY real APP labels (180), 0 invented labels
        store = VerifierLabelStore(self.service.verifier_db_path)
        counts = store.get_non_sensitive_counts()
        self.assertEqual(counts["total_ground_truth_records"], 180)
        self.assertEqual(counts["by_model_family"], {"APP": 180})

        first_app = next(
            e
            for e in self.service.get_all_events()
            if e.experiment_partition_role == ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE
        )
        with self.assertRaises(VerifierAccessDeniedError):
            store.get_label_by_source_ref(first_app.source_record_reference, access_token="BAD_TOKEN")
        with self.assertRaises(VerifierAccessDeniedError):
            store.get_privileged_cohort_class_summary(access_token="BAD_TOKEN")

        lbl = store.get_label_by_source_ref(first_app.source_record_reference, access_token=VERIFIER_PRIVILEGED_TOKEN)
        self.assertIsNotNone(lbl)
        assert lbl is not None
        self.assertIn(lbl.ground_truth_label, (0, 1))
        self.assertEqual(lbl.experiment_partition_role, ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE)

        # Synthetic NPA fixtures and negative controls must have NO ground truth in verifier store
        first_npa = next(
            e
            for e in self.service.get_all_events()
            if e.experiment_partition_role == ExperimentPartitionRole.SYNTHETIC_CONTRACT_FIXTURE
        )
        self.assertIsNone(
            store.get_label_by_source_ref(first_npa.source_record_reference, access_token=VERIFIER_PRIVILEGED_TOKEN)
        )
        self.assertFalse(first_npa.feedback_training_eligible)

        # Privileged class summary proves non-IID class prevalence across banks (offline prep only)
        priv = store.get_privileged_cohort_class_summary(access_token=VERIFIER_PRIVILEGED_TOKEN)
        rates = {}
        for row in priv["stream_labels_by_bank"]:
            if row["simulated_bank_id"] in BANK_IDS:
                self.assertGreater(row["positive_count"], 0)
                self.assertGreater(row["negative_count"], 0)
                rates[row["simulated_bank_id"]] = row["positive_count"] / row["total"]
        self.assertEqual(set(rates.keys()), set(BANK_IDS))
        self.assertGreater(rates["client_3"], rates["client_1"])

    # Check 13 & 14: Deterministic replay, configurable counts/ratios, and original step preservation
    def test_13_14_reproducible_replay_configurability_and_step_preservation(self) -> None:
        svc2 = MixedEventStreamService(stream_dir=self.tmp_stream_dir / "replay", config=self.cfg)
        m2 = svc2.build_stream(self.cfg, persist=False)
        self.assertEqual(m2["stream_order_sha256"], self.manifest["stream_order_sha256"])
        self.assertEqual(
            [e.event_id for e in svc2.get_all_events()],
            [e.event_id for e in self.service.get_all_events()],
        )

        # Configurable counts and ratios (not hardcoded to 105 or 180)
        custom_cfg = StreamConfig(
            seed=77,
            app_count=60,
            npa_contract_fixture_count=30,
            app_to_npa_ratio=(2, 1),
            include_negative_controls=True,
        )
        svc_custom = MixedEventStreamService(stream_dir=self.tmp_stream_dir / "custom", config=custom_cfg)
        m_custom = svc_custom.build_stream(custom_cfg, persist=False)
        self.assertEqual(m_custom["counts"]["genuine_app_events"], 60)
        self.assertEqual(m_custom["counts"]["npa_synthetic_contract_fixtures"], 30)
        self.assertEqual(m_custom["counts"]["total_events"], 97)

        # Original PaySim step preserved & non-decreasing across genuine APP events
        app_steps = [
            int(e.original_event_time_or_step)
            for e in self.service.get_all_events()
            if e.experiment_partition_role == ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE
        ]
        self.assertEqual(app_steps, sorted(app_steps))

    # Check 16, 17, 20: Negative controls, AgentDS retired, zero Kafka dependency
    def test_16_17_20_negative_controls_agentds_retired_and_no_kafka(self) -> None:
        negs = [
            e
            for e in self.service.get_all_events()
            if e.experiment_partition_role == ExperimentPartitionRole.NEGATIVE_CONTROL_FIXTURE
        ]
        self.assertEqual(len(negs), 7)
        kinds = {e.data_provenance.negative_control_kind for e in negs}
        self.assertEqual(
            kinds,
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
        for nc in negs:
            self.assertFalse(nc.feedback_training_eligible)
            self.assertEqual(nc.verification_status, VerificationStatus.NOT_APPLICABLE_NEGATIVE_CONTROL)

        # AgentDS / SynSEPA remain retired (HTTP 404)
        for retired_path in (
            "/api/v1/soc/research/phase3/summary",
            "/api/v1/soc/research/phase4/summary",
            "/api/v1/soc/research/phase5/summary",
        ):
            r = self.client.get(retired_path)
            self.assertEqual(r.status_code, 404)

        # No Kafka required or imported in serving/stream
        self.assertFalse(self.manifest["kafka_required"])
        self.assertNotIn("kafka", sys.modules)
        self.assertNotIn("confluent_kafka", sys.modules)


if __name__ == "__main__":
    unittest.main()
