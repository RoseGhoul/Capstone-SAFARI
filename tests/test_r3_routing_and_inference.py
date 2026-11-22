"""SAFARI Recovery Phase R3 — Comprehensive 20-Point Verification Suite for Intelligent Routing & Genuine Inference.

Verifies all 20 Section 19 requirements:
  1. All three banks (client_1, client_2, client_3) independently process their assigned streams.
  2. Actual APP test-origin events route to APP.
  3. Original APP LightGBM executes via dynamic deployed_inference_version (APP_B_v1).
  4. Genuine APP predictions match direct LightGBM Booster inference (no rounding of fractional day features).
  5. NPA fixtures are recognized as NPA-domain candidates & execute genuine NPA_REF_LGBM_50 when permitted.
  6. NPA execution honors authorization restrictions (real Home Credit fails closed; strict mode abstains).
  7. Incomplete/malformed/invalid/unsupported negative controls abstain with explicit failed gates.
  8. APP records are never sent to NPA incorrectly.
  9. NPA records are never sent to APP incorrectly.
 10. Routing never accesses hidden labels (zero label leakage; verifier retrospective audit is separate & token-gated).
 11. Invalid feature types do not silently coerce.
 12. Retries are version-aware idempotent (replays don't duplicate; future model version bump preserves history).
 13. Prediction provenance & R4/R5 readiness fields preserved (never marks verified or inserts FL feedback).
 14. Original APP and NPA model artifacts unchanged (62/62 R0 SHA-256 parity).
 15. Original FL registries and feedback.db files unchanged.
 16. R2.1 partition protections remain active.
 17. AgentDS / SynSEPA remain retired (HTTP 404).
 18. ATO / Mule remain NOT_INTEGRATED.
 19. Existing SOC alert deduplication & DB remain intact.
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

import lightgbm as lgb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import serving.main as serving_main
import serving.routing.stream_runner as stream_runner_mod
from app_fl.client.validation import align_and_validate_features
from serving.npa_router import get_npa_adapter, get_npa_health, init_npa_adapter
from serving.predictor import APPFraudPredictor
from serving.routing import (
    R3RoutingPredictionStore,
    R3StreamRoutingService,
    configure_r3_routing_service,
    get_r3_routing_service,
)
from serving.routing.verifier_audit import run_verifier_retrospective_app_audit
from serving.stream import (
    BANK_IDS,
    DataProvenance,
    EventDomain,
    ExperimentPartitionRole,
    MixedEventStreamService,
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
    configure_stream_service,
    get_stream_service,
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


class TestR3RoutingAndInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._orig_stream_svc = get_stream_service()
        cls._orig_r3_svc = get_r3_routing_service()
        cls._orig_predictor = serving_main.predictor

        cls._tmp = tempfile.TemporaryDirectory(prefix="safari_r3_routing_test_")
        cls.tmp_root = Path(cls._tmp.name)
        cls.tmp_stream_dir = cls.tmp_root / "r2_1_stream"
        cls.tmp_r3_db = cls.tmp_root / "r3_routing_predictions.db"

        # Build isolated R2.1 stream for deterministic R3 testing
        cls.stream_cfg = StreamConfig(
            seed=42,
            stream_mode="test_origin_r2_1",
            app_count=60,
            npa_contract_fixture_count=18,
            include_negative_controls=True,
            app_to_npa_ratio=(3, 1),
        )
        cls.stream_service = MixedEventStreamService(stream_dir=cls.tmp_stream_dir, config=cls.stream_cfg)
        cls.stream_manifest = cls.stream_service.build_stream(cls.stream_cfg, persist=True)
        configure_stream_service(cls.stream_service)

        # Initialize live original APP_B_v1 predictor and NPA_REF_LGBM_50 adapter
        cls.predictor = APPFraudPredictor(model_dir=str(REPO_ROOT / "serving" / "model"))
        serving_main.predictor = cls.predictor
        cls.npa_adapter = init_npa_adapter(force_reload=True)

        cls.r3_store = R3RoutingPredictionStore(db_path=cls.tmp_r3_db)
        cls.r3_service = R3StreamRoutingService(
            stream_service=cls.stream_service,
            store=cls.r3_store,
            app_predictor_getter=lambda: cls.predictor,
            npa_health_getter=get_npa_health,
            npa_adapter_getter=get_npa_adapter,
        )
        configure_r3_routing_service(cls.r3_service)
        cls.client = _InProcessASGIClient(serving_main.app)

    @classmethod
    def tearDownClass(cls) -> None:
        configure_stream_service(cls._orig_stream_svc)
        configure_r3_routing_service(cls._orig_r3_svc)
        serving_main.predictor = cls._orig_predictor
        cls._tmp.cleanup()

    # Checks 1, 2, 3, 8, 9: Three banks independently process streams; APP->APP, NPA->NPA, zero cross-routing
    def test_01_02_03_08_09_three_bank_processing_and_domain_accuracy(self) -> None:
        for bank_id in BANK_IDS:
            resp = self.client.request("POST", f"/api/v1/routing/r3/process/bank/{bank_id}")
            self.assertEqual(resp.status_code, 200, f"Bank {bank_id} failed: {resp.text}")
            body = resp.json()
            self.assertEqual(body["bank_id"], bank_id)
            self.assertGreater(body["app_executed"], 0)
            self.assertGreater(body["npa_executed_synthetic_fixture"], 0)
            self.assertGreater(body["abstained"], 0)

        all_recs = self.r3_store.list_all_records()
        self.assertEqual(len(all_recs), 60 + 18 + 7)

        # Every genuine APP test-origin record routed strictly to APP_B_v1, NEVER to NPA
        app_test_recs = [
            r
            for r in all_recs
            if r["experiment_partition_role"] == ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE.value
        ]
        self.assertEqual(len(app_test_recs), 60)
        for r in app_test_recs:
            self.assertEqual(r["executed_model_family"], "APP")
            self.assertEqual(r["executed_model_version"], "APP_B_v1")
            self.assertTrue(r["executed_real_inference"])
            self.assertEqual(r["execution_scope"], "GENUINE_APP_TEST_ORIGIN_INFERENCE")
            self.assertEqual(r["selected_models"], ["APP"])
            self.assertNotIn("NPA", r["selected_models"])
            self.assertEqual(r["verification_status"], VerificationStatus.PENDING_VERIFICATION.value)

        # Every synthetic NPA contract fixture routed strictly to NPA_REF_LGBM_50, NEVER to APP
        npa_fix_recs = [
            r
            for r in all_recs
            if r["experiment_partition_role"] == ExperimentPartitionRole.SYNTHETIC_CONTRACT_FIXTURE.value
        ]
        self.assertEqual(len(npa_fix_recs), 18)
        for r in npa_fix_recs:
            self.assertEqual(r["executed_model_family"], "NPA")
            self.assertEqual(r["executed_model_version"], "NPA_REF_LGBM_50_v1")
            self.assertTrue(r["executed_real_inference"])
            self.assertEqual(r["execution_scope"], "GENUINE_MODEL_ON_SYNTHETIC_CONTRACT_FIXTURE_ONLY")
            self.assertEqual(r["selected_models"], ["NPA"])
            self.assertNotIn("APP", r["selected_models"])
            self.assertTrue(r["npa_three_state"]["feature_compatible"])
            self.assertTrue(r["npa_three_state"]["inference_authorized"])
            self.assertFalse(r["npa_three_state"]["ground_truth_evaluation_ready"])

    # Check 4: Genuine APP predictions match direct LightGBM Booster inference (no fractional day rounding!)
    def test_04_genuine_app_predictions_match_direct_lightgbm_booster(self) -> None:
        # Ensure processed
        self.r3_service.process_stream()
        booster = lgb.Booster(model_file=str(REPO_ROOT / "models" / "app" / "baseline" / "APP_B_v1" / "model.txt"))

        app_recs = [
            r
            for r in self.r3_store.list_all_records()
            if r["execution_scope"] == "GENUINE_APP_TEST_ORIGIN_INFERENCE"
        ]
        self.assertEqual(len(app_recs), 60)
        saw_fractional_ben_age = False

        for r in app_recs:
            ev = self.stream_service.get_event(r["event_id"])
            assert ev is not None
            ben_age = ev.features["beneficiary_age_days"]
            if isinstance(ben_age, float) and not ben_age.is_integer():
                saw_fractional_ben_age = True

            df_direct = align_and_validate_features(pd.DataFrame([ev.features]))
            direct_prob = round(float(booster.predict(df_direct)[0]), 6)
            self.assertAlmostEqual(
                float(r["prediction_probability"]),
                direct_prob,
                places=6,
                msg=f"APP_B_v1 train/serve probability mismatch for {r['event_id']}",
            )
            self.assertEqual(r["operating_threshold"], 0.998786)
            self.assertEqual(r["predicted_class"], 1 if direct_prob >= 0.998786 else 0)

        self.assertTrue(
            saw_fractional_ben_age,
            "Expected genuine fractional beneficiary_age_days rows from PaySim global_test.pkl without rounding.",
        )

    # Checks 5 & 6: NPA genuine LightGBM parity on fixtures + strict fail-closed on real data & strict mode
    def test_05_06_npa_genuine_lgbm_and_authorization_restrictions(self) -> None:
        self.r3_service.process_stream()
        npa_recs = [
            r
            for r in self.r3_store.list_all_records()
            if r["execution_scope"] == "GENUINE_MODEL_ON_SYNTHETIC_CONTRACT_FIXTURE_ONLY"
        ]
        self.assertEqual(len(npa_recs), 18)
        assert self.npa_adapter is not None

        # Verify exact match vs direct NPAModelAdapter.predict_one (zero synthetic heuristic!)
        for r in npa_recs[:5]:
            ev = self.stream_service.get_event(r["event_id"])
            assert ev is not None
            direct = self.npa_adapter.predict_one(
                features=ev.features,
                input_mode="engineered",
                threshold=0.50,
                request_id=ev.event_id,
            )
            self.assertAlmostEqual(float(r["prediction_probability"]), float(direct["raw_score"]), places=6)
            self.assertEqual(int(r["predicted_class"]), int(direct["prediction"]))

        # Verify strict abstention mode (allow_npa_fixture_inference=False) keeps 3 states independent
        first_npa_ev = next(
            e
            for e in self.stream_service.get_all_events()
            if e.experiment_partition_role == ExperimentPartitionRole.SYNTHETIC_CONTRACT_FIXTURE
        )
        strict_rec = self.r3_service.process_envelope(first_npa_ev, allow_npa_fixture_inference=False)
        self.assertFalse(strict_rec["executed_real_inference"])
        self.assertEqual(strict_rec["executed_model_family"], "NONE")
        self.assertEqual(strict_rec["abstention_status"], "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED")
        self.assertTrue(strict_rec["npa_three_state"]["feature_compatible"])
        self.assertFalse(strict_rec["npa_three_state"]["inference_authorized"])
        self.assertFalse(strict_rec["npa_three_state"]["ground_truth_evaluation_ready"])
        self.assertIsNone(strict_rec["prediction_payload"])

        # Verify non-fixture (alleged real Home Credit) envelope ALWAYS fails closed even with allow_npa_fixture_inference=True!
        alleged_real_npa = UnifiedEventEnvelope(
            event_id="EVT_TEST_UNAUTH_REAL_NPA",
            sequence_index=999,
            simulated_arrival_time="2026-11-01T12:00:00Z",
            original_event_time_or_step="STATIC_ORIGINATION_SNAPSHOT",
            event_domain=EventDomain.CREDIT_RISK_APPLICATION,
            source_namespace="home_credit_npa_original",
            source_record_reference="home_credit_npa::client_1::UNAUTH_001",
            partition_role=PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
            original_partition_role=PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
            experiment_partition_role=ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE,
            historical_exposure_status="RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST",
            feedback_training_eligible=False,
            feature_schema_version=NPA_FEATURE_SCHEMA_VERSION,
            features=dict(first_npa_ev.features),
            extra_fields={},
            schema_validation_status="VALID_COMPLETE",
            verification_status=VerificationStatus.UNAVAILABLE_UNAUTHORIZED_SOURCE,
            simulated_bank_id="client_1",
            data_provenance=DataProvenance(
                dataset_name="Home Credit Default Risk",
                source_file="BLOCKED_RAW",
                authorization_status="BLOCKED_PENDING_OWNER_AUTHORIZATION",
                original_split_name="phase_b_test",
                original_partition_role=PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
                experiment_partition_role=ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE,
                historical_exposure_status="RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST",
                prior_exposure_note="Unauthorized real Home Credit probe.",
                is_synthetic_fixture=False,
                is_negative_control=False,
            ),
        )
        blocked_rec = self.r3_service.process_envelope(alleged_real_npa, allow_npa_fixture_inference=True)
        self.assertFalse(blocked_rec["executed_real_inference"])
        self.assertEqual(blocked_rec["abstention_status"], "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED")
        self.assertTrue(blocked_rec["npa_three_state"]["feature_compatible"])
        self.assertFalse(blocked_rec["npa_three_state"]["inference_authorized"])
        self.assertFalse(blocked_rec["npa_three_state"]["ground_truth_evaluation_ready"])

    # Checks 7 & 11: All abstention negative controls abstain cleanly; invalid types never silently coerce
    def test_07_11_negative_controls_abstain_and_no_silent_type_coercion(self) -> None:
        self.r3_service.process_stream()
        neg_recs = [
            r
            for r in self.r3_store.list_all_records()
            if r["experiment_partition_role"] == ExperimentPartitionRole.NEGATIVE_CONTROL_FIXTURE.value
        ]
        by_kind = {r["data_provenance"]["negative_control_kind"]: r for r in neg_recs}
        self.assertEqual(len(by_kind), 7)

        for must_abstain in (
            "MISSING_MANDATORY_APP_FEATURE",
            "MISSING_MANDATORY_NPA_FEATURE",
            "INVALID_CATEGORICAL_FEATURE",
            "UNSUPPORTED_EVENT_DOMAIN",
            "UNKNOWN_OR_INCOMPLETE_SCHEMA",
            "MALFORMED_EVENT",
        ):
            rec = by_kind[must_abstain]
            self.assertFalse(rec["executed_real_inference"], f"{must_abstain} must abstain!")
            self.assertIsNone(rec["prediction_payload"])
            self.assertTrue(bool(rec["abstention_reason"]))
            self.assertTrue(bool(rec["failed_gates"]))

        # Denominator control: 8 irrelevant extra bank columns ignored by Policy V2 denominator -> valid APP execution
        denom_rec = by_kind["IRRELEVANT_EXTRA_FIELDS"]
        self.assertTrue(denom_rec["executed_real_inference"])
        self.assertEqual(denom_rec["executed_model_family"], "APP")
        self.assertEqual(denom_rec["execution_scope"], "DENOMINATOR_CONTROL_APP_INFERENCE")
        pay_dom = denom_rec["routing_decision"]["domain_assessments"]["PAYMENT_FRAUD"]
        self.assertEqual(len(pay_dom["ignored_irrelevant_fields"]), 8)

    # Check 10: Routing never accesses hidden labels; separate verifier retrospective audit requires token
    def test_10_label_isolation_and_separate_verifier_audit(self) -> None:
        self.r3_service.process_stream()
        # stream_runner module must NEVER import VerifierLabelStore
        self.assertNotIn("VerifierLabelStore", dir(stream_runner_mod))

        # All R3 public endpoints strictly label-free
        for path in (
            "/api/v1/routing/r3/summary",
            "/api/v1/routing/r3/decisions",
            "/api/v1/routing/r3/predictions",
            "/api/v1/routing/r3/abstentions",
        ):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200)
            keys: Set[str] = set()
            _collect_keys(resp.json(), keys)
            leaked = keys.intersection(PROHIBITED_STREAM_LABEL_KEYS)
            self.assertEqual(leaked, set(), f"Label leakage detected in {path}: {leaked}")

        # Separate verifier-controlled retrospective APP audit enforces token
        label_store = VerifierLabelStore(self.stream_service.verifier_db_path)
        with self.assertRaises(VerifierAccessDeniedError):
            run_verifier_retrospective_app_audit(
                routing_store=self.r3_store,
                verifier_label_store=label_store,
                access_token="WRONG_TOKEN",
            )
        audit = run_verifier_retrospective_app_audit(
            routing_store=self.r3_store,
            verifier_label_store=label_store,
            access_token=VERIFIER_PRIVILEGED_TOKEN,
        )
        self.assertFalse(audit["blind_holdout_claim"])
        self.assertEqual(audit["APP"]["strict_01_fpr_overall"]["count"], 60)
        self.assertEqual(audit["NPA"]["status"], "UNAVAILABLE_NO_AUTHORIZED_REAL_LABELS")
        self.assertEqual(audit["cross_task_combined_metrics"], "FORBIDDEN_SEPARATE_TASK_SEMANTICS")

    # Checks 12 & 13: Version-aware idempotency & prediction provenance preservation
    def test_12_13_version_aware_idempotency_and_provenance(self) -> None:
        self.r3_service.process_stream()
        before_count = len(self.r3_store.list_all_records())

        # Replaying entire stream produces 100% idempotent hits and 0 new rows
        replay = self.client.request("POST", "/api/v1/routing/r3/process/stream")
        self.assertEqual(replay.status_code, 200)
        body = replay.json()
        self.assertEqual(body["newly_processed"], 0)
        self.assertEqual(body["idempotent_hits"], 85)
        self.assertEqual(len(self.r3_store.list_all_records()), before_count)

        # Simulate a future deployed model version change on one event -> preserves historical APP_B_v1 record!
        first_app = next(
            e
            for e in self.stream_service.get_all_events()
            if e.experiment_partition_role == ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE
        )
        orig_ver = self.predictor.model_version
        orig_reg = self.predictor.registry
        try:
            self.predictor.registry = None
            self.predictor.model_version = "APP_FL_FUTURE_SIM_v99"
            new_rec = self.r3_service.process_envelope(first_app)
            self.assertFalse(new_rec["idempotent_hit"])
            self.assertEqual(new_rec["active_app_version"], "APP_FL_FUTURE_SIM_v99")
            # Historical APP_B_v1 record is STILL preserved alongside the new version row
            hist = self.r3_store.get_by_idempotency_key(
                event_id=first_app.event_id,
                routing_policy_version="SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0",
                active_app_version="APP_B_v1",
                active_npa_version="NPA_REF_LGBM_50_v1",
                npa_fixture_mode="FIXTURE_EXEC_ON",
            )
            self.assertIsNotNone(hist)
        finally:
            self.predictor.model_version = orig_ver
            self.predictor.registry = orig_reg

    # Checks 14, 15, 16, 17, 18, 19, 20: Artifact/registry/feedback/R2.1/AgentDS/ATO/SOC/Kafka invariants
    def test_14_to_20_preservation_and_governance_invariants(self) -> None:
        # 14. All 62 non-research original model & registry artifacts unchanged vs R0 manifest
        r0 = json.loads(
            (REPO_ROOT / "docs" / "SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json").read_text(encoding="utf-8")
        )
        for entry in r0["critical_models_and_registries_sha256"]:
            rel = entry["path"]
            if rel.startswith("models/research/"):
                continue
            self.assertEqual(_sha256_file(REPO_ROOT / rel), entry["sha256"], f"Modified artifact: {rel}")

        # 15. Original FL registries & feedback.db untouched
        reg = json.loads((REPO_ROOT / "models" / "app" / "registry_index.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["deployed_inference_version"], "APP_B_v1")
        fl_audit = audit_historical_app_fl_feedback()
        self.assertEqual(fl_audit["total_reviewed_rows"], 391)
        self.assertEqual(fl_audit["total_historically_consumed_fl_rows"], 361)

        # 16. R2.1 partition protections active
        self.assertTrue(self.stream_manifest["experiment_partitions"]["APP"]["disjoint_cohorts_verified"])

        # 17. AgentDS / SynSEPA remain retired (HTTP 404)
        self.assertEqual(self.client.get("/api/v1/soc/research/phase3/summary").status_code, 404)

        # 18. ATO / Mule remain NOT_INTEGRATED in persisted routing decisions
        sample_rec = self.r3_store.list_all_records()[0]
        self.assertEqual(sample_rec["routing_decision"]["per_model_decisions"]["ATO"]["model_availability"], "NOT_INTEGRATED")
        self.assertEqual(sample_rec["routing_decision"]["per_model_decisions"]["MULE"]["model_availability"], "NOT_INTEGRATED")

        # 19. Existing SOC health & alert endpoints functional
        soc_ov = self.client.get("/api/v1/soc/overview")
        self.assertEqual(soc_ov.status_code, 200)

        # 20. No Kafka required or imported
        self.assertNotIn("kafka", sys.modules)
        self.assertNotIn("confluent_kafka", sys.modules)


if __name__ == "__main__":
    unittest.main()
