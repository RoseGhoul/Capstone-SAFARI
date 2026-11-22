"""SAFARI Recovery Phase R3 — Mixed-Stream Intelligent Routing & Genuine Original-Model Inference Service.

Connects the R2.1 test-origin mixed banking-event stream to Policy V2
(SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0) and executes genuine original-model inference:
  - APP: dynamic deployed_inference_version from APPModelRegistry (APP_B_v1) via APPFraudPredictor
  - NPA: genuine NPA_REF_LGBM_50 LightGBM Booster via NPAModelAdapter with explicit separation of
    the 3 independent states: (1) feature_compatible, (2) inference_authorized,
    (3) ground_truth_evaluation_ready. Real Home Credit data remains strictly fail-closed.

Strict R3 invariants:
  - NEVER imports or queries VerifierLabelStore (zero label leakage into routing/inference).
  - NEVER modifies original models, registries, or app_fl/sites_data/client_*/feedback.db.
  - NEVER marks events verified or runs FL training.
  - Persists version-aware idempotent routing & prediction records ready for R4/R5.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from serving.stream.builder import MixedEventStreamService, get_stream_service
from serving.stream.contracts import get_npa_dataset_authorization_status
from serving.stream.schemas import (
    APP_FEATURE_SCHEMA_VERSION,
    BANK_IDS,
    EventDomain,
    ExperimentPartitionRole,
    NPA_FEATURE_SCHEMA_VERSION,
    UnifiedEventEnvelope,
)

from .router_engine import IntelligentModelRouter
from .schemas import (
    BankingEventType,
    CreditRiskContext,
    DEFAULT_BANK_ENTRY_THRESHOLD,
    DEFAULT_COVERAGE_THRESHOLD,
    ModelServiceReadiness,
    PaymentContext,
    ROUTING_POLICY_VERSION,
    ShortlistingMode,
    UnifiedBankingEvent,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_R3_STORE_PATH = PROJECT_ROOT / "serving" / "simulation_data" / "r3_routing" / "r3_routing_predictions.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_record_id(
    event_id: str,
    policy_ver: str,
    app_ver: str,
    npa_ver: str,
    npa_fixture_mode: str,
) -> str:
    raw = f"{event_id}|{policy_ver}|{app_ver}|{npa_ver}|{npa_fixture_mode}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()
    return f"R3REC_{digest}"


def convert_stream_envelope_to_banking_event(envelope: UnifiedEventEnvelope) -> UnifiedBankingEvent:
    """Translates a strictly label-free R2.1 UnifiedEventEnvelope into a Policy V2 UnifiedBankingEvent.

    Uses ONLY domain semantics, feature schema version, and input feature dictionaries.
    NEVER inspects hidden labels or dataset filenames to choose a model.
    """
    bank_id = envelope.simulated_bank_id or "UNASSIGNED"
    base_meta: Dict[str, Any] = {
        "sequence_index": envelope.sequence_index,
        "feature_schema_version": envelope.feature_schema_version,
        "original_event_time_or_step": envelope.original_event_time_or_step,
        "experiment_partition_role": envelope.experiment_partition_role.value,
        "original_partition_role": envelope.original_partition_role.value,
        "historical_exposure_status": envelope.historical_exposure_status,
        "schema_validation_status": envelope.schema_validation_status,
        "is_synthetic_fixture": envelope.data_provenance.is_synthetic_fixture,
        "is_negative_control": envelope.data_provenance.is_negative_control,
    }

    if envelope.event_domain == EventDomain.PAYMENT_TRANSACTION:
        is_native_app_schema = envelope.feature_schema_version == APP_FEATURE_SCHEMA_VERSION
        app_feats = dict(envelope.features) if is_native_app_schema else {}
        unmapped = dict(envelope.extra_fields)
        if not is_native_app_schema:
            unmapped.update(envelope.features)
        pay_ctx = PaymentContext(
            transaction_id=envelope.event_id,
            raw_amount=envelope.features.get("amount") if isinstance(envelope.features.get("amount"), (int, float)) else None,
            app_features=app_feats,
            unmapped_source_features=unmapped,
            target_domain_aligned_with_app=is_native_app_schema,
        )
        return UnifiedBankingEvent(
            event_id=envelope.event_id,
            source_record_id=envelope.source_record_reference,
            simulated_bank_id=bank_id,
            event_type=BankingEventType.PAYMENT_TRANSACTION,
            event_timestamp=envelope.simulated_arrival_time,
            source_dataset=envelope.source_namespace,
            payment_context=pay_ctx,
            credit_risk_context=None,
            metadata=base_meta,
        )

    if envelope.event_domain == EventDomain.CREDIT_RISK_APPLICATION:
        is_native_npa_schema = envelope.feature_schema_version == NPA_FEATURE_SCHEMA_VERSION
        npa_feats = dict(envelope.features) if is_native_npa_schema else {}
        unmapped = dict(envelope.extra_fields)
        if not is_native_npa_schema:
            unmapped.update(envelope.features)
        credit_ctx = CreditRiskContext(
            observation_id=envelope.event_id,
            npa_features=npa_feats,
            npa_input_mode="engineered",
            unmapped_source_features=unmapped,
            target_domain_aligned_with_npa=is_native_npa_schema,
        )
        return UnifiedBankingEvent(
            event_id=envelope.event_id,
            source_record_id=envelope.source_record_reference,
            simulated_bank_id=bank_id,
            event_type=BankingEventType.CREDIT_RISK_OBSERVATION,
            event_timestamp=envelope.simulated_arrival_time,
            source_dataset=envelope.source_namespace,
            payment_context=None,
            credit_risk_context=credit_ctx,
            metadata=base_meta,
        )

    # Unsupported / unintegrated domain (e.g., offline ATO/Mule negative control) -> zero contexts -> clean abstention
    return UnifiedBankingEvent(
        event_id=envelope.event_id,
        source_record_id=envelope.source_record_reference,
        simulated_bank_id=bank_id,
        event_type=BankingEventType.PAYMENT_TRANSACTION,
        event_timestamp=envelope.simulated_arrival_time,
        source_dataset=envelope.source_namespace,
        payment_context=None,
        credit_risk_context=None,
        metadata=base_meta,
    )


class R3RoutingPredictionStore:
    """Version-aware idempotent SQLite persistence for R3 routing decisions and genuine model predictions.

    Preserves historical predictions whenever active model versions change in future phases,
    while guaranteeing identical replays under the same (event_id, policy, model versions)
    never create duplicate records.
    """

    def __init__(self, db_path: Path = DEFAULT_R3_STORE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS r3_routing_predictions (
                    record_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    sequence_index INTEGER NOT NULL,
                    source_record_reference TEXT NOT NULL,
                    stream_id TEXT NOT NULL,
                    simulated_bank_id TEXT NOT NULL,
                    routing_policy_version TEXT NOT NULL,
                    active_app_version TEXT NOT NULL,
                    active_npa_version TEXT NOT NULL,
                    npa_fixture_mode TEXT NOT NULL,
                    event_domain TEXT NOT NULL,
                    feature_schema_version TEXT NOT NULL,
                    original_partition_role TEXT NOT NULL,
                    experiment_partition_role TEXT NOT NULL,
                    historical_exposure_status TEXT NOT NULL,
                    feedback_training_eligible INTEGER NOT NULL DEFAULT 0,
                    routing_outcome TEXT NOT NULL,
                    routing_assessment TEXT NOT NULL,
                    selected_models_json TEXT NOT NULL,
                    authorized_inference_models_json TEXT NOT NULL,
                    executed_model_family TEXT NOT NULL,
                    executed_model_version TEXT,
                    execution_scope TEXT NOT NULL,
                    executed_real_inference INTEGER NOT NULL DEFAULT 0,
                    prediction_probability REAL,
                    predicted_class INTEGER,
                    operating_threshold REAL,
                    threshold_provenance_json TEXT NOT NULL,
                    risk_level TEXT,
                    decision_label TEXT,
                    npa_three_state_json TEXT NOT NULL,
                    model_artifact_provenance_json TEXT NOT NULL,
                    abstention_status TEXT,
                    abstention_reason TEXT,
                    failed_gates_json TEXT NOT NULL,
                    routing_explanation TEXT NOT NULL,
                    prediction_payload_json TEXT,
                    routing_decision_json TEXT NOT NULL,
                    data_provenance_json TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    inference_timestamp_utc TEXT NOT NULL,
                    UNIQUE (event_id, routing_policy_version, active_app_version, active_npa_version, npa_fixture_mode)
                );

                CREATE INDEX IF NOT EXISTS idx_r3_bank
                    ON r3_routing_predictions(simulated_bank_id, sequence_index);
                CREATE INDEX IF NOT EXISTS idx_r3_family
                    ON r3_routing_predictions(executed_model_family, executed_real_inference);
                CREATE INDEX IF NOT EXISTS idx_r3_event
                    ON r3_routing_predictions(event_id);
                """
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "record_id": str(row["record_id"]),
            "event_id": str(row["event_id"]),
            "sequence_index": int(row["sequence_index"]),
            "source_record_reference": str(row["source_record_reference"]),
            "stream_id": str(row["stream_id"]),
            "simulated_bank_id": str(row["simulated_bank_id"]),
            "routing_policy_version": str(row["routing_policy_version"]),
            "active_app_version": str(row["active_app_version"]),
            "active_npa_version": str(row["active_npa_version"]),
            "npa_fixture_mode": str(row["npa_fixture_mode"]),
            "event_domain": str(row["event_domain"]),
            "feature_schema_version": str(row["feature_schema_version"]),
            "original_partition_role": str(row["original_partition_role"]),
            "experiment_partition_role": str(row["experiment_partition_role"]),
            "historical_exposure_status": str(row["historical_exposure_status"]),
            "feedback_training_eligible": bool(row["feedback_training_eligible"]),
            "routing_outcome": str(row["routing_outcome"]),
            "routing_assessment": str(row["routing_assessment"]),
            "selected_models": json.loads(row["selected_models_json"]),
            "authorized_inference_models": json.loads(row["authorized_inference_models_json"]),
            "executed_model_family": str(row["executed_model_family"]),
            "executed_model_version": row["executed_model_version"],
            "execution_scope": str(row["execution_scope"]),
            "executed_real_inference": bool(row["executed_real_inference"]),
            "prediction_probability": row["prediction_probability"],
            "predicted_class": row["predicted_class"],
            "operating_threshold": row["operating_threshold"],
            "threshold_provenance": json.loads(row["threshold_provenance_json"]),
            "risk_level": row["risk_level"],
            "decision_label": row["decision_label"],
            "npa_three_state": json.loads(row["npa_three_state_json"]),
            "model_artifact_provenance": json.loads(row["model_artifact_provenance_json"]),
            "abstention_status": row["abstention_status"],
            "abstention_reason": row["abstention_reason"],
            "failed_gates": json.loads(row["failed_gates_json"]),
            "routing_explanation": str(row["routing_explanation"]),
            "prediction_payload": json.loads(row["prediction_payload_json"]) if row["prediction_payload_json"] else None,
            "routing_decision": json.loads(row["routing_decision_json"]),
            "data_provenance": json.loads(row["data_provenance_json"]),
            "verification_status": str(row["verification_status"]),
            "inference_timestamp_utc": str(row["inference_timestamp_utc"]),
        }

    def get_by_idempotency_key(
        self,
        *,
        event_id: str,
        routing_policy_version: str,
        active_app_version: str,
        active_npa_version: str,
        npa_fixture_mode: str,
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM r3_routing_predictions
                WHERE event_id = ?
                  AND routing_policy_version = ?
                  AND active_app_version = ?
                  AND active_npa_version = ?
                  AND npa_fixture_mode = ?
                """,
                (event_id, routing_policy_version, active_app_version, active_npa_version, npa_fixture_mode),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def insert_record(self, rec: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO r3_routing_predictions (
                    record_id, event_id, sequence_index, source_record_reference, stream_id,
                    simulated_bank_id, routing_policy_version, active_app_version, active_npa_version,
                    npa_fixture_mode, event_domain, feature_schema_version, original_partition_role,
                    experiment_partition_role, historical_exposure_status, feedback_training_eligible,
                    routing_outcome, routing_assessment, selected_models_json, authorized_inference_models_json,
                    executed_model_family, executed_model_version, execution_scope, executed_real_inference,
                    prediction_probability, predicted_class, operating_threshold, threshold_provenance_json,
                    risk_level, decision_label, npa_three_state_json, model_artifact_provenance_json,
                    abstention_status, abstention_reason, failed_gates_json, routing_explanation,
                    prediction_payload_json, routing_decision_json, data_provenance_json,
                    verification_status, inference_timestamp_utc
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    rec["record_id"],
                    rec["event_id"],
                    int(rec["sequence_index"]),
                    rec["source_record_reference"],
                    rec["stream_id"],
                    rec["simulated_bank_id"],
                    rec["routing_policy_version"],
                    rec["active_app_version"],
                    rec["active_npa_version"],
                    rec["npa_fixture_mode"],
                    rec["event_domain"],
                    rec["feature_schema_version"],
                    rec["original_partition_role"],
                    rec["experiment_partition_role"],
                    rec["historical_exposure_status"],
                    1 if rec["feedback_training_eligible"] else 0,
                    rec["routing_outcome"],
                    rec["routing_assessment"],
                    json.dumps(rec["selected_models"]),
                    json.dumps(rec["authorized_inference_models"]),
                    rec["executed_model_family"],
                    rec["executed_model_version"],
                    rec["execution_scope"],
                    1 if rec["executed_real_inference"] else 0,
                    rec["prediction_probability"],
                    rec["predicted_class"],
                    rec["operating_threshold"],
                    json.dumps(rec["threshold_provenance"]),
                    rec["risk_level"],
                    rec["decision_label"],
                    json.dumps(rec["npa_three_state"]),
                    json.dumps(rec["model_artifact_provenance"]),
                    rec["abstention_status"],
                    rec["abstention_reason"],
                    json.dumps(rec["failed_gates"]),
                    rec["routing_explanation"],
                    json.dumps(rec["prediction_payload"]) if rec["prediction_payload"] is not None else None,
                    json.dumps(rec["routing_decision"]),
                    json.dumps(rec["data_provenance"]),
                    rec["verification_status"],
                    rec["inference_timestamp_utc"],
                ),
            )

    def query_records(
        self,
        *,
        bank_id: Optional[str] = None,
        model_family: Optional[str] = None,
        executed_only: Optional[bool] = None,
        abstained_only: bool = False,
        page: int = 1,
        page_size: int = 50,
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if bank_id and bank_id.upper() != "ALL":
            clauses.append("simulated_bank_id = ?")
            params.append(bank_id)
        if model_family and model_family.upper() != "ALL":
            clauses.append("executed_model_family = ?")
            params.append(model_family.upper())
        if executed_only is True:
            clauses.append("executed_real_inference = 1")
        elif executed_only is False:
            clauses.append("executed_real_inference = 0")
        if abstained_only:
            clauses.append("executed_real_inference = 0")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        page_size = max(1, min(page_size, 500))
        with self._connect() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) FROM r3_routing_predictions {where_sql}", params).fetchone()[0]
            )
            total_pages = max(1, (total + page_size - 1) // page_size)
            page = max(1, min(page, total_pages))
            offset = (page - 1) * page_size
            rows = conn.execute(
                f"""
                SELECT * FROM r3_routing_predictions {where_sql}
                ORDER BY sequence_index ASC, inference_timestamp_utc ASC
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": [self._row_to_dict(r) for r in rows],
        }

    def list_all_records(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM r3_routing_predictions ORDER BY sequence_index ASC, inference_timestamp_utc ASC"
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_summary(self) -> Dict[str, Any]:
        records = self.list_all_records()
        by_bank: Dict[str, Any] = {}
        for bank_id in BANK_IDS:
            b_recs = [r for r in records if r["simulated_bank_id"] == bank_id]
            by_bank[bank_id] = {
                "total_processed": len(b_recs),
                "app_executed_genuine": sum(
                    1
                    for r in b_recs
                    if r["executed_model_family"] == "APP"
                    and r["executed_real_inference"]
                    and r["execution_scope"] == "GENUINE_APP_TEST_ORIGIN_INFERENCE"
                ),
                "app_executed_denominator_control": sum(
                    1
                    for r in b_recs
                    if r["executed_model_family"] == "APP"
                    and r["executed_real_inference"]
                    and r["execution_scope"] == "DENOMINATOR_CONTROL_APP_INFERENCE"
                ),
                "npa_executed_synthetic_fixture": sum(
                    1
                    for r in b_recs
                    if r["executed_model_family"] == "NPA"
                    and r["executed_real_inference"]
                    and r["execution_scope"] == "GENUINE_MODEL_ON_SYNTHETIC_CONTRACT_FIXTURE_ONLY"
                ),
                "abstained_count": sum(1 for r in b_recs if not r["executed_real_inference"]),
                "app_predicted_positive_strict": sum(
                    1
                    for r in b_recs
                    if r["executed_model_family"] == "APP"
                    and r["executed_real_inference"]
                    and r["execution_scope"] == "GENUINE_APP_TEST_ORIGIN_INFERENCE"
                    and r["predicted_class"] == 1
                ),
                "npa_fixture_predicted_positive": sum(
                    1
                    for r in b_recs
                    if r["executed_model_family"] == "NPA"
                    and r["executed_real_inference"]
                    and r["predicted_class"] == 1
                ),
                "by_routing_assessment": dict(Counter(r["routing_assessment"] for r in b_recs)),
            }

        return {
            "routing_policy_version": ROUTING_POLICY_VERSION,
            "labels_used_during_routing": False,
            "total_persisted_records": len(records),
            "unique_events_processed": len({r["event_id"] for r in records}),
            "by_executed_model_family": dict(Counter(r["executed_model_family"] for r in records)),
            "by_execution_scope": dict(Counter(r["execution_scope"] for r in records)),
            "by_routing_assessment": dict(Counter(r["routing_assessment"] for r in records)),
            "by_executed_model_version": dict(
                Counter(r["executed_model_version"] or "ABSTAINED" for r in records)
            ),
            "per_bank_summary": by_bank,
            "cross_task_metrics_computed": False,
            "verification_performed_in_r3": False,
            "fl_training_performed_in_r3": False,
        }


class R3StreamRoutingService:
    """Orchestrates R2.1 mixed-stream consumption through Policy V2 and genuine original APP/NPA models."""

    def __init__(
        self,
        *,
        stream_service: Optional[MixedEventStreamService] = None,
        store: Optional[R3RoutingPredictionStore] = None,
        app_predictor_getter: Optional[Callable[[], Any]] = None,
        npa_health_getter: Optional[Callable[[], Dict[str, Any]]] = None,
        npa_adapter_getter: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._stream_service = stream_service
        self.store = store or R3RoutingPredictionStore()
        self._app_predictor_getter = app_predictor_getter
        self._npa_health_getter = npa_health_getter
        self._npa_adapter_getter = npa_adapter_getter

    def _get_stream(self) -> MixedEventStreamService:
        return self._stream_service if self._stream_service is not None else get_stream_service()

    def _active_app_version(self) -> str:
        if self._app_predictor_getter is not None:
            pred = self._app_predictor_getter()
            if pred is not None:
                if hasattr(pred, "check_and_refresh") and getattr(pred, "registry", None) is not None:
                    try:
                        pred.check_and_refresh()
                    except Exception:
                        pass
                return str(getattr(pred, "model_version", "APP_B_v1"))
        return "APP_B_v1"

    def _active_npa_version(self) -> str:
        if self._npa_adapter_getter is not None:
            adapter = self._npa_adapter_getter()
            if adapter is not None and getattr(adapter, "ready", False):
                return str(adapter.get_model_info().get("model_version", "NPA_REF_LGBM_50_v1"))
        if self._npa_health_getter is not None:
            h = self._npa_health_getter()
            if h.get("model_version"):
                return str(h["model_version"])
        return "NPA_REF_LGBM_50_v1"

    def _evaluate_npa_authorization_for_envelope(
        self,
        envelope: UnifiedEventEnvelope,
        *,
        allow_npa_fixture_inference: bool,
    ) -> Dict[str, Any]:
        """Strictly separates the 3 independent NPA states:
          1. feature_compatible (computed by Policy V2 gates A-E)
          2. inference_authorized (real data requires owner attestation; permitted synthetic contract
             fixtures require explicit allow_npa_fixture_inference=True)
          3. ground_truth_evaluation_ready (False for synthetic fixtures & unauthorized real data)
        """
        npa_auth = get_npa_dataset_authorization_status()
        real_authorized = bool(npa_auth["authorized_for_real_data_ingestion"])
        is_permitted_synthetic_fixture = (
            envelope.experiment_partition_role == ExperimentPartitionRole.SYNTHETIC_CONTRACT_FIXTURE
            and envelope.data_provenance.is_synthetic_fixture is True
            and envelope.data_provenance.authorization_status == "PERMITTED_NON_SENSITIVE_CONTRACT_FIXTURE"
        )

        if is_permitted_synthetic_fixture:
            return {
                "npa_router_authorized": bool(allow_npa_fixture_inference),
                "authorization_scope": (
                    "SYNTHETIC_CONTRACT_FIXTURE_ONLY"
                    if allow_npa_fixture_inference
                    else "DISABLED_STRICT_ABSTENTION"
                ),
                "real_home_credit_authorized": real_authorized,
                "ground_truth_evaluation_ready": False,
                "notice": (
                    "Genuine NPA_REF_LGBM_50 execution on permitted non-sensitive synthetic contract fixture ONLY; "
                    "NOT a genuine Home Credit NPA performance evaluation."
                    if allow_npa_fixture_inference
                    else "NPA fixture inference disabled; returning structured abstention."
                ),
            }

        # Any real / non-fixture NPA record strictly requires verified owner Home Credit authorization
        return {
            "npa_router_authorized": real_authorized,
            "authorization_scope": "OWNER_AUTHORIZED_REAL_DATA" if real_authorized else "BLOCKED_PENDING_OWNER_AUTHORIZATION",
            "real_home_credit_authorized": real_authorized,
            "ground_truth_evaluation_ready": real_authorized,
            "notice": npa_auth["reason"],
        }

    def process_envelope(
        self,
        envelope: UnifiedEventEnvelope,
        *,
        allow_npa_fixture_inference: bool = True,
        coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
        bank_entry_threshold: float = DEFAULT_BANK_ENTRY_THRESHOLD,
        shortlisting_mode: ShortlistingMode = ShortlistingMode.HYBRID_ENTRY,
    ) -> Dict[str, Any]:
        """Routes and executes genuine model inference for one stream envelope with version-aware idempotency."""
        stream = self._get_stream()
        stream.ensure_loaded()
        stream_id = stream.get_config_summary()["stream_id"]

        active_app_ver = self._active_app_version()
        active_npa_ver = self._active_npa_version()
        npa_fixture_mode = "FIXTURE_EXEC_ON" if allow_npa_fixture_inference else "FIXTURE_ABSTAIN"

        # Version-aware idempotency check
        existing = self.store.get_by_idempotency_key(
            event_id=envelope.event_id,
            routing_policy_version=ROUTING_POLICY_VERSION,
            active_app_version=active_app_ver,
            active_npa_version=active_npa_ver,
            npa_fixture_mode=npa_fixture_mode,
        )
        if existing is not None:
            out = dict(existing)
            out["idempotent_hit"] = True
            return out

        # Evaluate NPA governance boundary independently of feature compatibility
        npa_gov = self._evaluate_npa_authorization_for_envelope(
            envelope,
            allow_npa_fixture_inference=allow_npa_fixture_inference,
        )

        # Convert label-free envelope into Policy V2 event & invoke IntelligentModelRouter
        banking_event = convert_stream_envelope_to_banking_event(envelope)
        router = IntelligentModelRouter(
            app_predictor_getter=self._app_predictor_getter,
            npa_health_getter=self._npa_health_getter,
            npa_adapter_getter=self._npa_adapter_getter,
            npa_inference_authorized=bool(npa_gov["npa_router_authorized"]),
            app_deployed_version=active_app_ver,
            npa_reference_version=active_npa_ver,
        )
        analyze_res = router.analyze(
            banking_event,
            coverage_threshold=coverage_threshold,
            bank_entry_threshold=bank_entry_threshold,
            shortlisting_mode=shortlisting_mode,
        )

        routing = analyze_res.routing
        app_eval = routing.per_model_decisions["APP"]
        npa_eval = routing.per_model_decisions["NPA"]
        app_out = analyze_res.predictions["APP"]
        npa_out = analyze_res.predictions["NPA"]

        # Independent 3-state NPA governance summary
        npa_three_state = {
            "feature_compatible": bool(npa_eval.model_eligible),
            "inference_authorized": bool(npa_eval.inference_authorized),
            "ground_truth_evaluation_ready": bool(npa_gov["ground_truth_evaluation_ready"]),
            "authorization_scope": npa_gov["authorization_scope"],
            "notice": npa_gov["notice"],
        }

        # Collect failed gates across applicable models for transparent abstention audit
        failed_gates: Dict[str, List[str]] = {}
        for m_key, m_eval in (("APP", app_eval), ("NPA", npa_eval)):
            if m_eval.eligibility_gates is None:
                continue
            fg: List[str] = []
            for g_name in (
                "gate_a_domain",
                "gate_b_feature_semantics",
                "gate_c_mandatory_inputs",
                "gate_d_feature_engineering",
                "gate_e_missing_value_support",
                "gate_f_model_readiness",
                "gate_g_validated_reliability",
            ):
                g_res = getattr(m_eval.eligibility_gates, g_name)
                if not g_res.passed:
                    fg.append(f"{g_name}: {g_res.reason}")
            if fg:
                failed_gates[m_key] = fg

        # Extract genuine execution result (APP and NPA remain strictly separated; never combined!)
        executed_model_family = "NONE"
        executed_model_version: Optional[str] = None
        execution_scope = "ABSTAINED"
        executed_real_inference = False
        pred_prob: Optional[float] = None
        pred_class: Optional[int] = None
        op_threshold: Optional[float] = None
        threshold_provenance: Dict[str, Any] = {}
        risk_level: Optional[str] = None
        decision_label: Optional[str] = None
        model_artifact_provenance: Dict[str, Any] = {}
        prediction_payload: Optional[Dict[str, Any]] = None
        abstention_status: Optional[str] = None
        abstention_reason: Optional[str] = None
        routing_explanation = ""

        if app_out.executed_real_inference and app_out.prediction is not None:
            executed_model_family = "APP"
            executed_model_version = app_out.model_version or active_app_ver
            executed_real_inference = True
            execution_scope = (
                "DENOMINATOR_CONTROL_APP_INFERENCE"
                if envelope.data_provenance.is_negative_control
                else "GENUINE_APP_TEST_ORIGIN_INFERENCE"
            )
            p_dict = dict(app_out.prediction)
            pred_prob = float(p_dict["fraud_probability"])
            pred_class = int(p_dict["prediction"])
            thresholds = dict(p_dict.get("thresholds", {}))
            op_threshold = float(thresholds.get("strict_01_fpr", 0.998786))
            risk_level = str(p_dict.get("risk_level", ""))
            decision_label = str(p_dict.get("decision", ""))
            threshold_provenance = {
                "model_family": "APP",
                "primary_operating_threshold_name": "strict_01_fpr",
                "strict_01_fpr": thresholds.get("strict_01_fpr"),
                "standard_10_fpr": thresholds.get("standard_10_fpr"),
                "provenance": "Calibrated on original PaySim gate_val (601..650); loaded from models/app/baseline/APP_B_v1/metadata.json via APPModelRegistry.",
            }
            live_pred = self._app_predictor_getter() if self._app_predictor_getter else None
            reg_idx_ver = None
            if live_pred is not None and getattr(live_pred, "registry", None) is not None:
                try:
                    reg_idx_ver = live_pred.registry._load_index().get("deployed_inference_version")
                except Exception:
                    reg_idx_ver = None
            model_artifact_provenance = {
                "model_family": "APP",
                "deployed_inference_version": reg_idx_ver or executed_model_version,
                "model_type": "LightGBM_GBDT_39F",
                "feature_schema_version": APP_FEATURE_SCHEMA_VERSION,
                "registry_source": "models/app/registry_index.json",
                "artifact_path": f"models/app/baseline/{executed_model_version}/model.txt",
            }
            prediction_payload = p_dict
            routing_explanation = app_eval.routing_reason

        elif npa_out.executed_real_inference and npa_out.prediction is not None:
            executed_model_family = "NPA"
            executed_model_version = npa_out.model_version or active_npa_ver
            executed_real_inference = True
            execution_scope = (
                "GENUINE_MODEL_ON_SYNTHETIC_CONTRACT_FIXTURE_ONLY"
                if envelope.data_provenance.is_synthetic_fixture
                else "GENUINE_AUTHORIZED_NPA_INFERENCE"
            )
            p_dict = dict(npa_out.prediction)
            pred_prob = float(p_dict["raw_score"])
            pred_class = int(p_dict["prediction"])
            op_threshold = float(p_dict.get("threshold_used", 0.50))
            risk_level = str(p_dict.get("operating_band", ""))
            decision_label = f"NPA_OPERATING_BAND_{risk_level}"
            threshold_provenance = {
                "model_family": "NPA",
                "operating_point": "balanced",
                "threshold": op_threshold,
                "calibrated": False,
                "calibration_notice": p_dict.get(
                    "calibration_notice",
                    "NON_PRIVATE_REFERENCE weighted score (scale_pos_weight=10.981544); NOT a calibrated probability of default.",
                ),
            }
            live_npa = self._npa_adapter_getter() if self._npa_adapter_getter else None
            npa_info = live_npa.get_model_info() if (live_npa is not None and getattr(live_npa, "ready", False)) else {}
            model_artifact_provenance = {
                "model_family": "NPA",
                "model_id": npa_info.get("model_id", "NPA_REF_LGBM_50"),
                "model_version": executed_model_version,
                "provenance": npa_info.get("provenance", "NON_PRIVATE_REFERENCE"),
                "feature_schema_version": NPA_FEATURE_SCHEMA_VERSION,
                "artifact_sha256": npa_info.get("artifact_sha256"),
                "preprocessor_sha256": npa_info.get("preprocessor_sha256"),
                "execution_scope": execution_scope,
                "ground_truth_evaluation_ready": False,
            }
            prediction_payload = p_dict
            routing_explanation = (
                f"{npa_eval.routing_reason} [Scope: {execution_scope}; NOT a genuine Home Credit performance evaluation.]"
            )
        else:
            # Structured abstention (no fabricated prediction!)
            abstention_status = routing.routing_assessment.value
            if npa_out.status == "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED":
                abstention_status = "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED"
                abstention_reason = npa_out.reason
            else:
                abstention_reason = routing.abstention_reason or (
                    f"[{routing.routing_assessment.value}] APP={app_out.status}: {app_out.reason} | "
                    f"NPA={npa_out.status}: {npa_out.reason}"
                )
            routing_explanation = abstention_reason

        record = {
            "record_id": _make_record_id(
                envelope.event_id,
                ROUTING_POLICY_VERSION,
                active_app_ver,
                active_npa_ver,
                npa_fixture_mode,
            ),
            "event_id": envelope.event_id,
            "sequence_index": envelope.sequence_index,
            "source_record_reference": envelope.source_record_reference,
            "stream_id": stream_id,
            "simulated_bank_id": envelope.simulated_bank_id or "UNASSIGNED",
            "routing_policy_version": ROUTING_POLICY_VERSION,
            "active_app_version": active_app_ver,
            "active_npa_version": active_npa_ver,
            "npa_fixture_mode": npa_fixture_mode,
            "event_domain": envelope.event_domain.value,
            "feature_schema_version": envelope.feature_schema_version,
            "original_partition_role": envelope.original_partition_role.value,
            "experiment_partition_role": envelope.experiment_partition_role.value,
            "historical_exposure_status": envelope.historical_exposure_status,
            "feedback_training_eligible": bool(envelope.feedback_training_eligible),
            "routing_outcome": routing.routing_outcome.value,
            "routing_assessment": routing.routing_assessment.value,
            "selected_models": list(routing.selected_models),
            "authorized_inference_models": list(routing.authorized_inference_models),
            "executed_model_family": executed_model_family,
            "executed_model_version": executed_model_version,
            "execution_scope": execution_scope,
            "executed_real_inference": executed_real_inference,
            "prediction_probability": pred_prob,
            "predicted_class": pred_class,
            "operating_threshold": op_threshold,
            "threshold_provenance": threshold_provenance,
            "risk_level": risk_level,
            "decision_label": decision_label,
            "npa_three_state": npa_three_state,
            "model_artifact_provenance": model_artifact_provenance,
            "abstention_status": abstention_status,
            "abstention_reason": abstention_reason,
            "failed_gates": failed_gates,
            "routing_explanation": routing_explanation,
            "prediction_payload": prediction_payload,
            "routing_decision": routing.model_dump(),
            "data_provenance": envelope.data_provenance.model_dump(),
            "verification_status": envelope.verification_status.value,
            "inference_timestamp_utc": _utc_now(),
        }
        self.store.insert_record(record)
        out = dict(record)
        out["idempotent_hit"] = False
        return out

    def process_event(
        self,
        event_id: str,
        *,
        allow_npa_fixture_inference: bool = True,
    ) -> Optional[Dict[str, Any]]:
        ev = self._get_stream().get_event(event_id)
        if ev is None:
            return None
        return self.process_envelope(ev, allow_npa_fixture_inference=allow_npa_fixture_inference)

    def process_bank(
        self,
        bank_id: str,
        *,
        allow_npa_fixture_inference: bool = True,
    ) -> Dict[str, Any]:
        if bank_id not in BANK_IDS:
            raise ValueError(f"Unknown bank_id '{bank_id}'. Expected one of {BANK_IDS}.")
        events = self._get_stream().get_all_events(bank_id=bank_id)
        processed: List[Dict[str, Any]] = []
        idempotent_hits = 0
        for ev in events:
            rec = self.process_envelope(ev, allow_npa_fixture_inference=allow_npa_fixture_inference)
            if rec.get("idempotent_hit"):
                idempotent_hits += 1
            processed.append(rec)
        return {
            "bank_id": bank_id,
            "total_events_in_bank_queue": len(events),
            "newly_processed": len(processed) - idempotent_hits,
            "idempotent_hits": idempotent_hits,
            "app_executed": sum(1 for r in processed if r["executed_model_family"] == "APP" and r["executed_real_inference"]),
            "npa_executed_synthetic_fixture": sum(
                1 for r in processed if r["executed_model_family"] == "NPA" and r["executed_real_inference"]
            ),
            "abstained": sum(1 for r in processed if not r["executed_real_inference"]),
        }

    def process_stream(
        self,
        *,
        bank_id: Optional[str] = None,
        allow_npa_fixture_inference: bool = True,
    ) -> Dict[str, Any]:
        events = self._get_stream().get_all_events(bank_id=bank_id)
        processed: List[Dict[str, Any]] = []
        idempotent_hits = 0
        for ev in events:
            rec = self.process_envelope(ev, allow_npa_fixture_inference=allow_npa_fixture_inference)
            if rec.get("idempotent_hit"):
                idempotent_hits += 1
            processed.append(rec)
        return {
            "scope": bank_id or "ALL_BANKS",
            "total_events_processed": len(processed),
            "newly_processed": len(processed) - idempotent_hits,
            "idempotent_hits": idempotent_hits,
            "app_executed": sum(1 for r in processed if r["executed_model_family"] == "APP" and r["executed_real_inference"]),
            "npa_executed_synthetic_fixture": sum(
                1 for r in processed if r["executed_model_family"] == "NPA" and r["executed_real_inference"]
            ),
            "abstained": sum(1 for r in processed if not r["executed_real_inference"]),
            "summary": self.store.get_summary(),
        }


_r3_service: Optional[R3StreamRoutingService] = None


def configure_r3_routing_service(service: R3StreamRoutingService) -> None:
    global _r3_service
    _r3_service = service


def get_r3_routing_service() -> R3StreamRoutingService:
    global _r3_service
    if _r3_service is None:
        from .api import _app_predictor_getter, _npa_adapter_getter, _npa_health_getter

        _r3_service = R3StreamRoutingService(
            app_predictor_getter=_app_predictor_getter,
            npa_health_getter=_npa_health_getter,
            npa_adapter_getter=_npa_adapter_getter,
        )
    return _r3_service
