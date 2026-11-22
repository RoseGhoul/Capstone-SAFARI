"""Reusable Bank-Isolated SQLite Feedback Storage & Non-Sensitive Orchestrator Store.

Storage isolation layout (strictly isolated from serving/soc_data/,
models/app/, serving/npa_model/, app_fl/, and npa_fl/):
  serving/simulation_data/app_npa/
    orchestrator_state.db          (clock + non-sensitive event/prediction pointer index; ZERO labels/features)
    banks/
      client_1/feedback.db         (client_1's private events, predictions, pending, outcomes, FL pool, audit trail)
      client_2/feedback.db         (client_2's private events, predictions, pending, outcomes, FL pool, audit trail)
      client_3/feedback.db         (client_3's private events, predictions, pending, outcomes, FL pool, audit trail)
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..schemas import BANK_IDS, PROHIBITED_LABEL_KEYS
from .causality import ALLOWED_REPLAY_PARTITION, parse_iso_timestamp
from .state_machine import (
    ClassificationOutcome,
    FeedbackLifecycleState,
    InvalidStateTransitionError,
    validate_transition,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SIMULATION_STORAGE_ROOT = PROJECT_ROOT / "serving" / "simulation_data" / "app_npa"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_labels_in_payload(obj: Any, ctx: str) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in PROHIBITED_LABEL_KEYS:
                raise ValueError(f"Ground-truth label leakage blocked in {ctx}: key {k!r}")
            _assert_no_labels_in_payload(v, ctx)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_labels_in_payload(item, ctx)


class BankLocalFeedbackStore:
    """Private SQLite feedback database owned exclusively by a single simulated bank."""

    def __init__(self, bank_id: str, db_path: Path) -> None:
        if bank_id not in BANK_IDS:
            raise ValueError(f"Unknown simulated bank_id: {bank_id!r}. Allowed: {BANK_IDS}")
        self.bank_id = bank_id
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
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
                CREATE TABLE IF NOT EXISTS incoming_events (
                    event_id TEXT PRIMARY KEY,
                    source_record_id TEXT NOT NULL,
                    customer_id TEXT,
                    bank_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_timestamp TEXT NOT NULL,
                    simulation_timestamp TEXT NOT NULL,
                    source_partition TEXT NOT NULL,
                    routing_policy_version TEXT NOT NULL,
                    feature_schema_version TEXT NOT NULL,
                    feature_payload_json TEXT NOT NULL,
                    lifecycle_state TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    source_record_id TEXT NOT NULL,
                    bank_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT,
                    feature_schema_version TEXT,
                    risk_domain TEXT NOT NULL,
                    research_task TEXT NOT NULL,
                    target_definition TEXT NOT NULL,
                    raw_model_score REAL,
                    calibrated INTEGER NOT NULL DEFAULT 0,
                    calibrated_probability REAL,
                    decision_threshold REAL,
                    predicted_class INTEGER,
                    decision_label TEXT,
                    bank_entry_coverage REAL,
                    model_feature_sufficiency REAL NOT NULL,
                    shap_weighted_coverage REAL,
                    gain_weighted_coverage REAL,
                    causality_mode TEXT NOT NULL,
                    causality_note TEXT NOT NULL,
                    research_mode INTEGER NOT NULL DEFAULT 1,
                    inference_executed INTEGER NOT NULL,
                    abstention_reason TEXT,
                    predicted_at_sim_ts TEXT NOT NULL,
                    lifecycle_state TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    UNIQUE(event_id, model_id),
                    FOREIGN KEY(event_id) REFERENCES incoming_events(event_id)
                );

                CREATE TABLE IF NOT EXISTS pending_verifications (
                    prediction_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    source_record_id TEXT NOT NULL,
                    bank_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    target_definition TEXT NOT NULL,
                    event_timestamp TEXT NOT NULL,
                    delay_days INTEGER NOT NULL,
                    verification_due_at TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    created_at_sim_ts TEXT NOT NULL,
                    updated_at_sim_ts TEXT NOT NULL,
                    FOREIGN KEY(prediction_id) REFERENCES predictions(prediction_id)
                );

                CREATE TABLE IF NOT EXISTS verification_outcomes (
                    prediction_id TEXT PRIMARY KEY,
                    bank_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    source_record_id TEXT NOT NULL,
                    target_definition TEXT NOT NULL,
                    predicted_class INTEGER NOT NULL,
                    observed_label INTEGER NOT NULL,
                    verification_due_at TEXT NOT NULL,
                    verification_released_at TEXT NOT NULL,
                    verification_provenance TEXT NOT NULL,
                    verification_caveat TEXT NOT NULL,
                    classification_outcome TEXT NOT NULL,
                    training_eligibility TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    FOREIGN KEY(prediction_id) REFERENCES predictions(prediction_id)
                );

                CREATE TABLE IF NOT EXISTS fl_eligibility_pool (
                    eligibility_id TEXT PRIMARY KEY,
                    prediction_id TEXT NOT NULL UNIQUE,
                    bank_id TEXT NOT NULL,
                    source_record_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    feature_schema_version TEXT NOT NULL,
                    observed_label INTEGER NOT NULL,
                    verification_provenance TEXT NOT NULL,
                    classification_outcome TEXT NOT NULL,
                    feature_reconstruction_ref TEXT NOT NULL,
                    eligible_at_sim_ts TEXT NOT NULL,
                    consumption_status TEXT NOT NULL DEFAULT 'UNCONSUMED',
                    training_round_id TEXT,
                    created_at_utc TEXT NOT NULL,
                    FOREIGN KEY(prediction_id) REFERENCES predictions(prediction_id)
                );

                CREATE TABLE IF NOT EXISTS training_consumption_history (
                    consumption_id TEXT PRIMARY KEY,
                    training_round_id TEXT NOT NULL,
                    prediction_id TEXT NOT NULL UNIQUE,
                    bank_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    consumed_at_sim_ts TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    FOREIGN KEY(prediction_id) REFERENCES predictions(prediction_id)
                );

                CREATE TABLE IF NOT EXISTS state_transitions (
                    transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    bank_id TEXT NOT NULL,
                    model_id TEXT,
                    from_state TEXT,
                    to_state TEXT NOT NULL,
                    sim_timestamp TEXT NOT NULL,
                    wall_timestamp_utc TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    note TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_pending_due
                    ON pending_verifications(verification_status, verification_due_at);
                CREATE INDEX IF NOT EXISTS idx_fl_pool_query
                    ON fl_eligibility_pool(bank_id, model_id, consumption_status, eligible_at_sim_ts);
                CREATE INDEX IF NOT EXISTS idx_transitions_entity
                    ON state_transitions(entity_id);
                """
            )

    def _assert_bank_ownership(self, record_bank_id: str) -> None:
        if record_bank_id != self.bank_id:
            raise ValueError(
                f"Cross-bank write blocked: store belongs to '{self.bank_id}', got bank_id='{record_bank_id}'."
            )

    def _log_transition(
        self,
        conn: sqlite3.Connection,
        *,
        entity_type: str,
        entity_id: str,
        model_id: Optional[str],
        from_state: Optional[FeedbackLifecycleState],
        to_state: FeedbackLifecycleState,
        sim_timestamp: str,
        provenance: str,
        note: str = "",
        allow_fl_consumption: bool = False,
    ) -> None:
        validate_transition(from_state, to_state, allow_fl_consumption=allow_fl_consumption)
        conn.execute(
            """
            INSERT INTO state_transitions (
                entity_type, entity_id, bank_id, model_id, from_state, to_state,
                sim_timestamp, wall_timestamp_utc, provenance, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entity_type,
                entity_id,
                self.bank_id,
                model_id,
                from_state.value if from_state is not None else None,
                to_state.value,
                sim_timestamp,
                _utc_now(),
                provenance,
                note,
            ),
        )

    def has_event(self, event_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM incoming_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            return row is not None

    def record_replayed_event_and_predictions(
        self,
        *,
        event_record: Dict[str, Any],
        prediction_records: List[Dict[str, Any]],
        pending_records: List[Dict[str, Any]],
    ) -> bool:
        """Atomically persists one incoming label-free event, its model prediction(s)/abstention(s),
        pending verification reference(s), and full state transitions inside this bank's DB.

        Returns True if inserted, False if event_id already existed (idempotent replay).
        """
        self._assert_bank_ownership(str(event_record["bank_id"]))
        _assert_no_labels_in_payload(event_record, "incoming_events")
        for pr in prediction_records:
            self._assert_bank_ownership(str(pr["bank_id"]))
            _assert_no_labels_in_payload(pr, "predictions")
        for pv in pending_records:
            self._assert_bank_ownership(str(pv["bank_id"]))
            _assert_no_labels_in_payload(pv, "pending_verifications")

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM incoming_events WHERE event_id = ?", (event_record["event_id"],)
            ).fetchone()
            if existing is not None:
                return False

            sim_ts = str(event_record["simulation_timestamp"])
            now_utc = _utc_now()
            conn.execute(
                """
                INSERT INTO incoming_events (
                    event_id, source_record_id, customer_id, bank_id, event_type,
                    event_timestamp, simulation_timestamp, source_partition,
                    routing_policy_version, feature_schema_version, feature_payload_json,
                    lifecycle_state, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_record["event_id"],
                    event_record["source_record_id"],
                    event_record.get("customer_id"),
                    self.bank_id,
                    event_record["event_type"],
                    event_record["event_timestamp"],
                    sim_ts,
                    event_record["source_partition"],
                    event_record["routing_policy_version"],
                    event_record["feature_schema_version"],
                    json.dumps(event_record["feature_payload"], sort_keys=True),
                    FeedbackLifecycleState.ROUTED.value,
                    now_utc,
                ),
            )
            self._log_transition(
                conn,
                entity_type="event",
                entity_id=event_record["event_id"],
                model_id=None,
                from_state=None,
                to_state=FeedbackLifecycleState.EVENT_RECEIVED,
                sim_timestamp=sim_ts,
                provenance="PHASE4_REPLAY_ENGINE",
                note=f"Reserved {event_record['source_partition']} event ingested for {self.bank_id}.",
            )
            self._log_transition(
                conn,
                entity_type="event",
                entity_id=event_record["event_id"],
                model_id=None,
                from_state=FeedbackLifecycleState.EVENT_RECEIVED,
                to_state=FeedbackLifecycleState.ROUTED,
                sim_timestamp=sim_ts,
                provenance=event_record["routing_policy_version"],
                note="Evaluated by SAFARI Policy V2 router.",
            )

            pending_by_pid = {pv["prediction_id"]: pv for pv in pending_records}
            for pr in prediction_records:
                pid = str(pr["prediction_id"])
                mid = str(pr["model_id"])
                executed = bool(pr["inference_executed"])
                final_state = (
                    FeedbackLifecycleState.AWAITING_VERIFICATION
                    if executed and pid in pending_by_pid
                    else (
                        FeedbackLifecycleState.PREDICTED
                        if executed
                        else FeedbackLifecycleState.INFERENCE_ABSTAINED
                    )
                )
                conn.execute(
                    """
                    INSERT INTO predictions (
                        prediction_id, event_id, source_record_id, bank_id, model_id,
                        model_version, feature_schema_version, risk_domain, research_task,
                        target_definition, raw_model_score, calibrated, calibrated_probability,
                        decision_threshold, predicted_class, decision_label,
                        bank_entry_coverage, model_feature_sufficiency, shap_weighted_coverage,
                        gain_weighted_coverage, causality_mode, causality_note, research_mode,
                        inference_executed, abstention_reason, predicted_at_sim_ts,
                        lifecycle_state, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        pr["event_id"],
                        pr["source_record_id"],
                        self.bank_id,
                        mid,
                        pr.get("model_version"),
                        pr.get("feature_schema_version"),
                        pr["risk_domain"],
                        pr["research_task"],
                        pr["target_definition"],
                        pr.get("raw_model_score"),
                        1 if pr.get("calibrated", False) else 0,
                        pr.get("calibrated_probability"),
                        pr.get("decision_threshold"),
                        pr.get("predicted_class"),
                        pr.get("decision_label"),
                        pr.get("bank_entry_coverage"),
                        float(pr.get("model_feature_sufficiency", 0.0)),
                        pr.get("shap_weighted_coverage"),
                        pr.get("gain_weighted_coverage"),
                        pr["causality_mode"],
                        pr["causality_note"],
                        1,
                        1 if executed else 0,
                        pr.get("abstention_reason"),
                        sim_ts,
                        final_state.value,
                        now_utc,
                    ),
                )
                self._log_transition(
                    conn,
                    entity_type="prediction",
                    entity_id=pid,
                    model_id=mid,
                    from_state=None,
                    to_state=FeedbackLifecycleState.EVENT_RECEIVED,
                    sim_timestamp=sim_ts,
                    provenance="PHASE4_REPLAY_ENGINE",
                )
                self._log_transition(
                    conn,
                    entity_type="prediction",
                    entity_id=pid,
                    model_id=mid,
                    from_state=FeedbackLifecycleState.EVENT_RECEIVED,
                    to_state=FeedbackLifecycleState.ROUTED,
                    sim_timestamp=sim_ts,
                    provenance=event_record["routing_policy_version"],
                )
                if executed:
                    self._log_transition(
                        conn,
                        entity_type="prediction",
                        entity_id=pid,
                        model_id=mid,
                        from_state=FeedbackLifecycleState.ROUTED,
                        to_state=FeedbackLifecycleState.PREDICTED,
                        sim_timestamp=sim_ts,
                        provenance=str(pr.get("model_version") or mid),
                        note=f"causality_mode={pr['causality_mode']}",
                    )
                    if pid in pending_by_pid:
                        pv = pending_by_pid[pid]
                        conn.execute(
                            """
                            INSERT INTO pending_verifications (
                                prediction_id, event_id, source_record_id, bank_id, model_id,
                                target_definition, event_timestamp, delay_days,
                                verification_due_at, verification_status,
                                created_at_sim_ts, updated_at_sim_ts
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                pid,
                                pv["event_id"],
                                pv["source_record_id"],
                                self.bank_id,
                                mid,
                                pv["target_definition"],
                                pv["event_timestamp"],
                                int(pv["delay_days"]),
                                pv["verification_due_at"],
                                FeedbackLifecycleState.AWAITING_VERIFICATION.value,
                                sim_ts,
                                sim_ts,
                            ),
                        )
                        self._log_transition(
                            conn,
                            entity_type="prediction",
                            entity_id=pid,
                            model_id=mid,
                            from_state=FeedbackLifecycleState.PREDICTED,
                            to_state=FeedbackLifecycleState.AWAITING_VERIFICATION,
                            sim_timestamp=sim_ts,
                            provenance="PHASE4_PENDING_QUEUE",
                            note=f"verification_due_at={pv['verification_due_at']} (delay={pv['delay_days']}d)",
                        )
                else:
                    self._log_transition(
                        conn,
                        entity_type="prediction",
                        entity_id=pid,
                        model_id=mid,
                        from_state=FeedbackLifecycleState.ROUTED,
                        to_state=FeedbackLifecycleState.INFERENCE_ABSTAINED,
                        sim_timestamp=sim_ts,
                        provenance=event_record["routing_policy_version"],
                        note=str(pr.get("abstention_reason") or "Abstained by Policy V2 gates."),
                    )
            return True

    def list_due_pending_verifications(
        self, simulation_clock: str, *, model_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Returns pending verifications whose verification_due_at <= simulation_clock."""
        clock_dt = parse_iso_timestamp(simulation_clock)
        with self._connect() as conn:
            if model_id:
                rows = conn.execute(
                    """
                    SELECT pv.*, p.predicted_class, p.model_version, p.feature_schema_version
                    FROM pending_verifications pv
                    JOIN predictions p ON p.prediction_id = pv.prediction_id
                    WHERE pv.verification_status = ? AND pv.model_id = ?
                    ORDER BY pv.verification_due_at ASC, pv.prediction_id ASC
                    """,
                    (FeedbackLifecycleState.AWAITING_VERIFICATION.value, model_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT pv.*, p.predicted_class, p.model_version, p.feature_schema_version
                    FROM pending_verifications pv
                    JOIN predictions p ON p.prediction_id = pv.prediction_id
                    WHERE pv.verification_status = ?
                    ORDER BY pv.verification_due_at ASC, pv.prediction_id ASC
                    """,
                    (FeedbackLifecycleState.AWAITING_VERIFICATION.value,),
                ).fetchall()
        due: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if parse_iso_timestamp(item["verification_due_at"]) <= clock_dt:
                due.append(item)
        return due

    def record_released_verification(
        self,
        *,
        prediction_id: str,
        model_id: str,
        model_version: str,
        feature_schema_version: str,
        event_id: str,
        source_record_id: str,
        target_definition: str,
        predicted_class: int,
        observed_label: int,
        verification_due_at: str,
        verification_released_at: str,
        verification_provenance: str,
        verification_caveat: str,
        classification_outcome: ClassificationOutcome,
        training_eligible: bool = True,
    ) -> bool:
        """Atomically records a delayed label release, classification outcome, and FL eligibility row.

        Idempotent: returns False if already released (prevents duplicate releases & duplicate FL rows).
        Enforces verification_released_at >= verification_due_at strictly.
        """
        if parse_iso_timestamp(verification_released_at) < parse_iso_timestamp(verification_due_at):
            raise ValueError(
                f"Early label release blocked for {prediction_id}: "
                f"clock {verification_released_at} < verification_due_at {verification_due_at}."
            )

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM verification_outcomes WHERE prediction_id = ?", (prediction_id,)
            ).fetchone()
            if existing is not None:
                return False

            pred_row = conn.execute(
                "SELECT bank_id, lifecycle_state FROM predictions WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if pred_row is None:
                raise KeyError(f"Unknown prediction_id '{prediction_id}' in bank '{self.bank_id}'.")
            self._assert_bank_ownership(str(pred_row["bank_id"]))
            curr_state = FeedbackLifecycleState(str(pred_row["lifecycle_state"]))
            if curr_state != FeedbackLifecycleState.AWAITING_VERIFICATION:
                raise InvalidStateTransitionError(
                    f"Cannot release verification for {prediction_id} from state {curr_state.value}."
                )

            now_utc = _utc_now()
            elig_label = "ELIGIBLE" if training_eligible else "INELIGIBLE"
            final_state = (
                FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL
                if training_eligible
                else FeedbackLifecycleState.INELIGIBLE_FOR_TRAINING
            )

            conn.execute(
                """
                UPDATE pending_verifications
                SET verification_status = ?, updated_at_sim_ts = ?
                WHERE prediction_id = ?
                """,
                (
                    FeedbackLifecycleState.SIMULATED_LABEL_RELEASED.value,
                    verification_released_at,
                    prediction_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO verification_outcomes (
                    prediction_id, bank_id, model_id, source_record_id, target_definition,
                    predicted_class, observed_label, verification_due_at,
                    verification_released_at, verification_provenance, verification_caveat,
                    classification_outcome, training_eligibility, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    self.bank_id,
                    model_id,
                    source_record_id,
                    target_definition,
                    int(predicted_class),
                    int(observed_label),
                    verification_due_at,
                    verification_released_at,
                    verification_provenance,
                    verification_caveat,
                    classification_outcome.value,
                    elig_label,
                    now_utc,
                ),
            )
            self._log_transition(
                conn,
                entity_type="prediction",
                entity_id=prediction_id,
                model_id=model_id,
                from_state=FeedbackLifecycleState.AWAITING_VERIFICATION,
                to_state=FeedbackLifecycleState.SIMULATED_LABEL_RELEASED,
                sim_timestamp=verification_released_at,
                provenance=verification_provenance,
                note=f"outcome={classification_outcome.value}; {verification_caveat}",
            )

            if training_eligible:
                elig_id = f"FL_ELIG_{uuid.uuid4().hex[:12].upper()}"
                feature_ref = f"bank://{self.bank_id}/incoming_events/{event_id}#schema={feature_schema_version}"
                conn.execute(
                    """
                    INSERT INTO fl_eligibility_pool (
                        eligibility_id, prediction_id, bank_id, source_record_id, event_id,
                        model_id, model_version, feature_schema_version, observed_label,
                        verification_provenance, classification_outcome,
                        feature_reconstruction_ref, eligible_at_sim_ts,
                        consumption_status, training_round_id, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'UNCONSUMED', NULL, ?)
                    """,
                    (
                        elig_id,
                        prediction_id,
                        self.bank_id,
                        source_record_id,
                        event_id,
                        model_id,
                        model_version,
                        feature_schema_version,
                        int(observed_label),
                        verification_provenance,
                        classification_outcome.value,
                        feature_ref,
                        verification_released_at,
                        now_utc,
                    ),
                )

            conn.execute(
                "UPDATE predictions SET lifecycle_state = ? WHERE prediction_id = ?",
                (final_state.value, prediction_id),
            )
            self._log_transition(
                conn,
                entity_type="prediction",
                entity_id=prediction_id,
                model_id=model_id,
                from_state=FeedbackLifecycleState.SIMULATED_LABEL_RELEASED,
                to_state=final_state,
                sim_timestamp=verification_released_at,
                provenance="PHASE4_FL_ELIGIBILITY_GATE",
                note=f"training_eligibility={elig_label} (unconsumed; zero FL executed in Phase 4)",
            )
            return True

    def get_eligible_feedback(
        self,
        *,
        model_id: str,
        expected_feature_schema_version: str,
        cutoff_timestamp: str,
    ) -> List[Dict[str, Any]]:
        """Read-only Phase 5 bank-local FL feedback loader query.

        Returns ONLY unconsumed, released, schema-matching records for this bank whose
        eligible_at_sim_ts <= cutoff_timestamp in deterministic order.
        Preserves BOTH correct (TP/TN) and incorrect (FP/FN) predictions.
        """
        cutoff_dt = parse_iso_timestamp(cutoff_timestamp)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    f.eligibility_id,
                    f.prediction_id,
                    f.bank_id,
                    f.source_record_id,
                    f.event_id,
                    f.model_id,
                    f.model_version,
                    f.feature_schema_version,
                    f.observed_label,
                    f.verification_provenance,
                    f.classification_outcome,
                    f.feature_reconstruction_ref,
                    f.eligible_at_sim_ts,
                    f.consumption_status,
                    f.training_round_id,
                    e.event_timestamp,
                    e.source_partition,
                    e.feature_payload_json,
                    p.predicted_class,
                    p.raw_model_score,
                    p.causality_mode
                FROM fl_eligibility_pool f
                JOIN incoming_events e ON e.event_id = f.event_id
                JOIN predictions p ON p.prediction_id = f.prediction_id
                WHERE f.bank_id = ?
                  AND f.model_id = ?
                  AND f.feature_schema_version = ?
                  AND f.consumption_status = 'UNCONSUMED'
                  AND p.lifecycle_state = ?
                  AND e.source_partition = ?
                ORDER BY f.eligible_at_sim_ts ASC, f.prediction_id ASC
                """,
                (
                    self.bank_id,
                    model_id,
                    expected_feature_schema_version,
                    FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL.value,
                    ALLOWED_REPLAY_PARTITION,
                ),
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if parse_iso_timestamp(d["eligible_at_sim_ts"]) <= cutoff_dt:
                d["feature_payload"] = json.loads(d.pop("feature_payload_json"))
                results.append(d)
        return results

    def get_prediction_detail(self, prediction_id: str) -> Optional[Dict[str, Any]]:
        """Returns full bank-local prediction provenance, pending status, released outcome
        (ONLY if already released!), FL eligibility row, and state-transition audit log.
        """
        with self._connect() as conn:
            pred = conn.execute(
                "SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,)
            ).fetchone()
            if pred is None:
                return None
            pending = conn.execute(
                "SELECT * FROM pending_verifications WHERE prediction_id = ?", (prediction_id,)
            ).fetchone()
            outcome = conn.execute(
                "SELECT * FROM verification_outcomes WHERE prediction_id = ?", (prediction_id,)
            ).fetchone()
            fl_row = conn.execute(
                "SELECT * FROM fl_eligibility_pool WHERE prediction_id = ?", (prediction_id,)
            ).fetchone()
            transitions = conn.execute(
                """
                SELECT from_state, to_state, sim_timestamp, wall_timestamp_utc, provenance, note
                FROM state_transitions
                WHERE entity_id = ?
                ORDER BY transition_id ASC
                """,
                (prediction_id,),
            ).fetchall()

        return {
            "prediction": dict(pred),
            "pending_verification": dict(pending) if pending is not None else None,
            "verification_outcome": dict(outcome) if outcome is not None else None,
            "fl_eligibility": dict(fl_row) if fl_row is not None else None,
            "state_transitions": [dict(t) for t in transitions],
        }

    def get_feedback_summary(self) -> Dict[str, Any]:
        """Returns per-model operational counts & FP/FN/TP/TN breakdown strictly from this bank's DB."""
        with self._connect() as conn:
            total_events = int(
                conn.execute("SELECT COUNT(*) FROM incoming_events").fetchone()[0]
            )
            models_summary: Dict[str, Any] = {}
            observed_mids = [
                str(r[0])
                for r in conn.execute("SELECT DISTINCT model_id FROM predictions ORDER BY model_id ASC").fetchall()
            ]
            target_mids = list(dict.fromkeys(["APP", "NPA", *observed_mids]))
            for mid in target_mids:
                preds_exec = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM predictions WHERE model_id = ? AND inference_executed = 1",
                        (mid,),
                    ).fetchone()[0]
                )
                abstentions = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM predictions WHERE model_id = ? AND inference_executed = 0",
                        (mid,),
                    ).fetchone()[0]
                )
                pending = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM pending_verifications WHERE model_id = ? AND verification_status = ?",
                        (mid, FeedbackLifecycleState.AWAITING_VERIFICATION.value),
                    ).fetchone()[0]
                )
                matured = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM verification_outcomes WHERE model_id = ?",
                        (mid,),
                    ).fetchone()[0]
                )
                outcome_rows = conn.execute(
                    """
                    SELECT classification_outcome, COUNT(*) AS cnt
                    FROM verification_outcomes
                    WHERE model_id = ?
                    GROUP BY classification_outcome
                    """,
                    (mid,),
                ).fetchall()
                counts = {r["classification_outcome"]: int(r["cnt"]) for r in outcome_rows}
                unconsumed = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM fl_eligibility_pool WHERE model_id = ? AND consumption_status = 'UNCONSUMED'",
                        (mid,),
                    ).fetchone()[0]
                )
                consumed = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM fl_eligibility_pool WHERE model_id = ? AND consumption_status = 'CONSUMED_BY_FL'",
                        (mid,),
                    ).fetchone()[0]
                )
                pos_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM fl_eligibility_pool WHERE model_id = ? AND consumption_status = 'UNCONSUMED' AND observed_label = 1",
                        (mid,),
                    ).fetchone()[0]
                )
                neg_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM fl_eligibility_pool WHERE model_id = ? AND consumption_status = 'UNCONSUMED' AND observed_label = 0",
                        (mid,),
                    ).fetchone()[0]
                )
                models_summary[mid] = {
                    "predictions_executed": preds_exec,
                    "abstentions": abstentions,
                    "pending_verifications": pending,
                    "matured_simulated_labels": matured,
                    "true_positives": counts.get(ClassificationOutcome.TRUE_POSITIVE.value, 0),
                    "true_negatives": counts.get(ClassificationOutcome.TRUE_NEGATIVE.value, 0),
                    "false_positives": counts.get(ClassificationOutcome.FALSE_POSITIVE.value, 0),
                    "false_negatives": counts.get(ClassificationOutcome.FALSE_NEGATIVE.value, 0),
                    "unconsumed_fl_eligible_records": unconsumed,
                    "consumed_by_fl_records": consumed,
                    "positive_feedback_count": pos_cnt,
                    "negative_feedback_count": neg_cnt,
                    "feedback_readiness_status": (
                        "INSUFFICIENT_MATURED_CREDIT_FEEDBACK"
                        if (mid == "NPA" and unconsumed == 0)
                        else ("READY_FOR_FUTURE_FL" if unconsumed > 0 else "AWAITING_MATURED_FEEDBACK")
                    ),
                }

        return {
            "bank_id": self.bank_id,
            "db_path": str(self.db_path),
            "events_received": total_events,
            "models": models_summary,
        }

    # ------------------------------------------------------------------
    # Phase 5 Extensions: High-Throughput Atomic Batching & FL Consumption
    # ------------------------------------------------------------------

    def record_replayed_batch_atomic(
        self,
        items: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
    ) -> Tuple[int, int]:
        """Atomically ingests a batch of (event_record, prediction_record, pending_record)
        for this bank in a single SQLite transaction (idempotent on duplicate event_id).

        Returns (inserted_count, skipped_count).
        """
        if not items:
            return 0, 0
        now_utc = _utc_now()
        inserted = 0
        skipped = 0

        with self._connect() as conn:
            existing_ids = {
                str(r[0]) for r in conn.execute("SELECT event_id FROM incoming_events").fetchall()
            }
            ev_rows = []
            pred_rows = []
            pend_rows = []
            trans_rows = []

            for ev, pr, pv in items:
                self._assert_bank_ownership(str(ev["bank_id"]))
                self._assert_bank_ownership(str(pr["bank_id"]))
                self._assert_bank_ownership(str(pv["bank_id"]))
                eid = str(ev["event_id"])
                if eid in existing_ids:
                    skipped += 1
                    continue
                existing_ids.add(eid)
                inserted += 1

                sim_ts = str(ev["simulation_timestamp"])
                pid = str(pr["prediction_id"])
                mid = str(pr["model_id"])

                ev_rows.append(
                    (
                        eid,
                        ev["source_record_id"],
                        ev.get("customer_id"),
                        self.bank_id,
                        ev["event_type"],
                        ev["event_timestamp"],
                        sim_ts,
                        ev["source_partition"],
                        ev["routing_policy_version"],
                        ev["feature_schema_version"],
                        json.dumps(ev["feature_payload"], sort_keys=True),
                        FeedbackLifecycleState.ROUTED.value,
                        now_utc,
                    )
                )
                pred_rows.append(
                    (
                        pid,
                        eid,
                        pr["source_record_id"],
                        self.bank_id,
                        mid,
                        pr.get("model_version"),
                        pr.get("feature_schema_version"),
                        pr["risk_domain"],
                        pr["research_task"],
                        pr["target_definition"],
                        pr.get("raw_model_score"),
                        1 if pr.get("calibrated", False) else 0,
                        pr.get("calibrated_probability"),
                        pr.get("decision_threshold"),
                        pr.get("predicted_class"),
                        pr.get("decision_label"),
                        pr.get("bank_entry_coverage"),
                        float(pr.get("model_feature_sufficiency", 0.0)),
                        pr.get("shap_weighted_coverage"),
                        pr.get("gain_weighted_coverage"),
                        pr["causality_mode"],
                        pr["causality_note"],
                        1,
                        1,
                        None,
                        sim_ts,
                        FeedbackLifecycleState.AWAITING_VERIFICATION.value,
                        now_utc,
                    )
                )
                pend_rows.append(
                    (
                        pid,
                        eid,
                        pv["source_record_id"],
                        self.bank_id,
                        mid,
                        pv["target_definition"],
                        pv["event_timestamp"],
                        int(pv["delay_days"]),
                        pv["verification_due_at"],
                        FeedbackLifecycleState.AWAITING_VERIFICATION.value,
                        sim_ts,
                        sim_ts,
                    )
                )
                trans_rows.append(
                    (
                        "prediction",
                        pid,
                        self.bank_id,
                        mid,
                        FeedbackLifecycleState.PREDICTED.value,
                        FeedbackLifecycleState.AWAITING_VERIFICATION.value,
                        sim_ts,
                        now_utc,
                        "PHASE5_BATCH_REPLAY",
                        f"due={pv['verification_due_at']} ({pv['delay_days']}d)",
                    )
                )

            if ev_rows:
                conn.executemany(
                    """
                    INSERT INTO incoming_events (
                        event_id, source_record_id, customer_id, bank_id, event_type,
                        event_timestamp, simulation_timestamp, source_partition,
                        routing_policy_version, feature_schema_version, feature_payload_json,
                        lifecycle_state, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ev_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO predictions (
                        prediction_id, event_id, source_record_id, bank_id, model_id,
                        model_version, feature_schema_version, risk_domain, research_task,
                        target_definition, raw_model_score, calibrated, calibrated_probability,
                        decision_threshold, predicted_class, decision_label,
                        bank_entry_coverage, model_feature_sufficiency, shap_weighted_coverage,
                        gain_weighted_coverage, causality_mode, causality_note, research_mode,
                        inference_executed, abstention_reason, predicted_at_sim_ts,
                        lifecycle_state, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    pred_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO pending_verifications (
                        prediction_id, event_id, source_record_id, bank_id, model_id,
                        target_definition, event_timestamp, delay_days,
                        verification_due_at, verification_status,
                        created_at_sim_ts, updated_at_sim_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    pend_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO state_transitions (
                        entity_type, entity_id, bank_id, model_id, from_state, to_state,
                        sim_timestamp, wall_timestamp_utc, provenance, note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    trans_rows,
                )
        return inserted, skipped

    def record_released_verifications_batch(
        self,
        release_items: List[Dict[str, Any]],
    ) -> int:
        """Atomically releases a batch of matured delayed verifications in a single SQLite transaction.

        Enforces verification_released_at >= verification_due_at strictly for every item.
        Idempotent on already-released prediction_ids.
        """
        if not release_items:
            return 0
        now_utc = _utc_now()
        with self._connect() as conn:
            existing_vo = {
                str(r[0]) for r in conn.execute("SELECT prediction_id FROM verification_outcomes").fetchall()
            }
            upd_pv = []
            ins_vo = []
            ins_fl = []
            upd_pred = []
            ins_tr = []

            for it in release_items:
                pid = str(it["prediction_id"])
                if pid in existing_vo:
                    continue
                if parse_iso_timestamp(str(it["verification_released_at"])) < parse_iso_timestamp(
                    str(it["verification_due_at"])
                ):
                    raise ValueError(
                        f"Early label release blocked for {pid}: "
                        f"{it['verification_released_at']} < {it['verification_due_at']}"
                    )
                existing_vo.add(pid)
                mid = str(it["model_id"])
                rel_at = str(it["verification_released_at"])
                prov = str(it["verification_provenance"])
                outcome_val = str(it["classification_outcome"])
                eid = str(it["event_id"])
                schema_v = str(it["feature_schema_version"])
                elig_id = f"FL_ELIG_{uuid.uuid4().hex[:12].upper()}"
                f_ref = f"bank://{self.bank_id}/incoming_events/{eid}#schema={schema_v}"

                upd_pv.append((FeedbackLifecycleState.SIMULATED_LABEL_RELEASED.value, rel_at, pid))
                ins_vo.append(
                    (
                        pid,
                        self.bank_id,
                        mid,
                        str(it["source_record_id"]),
                        str(it["target_definition"]),
                        int(it["predicted_class"]),
                        int(it["observed_label"]),
                        str(it["verification_due_at"]),
                        rel_at,
                        prov,
                        str(it["verification_caveat"]),
                        outcome_val,
                        "ELIGIBLE",
                        now_utc,
                    )
                )
                ins_fl.append(
                    (
                        elig_id,
                        pid,
                        self.bank_id,
                        str(it["source_record_id"]),
                        eid,
                        mid,
                        str(it["model_version"]),
                        schema_v,
                        int(it["observed_label"]),
                        prov,
                        outcome_val,
                        f_ref,
                        rel_at,
                        now_utc,
                    )
                )
                upd_pred.append((FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL.value, pid))
                ins_tr.append(
                    (
                        "prediction",
                        pid,
                        self.bank_id,
                        mid,
                        FeedbackLifecycleState.AWAITING_VERIFICATION.value,
                        FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL.value,
                        rel_at,
                        now_utc,
                        prov,
                        f"outcome={outcome_val}",
                    )
                )

            if ins_vo:
                conn.executemany(
                    "UPDATE pending_verifications SET verification_status = ?, updated_at_sim_ts = ? WHERE prediction_id = ?",
                    upd_pv,
                )
                conn.executemany(
                    """
                    INSERT INTO verification_outcomes (
                        prediction_id, bank_id, model_id, source_record_id, target_definition,
                        predicted_class, observed_label, verification_due_at,
                        verification_released_at, verification_provenance, verification_caveat,
                        classification_outcome, training_eligibility, recorded_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ins_vo,
                )
                conn.executemany(
                    """
                    INSERT INTO fl_eligibility_pool (
                        eligibility_id, prediction_id, bank_id, source_record_id, event_id,
                        model_id, model_version, feature_schema_version, observed_label,
                        verification_provenance, classification_outcome,
                        feature_reconstruction_ref, eligible_at_sim_ts,
                        consumption_status, training_round_id, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'UNCONSUMED', NULL, ?)
                    """,
                    ins_fl,
                )
                conn.executemany(
                    "UPDATE predictions SET lifecycle_state = ? WHERE prediction_id = ?",
                    upd_pred,
                )
                conn.executemany(
                    """
                    INSERT INTO state_transitions (
                        entity_type, entity_id, bank_id, model_id, from_state, to_state,
                        sim_timestamp, wall_timestamp_utc, provenance, note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ins_tr,
                )
            return len(ins_vo)

    def reserve_eligible_feedback(
        self,
        *,
        model_id: str,
        expected_feature_schema_version: str,
        cutoff_timestamp: str,
        training_round_id: str,
    ) -> List[Dict[str, Any]]:
        """Phase 5 atomic reservation: claims UNCONSUMED eligible rows for training_round_id.

        Idempotent: if training_round_id already holds RESERVED rows (e.g., retry after crash
        before commit), returns those exact reserved rows without double-claiming.
        Prevents concurrent rounds from claiming the same rows.
        """
        if not training_round_id or not str(training_round_id).strip():
            raise ValueError("training_round_id must be a non-empty string.")
        cutoff_dt = parse_iso_timestamp(cutoff_timestamp)

        with self._connect() as conn:
            # First check if this round_id ALREADY committed consumption (idempotency guard)
            committed_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM training_consumption_history WHERE training_round_id = ? AND model_id = ?",
                    (training_round_id, model_id),
                ).fetchone()[0]
            )
            if committed_cnt > 0:
                return []

            # Fetch any rows already RESERVED by this exact training_round_id OR UNCONSUMED eligible rows
            rows = conn.execute(
                """
                SELECT
                    f.eligibility_id,
                    f.prediction_id,
                    f.bank_id,
                    f.source_record_id,
                    f.event_id,
                    f.model_id,
                    f.model_version,
                    f.feature_schema_version,
                    f.observed_label,
                    f.verification_provenance,
                    f.classification_outcome,
                    f.feature_reconstruction_ref,
                    f.eligible_at_sim_ts,
                    f.consumption_status,
                    f.training_round_id,
                    e.event_timestamp,
                    e.source_partition,
                    e.feature_payload_json,
                    p.predicted_class,
                    p.raw_model_score,
                    p.causality_mode
                FROM fl_eligibility_pool f
                JOIN incoming_events e ON e.event_id = f.event_id
                JOIN predictions p ON p.prediction_id = f.prediction_id
                WHERE f.bank_id = ?
                  AND f.model_id = ?
                  AND f.feature_schema_version = ?
                  AND p.lifecycle_state = ?
                  AND e.source_partition = ?
                  AND (
                      f.consumption_status = 'UNCONSUMED'
                      OR (f.consumption_status = 'RESERVED' AND f.training_round_id = ?)
                  )
                ORDER BY f.eligible_at_sim_ts ASC, f.prediction_id ASC
                """,
                (
                    self.bank_id,
                    model_id,
                    expected_feature_schema_version,
                    FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL.value,
                    ALLOWED_REPLAY_PARTITION,
                    training_round_id,
                ),
            ).fetchall()

            claimed: List[Dict[str, Any]] = []
            pids_to_reserve: List[Tuple[str, str]] = []
            for r in rows:
                d = dict(r)
                if parse_iso_timestamp(d["eligible_at_sim_ts"]) <= cutoff_dt:
                    if d["consumption_status"] == "UNCONSUMED":
                        pids_to_reserve.append((training_round_id, d["prediction_id"]))
                    d["consumption_status"] = "RESERVED"
                    d["training_round_id"] = training_round_id
                    d["feature_payload"] = json.loads(d.pop("feature_payload_json"))
                    claimed.append(d)

            if pids_to_reserve:
                conn.executemany(
                    """
                    UPDATE fl_eligibility_pool
                    SET consumption_status = 'RESERVED', training_round_id = ?
                    WHERE prediction_id = ? AND consumption_status = 'UNCONSUMED'
                    """,
                    pids_to_reserve,
                )
            return claimed

    def commit_reserved_feedback(
        self,
        *,
        model_id: str,
        training_round_id: str,
        consumed_at_sim_ts: str,
    ) -> int:
        """Atomically commits RESERVED feedback for training_round_id -> CONSUMED_BY_FL.

        Called ONLY after successful global aggregation and durable candidate artifact creation.
        Idempotent on repeat calls for the same training_round_id.
        """
        now_utc = _utc_now()
        with self._connect() as conn:
            reserved_rows = conn.execute(
                """
                SELECT prediction_id
                FROM fl_eligibility_pool
                WHERE bank_id = ? AND model_id = ?
                  AND consumption_status = 'RESERVED'
                  AND training_round_id = ?
                ORDER BY prediction_id ASC
                """,
                (self.bank_id, model_id, training_round_id),
            ).fetchall()
            if not reserved_rows:
                return 0

            pids = [str(r["prediction_id"]) for r in reserved_rows]
            # Validate state machine transition explicitly (allow_fl_consumption=True in Phase 5)
            validate_transition(
                FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL,
                FeedbackLifecycleState.CONSUMED_BY_FL,
                allow_fl_consumption=True,
            )

            conn.executemany(
                """
                UPDATE fl_eligibility_pool
                SET consumption_status = 'CONSUMED_BY_FL'
                WHERE prediction_id = ? AND training_round_id = ? AND consumption_status = 'RESERVED'
                """,
                [(pid, training_round_id) for pid in pids],
            )
            conn.executemany(
                "UPDATE predictions SET lifecycle_state = ? WHERE prediction_id = ?",
                [(FeedbackLifecycleState.CONSUMED_BY_FL.value, pid) for pid in pids],
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO training_consumption_history (
                    consumption_id, training_round_id, prediction_id, bank_id,
                    model_id, consumed_at_sim_ts, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        f"FL_CONS_{uuid.uuid4().hex[:12].upper()}",
                        training_round_id,
                        pid,
                        self.bank_id,
                        model_id,
                        consumed_at_sim_ts,
                        now_utc,
                    )
                    for pid in pids
                ],
            )
            conn.executemany(
                """
                INSERT INTO state_transitions (
                    entity_type, entity_id, bank_id, model_id, from_state, to_state,
                    sim_timestamp, wall_timestamp_utc, provenance, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        "prediction",
                        pid,
                        self.bank_id,
                        model_id,
                        FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL.value,
                        FeedbackLifecycleState.CONSUMED_BY_FL.value,
                        consumed_at_sim_ts,
                        now_utc,
                        f"PHASE5_FL_ROUND:{training_round_id}",
                        "Committed after durable global candidate artifact creation.",
                    )
                    for pid in pids
                ],
            )
            return len(pids)

    def rollback_reserved_feedback(
        self,
        *,
        model_id: str,
        training_round_id: str,
    ) -> int:
        """Releases RESERVED feedback back to UNCONSUMED on failed/skipped rounds (zero loss)."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE fl_eligibility_pool
                SET consumption_status = 'UNCONSUMED', training_round_id = NULL
                WHERE bank_id = ? AND model_id = ?
                  AND consumption_status = 'RESERVED'
                  AND training_round_id = ?
                """,
                (self.bank_id, model_id, training_round_id),
            )
            return int(cur.rowcount)

    def get_consumption_audit(self, model_id: Optional[str] = None) -> Dict[str, Any]:
        """Returns bank-local consumption & reservation audit counts per training_round_id."""
        with self._connect() as conn:
            if model_id:
                by_round = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT training_round_id, model_id, COUNT(*) AS consumed_count,
                               MIN(consumed_at_sim_ts) AS consumed_at_sim_ts
                        FROM training_consumption_history
                        WHERE model_id = ?
                        GROUP BY training_round_id, model_id
                        ORDER BY MIN(recorded_at_utc) ASC
                        """,
                        (model_id,),
                    ).fetchall()
                ]
                status_counts = {
                    str(r["consumption_status"]): int(r["cnt"])
                    for r in conn.execute(
                        """
                        SELECT consumption_status, COUNT(*) AS cnt
                        FROM fl_eligibility_pool
                        WHERE model_id = ?
                        GROUP BY consumption_status
                        """,
                        (model_id,),
                    ).fetchall()
                }
            else:
                by_round = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT training_round_id, model_id, COUNT(*) AS consumed_count,
                               MIN(consumed_at_sim_ts) AS consumed_at_sim_ts
                        FROM training_consumption_history
                        GROUP BY training_round_id, model_id
                        ORDER BY MIN(recorded_at_utc) ASC
                        """
                    ).fetchall()
                ]
                status_counts = {
                    str(r["consumption_status"]): int(r["cnt"])
                    for r in conn.execute(
                        """
                        SELECT consumption_status, COUNT(*) AS cnt
                        FROM fl_eligibility_pool
                        GROUP BY consumption_status
                        """
                    ).fetchall()
                }
        return {
            "bank_id": self.bank_id,
            "pool_status_counts": status_counts,
            "consumed_by_round": by_round,
        }


class OrchestratorStateStore:
    """Central non-sensitive simulator clock & orchestration index (ZERO labels, ZERO raw features)."""

    def __init__(self, db_path: Path) -> None:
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
                CREATE TABLE IF NOT EXISTS simulation_clock (
                    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                    simulation_id TEXT NOT NULL,
                    initial_timestamp TEXT NOT NULL,
                    current_timestamp TEXT NOT NULL,
                    allowed_partition TEXT NOT NULL,
                    status TEXT NOT NULL,
                    clock_advances_count INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS clock_history (
                    step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_timestamp TEXT NOT NULL,
                    to_timestamp TEXT NOT NULL,
                    reason TEXT,
                    labels_released_count INTEGER NOT NULL DEFAULT 0,
                    recorded_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS orchestration_index (
                    event_id TEXT PRIMARY KEY,
                    source_record_id TEXT NOT NULL,
                    bank_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_timestamp TEXT NOT NULL,
                    source_partition TEXT NOT NULL,
                    status TEXT NOT NULL,
                    replayed_at_sim_ts TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prediction_lookup_index (
                    prediction_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    bank_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                """
            )

    def get_clock_state(self) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM simulation_clock WHERE singleton_id = 1").fetchone()
            return dict(row) if row is not None else None

    def initialize_clock(self, initial_timestamp: str, *, simulation_id: Optional[str] = None) -> Dict[str, Any]:
        norm_ts = parse_iso_timestamp(initial_timestamp).replace(microsecond=0).isoformat()
        now_utc = _utc_now()
        sim_id = simulation_id or f"SIM_{uuid.uuid4().hex[:10].upper()}"
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM simulation_clock WHERE singleton_id = 1").fetchone()
            if existing is not None:
                return dict(existing)
            conn.execute(
                """
                INSERT INTO simulation_clock (
                    singleton_id, simulation_id, initial_timestamp, current_timestamp,
                    allowed_partition, status, clock_advances_count, created_at_utc, updated_at_utc
                ) VALUES (1, ?, ?, ?, ?, 'INITIALIZED', 0, ?, ?)
                """,
                (sim_id, norm_ts, norm_ts, ALLOWED_REPLAY_PARTITION, now_utc, now_utc),
            )
            return dict(conn.execute("SELECT * FROM simulation_clock WHERE singleton_id = 1").fetchone())

    def advance_clock(
        self,
        target_timestamp: str,
        *,
        reason: str = "",
        labels_released_count: int = 0,
    ) -> Tuple[Dict[str, Any], bool]:
        """Advances the monotonic simulated clock deterministically.

        Rejects backward timestamps (ValueError). Idempotent when target == current.
        Returns (clock_state_dict, did_advance).
        """
        target_dt = parse_iso_timestamp(target_timestamp).replace(microsecond=0)
        target_iso = target_dt.isoformat()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM simulation_clock WHERE singleton_id = 1").fetchone()
            if row is None:
                raise RuntimeError("Simulation clock is not initialized. Call initialize() first.")
            curr_iso = str(row["current_timestamp"])
            curr_dt = parse_iso_timestamp(curr_iso)
            if target_dt < curr_dt:
                raise ValueError(
                    f"Backward clock advancement prohibited: target ({target_iso}) < current ({curr_iso})."
                )
            if target_dt == curr_dt:
                return dict(row), False
            now_utc = _utc_now()
            conn.execute(
                """
                UPDATE simulation_clock
                SET current_timestamp = ?,
                    clock_advances_count = clock_advances_count + 1,
                    status = 'ACTIVE',
                    updated_at_utc = ?
                WHERE singleton_id = 1
                """,
                (target_iso, now_utc),
            )
            conn.execute(
                """
                INSERT INTO clock_history (
                    from_timestamp, to_timestamp, reason, labels_released_count, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (curr_iso, target_iso, reason, int(labels_released_count), now_utc),
            )
            updated = dict(conn.execute("SELECT * FROM simulation_clock WHERE singleton_id = 1").fetchone())
            return updated, True

    def update_last_clock_release_count(self, labels_released_count: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE clock_history
                SET labels_released_count = ?
                WHERE step_id = (SELECT MAX(step_id) FROM clock_history)
                """,
                (int(labels_released_count),),
            )

    def register_event_and_predictions(
        self,
        *,
        event_id: str,
        source_record_id: str,
        bank_id: str,
        event_type: str,
        event_timestamp: str,
        source_partition: str,
        status: str,
        replayed_at_sim_ts: str,
        prediction_pointers: List[Tuple[str, str, str]],
    ) -> None:
        """Records strictly non-sensitive orchestration metadata (ZERO labels, ZERO features)."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO orchestration_index (
                    event_id, source_record_id, bank_id, event_type,
                    event_timestamp, source_partition, status, replayed_at_sim_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    source_record_id,
                    bank_id,
                    event_type,
                    event_timestamp,
                    source_partition,
                    status,
                    replayed_at_sim_ts,
                ),
            )
            for pid, mid, p_status in prediction_pointers:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO prediction_lookup_index (
                        prediction_id, event_id, bank_id, model_id, status
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (pid, event_id, bank_id, mid, p_status),
                )

    def update_prediction_status(self, prediction_id: str, new_status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE prediction_lookup_index SET status = ? WHERE prediction_id = ?",
                (new_status, prediction_id),
            )

    def register_events_and_predictions_batch(
        self,
        event_rows: List[Tuple[str, str, str, str, str, str, str, str]],
        pointer_rows: List[Tuple[str, str, str, str, str]],
    ) -> None:
        """Batch-registers non-sensitive orchestration metadata in one transaction (ZERO labels/features)."""
        if not event_rows and not pointer_rows:
            return
        with self._connect() as conn:
            if event_rows:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO orchestration_index (
                        event_id, source_record_id, bank_id, event_type,
                        event_timestamp, source_partition, status, replayed_at_sim_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    event_rows,
                )
            if pointer_rows:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO prediction_lookup_index (
                        prediction_id, event_id, bank_id, model_id, status
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    pointer_rows,
                )

    def update_predictions_status_batch(self, prediction_ids: List[str], new_status: str) -> None:
        if not prediction_ids:
            return
        with self._connect() as conn:
            conn.executemany(
                "UPDATE prediction_lookup_index SET status = ? WHERE prediction_id = ?",
                [(new_status, pid) for pid in prediction_ids],
            )

    def lookup_prediction_bank(self, prediction_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM prediction_lookup_index WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_index_counts(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total_events = int(conn.execute("SELECT COUNT(*) FROM orchestration_index").fetchone()[0])
            total_preds = int(conn.execute("SELECT COUNT(*) FROM prediction_lookup_index").fetchone()[0])
            by_bank = {
                r["bank_id"]: int(r["cnt"])
                for r in conn.execute(
                    "SELECT bank_id, COUNT(*) AS cnt FROM orchestration_index GROUP BY bank_id"
                ).fetchall()
            }
            history_rows = conn.execute(
                "SELECT from_timestamp, to_timestamp, reason, labels_released_count FROM clock_history ORDER BY step_id ASC"
            ).fetchall()
        return {
            "total_replayed_events": total_events,
            "total_prediction_pointers": total_preds,
            "events_by_bank": by_bank,
            "clock_history": [dict(r) for r in history_rows],
        }
