"""SAFARI Recovery Phase R4 — Physically Isolated Per-Bank Verification & Feedback SQLite Store.

Each simulated bank (client_1, client_2, client_3) owns a dedicated SQLite database under
`serving/simulation_data/r4_feedback/<bank_id>/bank_verification_feedback.db`.

Hard invariants:
  - Strictly isolated from historical `app_fl/sites_data/client_*/feedback.db` (zero writes there).
  - Separate tables for APP (`bank_app_events`), NPA (`bank_npa_events`), and audit history (`bank_audit_log`).
  - Bank identity immutability: a store opened for `client_1` refuses any cross-bank record read/write
    with `BankIsolationViolationError`.
  - Atomic transaction boundaries for every state transition and verification update.
  - Uniqueness constraint on `(event_id, model_version)` guarantees zero duplicate feedback rows.
  - Historical predictions and verified labels are never overwritten or silently mutated.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from serving.stream.schemas import BANK_IDS

from .schemas import (
    BankIsolationViolationError,
    ClassificationOutcome,
    VerificationLifecycleStatus,
    assert_valid_transition,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BankVerificationStore:
    """Physically isolated bank-local verification & feedback SQLite database for one simulated bank."""

    def __init__(self, *, bank_id: str, db_path: Path) -> None:
        if bank_id not in BANK_IDS:
            raise ValueError(f"Unknown simulated bank_id '{bank_id}'. Expected one of {BANK_IDS}.")
        self.bank_id = bank_id
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _assert_same_bank(self, requested_bank_id: str) -> None:
        if requested_bank_id != self.bank_id:
            raise BankIsolationViolationError(
                f"Cross-bank isolation violation: bank store '{self.bank_id}' refused access for '{requested_bank_id}'."
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute("PRAGMA foreign_keys = ON")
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
                CREATE TABLE IF NOT EXISTS bank_app_events (
                    record_pk INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_id TEXT NOT NULL DEFAULT 'APP_MODEL_B_ABLATED',
                    source_record_reference TEXT NOT NULL,
                    simulated_bank_id TEXT NOT NULL,
                    stream_id TEXT NOT NULL,
                    sequence_index INTEGER NOT NULL,
                    original_event_time_or_step INTEGER NOT NULL,
                    original_partition_role TEXT NOT NULL,
                    experiment_partition_role TEXT NOT NULL,
                    historical_exposure_status TEXT NOT NULL,
                    routing_record_id TEXT NOT NULL,
                    routing_policy_version TEXT NOT NULL,
                    routing_outcome TEXT NOT NULL,
                    routing_assessment TEXT NOT NULL,
                    feature_schema_version TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    prediction_probability REAL NOT NULL,
                    predicted_class_strict INTEGER NOT NULL,
                    predicted_class_standard INTEGER NOT NULL,
                    threshold_strict REAL NOT NULL,
                    threshold_standard REAL NOT NULL,
                    threshold_provenance_json TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    decision_label TEXT NOT NULL,
                    simulated_prediction_time_utc TEXT NOT NULL,
                    scheduled_verification_due_utc TEXT NOT NULL,
                    verification_delay_days INTEGER NOT NULL,
                    timing_semantics_note TEXT NOT NULL,
                    lifecycle_status TEXT NOT NULL,
                    verified_at_utc TEXT,
                    verified_label INTEGER,
                    verified_target_name TEXT,
                    verified_aux_components_json TEXT,
                    verification_provenance TEXT,
                    outcome_strict TEXT,
                    outcome_standard TEXT,
                    feedback_training_eligible INTEGER NOT NULL DEFAULT 0,
                    ineligibility_reason TEXT,
                    fl_consumption_status TEXT NOT NULL DEFAULT 'NOT_CONSUMED',
                    fl_consumed_round INTEGER,
                    data_provenance_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    UNIQUE (event_id, model_version)
                );

                CREATE INDEX IF NOT EXISTS idx_bank_app_status
                    ON bank_app_events(lifecycle_status, scheduled_verification_due_utc);
                CREATE INDEX IF NOT EXISTS idx_bank_app_eligible
                    ON bank_app_events(feedback_training_eligible, fl_consumption_status);

                CREATE TABLE IF NOT EXISTS bank_npa_events (
                    record_pk INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_id TEXT NOT NULL DEFAULT 'NPA_REF_LGBM_50',
                    source_record_reference TEXT NOT NULL,
                    simulated_bank_id TEXT NOT NULL,
                    stream_id TEXT NOT NULL,
                    sequence_index INTEGER NOT NULL,
                    original_partition_role TEXT NOT NULL,
                    experiment_partition_role TEXT NOT NULL,
                    historical_exposure_status TEXT NOT NULL,
                    routing_record_id TEXT NOT NULL,
                    routing_policy_version TEXT NOT NULL,
                    routing_outcome TEXT NOT NULL,
                    routing_assessment TEXT NOT NULL,
                    feature_schema_version TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    execution_scope TEXT NOT NULL,
                    executed_real_inference INTEGER NOT NULL DEFAULT 0,
                    prediction_score REAL,
                    predicted_class INTEGER,
                    operating_threshold REAL,
                    risk_band TEXT,
                    npa_three_state_json TEXT NOT NULL,
                    simulated_prediction_time_utc TEXT NOT NULL,
                    lifecycle_status TEXT NOT NULL DEFAULT 'NO_AUTHORIZED_GROUND_TRUTH',
                    ground_truth_status TEXT NOT NULL DEFAULT 'NO_AUTHORIZED_GROUND_TRUTH',
                    verified_label INTEGER CHECK (verified_label IS NULL),
                    classification_outcome TEXT CHECK (classification_outcome IS NULL),
                    feedback_training_eligible INTEGER NOT NULL DEFAULT 0 CHECK (feedback_training_eligible = 0),
                    fl_consumption_status TEXT NOT NULL DEFAULT 'NOT_APPLICABLE',
                    timing_semantics_note TEXT NOT NULL,
                    data_provenance_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    UNIQUE (event_id, model_version)
                );

                CREATE TABLE IF NOT EXISTS bank_audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    from_status TEXT,
                    to_status TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    simulated_clock_utc TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_bank_audit_event
                    ON bank_audit_log(event_id, audit_id);
                """
            )

    @staticmethod
    def _row_to_app_dict(row: sqlite3.Row, *, include_labels: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "event_id": str(row["event_id"]),
            "model_version": str(row["model_version"]),
            "model_id": str(row["model_id"]),
            "source_record_reference": str(row["source_record_reference"]),
            "simulated_bank_id": str(row["simulated_bank_id"]),
            "stream_id": str(row["stream_id"]),
            "sequence_index": int(row["sequence_index"]),
            "original_event_time_or_step": int(row["original_event_time_or_step"]),
            "original_partition_role": str(row["original_partition_role"]),
            "experiment_partition_role": str(row["experiment_partition_role"]),
            "historical_exposure_status": str(row["historical_exposure_status"]),
            "routing_record_id": str(row["routing_record_id"]),
            "routing_policy_version": str(row["routing_policy_version"]),
            "routing_outcome": str(row["routing_outcome"]),
            "routing_assessment": str(row["routing_assessment"]),
            "feature_schema_version": str(row["feature_schema_version"]),
            "features": json.loads(row["features_json"]),
            "prediction_probability": float(row["prediction_probability"]),
            "predicted_class_strict": int(row["predicted_class_strict"]),
            "predicted_class_standard": int(row["predicted_class_standard"]),
            "threshold_strict": float(row["threshold_strict"]),
            "threshold_standard": float(row["threshold_standard"]),
            "threshold_provenance": json.loads(row["threshold_provenance_json"]),
            "risk_level": str(row["risk_level"]),
            "decision_label": str(row["decision_label"]),
            "simulated_prediction_time_utc": str(row["simulated_prediction_time_utc"]),
            "scheduled_verification_due_utc": str(row["scheduled_verification_due_utc"]),
            "verification_delay_days": int(row["verification_delay_days"]),
            "timing_semantics_note": str(row["timing_semantics_note"]),
            "lifecycle_status": str(row["lifecycle_status"]),
            "verified_at_utc": row["verified_at_utc"],
            "feedback_training_eligible": bool(row["feedback_training_eligible"]),
            "ineligibility_reason": row["ineligibility_reason"],
            "fl_consumption_status": str(row["fl_consumption_status"]),
            "fl_consumed_round": row["fl_consumed_round"],
            "data_provenance": json.loads(row["data_provenance_json"]),
            "created_at_utc": str(row["created_at_utc"]),
            "updated_at_utc": str(row["updated_at_utc"]),
        }
        if include_labels:
            out["verified_label"] = row["verified_label"]
            out["verified_target_name"] = row["verified_target_name"]
            out["verified_aux_components"] = (
                json.loads(row["verified_aux_components_json"]) if row["verified_aux_components_json"] else None
            )
            out["verification_provenance"] = row["verification_provenance"]
            out["outcome_strict"] = row["outcome_strict"]
            out["outcome_standard"] = row["outcome_standard"]
        return out

    @staticmethod
    def _row_to_npa_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "event_id": str(row["event_id"]),
            "model_version": str(row["model_version"]),
            "model_id": str(row["model_id"]),
            "source_record_reference": str(row["source_record_reference"]),
            "simulated_bank_id": str(row["simulated_bank_id"]),
            "stream_id": str(row["stream_id"]),
            "sequence_index": int(row["sequence_index"]),
            "original_partition_role": str(row["original_partition_role"]),
            "experiment_partition_role": str(row["experiment_partition_role"]),
            "historical_exposure_status": str(row["historical_exposure_status"]),
            "routing_record_id": str(row["routing_record_id"]),
            "routing_policy_version": str(row["routing_policy_version"]),
            "routing_outcome": str(row["routing_outcome"]),
            "routing_assessment": str(row["routing_assessment"]),
            "feature_schema_version": str(row["feature_schema_version"]),
            "features": json.loads(row["features_json"]),
            "execution_scope": str(row["execution_scope"]),
            "executed_real_inference": bool(row["executed_real_inference"]),
            "prediction_score": row["prediction_score"],
            "predicted_class": row["predicted_class"],
            "operating_threshold": row["operating_threshold"],
            "risk_band": row["risk_band"],
            "npa_three_state": json.loads(row["npa_three_state_json"]),
            "simulated_prediction_time_utc": str(row["simulated_prediction_time_utc"]),
            "lifecycle_status": str(row["lifecycle_status"]),
            "ground_truth_status": str(row["ground_truth_status"]),
            "verified_label": None,
            "classification_outcome": None,
            "feedback_training_eligible": False,
            "fl_consumption_status": str(row["fl_consumption_status"]),
            "timing_semantics_note": str(row["timing_semantics_note"]),
            "data_provenance": json.loads(row["data_provenance_json"]),
            "created_at_utc": str(row["created_at_utc"]),
        }

    def record_app_prediction_idempotent(
        self,
        rec: Dict[str, Any],
        *,
        simulated_clock_utc: str,
        initial_post_record_status: VerificationLifecycleStatus,
        ineligibility_reason: Optional[str] = None,
    ) -> bool:
        """Atomically records a persisted R3 APP prediction (PREDICTION_RECORDED -> AWAITING_VERIFICATION / TRAINING_INELIGIBLE).

        Returns True if newly inserted, False if already present (idempotent replay; never mutates existing row!).
        """
        self._assert_same_bank(str(rec["simulated_bank_id"]))
        assert_valid_transition(
            VerificationLifecycleStatus.PREDICTION_RECORDED,
            initial_post_record_status,
            event_id=str(rec["event_id"]),
        )
        now_utc = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT record_pk FROM bank_app_events WHERE event_id = ? AND model_version = ?",
                (rec["event_id"], rec["model_version"]),
            ).fetchone()
            if existing is not None:
                return False

            conn.execute(
                """
                INSERT INTO bank_app_events (
                    event_id, model_version, model_id, source_record_reference, simulated_bank_id,
                    stream_id, sequence_index, original_event_time_or_step, original_partition_role,
                    experiment_partition_role, historical_exposure_status, routing_record_id,
                    routing_policy_version, routing_outcome, routing_assessment, feature_schema_version,
                    features_json, prediction_probability, predicted_class_strict, predicted_class_standard,
                    threshold_strict, threshold_standard, threshold_provenance_json, risk_level,
                    decision_label, simulated_prediction_time_utc, scheduled_verification_due_utc,
                    verification_delay_days, timing_semantics_note, lifecycle_status,
                    feedback_training_eligible, ineligibility_reason, fl_consumption_status,
                    data_provenance_json, created_at_utc, updated_at_utc
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, 'NOT_CONSUMED', ?, ?, ?
                )
                """,
                (
                    rec["event_id"],
                    rec["model_version"],
                    rec["model_id"],
                    rec["source_record_reference"],
                    rec["simulated_bank_id"],
                    rec["stream_id"],
                    int(rec["sequence_index"]),
                    int(rec["original_event_time_or_step"]),
                    rec["original_partition_role"],
                    rec["experiment_partition_role"],
                    rec["historical_exposure_status"],
                    rec["routing_record_id"],
                    rec["routing_policy_version"],
                    rec["routing_outcome"],
                    rec["routing_assessment"],
                    rec["feature_schema_version"],
                    json.dumps(rec["features"], sort_keys=True),
                    float(rec["prediction_probability"]),
                    int(rec["predicted_class_strict"]),
                    int(rec["predicted_class_standard"]),
                    float(rec["threshold_strict"]),
                    float(rec["threshold_standard"]),
                    json.dumps(rec["threshold_provenance"], sort_keys=True),
                    rec["risk_level"],
                    rec["decision_label"],
                    rec["simulated_prediction_time_utc"],
                    rec["scheduled_verification_due_utc"],
                    int(rec["verification_delay_days"]),
                    rec["timing_semantics_note"],
                    initial_post_record_status.value,
                    ineligibility_reason,
                    json.dumps(rec["data_provenance"], sort_keys=True),
                    now_utc,
                    now_utc,
                ),
            )
            # Record explicit two-step audit trail: None -> PREDICTION_RECORDED -> initial_post_record_status
            conn.executemany(
                """
                INSERT INTO bank_audit_log (
                    event_id, model_family, model_version, from_status, to_status,
                    actor, reason, simulated_clock_utc, recorded_at_utc
                ) VALUES (?, 'APP', ?, ?, ?, 'R4_INGESTION', ?, ?, ?)
                """,
                [
                    (
                        rec["event_id"],
                        rec["model_version"],
                        None,
                        VerificationLifecycleStatus.PREDICTION_RECORDED.value,
                        "Persisted R3 genuine APP_B_v1 prediction with unmodified 39-feature vector (label hidden).",
                        simulated_clock_utc,
                        now_utc,
                    ),
                    (
                        rec["event_id"],
                        rec["model_version"],
                        VerificationLifecycleStatus.PREDICTION_RECORDED.value,
                        initial_post_record_status.value,
                        (
                            f"Scheduled simulated delayed verification due at {rec['scheduled_verification_due_utc']}."
                            if initial_post_record_status == VerificationLifecycleStatus.AWAITING_VERIFICATION
                            else (ineligibility_reason or "Marked TRAINING_INELIGIBLE by governance rules.")
                        ),
                        simulated_clock_utc,
                        now_utc,
                    ),
                ],
            )
            return True

    def record_npa_event_idempotent(
        self,
        rec: Dict[str, Any],
        *,
        simulated_clock_utc: str,
    ) -> bool:
        """Atomically preserves bank-local NPA event/prediction history with NO_AUTHORIZED_GROUND_TRUTH."""
        self._assert_same_bank(str(rec["simulated_bank_id"]))
        now_utc = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT record_pk FROM bank_npa_events WHERE event_id = ? AND model_version = ?",
                (rec["event_id"], rec["model_version"]),
            ).fetchone()
            if existing is not None:
                return False

            conn.execute(
                """
                INSERT INTO bank_npa_events (
                    event_id, model_version, model_id, source_record_reference, simulated_bank_id,
                    stream_id, sequence_index, original_partition_role, experiment_partition_role,
                    historical_exposure_status, routing_record_id, routing_policy_version,
                    routing_outcome, routing_assessment, feature_schema_version, features_json,
                    execution_scope, executed_real_inference, prediction_score, predicted_class,
                    operating_threshold, risk_band, npa_three_state_json,
                    simulated_prediction_time_utc, lifecycle_status, ground_truth_status,
                    verified_label, classification_outcome, feedback_training_eligible,
                    fl_consumption_status, timing_semantics_note, data_provenance_json, created_at_utc
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    'NO_AUTHORIZED_GROUND_TRUTH', 'NO_AUTHORIZED_GROUND_TRUTH',
                    NULL, NULL, 0, 'NOT_APPLICABLE', ?, ?, ?
                )
                """,
                (
                    rec["event_id"],
                    rec["model_version"],
                    rec["model_id"],
                    rec["source_record_reference"],
                    rec["simulated_bank_id"],
                    rec["stream_id"],
                    int(rec["sequence_index"]),
                    rec["original_partition_role"],
                    rec["experiment_partition_role"],
                    rec["historical_exposure_status"],
                    rec["routing_record_id"],
                    rec["routing_policy_version"],
                    rec["routing_outcome"],
                    rec["routing_assessment"],
                    rec["feature_schema_version"],
                    json.dumps(rec["features"], sort_keys=True),
                    rec["execution_scope"],
                    1 if rec["executed_real_inference"] else 0,
                    rec.get("prediction_score"),
                    rec.get("predicted_class"),
                    rec.get("operating_threshold"),
                    rec.get("risk_band"),
                    json.dumps(rec["npa_three_state"], sort_keys=True),
                    rec["simulated_prediction_time_utc"],
                    rec["timing_semantics_note"],
                    json.dumps(rec["data_provenance"], sort_keys=True),
                    now_utc,
                ),
            )
            conn.execute(
                """
                INSERT INTO bank_audit_log (
                    event_id, model_family, model_version, from_status, to_status,
                    actor, reason, simulated_clock_utc, recorded_at_utc
                ) VALUES (?, 'NPA', ?, NULL, 'NO_AUTHORIZED_GROUND_TRUTH', 'R4_INGESTION', ?, ?, ?)
                """,
                (
                    rec["event_id"],
                    rec["model_version"],
                    "Preserved NPA synthetic contract fixture history; excluded from ground-truth verification and FL feedback.",
                    simulated_clock_utc,
                    now_utc,
                ),
            )
            return True

    def mark_due_app_events(self, *, current_clock_utc: str) -> int:
        """Transitions AWAITING_VERIFICATION APP events whose due timestamp <= current_clock_utc into VERIFICATION_DUE."""
        now_utc = _utc_now()
        transitioned = 0
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, model_version, scheduled_verification_due_utc
                FROM bank_app_events
                WHERE lifecycle_status = ?
                  AND scheduled_verification_due_utc <= ?
                ORDER BY sequence_index ASC
                """,
                (VerificationLifecycleStatus.AWAITING_VERIFICATION.value, current_clock_utc),
            ).fetchall()
            for r in rows:
                assert_valid_transition(
                    VerificationLifecycleStatus.AWAITING_VERIFICATION,
                    VerificationLifecycleStatus.VERIFICATION_DUE,
                    event_id=str(r["event_id"]),
                )
                conn.execute(
                    """
                    UPDATE bank_app_events
                    SET lifecycle_status = ?, updated_at_utc = ?
                    WHERE event_id = ? AND model_version = ? AND lifecycle_status = ?
                    """,
                    (
                        VerificationLifecycleStatus.VERIFICATION_DUE.value,
                        now_utc,
                        r["event_id"],
                        r["model_version"],
                        VerificationLifecycleStatus.AWAITING_VERIFICATION.value,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO bank_audit_log (
                        event_id, model_family, model_version, from_status, to_status,
                        actor, reason, simulated_clock_utc, recorded_at_utc
                    ) VALUES (?, 'APP', ?, ?, ?, 'SIMULATED_CLOCK', ?, ?, ?)
                    """,
                    (
                        r["event_id"],
                        r["model_version"],
                        VerificationLifecycleStatus.AWAITING_VERIFICATION.value,
                        VerificationLifecycleStatus.VERIFICATION_DUE.value,
                        f"Simulated clock reached/passed scheduled due time ({r['scheduled_verification_due_utc']}).",
                        current_clock_utc,
                        now_utc,
                    ),
                )
                transitioned += 1
        return transitioned

    def list_due_app_events(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM bank_app_events
                WHERE lifecycle_status = ?
                ORDER BY sequence_index ASC
                """,
                (VerificationLifecycleStatus.VERIFICATION_DUE.value,),
            ).fetchall()
        return [self._row_to_app_dict(r, include_labels=False) for r in rows]

    def finalize_app_verification_atomic(
        self,
        *,
        event_id: str,
        model_version: str,
        verified_label: int,
        verified_target_name: str,
        verified_aux_components: Dict[str, int],
        verification_provenance: str,
        outcome_strict: ClassificationOutcome,
        outcome_standard: ClassificationOutcome,
        eligible_for_feedback: bool,
        ineligibility_reason: Optional[str],
        simulated_clock_utc: str,
        fail_before_commit_hook: Optional[Any] = None,
    ) -> bool:
        """Atomically transitions VERIFICATION_DUE -> VERIFIED -> (FEEDBACK_CANDIDATE | TRAINING_INELIGIBLE).

        Idempotent: refuses to overwrite already-verified records (returns False).
        Crash-consistent: if fail_before_commit_hook raises, transaction rolls back completely and
        record stays VERIFICATION_DUE for safe retry.
        """
        final_status = (
            VerificationLifecycleStatus.FEEDBACK_CANDIDATE
            if eligible_for_feedback
            else VerificationLifecycleStatus.TRAINING_INELIGIBLE
        )
        now_utc = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT lifecycle_status, verified_label, simulated_bank_id
                FROM bank_app_events
                WHERE event_id = ? AND model_version = ?
                """,
                (event_id, model_version),
            ).fetchone()
            if row is None:
                raise KeyError(f"APP event '{event_id}' ({model_version}) not found in bank '{self.bank_id}'.")
            self._assert_same_bank(str(row["simulated_bank_id"]))

            cur_status = VerificationLifecycleStatus(str(row["lifecycle_status"]))
            # Idempotent guard: already verified/candidate/consumed -> never overwrite label!
            if cur_status in (
                VerificationLifecycleStatus.VERIFIED,
                VerificationLifecycleStatus.FEEDBACK_CANDIDATE,
                VerificationLifecycleStatus.RESERVED_FOR_FL,
                VerificationLifecycleStatus.CONSUMED_BY_FL,
            ):
                return False

            assert_valid_transition(cur_status, VerificationLifecycleStatus.VERIFIED, event_id=event_id)
            assert_valid_transition(VerificationLifecycleStatus.VERIFIED, final_status, event_id=event_id)

            conn.execute(
                """
                UPDATE bank_app_events
                SET lifecycle_status = ?,
                    verified_at_utc = ?,
                    verified_label = ?,
                    verified_target_name = ?,
                    verified_aux_components_json = ?,
                    verification_provenance = ?,
                    outcome_strict = ?,
                    outcome_standard = ?,
                    feedback_training_eligible = ?,
                    ineligibility_reason = ?,
                    updated_at_utc = ?
                WHERE event_id = ? AND model_version = ? AND lifecycle_status = ?
                """,
                (
                    final_status.value,
                    simulated_clock_utc,
                    int(verified_label),
                    verified_target_name,
                    json.dumps(verified_aux_components, sort_keys=True),
                    verification_provenance,
                    outcome_strict,
                    outcome_standard,
                    1 if eligible_for_feedback else 0,
                    ineligibility_reason,
                    now_utc,
                    event_id,
                    model_version,
                    VerificationLifecycleStatus.VERIFICATION_DUE.value,
                ),
            )
            # Audit trail strictly excludes raw label value (label-free logs!)
            conn.executemany(
                """
                INSERT INTO bank_audit_log (
                    event_id, model_family, model_version, from_status, to_status,
                    actor, reason, simulated_clock_utc, recorded_at_utc
                ) VALUES (?, 'APP', ?, ?, ?, 'PRIVILEGED_VERIFIER', ?, ?, ?)
                """,
                [
                    (
                        event_id,
                        model_version,
                        VerificationLifecycleStatus.VERIFICATION_DUE.value,
                        VerificationLifecycleStatus.VERIFIED.value,
                        "Verified persisted APP prediction against isolated VerifierLabelStore.",
                        simulated_clock_utc,
                        now_utc,
                    ),
                    (
                        event_id,
                        model_version,
                        VerificationLifecycleStatus.VERIFIED.value,
                        final_status.value,
                        (
                            "Marked FEEDBACK_CANDIDATE (NOT_CONSUMED; ready for future R5 FL adapter)."
                            if eligible_for_feedback
                            else (ineligibility_reason or "Marked TRAINING_INELIGIBLE.")
                        ),
                        simulated_clock_utc,
                        now_utc,
                    ),
                ],
            )
            if fail_before_commit_hook is not None:
                fail_before_commit_hook()
            return True

    def list_app_events(self, *, include_labels: bool = False) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bank_app_events ORDER BY sequence_index ASC, record_pk ASC"
            ).fetchall()
        return [self._row_to_app_dict(r, include_labels=include_labels) for r in rows]

    def list_npa_events(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bank_npa_events ORDER BY sequence_index ASC, record_pk ASC"
            ).fetchall()
        return [self._row_to_npa_dict(r) for r in rows]

    def list_audit_log(self, *, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bank_audit_log ORDER BY audit_id DESC LIMIT ?",
                (max(1, min(limit, 2000)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_public_summary(self) -> Dict[str, Any]:
        """Strictly label-free operational summary (counts by lifecycle status only; zero class/label counts!)."""
        with self._connect() as conn:
            app_rows = conn.execute(
                "SELECT lifecycle_status, feedback_training_eligible, fl_consumption_status FROM bank_app_events"
            ).fetchall()
            npa_rows = conn.execute(
                "SELECT lifecycle_status, ground_truth_status, executed_real_inference FROM bank_npa_events"
            ).fetchall()

        app_status_counts = dict(Counter(str(r["lifecycle_status"]) for r in app_rows))
        pending = app_status_counts.get(VerificationLifecycleStatus.AWAITING_VERIFICATION.value, 0)
        due = app_status_counts.get(VerificationLifecycleStatus.VERIFICATION_DUE.value, 0)
        verified_total = sum(
            app_status_counts.get(s.value, 0)
            for s in (
                VerificationLifecycleStatus.VERIFIED,
                VerificationLifecycleStatus.FEEDBACK_CANDIDATE,
                VerificationLifecycleStatus.RESERVED_FOR_FL,
                VerificationLifecycleStatus.CONSUMED_BY_FL,
            )
        )
        eligible_feedback = sum(
            1
            for r in app_rows
            if int(r["feedback_training_eligible"]) == 1
            and str(r["lifecycle_status"]) == VerificationLifecycleStatus.FEEDBACK_CANDIDATE.value
        )
        ineligible = app_status_counts.get(VerificationLifecycleStatus.TRAINING_INELIGIBLE.value, 0)
        consumed = sum(1 for r in app_rows if str(r["fl_consumption_status"]) == "CONSUMED_BY_FL")

        return {
            "bank_id": self.bank_id,
            "db_filename": self.db_path.name,
            "labels_exposed": False,
            "APP": {
                "total_events": len(app_rows),
                "pending_verification": pending,
                "verification_due": due,
                "verified_events": verified_total,
                "eligible_feedback_rows": eligible_feedback,
                "ineligible_rows": ineligible,
                "consumed_feedback_rows": consumed,
                "by_lifecycle_status": app_status_counts,
            },
            "NPA": {
                "total_events": len(npa_rows),
                "executed_synthetic_fixtures": sum(1 for r in npa_rows if int(r["executed_real_inference"]) == 1),
                "verified_events": 0,
                "eligible_feedback_rows": 0,
                "ground_truth_status": "NO_AUTHORIZED_GROUND_TRUTH",
                "by_lifecycle_status": dict(Counter(str(r["lifecycle_status"]) for r in npa_rows)),
            },
        }
