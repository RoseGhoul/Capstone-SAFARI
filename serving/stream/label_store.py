"""SAFARI Recovery Phase R2.1 — Separate Verifier-Controlled Ground-Truth Label & Partition Store.

Strict isolation invariants:
  - Stored in a dedicated SQLite DB outside the public label-free stream JSON.
  - NEVER imported or queried by public stream API endpoints (/api/v1/stream/*) or live routers.
  - Requires an explicit verifier access token to read labels or class-level cohort statistics.
  - Preserves task-specific target semantics (APP app_fraud_label vs NPA TARGET)
    keyed strictly by immutable source_record_reference.
  - Tracks disjoint experiment cohort allocations (TEST_ORIGIN_FEEDBACK_CANDIDATE,
    RESERVED_CANDIDATE_VALIDATION, RESERVED_FINAL_EVALUATION) so records committed
    to feedback can never overlap reserved validation/evaluation cohorts.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .schemas import ExperimentPartitionRole, PartitionRole, VerifierLabelRecord

VERIFIER_PRIVILEGED_TOKEN = "SAFARI_VERIFIER_PRIVILEGED_ACCESS_v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VerifierAccessDeniedError(PermissionError):
    """Raised when an unauthorized caller attempts to read ground-truth labels or privileged class stats."""


class VerifierLabelStore:
    """Isolated ground-truth & privileged partition store accessible ONLY to the privileged verifier."""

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
                CREATE TABLE IF NOT EXISTS verifier_ground_truth (
                    source_record_reference TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    target_name TEXT NOT NULL,
                    target_semantics TEXT NOT NULL,
                    ground_truth_label INTEGER NOT NULL,
                    aux_target_components_json TEXT NOT NULL,
                    original_event_time_or_step TEXT,
                    partition_role TEXT NOT NULL,
                    original_partition_role TEXT NOT NULL DEFAULT 'PREVIOUSLY_INSPECTED_EVALUATION',
                    experiment_partition_role TEXT NOT NULL DEFAULT 'TEST_ORIGIN_FEEDBACK_CANDIDATE',
                    historical_exposure_status TEXT NOT NULL DEFAULT 'RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST',
                    simulated_bank_id TEXT,
                    eligible_for_new_fl_feedback INTEGER NOT NULL DEFAULT 0,
                    verification_provenance TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_verifier_event_id
                    ON verifier_ground_truth(event_id);
                CREATE INDEX IF NOT EXISTS idx_verifier_family_role
                    ON verifier_ground_truth(model_family, experiment_partition_role);

                CREATE TABLE IF NOT EXISTS privileged_cohort_audit (
                    cohort_key TEXT PRIMARY KEY,
                    model_family TEXT NOT NULL,
                    experiment_partition_role TEXT NOT NULL,
                    simulated_bank_id TEXT,
                    total_count INTEGER NOT NULL,
                    positive_count INTEGER NOT NULL,
                    negative_count INTEGER NOT NULL,
                    step_min INTEGER,
                    step_max INTEGER,
                    record_ids_sha256 TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL
                );
                """
            )
            # Graceful migration if opening an older R2 DB
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(verifier_ground_truth)").fetchall()
            }
            for col_name, col_def in [
                ("original_partition_role", "TEXT NOT NULL DEFAULT 'PREVIOUSLY_INSPECTED_EVALUATION'"),
                ("experiment_partition_role", "TEXT NOT NULL DEFAULT 'TEST_ORIGIN_FEEDBACK_CANDIDATE'"),
                ("historical_exposure_status", "TEXT NOT NULL DEFAULT 'RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST'"),
            ]:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE verifier_ground_truth ADD COLUMN {col_name} {col_def}")

    def _assert_verifier_token(self, access_token: str) -> None:
        if access_token != VERIFIER_PRIVILEGED_TOKEN:
            raise VerifierAccessDeniedError(
                "Unauthorized attempt to read isolated VerifierLabelStore without privileged verifier token."
            )

    def replace_stream_labels(
        self,
        records: List[VerifierLabelRecord],
        *,
        privileged_cohort_summaries: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """Atomically replaces the isolated verifier label set & privileged cohort stats for a freshly built stream."""
        now_utc = _utc_now()
        with self._connect() as conn:
            conn.execute("DELETE FROM verifier_ground_truth")
            if records:
                conn.executemany(
                    """
                    INSERT INTO verifier_ground_truth (
                        source_record_reference, event_id, model_family, target_name,
                        target_semantics, ground_truth_label, aux_target_components_json,
                        original_event_time_or_step, partition_role, original_partition_role,
                        experiment_partition_role, historical_exposure_status, simulated_bank_id,
                        eligible_for_new_fl_feedback, verification_provenance, recorded_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            r.source_record_reference,
                            r.event_id,
                            r.model_family,
                            r.target_name,
                            r.target_semantics,
                            int(r.ground_truth_label),
                            json.dumps(r.aux_target_components, sort_keys=True),
                            None if r.original_event_time_or_step is None else str(r.original_event_time_or_step),
                            r.partition_role.value,
                            r.original_partition_role.value,
                            r.experiment_partition_role.value,
                            r.historical_exposure_status,
                            r.simulated_bank_id,
                            1 if r.eligible_for_new_fl_feedback else 0,
                            r.verification_provenance,
                            now_utc,
                        )
                        for r in records
                    ],
                )
            conn.execute("DELETE FROM privileged_cohort_audit")
            if privileged_cohort_summaries:
                conn.executemany(
                    """
                    INSERT INTO privileged_cohort_audit (
                        cohort_key, model_family, experiment_partition_role, simulated_bank_id,
                        total_count, positive_count, negative_count, step_min, step_max,
                        record_ids_sha256, recorded_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            str(s["cohort_key"]),
                            str(s["model_family"]),
                            str(s["experiment_partition_role"]),
                            s.get("simulated_bank_id"),
                            int(s["total_count"]),
                            int(s["positive_count"]),
                            int(s["negative_count"]),
                            s.get("step_min"),
                            s.get("step_max"),
                            str(s["record_ids_sha256"]),
                            now_utc,
                        )
                        for s in privileged_cohort_summaries
                    ],
                )
        return len(records)

    def get_label_by_source_ref(
        self,
        source_record_reference: str,
        *,
        access_token: str,
    ) -> Optional[VerifierLabelRecord]:
        """Retrieves a single ground-truth record strictly via immutable source_record_reference."""
        self._assert_verifier_token(access_token)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM verifier_ground_truth WHERE source_record_reference = ?",
                (source_record_reference,),
            ).fetchone()
        if row is None:
            return None
        step_raw = row["original_event_time_or_step"]
        step_val: Optional[Any] = None
        if step_raw is not None:
            step_val = int(step_raw) if str(step_raw).isdigit() else str(step_raw)
        return VerifierLabelRecord(
            source_record_reference=str(row["source_record_reference"]),
            event_id=str(row["event_id"]),
            model_family=str(row["model_family"]),  # type: ignore[arg-type]
            target_name=str(row["target_name"]),
            target_semantics=str(row["target_semantics"]),
            ground_truth_label=int(row["ground_truth_label"]),
            aux_target_components=json.loads(row["aux_target_components_json"]),
            original_event_time_or_step=step_val,
            partition_role=PartitionRole(str(row["partition_role"])),
            original_partition_role=PartitionRole(str(row["original_partition_role"])),
            experiment_partition_role=ExperimentPartitionRole(str(row["experiment_partition_role"])),
            historical_exposure_status=str(row["historical_exposure_status"]),  # type: ignore[arg-type]
            simulated_bank_id=row["simulated_bank_id"],
            eligible_for_new_fl_feedback=bool(row["eligible_for_new_fl_feedback"]),
            verification_provenance=str(row["verification_provenance"]),
        )

    def get_privileged_cohort_class_summary(self, *, access_token: str) -> Dict[str, Any]:
        """Returns privileged positive/negative class counts per cohort and bank (verifier-only)."""
        self._assert_verifier_token(access_token)
        with self._connect() as conn:
            cohort_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM privileged_cohort_audit ORDER BY cohort_key"
                ).fetchall()
            ]
            stream_bank_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT model_family, experiment_partition_role, simulated_bank_id,
                           COUNT(*) AS total,
                           SUM(CASE WHEN ground_truth_label = 1 THEN 1 ELSE 0 END) AS positive_count,
                           SUM(CASE WHEN ground_truth_label = 0 THEN 1 ELSE 0 END) AS negative_count
                    FROM verifier_ground_truth
                    GROUP BY model_family, experiment_partition_role, simulated_bank_id
                    ORDER BY model_family, experiment_partition_role, simulated_bank_id
                    """
                ).fetchall()
            ]
        return {
            "access_scope": "PRIVILEGED_VERIFIER_ONLY",
            "cohort_allocations": cohort_rows,
            "stream_labels_by_bank": stream_bank_rows,
        }

    def get_non_sensitive_counts(self) -> Dict[str, Any]:
        """Returns aggregate label-store metadata (total counts only; zero class/individual labels)."""
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM verifier_ground_truth").fetchone()[0])
            by_family = {
                str(r["model_family"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT model_family, COUNT(*) AS cnt FROM verifier_ground_truth GROUP BY model_family"
                ).fetchall()
            }
            by_role = {
                str(r["experiment_partition_role"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT experiment_partition_role, COUNT(*) AS cnt FROM verifier_ground_truth GROUP BY experiment_partition_role"
                ).fetchall()
            }
        return {
            "db_path": str(self.db_path),
            "total_ground_truth_records": total,
            "by_model_family": by_family,
            "by_experiment_partition_role": by_role,
            "public_api_access": "BLOCKED_VERIFIER_ONLY",
        }
