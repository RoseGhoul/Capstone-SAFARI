"""
SAFARI Stage D1-C — Dedicated SQLite Persistence Layer for SOC Demo MVP.

Strictly isolated database (default: serving/soc_data/safari_soc_demo.db,
configurable via SAFARI_SOC_DB_PATH). Never touches protected NPA privacy ledgers,
governance registries, or APP federated client feedback SQLite databases.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .schemas import (
    AlertSeverity,
    AlertStatus,
    CaseNote,
    EvaluationStatus,
    EventDomain,
    InvestigationCase,
    ModelPrediction,
    SOCAlert,
    SOCEvent,
    SOCIncidentSummary,
    StatusHistoryEntry,
)

EXCLUDED_UNINTEGRATED_MODELS = ("ATO", "MULE")
SEVERITY_RANK = {
    "CRITICAL": 5,
    "HIGH": 4,
    "MEDIUM": 3,
    "LOW": 2,
    "INFORMATIONAL": 1,
}
STATUS_ACTIVE_RANK = {
    "ESCALATED": 5,
    "INVESTIGATING": 4,
    "NEW": 3,
    "RESOLVED": 2,
    "FALSE_POSITIVE": 1,
}


def compute_alert_dedup_key(
    source_namespace: str,
    source_event_id: str,
    model_version: str,
    policy_id: str,
) -> str:
    raw = f"{source_namespace}|{source_event_id}|{model_version}|{policy_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def compute_incident_identity(
    *,
    bank_id: Optional[str],
    customer_key: str,
    source_model: str,
    policy_id: str,
    timestamp_iso: str,
) -> Tuple[str, str]:
    day_bucket = str(timestamp_iso or "")[:10] or "unknown-day"
    inc_key = f"{bank_id or 'GLOBAL'}|{customer_key}|{source_model}|{policy_id}|{day_bucket}"
    inc_id = f"INC-{hashlib.sha256(inc_key.encode('utf-8')).hexdigest()[:8].upper()}"
    return inc_id, inc_key


def _extract_customer_key(payload_preview: Dict[str, Any], scenario_key: Optional[str], event_id: str) -> str:
    if isinstance(payload_preview, dict):
        for k in ("customer_ref", "customer_id", "account_id", "applicant_id"):
            val = payload_preview.get(k)
            if val:
                return str(val)
    if scenario_key:
        return f"scenario:{scenario_key}"
    return f"event:{event_id}"

DEFAULT_SOC_DB_PATH = Path(__file__).resolve().parent.parent / "soc_data" / "safari_soc_demo.db"

ALLOWED_ALERT_SORT_COLUMNS = {
    "timestamp": "timestamp",
    "severity": (
        "CASE severity "
        "WHEN 'CRITICAL' THEN 5 "
        "WHEN 'HIGH' THEN 4 "
        "WHEN 'MEDIUM' THEN 3 "
        "WHEN 'LOW' THEN 2 "
        "ELSE 1 END"
    ),
    "model_score": "COALESCE(model_score, -1.0)",
    "status": "status",
    "source_model": "source_model",
    "alert_id": "alert_id",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class SOCDatabase:
    """Thread-safe SQLite store for SAFARI SOC synthetic events, alerts, cases, notes, and feedback."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        env_path = os.environ.get("SAFARI_SOC_DB_PATH")
        resolved = Path(db_path) if db_path is not None else Path(env_path) if env_path else DEFAULT_SOC_DB_PATH
        self.db_path = resolved
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS soc_events (
                    event_id TEXT PRIMARY KEY,
                    contract_version TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    bank_id TEXT,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_provenance TEXT NOT NULL,
                    demo_mode INTEGER NOT NULL DEFAULT 1,
                    evaluation_status TEXT NOT NULL,
                    prediction_json TEXT NOT NULL,
                    scenario_key TEXT,
                    summary TEXT NOT NULL DEFAULT '',
                    payload_preview_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_soc_events_ts ON soc_events(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_soc_events_model ON soc_events(model_id);
                CREATE INDEX IF NOT EXISTS idx_soc_events_bank ON soc_events(bank_id);

                CREATE TABLE IF NOT EXISTS soc_alerts (
                    alert_id TEXT PRIMARY KEY,
                    contract_version TEXT NOT NULL,
                    event_id TEXT NOT NULL REFERENCES soc_events(event_id) ON DELETE CASCADE,
                    source_model TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    policy_id TEXT NOT NULL,
                    policy_label TEXT NOT NULL,
                    model_score REAL,
                    score_semantics TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'NEW',
                    assigned_analyst TEXT,
                    bank_id TEXT,
                    demo_mode INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_soc_alerts_ts ON soc_alerts(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_soc_alerts_status ON soc_alerts(status);
                CREATE INDEX IF NOT EXISTS idx_soc_alerts_sev ON soc_alerts(severity);
                CREATE INDEX IF NOT EXISTS idx_soc_alerts_model ON soc_alerts(source_model);
                CREATE INDEX IF NOT EXISTS idx_soc_alerts_bank ON soc_alerts(bank_id);

                CREATE TABLE IF NOT EXISTS soc_cases (
                    case_id TEXT PRIMARY KEY,
                    contract_version TEXT NOT NULL,
                    alert_id TEXT NOT NULL UNIQUE REFERENCES soc_alerts(alert_id) ON DELETE CASCADE,
                    status TEXT NOT NULL DEFAULT 'INVESTIGATING',
                    assigned_to TEXT,
                    disposition TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_soc_cases_status ON soc_cases(status);
                CREATE INDEX IF NOT EXISTS idx_soc_cases_alert ON soc_cases(alert_id);

                CREATE TABLE IF NOT EXISTS soc_case_notes (
                    note_id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES soc_cases(case_id) ON DELETE CASCADE,
                    author TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_soc_notes_case ON soc_case_notes(case_id, created_at ASC);

                CREATE TABLE IF NOT EXISTS soc_status_history (
                    history_id TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    from_status TEXT,
                    to_status TEXT NOT NULL,
                    changed_by TEXT NOT NULL,
                    reason TEXT,
                    changed_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_soc_hist_entity ON soc_status_history(entity_type, entity_id, changed_at ASC);

                CREATE TABLE IF NOT EXISTS soc_analyst_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    event_id TEXT NOT NULL REFERENCES soc_events(event_id) ON DELETE CASCADE,
                    alert_id TEXT,
                    case_id TEXT,
                    model_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    analyst_id TEXT NOT NULL,
                    notes TEXT,
                    demo_mode INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS soc_demo_history (
                    action_id TEXT PRIMARY KEY,
                    action_type TEXT NOT NULL,
                    scenario_key TEXT,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                """
            )
            self._ensure_cleanup_columns(conn)

    @staticmethod
    def _ensure_cleanup_columns(conn: sqlite3.Connection) -> None:
        """Idempotent additive schema migration for archival, alert deduplication, and incident grouping."""
        def add_col(table: str, col: str, ddl: str) -> None:
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if col not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

        add_col("soc_events", "archived", "INTEGER NOT NULL DEFAULT 0")
        add_col("soc_events", "archive_reason", "TEXT")
        add_col("soc_events", "source_namespace", "TEXT NOT NULL DEFAULT 'soc_demo'")
        add_col("soc_events", "source_event_id", "TEXT")
        add_col("soc_events", "replay_run_id", "TEXT")

        add_col("soc_alerts", "archived", "INTEGER NOT NULL DEFAULT 0")
        add_col("soc_alerts", "archive_reason", "TEXT")
        add_col("soc_alerts", "source_namespace", "TEXT NOT NULL DEFAULT 'soc_demo'")
        add_col("soc_alerts", "source_event_id", "TEXT")
        add_col("soc_alerts", "model_version", "TEXT NOT NULL DEFAULT ''")
        add_col("soc_alerts", "dedup_key", "TEXT")
        add_col("soc_alerts", "incident_id", "TEXT")
        add_col("soc_alerts", "incident_key", "TEXT")
        add_col("soc_alerts", "verification_state", "TEXT NOT NULL DEFAULT 'MODEL_FLAGGED'")

        add_col("soc_cases", "archived", "INTEGER NOT NULL DEFAULT 0")
        add_col("soc_cases", "archive_reason", "TEXT")
        add_col("soc_cases", "incident_id", "TEXT")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_soc_alerts_archived ON soc_alerts(archived)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_soc_alerts_incident ON soc_alerts(incident_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_soc_events_archived ON soc_events(archived)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_soc_cases_incident ON soc_cases(incident_id)")
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_soc_alerts_dedup_unique
            ON soc_alerts(dedup_key)
            WHERE archived = 0 AND dedup_key IS NOT NULL
            """
        )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> SOCEvent:
        pred = ModelPrediction.model_validate(json.loads(row["prediction_json"]))
        keys = row.keys()
        return SOCEvent(
            contract_version=row["contract_version"],
            event_id=row["event_id"],
            event_type=EventDomain(row["event_type"]),
            timestamp=row["timestamp"],
            source=row["source"],
            bank_id=row["bank_id"],
            model_id=row["model_id"],
            model_version=row["model_version"],
            model_provenance=row["model_provenance"],
            demo_mode=bool(row["demo_mode"]),
            evaluation_status=EvaluationStatus(row["evaluation_status"]),
            prediction=pred,
            scenario_key=row["scenario_key"],
            summary=row["summary"] or "",
            payload_preview=json.loads(row["payload_preview_json"] or "{}"),
            created_at=row["created_at"],
            source_namespace=row["source_namespace"] if "source_namespace" in keys and row["source_namespace"] else "soc_demo",
            source_event_id=row["source_event_id"] if "source_event_id" in keys else None,
            replay_run_id=row["replay_run_id"] if "replay_run_id" in keys else None,
            archived=bool(row["archived"]) if "archived" in keys else False,
        )

    @staticmethod
    def _row_to_alert(row: sqlite3.Row, *, occurrence_count: int = 1) -> SOCAlert:
        keys = row.keys()
        return SOCAlert(
            contract_version=row["contract_version"],
            alert_id=row["alert_id"],
            event_id=row["event_id"],
            source_model=row["source_model"],
            timestamp=row["timestamp"],
            severity=AlertSeverity(row["severity"]),
            reason=row["reason"],
            policy_id=row["policy_id"],
            policy_label=row["policy_label"],
            model_score=row["model_score"],
            score_semantics=row["score_semantics"] or "",
            status=AlertStatus(row["status"]),
            assigned_analyst=row["assigned_analyst"],
            bank_id=row["bank_id"],
            demo_mode=bool(row["demo_mode"]),
            updated_at=row["updated_at"],
            source_namespace=row["source_namespace"] if "source_namespace" in keys and row["source_namespace"] else "soc_demo",
            source_event_id=row["source_event_id"] if "source_event_id" in keys else None,
            model_version=row["model_version"] if "model_version" in keys and row["model_version"] else "",
            dedup_key=row["dedup_key"] if "dedup_key" in keys else None,
            incident_id=row["incident_id"] if "incident_id" in keys else None,
            incident_key=row["incident_key"] if "incident_key" in keys else None,
            verification_state=row["verification_state"] if "verification_state" in keys and row["verification_state"] else "MODEL_FLAGGED",
            occurrence_count=occurrence_count,
            archived=bool(row["archived"]) if "archived" in keys else False,
        )

    def _hydrate_case(self, conn: sqlite3.Connection, row: sqlite3.Row) -> InvestigationCase:
        cid = row["case_id"]
        keys = row.keys()
        inc_id = row["incident_id"] if "incident_id" in keys else None
        note_rows = conn.execute(
            "SELECT * FROM soc_case_notes WHERE case_id = ? ORDER BY created_at ASC",
            (cid,),
        ).fetchall()
        hist_rows = conn.execute(
            "SELECT * FROM soc_status_history WHERE entity_type = 'CASE' AND entity_id = ? ORDER BY changed_at ASC",
            (cid,),
        ).fetchall()
        primary_alert = conn.execute("SELECT * FROM soc_alerts WHERE alert_id = ?", (row["alert_id"],)).fetchone()
        if not inc_id and primary_alert is not None and "incident_id" in primary_alert.keys():
            inc_id = primary_alert["incident_id"]
        related_ids: List[str] = [row["alert_id"]]
        if inc_id:
            rel_rows = conn.execute(
                "SELECT alert_id FROM soc_alerts WHERE incident_id = ? AND archived = 0 ORDER BY timestamp DESC",
                (inc_id,),
            ).fetchall()
            if rel_rows:
                related_ids = [r["alert_id"] for r in rel_rows]

        return InvestigationCase(
            contract_version=row["contract_version"],
            case_id=cid,
            alert_id=row["alert_id"],
            incident_id=inc_id,
            status=AlertStatus(row["status"]),
            assigned_to=row["assigned_to"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            disposition=row["disposition"],
            related_alert_count=len(related_ids),
            related_alert_ids=related_ids,
            source_model=primary_alert["source_model"] if primary_alert is not None else None,
            severity=AlertSeverity(primary_alert["severity"]) if primary_alert is not None else None,
            bank_id=primary_alert["bank_id"] if primary_alert is not None else None,
            notes=[
                CaseNote(
                    note_id=nr["note_id"],
                    case_id=nr["case_id"],
                    author=nr["author"],
                    content=nr["content"],
                    created_at=nr["created_at"],
                )
                for nr in note_rows
            ],
            status_history=[
                StatusHistoryEntry(
                    history_id=hr["history_id"],
                    entity_type="CASE",
                    entity_id=hr["entity_id"],
                    from_status=hr["from_status"],
                    to_status=hr["to_status"],
                    changed_by=hr["changed_by"],
                    reason=hr["reason"],
                    changed_at=hr["changed_at"],
                )
                for hr in hist_rows
            ],
        )

    # ------------------------------------------------------------------
    # Write Operations (Atomic Idempotent Event, Alert & Case Creation)
    # ------------------------------------------------------------------
    def insert_event_idempotent(self, event: SOCEvent) -> Tuple[SOCEvent, bool]:
        """Inserts event or returns existing active event matching (source_namespace, source_event_id)."""
        ns = event.source_namespace or "soc_demo"
        src_ev_id = event.source_event_id or event.event_id
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                """
                SELECT * FROM soc_events
                WHERE archived = 0 AND ((source_namespace = ? AND source_event_id = ?) OR event_id = ?)
                LIMIT 1
                """,
                (ns, src_ev_id, event.event_id),
            ).fetchone()
            if existing is not None:
                return self._row_to_event(existing), False

            conn.execute(
                """
                INSERT INTO soc_events (
                    event_id, contract_version, event_type, timestamp, source, bank_id,
                    model_id, model_version, model_provenance, demo_mode, evaluation_status,
                    prediction_json, scenario_key, summary, payload_preview_json, created_at,
                    source_namespace, source_event_id, replay_run_id, archived
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.contract_version,
                    event.event_type.value,
                    event.timestamp,
                    event.source,
                    event.bank_id,
                    event.model_id,
                    event.model_version,
                    event.model_provenance,
                    1 if event.demo_mode else 0,
                    event.evaluation_status.value,
                    event.prediction.model_dump_json(),
                    event.scenario_key,
                    event.summary,
                    json.dumps(event.payload_preview),
                    event.created_at,
                    ns,
                    src_ev_id,
                    event.replay_run_id,
                    1 if event.archived else 0,
                ),
            )
            row = conn.execute("SELECT * FROM soc_events WHERE event_id = ?", (event.event_id,)).fetchone()
            return self._row_to_event(row), True

    def insert_event(self, event: SOCEvent) -> SOCEvent:
        ev, _ = self.insert_event_idempotent(event)
        return ev

    def insert_alert_idempotent(
        self, alert: SOCAlert, *, changed_by: str = "soc_detection_engine"
    ) -> Tuple[SOCAlert, bool]:
        """Atomically inserts an alert or returns the canonical existing alert for the same dedup_key."""
        with self._lock, self._connect() as conn:
            ev_row = conn.execute("SELECT * FROM soc_events WHERE event_id = ?", (alert.event_id,)).fetchone()
            ev_payload: Dict[str, Any] = {}
            ev_scenario: Optional[str] = None
            ev_model_ver = ""
            ev_ns = "soc_demo"
            ev_src_id = alert.event_id
            if ev_row is not None:
                ev_payload = json.loads(ev_row["payload_preview_json"] or "{}")
                ev_scenario = ev_row["scenario_key"]
                ev_model_ver = ev_row["model_version"] or ""
                ev_ns = ev_row["source_namespace"] or "soc_demo"
                ev_src_id = ev_row["source_event_id"] or ev_row["event_id"]

            ns = alert.source_namespace or ev_ns or "soc_demo"
            src_ev_id = alert.source_event_id or ev_src_id or alert.event_id
            mver = alert.model_version or ev_model_ver or alert.source_model
            dkey = alert.dedup_key or compute_alert_dedup_key(ns, src_ev_id, mver, alert.policy_id)

            existing = conn.execute(
                "SELECT * FROM soc_alerts WHERE archived = 0 AND dedup_key = ? LIMIT 1",
                (dkey,),
            ).fetchone()
            if existing is not None:
                return self._row_to_alert(existing), False

            inc_id = alert.incident_id
            inc_key = alert.incident_key
            if not inc_id or not inc_key:
                cust_key = _extract_customer_key(ev_payload, ev_scenario, alert.event_id)
                inc_id, inc_key = compute_incident_identity(
                    bank_id=alert.bank_id,
                    customer_key=cust_key,
                    source_model=alert.source_model,
                    policy_id=alert.policy_id,
                    timestamp_iso=alert.timestamp,
                )

            ver_state = alert.verification_state or (
                "VERIFIED_NEGATIVE" if alert.status == AlertStatus.FALSE_POSITIVE else "MODEL_FLAGGED"
            )

            try:
                conn.execute(
                    """
                    INSERT INTO soc_alerts (
                        alert_id, contract_version, event_id, source_model, timestamp, severity,
                        reason, policy_id, policy_label, model_score, score_semantics, status,
                        assigned_analyst, bank_id, demo_mode, updated_at,
                        source_namespace, source_event_id, model_version, dedup_key,
                        incident_id, incident_key, verification_state, archived
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alert.alert_id,
                        alert.contract_version,
                        alert.event_id,
                        alert.source_model,
                        alert.timestamp,
                        alert.severity.value,
                        alert.reason,
                        alert.policy_id,
                        alert.policy_label,
                        alert.model_score,
                        alert.score_semantics,
                        alert.status.value,
                        alert.assigned_analyst,
                        alert.bank_id,
                        1 if alert.demo_mode else 0,
                        alert.updated_at,
                        ns,
                        src_ev_id,
                        mver,
                        dkey,
                        inc_id,
                        inc_key,
                        ver_state,
                        1 if alert.archived else 0,
                    ),
                )
            except sqlite3.IntegrityError:
                existing_race = conn.execute(
                    "SELECT * FROM soc_alerts WHERE archived = 0 AND dedup_key = ? LIMIT 1",
                    (dkey,),
                ).fetchone()
                if existing_race is not None:
                    return self._row_to_alert(existing_race), False
                raise

            conn.execute(
                """
                INSERT INTO soc_status_history (
                    history_id, entity_type, entity_id, from_status, to_status,
                    changed_by, reason, changed_at
                ) VALUES (?, 'ALERT', ?, NULL, ?, ?, ?, ?)
                """,
                (
                    f"hist_{uuid.uuid4().hex[:12]}",
                    alert.alert_id,
                    alert.status.value,
                    changed_by,
                    f"Alert generated under {alert.policy_id}",
                    alert.timestamp,
                ),
            )
            inserted = conn.execute("SELECT * FROM soc_alerts WHERE alert_id = ?", (alert.alert_id,)).fetchone()
            return self._row_to_alert(inserted), True

    def insert_alert(self, alert: SOCAlert, *, changed_by: str = "soc_detection_engine") -> SOCAlert:
        al, _ = self.insert_alert_idempotent(alert, changed_by=changed_by)
        return al

    def update_alert(
        self,
        alert_id: str,
        *,
        status: Optional[AlertStatus] = None,
        assigned_analyst: Optional[str] = None,
        reason: Optional[str] = None,
        changed_by: str = "soc_analyst",
    ) -> Optional[SOCAlert]:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM soc_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            if row is None:
                return None

            prev_status = row["status"]
            new_status = status.value if status is not None else prev_status
            new_analyst = assigned_analyst if assigned_analyst is not None else row["assigned_analyst"]

            conn.execute(
                """
                UPDATE soc_alerts
                SET status = ?, assigned_analyst = ?, updated_at = ?
                WHERE alert_id = ?
                """,
                (new_status, new_analyst, now, alert_id),
            )

            if new_status != prev_status or reason:
                conn.execute(
                    """
                    INSERT INTO soc_status_history (
                        history_id, entity_type, entity_id, from_status, to_status,
                        changed_by, reason, changed_at
                    ) VALUES (?, 'ALERT', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"hist_{uuid.uuid4().hex[:12]}",
                        alert_id,
                        prev_status,
                        new_status,
                        changed_by,
                        reason or "Alert updated by analyst",
                        now,
                    ),
                )

            # Keep linked case synchronized if one exists
            case_row = conn.execute("SELECT * FROM soc_cases WHERE alert_id = ?", (alert_id,)).fetchone()
            if case_row is not None and (new_status != case_row["status"] or assigned_analyst is not None):
                prev_case_status = case_row["status"]
                conn.execute(
                    """
                    UPDATE soc_cases
                    SET status = ?, assigned_to = ?, updated_at = ?
                    WHERE case_id = ?
                    """,
                    (
                        new_status,
                        new_analyst if assigned_analyst is not None else case_row["assigned_to"],
                        now,
                        case_row["case_id"],
                    ),
                )
                if new_status != prev_case_status:
                    conn.execute(
                        """
                        INSERT INTO soc_status_history (
                            history_id, entity_type, entity_id, from_status, to_status,
                            changed_by, reason, changed_at
                        ) VALUES (?, 'CASE', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"hist_{uuid.uuid4().hex[:12]}",
                            case_row["case_id"],
                            prev_case_status,
                            new_status,
                            changed_by,
                            reason or "Synchronized from alert status update",
                            now,
                        ),
                    )

            updated = conn.execute("SELECT * FROM soc_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(updated)

    def create_case(
        self,
        *,
        alert_id: str,
        assigned_to: Optional[str] = "analyst_tier1",
        initial_note: Optional[str] = None,
        created_by: str = "analyst_tier1",
        initial_status: AlertStatus = AlertStatus.INVESTIGATING,
        disposition: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> Tuple[InvestigationCase, bool]:
        """Creates an investigation case for alert_id/incident_id, or returns existing case (idempotent)."""
        ts = created_at or utc_now_iso()
        with self._lock, self._connect() as conn:
            alert_row = conn.execute(
                "SELECT * FROM soc_alerts WHERE alert_id = ? AND archived = 0", (alert_id,)
            ).fetchone()
            if alert_row is None:
                raise KeyError(f"Alert '{alert_id}' not found.")

            inc_id = alert_row["incident_id"] if "incident_id" in alert_row.keys() else None

            existing = conn.execute(
                "SELECT * FROM soc_cases WHERE alert_id = ? AND archived = 0", (alert_id,)
            ).fetchone()
            if existing is None and inc_id:
                existing = conn.execute(
                    "SELECT * FROM soc_cases WHERE incident_id = ? AND archived = 0 ORDER BY created_at ASC LIMIT 1",
                    (inc_id,),
                ).fetchone()
            if existing is not None:
                return self._hydrate_case(conn, existing), False

            case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
            conn.execute(
                """
                INSERT INTO soc_cases (
                    case_id, contract_version, alert_id, incident_id, status, assigned_to,
                    disposition, created_at, updated_at, archived
                ) VALUES (?, 'safari-soc-v1', ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (case_id, alert_id, inc_id, initial_status.value, assigned_to, disposition, ts, ts),
            )
            conn.execute(
                """
                INSERT INTO soc_status_history (
                    history_id, entity_type, entity_id, from_status, to_status,
                    changed_by, reason, changed_at
                ) VALUES (?, 'CASE', ?, NULL, ?, ?, ?, ?)
                """,
                (
                    f"hist_{uuid.uuid4().hex[:12]}",
                    case_id,
                    initial_status.value,
                    created_by,
                    "Investigation opened",
                    ts,
                ),
            )

            # Update linked alert status & assignee
            prev_alert_status = alert_row["status"]
            if prev_alert_status != initial_status.value or assigned_to != alert_row["assigned_analyst"]:
                conn.execute(
                    """
                    UPDATE soc_alerts
                    SET status = ?, assigned_analyst = ?, updated_at = ?
                    WHERE alert_id = ?
                    """,
                    (initial_status.value, assigned_to, ts, alert_id),
                )
                if prev_alert_status != initial_status.value:
                    conn.execute(
                        """
                        INSERT INTO soc_status_history (
                            history_id, entity_type, entity_id, from_status, to_status,
                            changed_by, reason, changed_at
                        ) VALUES (?, 'ALERT', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"hist_{uuid.uuid4().hex[:12]}",
                            alert_id,
                            prev_alert_status,
                            initial_status.value,
                            created_by,
                            f"Case {case_id} opened",
                            ts,
                        ),
                    )

            if initial_note and initial_note.strip():
                conn.execute(
                    """
                    INSERT INTO soc_case_notes (note_id, case_id, author, content, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (f"note_{uuid.uuid4().hex[:12]}", case_id, created_by, initial_note.strip(), ts),
                )

            case_row = conn.execute("SELECT * FROM soc_cases WHERE case_id = ?", (case_id,)).fetchone()
            return self._hydrate_case(conn, case_row), True

    def update_case(
        self,
        case_id: str,
        *,
        status: Optional[AlertStatus] = None,
        assigned_to: Optional[str] = None,
        disposition: Optional[str] = None,
        reason: Optional[str] = None,
        changed_by: str = "soc_analyst",
        changed_at: Optional[str] = None,
    ) -> Optional[InvestigationCase]:
        ts = changed_at or utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM soc_cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                return None

            prev_status = row["status"]
            new_status = status.value if status is not None else prev_status
            new_assigned = assigned_to if assigned_to is not None else row["assigned_to"]
            new_disp = disposition if disposition is not None else row["disposition"]

            conn.execute(
                """
                UPDATE soc_cases
                SET status = ?, assigned_to = ?, disposition = ?, updated_at = ?
                WHERE case_id = ?
                """,
                (new_status, new_assigned, new_disp, ts, case_id),
            )
            if new_status != prev_status or reason or disposition is not None:
                conn.execute(
                    """
                    INSERT INTO soc_status_history (
                        history_id, entity_type, entity_id, from_status, to_status,
                        changed_by, reason, changed_at
                    ) VALUES (?, 'CASE', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"hist_{uuid.uuid4().hex[:12]}",
                        case_id,
                        prev_status,
                        new_status,
                        changed_by,
                        reason or (f"Disposition recorded: {new_disp}" if disposition else "Case status updated"),
                        ts,
                    ),
                )

            # Keep linked alert in sync
            alert_row = conn.execute("SELECT * FROM soc_alerts WHERE alert_id = ?", (row["alert_id"],)).fetchone()
            if alert_row is not None:
                prev_alert_status = alert_row["status"]
                conn.execute(
                    """
                    UPDATE soc_alerts
                    SET status = ?, assigned_analyst = ?, updated_at = ?
                    WHERE alert_id = ?
                    """,
                    (new_status, new_assigned, ts, row["alert_id"]),
                )
                if prev_alert_status != new_status:
                    conn.execute(
                        """
                        INSERT INTO soc_status_history (
                            history_id, entity_type, entity_id, from_status, to_status,
                            changed_by, reason, changed_at
                        ) VALUES (?, 'ALERT', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"hist_{uuid.uuid4().hex[:12]}",
                            row["alert_id"],
                            prev_alert_status,
                            new_status,
                            changed_by,
                            reason or f"Updated via case {case_id}",
                            ts,
                        ),
                    )

            updated = conn.execute("SELECT * FROM soc_cases WHERE case_id = ?", (case_id,)).fetchone()
            return self._hydrate_case(conn, updated)

    def add_case_note(
        self,
        case_id: str,
        *,
        author: str,
        content: str,
        created_at: Optional[str] = None,
    ) -> Optional[CaseNote]:
        ts = created_at or utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT case_id FROM soc_cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                return None
            note_id = f"note_{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO soc_case_notes (note_id, case_id, author, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (note_id, case_id, author.strip(), content.strip(), ts),
            )
            conn.execute("UPDATE soc_cases SET updated_at = ? WHERE case_id = ?", (ts, case_id))
            return CaseNote(
                note_id=note_id,
                case_id=case_id,
                author=author.strip(),
                content=content.strip(),
                created_at=ts,
            )

    def record_analyst_feedback(
        self,
        *,
        event_id: str,
        alert_id: Optional[str],
        case_id: Optional[str],
        model_id: str,
        verdict: str,
        analyst_id: str,
        notes: Optional[str],
    ) -> Dict[str, Any]:
        ts = utc_now_iso()
        fb_id = f"fb_{uuid.uuid4().hex[:12]}"
        with self._lock, self._connect() as conn:
            ev = conn.execute("SELECT event_id FROM soc_events WHERE event_id = ?", (event_id,)).fetchone()
            if ev is None:
                raise KeyError(f"Event '{event_id}' not found.")
            conn.execute(
                """
                INSERT INTO soc_analyst_feedback (
                    feedback_id, event_id, alert_id, case_id, model_id,
                    verdict, analyst_id, notes, demo_mode, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (fb_id, event_id, alert_id, case_id, model_id, verdict, analyst_id, notes, ts),
            )
        return {
            "feedback_id": fb_id,
            "event_id": event_id,
            "alert_id": alert_id,
            "case_id": case_id,
            "model_id": model_id,
            "verdict": verdict,
            "analyst_id": analyst_id,
            "notes": notes,
            "demo_mode": True,
            "created_at": ts,
            "storage_scope": "isolated_soc_demo_sqlite",
        }

    def record_demo_action(
        self,
        action_type: str,
        scenario_key: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO soc_demo_history (action_id, action_type, scenario_key, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"demo_{uuid.uuid4().hex[:12]}",
                    action_type,
                    scenario_key,
                    json.dumps(details or {}),
                    utc_now_iso(),
                ),
            )

    def reset_demo_data(self) -> Dict[str, Any]:
        """Deletes all records strictly inside the dedicated synthetic SOC SQLite DB."""
        with self._lock, self._connect() as conn:
            counts = {
                "events_deleted": conn.execute("SELECT COUNT(*) FROM soc_events").fetchone()[0],
                "alerts_deleted": conn.execute("SELECT COUNT(*) FROM soc_alerts").fetchone()[0],
                "cases_deleted": conn.execute("SELECT COUNT(*) FROM soc_cases").fetchone()[0],
                "notes_deleted": conn.execute("SELECT COUNT(*) FROM soc_case_notes").fetchone()[0],
                "feedback_deleted": conn.execute("SELECT COUNT(*) FROM soc_analyst_feedback").fetchone()[0],
            }
            conn.execute("DELETE FROM soc_analyst_feedback")
            conn.execute("DELETE FROM soc_case_notes")
            conn.execute("DELETE FROM soc_status_history")
            conn.execute("DELETE FROM soc_cases")
            conn.execute("DELETE FROM soc_alerts")
            conn.execute("DELETE FROM soc_events")
            conn.execute(
                """
                INSERT INTO soc_demo_history (action_id, action_type, scenario_key, details_json, created_at)
                VALUES (?, 'RESET', NULL, ?, ?)
                """,
                (f"demo_{uuid.uuid4().hex[:12]}", json.dumps(counts), utc_now_iso()),
            )
        return counts

    # ------------------------------------------------------------------
    # Read & Query Operations
    # ------------------------------------------------------------------
    @staticmethod
    def _window_cutoff_iso(window: Optional[str]) -> Optional[str]:
        if not window or window.lower() == "all":
            return None
        now = datetime.now(timezone.utc)
        mapping = {
            "1h": timedelta(hours=1),
            "6h": timedelta(hours=6),
            "24h": timedelta(hours=24),
            "7d": timedelta(days=7),
            "30d": timedelta(days=30),
        }
        delta = mapping.get(window.lower())
        if delta is None:
            return None
        return (now - delta).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    def get_event(self, event_id: str) -> Optional[SOCEvent]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM soc_events WHERE event_id = ?", (event_id,)).fetchone()
            return self._row_to_event(row) if row is not None else None

    def list_events(
        self,
        *,
        model: Optional[str] = None,
        event_type: Optional[str] = None,
        bank_id: Optional[str] = None,
        window: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[SOCEvent], int]:
        where = ["archived = 0", "model_id NOT IN ('ATO', 'MULE')"]
        params: List[Any] = []
        if model and model.upper() != "ALL":
            where.append("model_id = ?")
            params.append(model.upper())
        if event_type and event_type.upper() != "ALL":
            where.append("event_type = ?")
            params.append(event_type.upper())
        if bank_id and bank_id.upper() != "ALL":
            where.append("bank_id = ?")
            params.append(bank_id)
        cutoff = self._window_cutoff_iso(window)
        if cutoff:
            where.append("timestamp >= ?")
            params.append(cutoff)

        clause = " AND ".join(where)
        offset = (page - 1) * page_size
        with self._lock, self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM soc_events WHERE {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM soc_events WHERE {clause} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                [*params, page_size, offset],
            ).fetchall()
            return [self._row_to_event(r) for r in rows], int(total)

    def get_alert(self, alert_id: str) -> Optional[SOCAlert]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM soc_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            return self._row_to_alert(row) if row is not None else None

    def _build_incident_summary(
        self, conn: sqlite3.Connection, alert_rows: List[sqlite3.Row]
    ) -> SOCIncidentSummary:
        # Sort newest first for latest_score / primary_alert_id
        ordered = sorted(alert_rows, key=lambda r: (str(r["timestamp"]), str(r["alert_id"])), reverse=True)
        latest = ordered[0]
        earliest = ordered[-1]
        inc_id = latest["incident_id"] or f"INC-{latest['alert_id'][-8:]}"
        inc_key = latest["incident_key"] or latest["event_id"]

        highest_sev = max(
            (str(r["severity"]) for r in ordered),
            key=lambda s: SEVERITY_RANK.get(s, 0),
        )
        eff_status = max(
            (str(r["status"]) for r in ordered),
            key=lambda s: STATUS_ACTIVE_RANK.get(s, 0),
        )
        # Find linked case across any alert in the incident
        alert_ids = [str(r["alert_id"]) for r in ordered]
        placeholders = ",".join("?" for _ in alert_ids)
        case_row = conn.execute(
            f"""
            SELECT case_id, status FROM soc_cases
            WHERE archived = 0 AND (incident_id = ? OR alert_id IN ({placeholders}))
            ORDER BY created_at ASC LIMIT 1
            """,
            [inc_id, *alert_ids],
        ).fetchone()

        ev_row = conn.execute("SELECT prediction_json FROM soc_events WHERE event_id = ?", (latest["event_id"],)).fetchone()
        thr: Optional[float] = None
        if ev_row is not None:
            try:
                thr = json.loads(ev_row["prediction_json"] or "{}").get("threshold")
            except Exception:
                thr = None

        ver_state = latest["verification_state"] or (
            "VERIFIED_NEGATIVE" if eff_status == "FALSE_POSITIVE" else "MODEL_FLAGGED"
        )
        occ = len(ordered)
        return SOCIncidentSummary(
            incident_id=inc_id,
            incident_key=inc_key,
            primary_alert_id=str(latest["alert_id"]),
            source_model=str(latest["source_model"]),
            model_version=str(latest["model_version"] or ""),
            bank_id=latest["bank_id"],
            policy_id=str(latest["policy_id"]),
            highest_severity=AlertSeverity(highest_sev),
            status=AlertStatus(eff_status),
            verification_state=str(ver_state),
            reason=str(latest["reason"]),
            latest_score=latest["model_score"],
            decision_threshold=float(thr) if isinstance(thr, (int, float)) else None,
            occurrence_count=occ,
            first_seen=str(earliest["timestamp"]),
            last_seen=str(latest["timestamp"]),
            case_id=str(case_row["case_id"]) if case_row is not None else None,
            case_status=AlertStatus(case_row["status"]) if case_row is not None else None,
            alert_ids=alert_ids,
            underlying_alerts=[self._row_to_alert(r, occurrence_count=occ) for r in ordered],
        )

    def get_incident_detail(self, incident_id: str) -> Optional[SOCIncidentSummary]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM soc_alerts
                WHERE incident_id = ? AND archived = 0 AND source_model NOT IN ('ATO', 'MULE')
                ORDER BY timestamp DESC, alert_id ASC
                """,
                (incident_id,),
            ).fetchall()
            if not rows:
                return None
            return self._build_incident_summary(conn, rows)

    def list_incidents(
        self,
        *,
        search: Optional[str] = None,
        model: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        bank_id: Optional[str] = None,
        window: Optional[str] = None,
        page: int = 1,
        page_size: int = 15,
    ) -> Tuple[List[SOCIncidentSummary], int, int]:
        where = ["archived = 0", "source_model NOT IN ('ATO', 'MULE')"]
        params: List[Any] = []
        if search and search.strip():
            q = f"%{search.strip()}%"
            where.append(
                "(alert_id LIKE ? OR event_id LIKE ? OR COALESCE(incident_id, '') LIKE ? OR reason LIKE ? OR COALESCE(assigned_analyst, '') LIKE ? OR source_model LIKE ?)"
            )
            params.extend([q, q, q, q, q, q])
        if model and model.upper() != "ALL":
            where.append("source_model = ?")
            params.append(model.upper())
        if severity and severity.upper() != "ALL":
            where.append("severity = ?")
            params.append(severity.upper())
        if status and status.upper() != "ALL":
            where.append("status = ?")
            params.append(status.upper())
        if bank_id and bank_id.upper() != "ALL":
            where.append("bank_id = ?")
            params.append(bank_id)
        cutoff = self._window_cutoff_iso(window)
        if cutoff:
            where.append("timestamp >= ?")
            params.append(cutoff)

        clause = " AND ".join(where)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM soc_alerts WHERE {clause} ORDER BY timestamp DESC, alert_id ASC",
                params,
            ).fetchall()
            grouped: Dict[str, List[sqlite3.Row]] = {}
            for r in rows:
                gid = r["incident_id"] or f"INC-{r['alert_id'][-8:]}"
                grouped.setdefault(gid, []).append(r)

            summaries = [self._build_incident_summary(conn, grp) for grp in grouped.values()]
            summaries.sort(key=lambda s: (s.last_seen, s.incident_id), reverse=True)
            total_incidents = len(summaries)
            total_underlying = len(rows)
            start = (page - 1) * page_size
            return summaries[start : start + page_size], total_incidents, total_underlying

    def get_alert_detail(self, alert_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            arow = conn.execute("SELECT * FROM soc_alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            if arow is None:
                return None
            inc_id = arow["incident_id"] if "incident_id" in arow.keys() else None
            rel_rows: List[sqlite3.Row] = []
            if inc_id:
                rel_rows = conn.execute(
                    """
                    SELECT * FROM soc_alerts
                    WHERE incident_id = ? AND archived = 0 AND source_model NOT IN ('ATO', 'MULE')
                    ORDER BY timestamp DESC, alert_id ASC
                    """,
                    (inc_id,),
                ).fetchall()
            occ = max(1, len(rel_rows))
            alert = self._row_to_alert(arow, occurrence_count=occ)
            erow = conn.execute("SELECT * FROM soc_events WHERE event_id = ?", (alert.event_id,)).fetchone()
            event = self._row_to_event(erow)
            crow = conn.execute(
                "SELECT * FROM soc_cases WHERE archived = 0 AND (alert_id = ? OR (incident_id IS NOT NULL AND incident_id = ?)) ORDER BY created_at ASC LIMIT 1",
                (alert_id, inc_id),
            ).fetchone()
            case_obj = self._hydrate_case(conn, crow) if crow is not None else None
            incident_summary = self._build_incident_summary(conn, rel_rows) if rel_rows else None
            related_alerts = [self._row_to_alert(r, occurrence_count=occ) for r in rel_rows]

            alert_hist = conn.execute(
                "SELECT * FROM soc_status_history WHERE entity_type = 'ALERT' AND entity_id = ? ORDER BY changed_at ASC",
                (alert_id,),
            ).fetchall()

            timeline: List[Dict[str, Any]] = [
                {
                    "timestamp": event.timestamp,
                    "kind": "EVENT_INGESTED",
                    "actor": event.source,
                    "detail": event.summary or f"{event.event_type.value} analyzed by {event.model_id}",
                }
            ]
            for h in alert_hist:
                timeline.append(
                    {
                        "timestamp": h["changed_at"],
                        "kind": "ALERT_STATUS",
                        "actor": h["changed_by"],
                        "detail": (
                            f"{h['from_status'] or 'CREATED'} -> {h['to_status']}"
                            + (f" ({h['reason']})" if h["reason"] else "")
                        ),
                    }
                )
            if case_obj is not None:
                for ch in case_obj.status_history:
                    timeline.append(
                        {
                            "timestamp": ch.changed_at,
                            "kind": "CASE_STATUS",
                            "actor": ch.changed_by,
                            "detail": (
                                f"Case {case_obj.case_id}: {ch.from_status or 'OPENED'} -> {ch.to_status}"
                                + (f" ({ch.reason})" if ch.reason else "")
                            ),
                        }
                    )
                for n in case_obj.notes:
                    timeline.append(
                        {
                            "timestamp": n.created_at,
                            "kind": "ANALYST_NOTE",
                            "actor": n.author,
                            "detail": n.content,
                        }
                    )
            timeline.sort(key=lambda x: x["timestamp"])

            return {
                "alert": alert,
                "event": event,
                "related_case": case_obj,
                "timeline": timeline,
                "incident": incident_summary,
                "related_alerts": related_alerts,
                "detection_policy": {
                    "policy_id": alert.policy_id,
                    "policy_label": alert.policy_label,
                    "threshold": event.prediction.threshold,
                    "threshold_source": event.prediction.threshold_source,
                    "score_semantics": event.prediction.score_semantics,
                    "demo_mode": alert.demo_mode,
                },
            }

    def list_alerts(
        self,
        *,
        search: Optional[str] = None,
        model: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        bank_id: Optional[str] = None,
        window: Optional[str] = None,
        sort_by: str = "timestamp",
        sort_dir: str = "desc",
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[SOCAlert], int]:
        where = ["archived = 0", "source_model NOT IN ('ATO', 'MULE')"]
        params: List[Any] = []
        if search and search.strip():
            q = f"%{search.strip()}%"
            where.append("(alert_id LIKE ? OR event_id LIKE ? OR COALESCE(incident_id, '') LIKE ? OR reason LIKE ? OR COALESCE(assigned_analyst, '') LIKE ? OR source_model LIKE ?)")
            params.extend([q, q, q, q, q, q])
        if model and model.upper() != "ALL":
            where.append("source_model = ?")
            params.append(model.upper())
        if severity and severity.upper() != "ALL":
            where.append("severity = ?")
            params.append(severity.upper())
        if status and status.upper() != "ALL":
            where.append("status = ?")
            params.append(status.upper())
        if bank_id and bank_id.upper() != "ALL":
            where.append("bank_id = ?")
            params.append(bank_id)
        cutoff = self._window_cutoff_iso(window)
        if cutoff:
            where.append("timestamp >= ?")
            params.append(cutoff)

        order_expr = ALLOWED_ALERT_SORT_COLUMNS.get(sort_by, "timestamp")
        direction = "ASC" if str(sort_dir).lower() == "asc" else "DESC"
        clause = " AND ".join(where)
        offset = (page - 1) * page_size
        with self._lock, self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM soc_alerts WHERE {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM soc_alerts WHERE {clause} ORDER BY {order_expr} {direction}, alert_id ASC LIMIT ? OFFSET ?",
                [*params, page_size, offset],
            ).fetchall()
            inc_counts = {
                r["incident_id"]: r["n"]
                for r in conn.execute(
                    "SELECT incident_id, COUNT(*) AS n FROM soc_alerts WHERE archived = 0 AND incident_id IS NOT NULL GROUP BY incident_id"
                ).fetchall()
            }
            return [
                self._row_to_alert(r, occurrence_count=inc_counts.get(r["incident_id"], 1))
                for r in rows
            ], int(total)

    def get_case(self, case_id: str) -> Optional[InvestigationCase]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM soc_cases WHERE case_id = ? AND archived = 0", (case_id,)).fetchone()
            return self._hydrate_case(conn, row) if row is not None else None

    def get_case_detail(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM soc_cases WHERE case_id = ? AND archived = 0", (case_id,)).fetchone()
            if row is None:
                return None
            case_obj = self._hydrate_case(conn, row)
            arow = conn.execute("SELECT * FROM soc_alerts WHERE alert_id = ?", (case_obj.alert_id,)).fetchone()
            alert = self._row_to_alert(arow, occurrence_count=case_obj.related_alert_count) if arow is not None else None
            event = None
            if alert is not None:
                erow = conn.execute("SELECT * FROM soc_events WHERE event_id = ?", (alert.event_id,)).fetchone()
                event = self._row_to_event(erow) if erow is not None else None
            related_alerts: List[SOCAlert] = []
            related_events: List[SOCEvent] = []
            if case_obj.incident_id:
                r_rows = conn.execute(
                    "SELECT * FROM soc_alerts WHERE incident_id = ? AND archived = 0 ORDER BY timestamp DESC",
                    (case_obj.incident_id,),
                ).fetchall()
                occ = max(1, len(r_rows))
                related_alerts = [self._row_to_alert(r, occurrence_count=occ) for r in r_rows]
                ev_ids = [r["event_id"] for r in r_rows]
                if ev_ids:
                    ph = ",".join("?" for _ in ev_ids)
                    e_rows = conn.execute(
                        f"SELECT * FROM soc_events WHERE event_id IN ({ph}) ORDER BY timestamp DESC",
                        ev_ids,
                    ).fetchall()
                    related_events = [self._row_to_event(e) for e in e_rows]
            elif alert is not None:
                related_alerts = [alert]
                if event is not None:
                    related_events = [event]
            return {
                "case": case_obj,
                "alert": alert,
                "event": event,
                "related_alerts": related_alerts,
                "related_events": related_events,
            }

    def list_cases(
        self,
        *,
        status: Optional[str] = None,
        assigned_to: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[InvestigationCase], int]:
        where = [
            "c.archived = 0",
            "a.archived = 0",
            "a.source_model NOT IN ('ATO', 'MULE')",
        ]
        params: List[Any] = []
        if status and status.upper() != "ALL":
            where.append("c.status = ?")
            params.append(status.upper())
        if assigned_to and assigned_to.strip():
            where.append("c.assigned_to = ?")
            params.append(assigned_to.strip())
        clause = " AND ".join(where)
        offset = (page - 1) * page_size
        with self._lock, self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM soc_cases c JOIN soc_alerts a ON a.alert_id = c.alert_id WHERE {clause}",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"SELECT c.* FROM soc_cases c JOIN soc_alerts a ON a.alert_id = c.alert_id WHERE {clause} ORDER BY c.updated_at DESC LIMIT ? OFFSET ?",
                [*params, page_size, offset],
            ).fetchall()
            return [self._hydrate_case(conn, r) for r in rows], int(total)

    def get_last_inference_by_model(self) -> Dict[str, str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT model_id, MAX(timestamp) AS last_ts
                FROM soc_events
                WHERE archived = 0 AND model_id NOT IN ('ATO', 'MULE')
                  AND evaluation_status IN ('EVALUATED', 'SYNTHETIC_DEMO')
                GROUP BY model_id
                """
            ).fetchall()
            return {r["model_id"]: r["last_ts"] for r in rows if r["last_ts"]}

    def get_demo_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM soc_demo_history ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "action_id": r["action_id"],
                    "action_type": r["action_type"],
                    "scenario_key": r["scenario_key"],
                    "details": json.loads(r["details_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def compute_overview(
        self,
        *,
        window: Optional[str] = None,
        model: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        bank_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Computes all overview KPIs and chart breakdowns strictly from active, supported SQLite rows (excluding archived & ATO/Mule)."""
        cutoff = self._window_cutoff_iso(window)

        ev_where = ["archived = 0", "model_id NOT IN ('ATO', 'MULE')"]
        ev_params: List[Any] = []
        if cutoff:
            ev_where.append("timestamp >= ?")
            ev_params.append(cutoff)
        if model and model.upper() != "ALL":
            ev_where.append("model_id = ?")
            ev_params.append(model.upper())
        if bank_id and bank_id.upper() != "ALL":
            ev_where.append("bank_id = ?")
            ev_params.append(bank_id)
        # If severity or status filter is set, scope events to those linked to matching alerts
        al_where = ["archived = 0", "source_model NOT IN ('ATO', 'MULE')"]
        al_params: List[Any] = []
        if cutoff:
            al_where.append("timestamp >= ?")
            al_params.append(cutoff)
        if model and model.upper() != "ALL":
            al_where.append("source_model = ?")
            al_params.append(model.upper())
        if severity and severity.upper() != "ALL":
            al_where.append("severity = ?")
            al_params.append(severity.upper())
        if status and status.upper() != "ALL":
            al_where.append("status = ?")
            al_params.append(status.upper())
        if bank_id and bank_id.upper() != "ALL":
            al_where.append("bank_id = ?")
            al_params.append(bank_id)

        al_clause = " AND ".join(al_where)
        if (severity and severity.upper() != "ALL") or (status and status.upper() != "ALL"):
            ev_where.append(f"event_id IN (SELECT event_id FROM soc_alerts WHERE {al_clause})")
            ev_params.extend(al_params)

        ev_clause = " AND ".join(ev_where)

        with self._lock, self._connect() as conn:
            ev_rows = conn.execute(
                f"SELECT * FROM soc_events WHERE {ev_clause} ORDER BY timestamp ASC",
                ev_params,
            ).fetchall()
            al_rows = conn.execute(
                f"SELECT * FROM soc_alerts WHERE {al_clause} ORDER BY timestamp DESC",
                al_params,
            ).fetchall()
            alert_ids = [r["alert_id"] for r in al_rows]
            if alert_ids:
                placeholders = ",".join("?" for _ in alert_ids)
                case_rows = conn.execute(
                    f"SELECT * FROM soc_cases WHERE archived = 0 AND alert_id IN ({placeholders})",
                    alert_ids,
                ).fetchall()
            else:
                case_rows = []
            inc_counts = {
                r["incident_id"]: r["n"]
                for r in conn.execute(
                    "SELECT incident_id, COUNT(*) AS n FROM soc_alerts WHERE archived = 0 AND incident_id IS NOT NULL GROUP BY incident_id"
                ).fetchall()
            }

        total_events = len(ev_rows)
        total_alerts = len(al_rows)
        open_alerts = sum(1 for r in al_rows if r["status"] in ("NEW", "INVESTIGATING", "ESCALATED"))
        high_critical = sum(1 for r in al_rows if r["severity"] in ("CRITICAL", "HIGH"))
        active_investigations = sum(1 for r in case_rows if r["status"] in ("NEW", "INVESTIGATING", "ESCALATED"))
        resolved_cases = sum(1 for r in case_rows if r["status"] in ("RESOLVED", "FALSE_POSITIVE"))

        # Distinguish synthetic demo vs live API-invoked results
        live_api_count = sum(
            1 for r in ev_rows if r["source"] in ("LIVE_APP_WORKBENCH", "LIVE_APP_API")
        )
        synthetic_demo_count = total_events - live_api_count

        # Time buckets (hourly for <=24h, daily otherwise)
        use_day = (window or "all").lower() in ("7d", "30d", "all")
        bucket_len = 10 if use_day else 13  # YYYY-MM-DD vs YYYY-MM-DDTHH
        ev_buckets: Dict[str, int] = {}
        al_buckets: Dict[str, int] = {}
        for r in ev_rows:
            b = str(r["timestamp"])[:bucket_len] + ("" if use_day else ":00")
            ev_buckets[b] = ev_buckets.get(b, 0) + 1
        for r in al_rows:
            b = str(r["timestamp"])[:bucket_len] + ("" if use_day else ":00")
            al_buckets[b] = al_buckets.get(b, 0) + 1
        all_buckets = sorted(set(ev_buckets.keys()) | set(al_buckets.keys()))

        events_over_time = [{"bucket": b, "count": ev_buckets.get(b, 0)} for b in all_buckets]
        alerts_over_time = [{"bucket": b, "count": al_buckets.get(b, 0)} for b in all_buckets]

        sev_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"]
        sev_counts = {s: 0 for s in sev_order}
        for r in al_rows:
            sev_counts[r["severity"]] = sev_counts.get(r["severity"], 0) + 1
        severity_distribution = [{"severity": s, "count": sev_counts[s]} for s in sev_order]

        model_order = ["APP", "NPA", "SYSTEM"]
        ev_by_model = {m: 0 for m in model_order}
        al_by_model = {m: 0 for m in model_order}
        for r in ev_rows:
            m = r["model_id"]
            if m in ev_by_model:
                ev_by_model[m] += 1
        for r in al_rows:
            m = r["source_model"]
            if m in al_by_model:
                al_by_model[m] += 1
        events_by_model = [{"model": m, "events": ev_by_model[m], "alerts": al_by_model.get(m, 0)} for m in model_order]
        alerts_by_model = [{"model": m, "count": al_by_model[m]} for m in model_order]

        status_order = ["NEW", "INVESTIGATING", "ESCALATED", "RESOLVED", "FALSE_POSITIVE"]
        st_counts = {s: 0 for s in status_order}
        for r in al_rows:
            st_counts[r["status"]] = st_counts.get(r["status"], 0) + 1
        status_distribution = [{"status": s, "count": st_counts[s]} for s in status_order]

        bank_ev: Dict[str, int] = {}
        bank_al: Dict[str, int] = {}
        for r in ev_rows:
            bk = r["bank_id"] or "UNASSIGNED"
            bank_ev[bk] = bank_ev.get(bk, 0) + 1
        for r in al_rows:
            bk = r["bank_id"] or "UNASSIGNED"
            bank_al[bk] = bank_al.get(bk, 0) + 1
        bank_keys = sorted(set(bank_ev.keys()) | set(bank_al.keys()))
        bank_distribution = [
            {"bank_id": bk, "events": bank_ev.get(bk, 0), "alerts": bank_al.get(bk, 0)}
            for bk in bank_keys
        ]

        # Return up to 12 most recent unique-incident representative alerts
        seen_inc: set[str] = set()
        recent_alerts: List[SOCAlert] = []
        for r in al_rows:
            gid = r["incident_id"] or r["alert_id"]
            if gid in seen_inc:
                continue
            seen_inc.add(gid)
            recent_alerts.append(self._row_to_alert(r, occurrence_count=inc_counts.get(r["incident_id"], 1)))
            if len(recent_alerts) >= 12:
                break

        return {
            "total_analyzed_events": total_events,
            "total_generated_alerts": total_alerts,
            "open_alerts": open_alerts,
            "high_critical_alerts": high_critical,
            "active_investigations": active_investigations,
            "resolved_cases": resolved_cases,
            "data_source_breakdown": {
                "synthetic_demo_events": synthetic_demo_count,
                "live_api_evaluated_events": live_api_count,
            },
            "events_over_time": events_over_time,
            "alerts_over_time": alerts_over_time,
            "severity_distribution": severity_distribution,
            "events_by_model": events_by_model,
            "alerts_by_model": alerts_by_model,
            "status_distribution": status_distribution,
            "bank_distribution": bank_distribution,
            "recent_alerts": recent_alerts,
        }


def compute_total_pages(total: int, page_size: int) -> int:
    return max(1, math.ceil(total / page_size)) if total > 0 else 1
