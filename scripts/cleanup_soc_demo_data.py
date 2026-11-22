"""SAFARI Post-Phase 7: Safe, Repeatable Cleanup & Migration Script for Isolated SOC Demo SQLite DB.

Strictly scoped to the isolated synthetic SOC demonstration database
(default: serving/soc_data/safari_soc_demo.db). Refuses to run against any
research feedback store, model artifact directory, or protected ledger.

Supports:
  --dry-run   Inspect schema, counts, ATO/Mule records, exact duplicates, and planned actions.
  --apply     Create timestamped backup (with SHA-256), apply schema migration, archive ATO/Mule
              records (preserving audit/referential integrity), deduplicate exact duplicate alerts,
              backfill dedup_key & incident_id, and add unique dedup index inside one transaction.
  --verify    Verify zero active ATO/Mule alerts/cases, zero exact duplicates, zero orphaned rows,
              PRAGMA integrity_check, and PRAGMA foreign_key_check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOC_DB = PROJECT_ROOT / "serving" / "soc_data" / "safari_soc_demo.db"
BACKUP_DIR = PROJECT_ROOT / "serving" / "soc_data" / "backups"
UNSUPPORTED_MODELS = ("ATO", "MULE")

FORBIDDEN_PATH_FRAGMENTS = (
    "research_data",
    "agentds_phase5",
    "agentds_phase7_demo",
    "models",
    "app_fl",
    "npa_fl",
    "privacy",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_isolated_soc_db(db_path: Path) -> None:
    resolved = db_path.resolve()
    lower = str(resolved).lower()
    for frag in FORBIDDEN_PATH_FRAGMENTS:
        if frag in lower:
            raise ValueError(
                f"SAFETY BLOCK: Refusing to modify '{resolved}' because path contains forbidden scope '{frag}'. "
                "Cleanup is strictly limited to the isolated synthetic SOC demonstration database."
            )
    if resolved.suffix.lower() not in (".db", ".sqlite", ".sqlite3"):
        raise ValueError(f"SAFETY BLOCK: Target '{resolved}' is not a SQLite database file.")


def compute_dedup_key(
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
    # Group within a 24-hour UTC day window per (bank, customer/account scope, model, risk policy)
    day_bucket = str(timestamp_iso or "")[:10] or "unknown-day"
    inc_key = f"{bank_id or 'GLOBAL'}|{customer_key}|{source_model}|{policy_id}|{day_bucket}"
    inc_id = f"INC-{hashlib.sha256(inc_key.encode('utf-8')).hexdigest()[:8].upper()}"
    return inc_id, inc_key


def _extract_customer_key(payload_preview_json: Optional[str], scenario_key: Optional[str], event_id: str) -> str:
    try:
        payload = json.loads(payload_preview_json or "{}")
    except Exception:
        payload = {}
    if isinstance(payload, dict):
        for k in ("customer_ref", "customer_id", "account_id", "applicant_id"):
            val = payload.get(k)
            if val:
                return str(val)
    # Fallback for pre-migration seeded rows without explicit customer_ref:
    # group same scenario_key within bank+model+policy+day so repeated synthetic demo alerts group cleanly
    # while keeping distinct scenarios/accounts separate.
    if scenario_key:
        return f"scenario:{scenario_key}"
    return f"event:{event_id}"


def ensure_cleanup_schema(conn: sqlite3.Connection) -> List[str]:
    """Non-destructive additive schema migration for archival, idempotency, and incident grouping."""
    added: List[str] = []

    def add_col(table: str, col: str, ddl: str) -> None:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if col not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")
            added.append(f"{table}.{col}")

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
    return added


def inspect_database(db_path: Path) -> Dict[str, Any]:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        fk_errors = [dict(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]

        alert_cols = {r[1] for r in conn.execute("PRAGMA table_info(soc_alerts)").fetchall()}
        has_archived = "archived" in alert_cols
        has_dedup = "dedup_key" in alert_cols

        active_filter = "archived = 0" if has_archived else "1=1"

        totals = {
            "soc_events": conn.execute("SELECT COUNT(*) FROM soc_events").fetchone()[0],
            "soc_alerts": conn.execute("SELECT COUNT(*) FROM soc_alerts").fetchone()[0],
            "soc_cases": conn.execute("SELECT COUNT(*) FROM soc_cases").fetchone()[0],
            "soc_case_notes": conn.execute("SELECT COUNT(*) FROM soc_case_notes").fetchone()[0],
            "soc_status_history": conn.execute("SELECT COUNT(*) FROM soc_status_history").fetchone()[0],
            "soc_analyst_feedback": conn.execute("SELECT COUNT(*) FROM soc_analyst_feedback").fetchone()[0],
        }

        ato_events = conn.execute(
            f"SELECT COUNT(*) FROM soc_events WHERE model_id = 'ATO' AND {active_filter}"
        ).fetchone()[0]
        mule_events = conn.execute(
            f"SELECT COUNT(*) FROM soc_events WHERE model_id = 'MULE' AND {active_filter}"
        ).fetchone()[0]
        ato_alerts = conn.execute(
            f"SELECT COUNT(*) FROM soc_alerts WHERE source_model = 'ATO' AND {active_filter}"
        ).fetchone()[0]
        mule_alerts = conn.execute(
            f"SELECT COUNT(*) FROM soc_alerts WHERE source_model = 'MULE' AND {active_filter}"
        ).fetchone()[0]
        ato_mule_cases = conn.execute(
            f"""
            SELECT COUNT(*) FROM soc_cases c
            JOIN soc_alerts a ON a.alert_id = c.alert_id
            WHERE a.source_model IN ('ATO', 'MULE') AND {'c.archived = 0' if has_archived else '1=1'}
            """
        ).fetchone()[0]

        remaining_alerts_by_model = {
            r["source_model"]: r["n"]
            for r in conn.execute(
                f"""
                SELECT source_model, COUNT(*) AS n
                FROM soc_alerts
                WHERE source_model NOT IN ('ATO', 'MULE') AND {active_filter}
                GROUP BY source_model
                """
            ).fetchall()
        }

        exact_same_event_dups = conn.execute(
            f"""
            SELECT COUNT(*) FROM (
                SELECT event_id, source_model, policy_id
                FROM soc_alerts
                WHERE {active_filter}
                GROUP BY event_id, source_model, policy_id
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]

        exact_dedup_key_dups = 0
        if has_dedup:
            exact_dedup_key_dups = conn.execute(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT dedup_key FROM soc_alerts
                    WHERE {active_filter} AND dedup_key IS NOT NULL
                    GROUP BY dedup_key HAVING COUNT(*) > 1
                )
                """
            ).fetchone()[0]

        archived_counts = {
            "archived_events": conn.execute("SELECT COUNT(*) FROM soc_events WHERE archived = 1").fetchone()[0]
            if has_archived
            else 0,
            "archived_alerts": conn.execute("SELECT COUNT(*) FROM soc_alerts WHERE archived = 1").fetchone()[0]
            if has_archived
            else 0,
            "archived_cases": conn.execute("SELECT COUNT(*) FROM soc_cases WHERE archived = 1").fetchone()[0]
            if has_archived
            else 0,
        }

        return {
            "db_path": str(db_path.resolve()),
            "db_sha256": sha256_file(db_path),
            "integrity_check": integrity,
            "foreign_key_errors": fk_errors,
            "totals": totals,
            "active_ato_events": ato_events,
            "active_mule_events": mule_events,
            "active_ato_alerts": ato_alerts,
            "active_mule_alerts": mule_alerts,
            "active_ato_mule_cases": ato_mule_cases,
            "exact_same_event_duplicate_groups": exact_same_event_dups,
            "exact_dedup_key_duplicate_groups": exact_dedup_key_dups,
            "remaining_supported_active_alerts_by_model": remaining_alerts_by_model,
            "remaining_supported_active_alerts_total": sum(remaining_alerts_by_model.values()),
            "archived_counts": archived_counts,
        }
    finally:
        conn.close()


def apply_cleanup(db_path: Path, *, create_backup: bool = True) -> Dict[str, Any]:
    assert_isolated_soc_db(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"SOC demo database not found: {db_path}")

    pre_sha = sha256_file(db_path)
    backup_path: Optional[Path] = None
    if create_backup:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = BACKUP_DIR / f"{db_path.stem}_backup_{stamp}.db"
        shutil.copy2(db_path, backup_path)

    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        added_cols = ensure_cleanup_schema(conn)

        # 1. Archive unsupported ATO / MULE cases, alerts, and events (never orphan rows!)
        cur_cases = conn.execute(
            """
            UPDATE soc_cases
            SET archived = 1, archive_reason = 'ATO_MULE_UNINTEGRATED_EXCLUDED'
            WHERE archived = 0
              AND alert_id IN (SELECT alert_id FROM soc_alerts WHERE source_model IN ('ATO', 'MULE'))
            """
        )
        ato_alerts_archived = conn.execute(
            """
            UPDATE soc_alerts
            SET archived = 1, archive_reason = 'ATO_UNINTEGRATED_EXCLUDED'
            WHERE archived = 0 AND source_model = 'ATO'
            """
        ).rowcount
        mule_alerts_archived = conn.execute(
            """
            UPDATE soc_alerts
            SET archived = 1, archive_reason = 'MULE_UNINTEGRATED_EXCLUDED'
            WHERE archived = 0 AND source_model = 'MULE'
            """
        ).rowcount
        ato_mule_events_archived = conn.execute(
            """
            UPDATE soc_events
            SET archived = 1, archive_reason = 'ATO_MULE_UNINTEGRATED_EXCLUDED'
            WHERE archived = 0 AND model_id IN ('ATO', 'MULE')
            """
        ).rowcount

        # 2. Backfill source_event_id, model_version, dedup_key, verification_state, incident_id
        #    and archive any confirmed exact duplicate alerts sharing the same dedup_key.
        active_rows = conn.execute(
            """
            SELECT a.alert_id, a.event_id, a.source_model, a.policy_id, a.bank_id, a.timestamp,
                   a.status, a.source_namespace, a.source_event_id, a.model_version, a.dedup_key,
                   e.model_version AS ev_model_version, e.scenario_key, e.payload_preview_json,
                   e.source_event_id AS ev_source_event_id, e.source_namespace AS ev_source_namespace
            FROM soc_alerts a
            JOIN soc_events e ON e.event_id = a.event_id
            WHERE a.archived = 0
            ORDER BY a.timestamp ASC, a.alert_id ASC
            """
        ).fetchall()

        seen_dedup: Dict[str, str] = {}
        exact_dups_archived = 0
        alerts_backfilled = 0

        for r in active_rows:
            ns = r["source_namespace"] or r["ev_source_namespace"] or "soc_demo"
            src_ev_id = r["source_event_id"] or r["ev_source_event_id"] or r["event_id"]
            mver = r["model_version"] or r["ev_model_version"] or r["source_model"]
            dkey = r["dedup_key"] or compute_dedup_key(ns, src_ev_id, mver, r["policy_id"])

            if dkey in seen_dedup:
                canonical_alert_id = seen_dedup[dkey]
                # Preserve any case notes/history if a duplicate had a case attached
                dup_case = conn.execute(
                    "SELECT case_id FROM soc_cases WHERE alert_id = ?", (r["alert_id"],)
                ).fetchone()
                if dup_case is not None:
                    canon_case = conn.execute(
                        "SELECT case_id FROM soc_cases WHERE alert_id = ?", (canonical_alert_id,)
                    ).fetchone()
                    if canon_case is not None:
                        conn.execute(
                            "UPDATE soc_case_notes SET case_id = ? WHERE case_id = ?",
                            (canon_case["case_id"], dup_case["case_id"]),
                        )
                        conn.execute(
                            "UPDATE soc_cases SET archived = 1, archive_reason = ? WHERE case_id = ?",
                            (f"EXACT_DUPLICATE_MERGED_INTO:{canon_case['case_id']}", dup_case["case_id"]),
                        )
                    else:
                        conn.execute(
                            "UPDATE soc_cases SET alert_id = ? WHERE case_id = ?",
                            (canonical_alert_id, dup_case["case_id"]),
                        )
                conn.execute(
                    """
                    UPDATE soc_alerts
                    SET archived = 1, archive_reason = ?
                    WHERE alert_id = ?
                    """,
                    (f"EXACT_DUPLICATE_OF:{canonical_alert_id}", r["alert_id"]),
                )
                exact_dups_archived += 1
                continue

            seen_dedup[dkey] = r["alert_id"]
            cust_key = _extract_customer_key(r["payload_preview_json"], r["scenario_key"], r["event_id"])
            inc_id, inc_key = compute_incident_identity(
                bank_id=r["bank_id"],
                customer_key=cust_key,
                source_model=r["source_model"],
                policy_id=r["policy_id"],
                timestamp_iso=r["timestamp"],
            )
            ver_state = (
                "VERIFIED_NEGATIVE"
                if r["status"] == "FALSE_POSITIVE"
                else "MODEL_FLAGGED"
            )
            conn.execute(
                """
                UPDATE soc_alerts
                SET source_namespace = ?, source_event_id = ?, model_version = ?,
                    dedup_key = ?, incident_id = ?, incident_key = ?, verification_state = ?
                WHERE alert_id = ?
                """,
                (ns, src_ev_id, mver, dkey, inc_id, inc_key, ver_state, r["alert_id"]),
            )
            conn.execute(
                """
                UPDATE soc_events
                SET source_namespace = COALESCE(source_namespace, ?),
                    source_event_id = COALESCE(source_event_id, ?)
                WHERE event_id = ?
                """,
                (ns, src_ev_id, r["event_id"]),
            )
            conn.execute(
                "UPDATE soc_cases SET incident_id = ? WHERE alert_id = ? AND incident_id IS NULL",
                (inc_id, r["alert_id"]),
            )
            alerts_backfilled += 1

        conn.commit()
        post_report = inspect_database(db_path)
        return {
            "status": "APPLIED",
            "pre_cleanup_sha256": pre_sha,
            "backup_path": str(backup_path) if backup_path else None,
            "backup_sha256": sha256_file(backup_path) if backup_path and backup_path.is_file() else None,
            "schema_columns_added": added_cols,
            "changes": {
                "ato_alerts_archived": ato_alerts_archived,
                "mule_alerts_archived": mule_alerts_archived,
                "ato_mule_cases_archived": cur_cases.rowcount,
                "ato_mule_events_archived": ato_mule_events_archived,
                "exact_duplicate_alerts_archived": exact_dups_archived,
                "active_alerts_backfilled": alerts_backfilled,
            },
            "post_cleanup": post_report,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def verify_database(db_path: Path) -> Dict[str, Any]:
    report = inspect_database(db_path)
    issues: List[str] = []
    if report["integrity_check"] != ["ok"]:
        issues.append(f"SQLite integrity_check failed: {report['integrity_check']}")
    if report["foreign_key_errors"]:
        issues.append(f"Foreign key errors present: {report['foreign_key_errors']}")
    if report["active_ato_alerts"] != 0:
        issues.append(f"Expected 0 active ATO alerts, found {report['active_ato_alerts']}")
    if report["active_mule_alerts"] != 0:
        issues.append(f"Expected 0 active MULE alerts, found {report['active_mule_alerts']}")
    if report["active_ato_mule_cases"] != 0:
        issues.append(f"Expected 0 active ATO/MULE cases, found {report['active_ato_mule_cases']}")
    if report["exact_same_event_duplicate_groups"] != 0:
        issues.append(f"Found {report['exact_same_event_duplicate_groups']} exact same-event duplicate alert groups")
    if report["exact_dedup_key_duplicate_groups"] != 0:
        issues.append(f"Found {report['exact_dedup_key_duplicate_groups']} exact dedup_key duplicate alert groups")
    return {
        "verified": len(issues) == 0,
        "issues": issues,
        "inspection": report,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Safe cleanup & migration for SAFARI isolated SOC demo SQLite DB.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_SOC_DB, help="Path to safari_soc_demo.db")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Inspect without mutating database")
    mode.add_argument("--apply", action="store_true", help="Create backup and apply transactional cleanup")
    mode.add_argument("--verify", action="store_true", help="Verify zero ATO/Mule active rows and integrity")
    args = parser.parse_args(argv)

    assert_isolated_soc_db(args.db_path)
    if args.dry_run:
        res = inspect_database(args.db_path)
        print(json.dumps({"mode": "dry-run", **res}, indent=2))
        return 0
    if args.apply:
        res = apply_cleanup(args.db_path, create_backup=True)
        print(json.dumps({"mode": "apply", **res}, indent=2))
        return 0
    if args.verify:
        res = verify_database(args.db_path)
        print(json.dumps({"mode": "verify", **res}, indent=2))
        return 0 if res["verified"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
