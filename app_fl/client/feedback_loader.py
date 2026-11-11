import json
import os
import sqlite3
from typing import Any, Dict, List, Optional
import pandas as pd

from app_fl.common.config import APP_MODEL_B_FEATURES, FORBIDDEN_COLUMNS, SITES_DATA_DIR
from app_fl.common.logging import get_fl_logger
from app_fl.common.schemas import (
    ErrorType,
    GroundTruthLabel,
    HumanFeedbackSubmission,
    ReviewStatus,
)

logger = get_fl_logger("FeedbackDB")


class FeedbackDatabase:
    """
    Phase 2: SQLite Local Feedback Database for reviewed APP fraud transactions.
    Stores human ground truth locally at each bank site. Never stores raw PII
    (nameOrig, nameDest, raw account numbers) and strictly excludes UNCERTAIN
    reviews from training exports.
    """

    def __init__(self, site_id: str = "client_1", db_path: Optional[str] = None):
        self.site_id = site_id
        if db_path is None:
            site_dir = os.path.join(SITES_DATA_DIR, site_id)
            os.makedirs(site_dir, exist_ok=True)
            db_path = os.path.join(site_dir, "feedback.db")
        else:
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _get_conn(self):
        from contextlib import contextmanager

        @contextmanager
        def _conn_ctx():
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
            finally:
                conn.close()

        return _conn_ctx()

    def _init_db(self) -> None:
        with self._get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reviewed_transactions (
                    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id TEXT UNIQUE NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    prediction INTEGER NOT NULL,
                    fraud_probability REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    review_status TEXT NOT NULL,
                    ground_truth TEXT NOT NULL,
                    training_label INTEGER,
                    fraud_type TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    reviewer_notes TEXT,
                    step INTEGER DEFAULT 550,
                    features_json TEXT,
                    used_in_fl_round INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()

    def add_review(self, submission: HumanFeedbackSubmission) -> int:
        """Inserts or updates a reviewed transaction in the local feedback database."""
        # Ensure forbidden columns are never persisted in features_json
        clean_features = None
        if submission.features is not None:
            clean_features = {
                k: v
                for k, v in submission.features.items()
                if k in APP_MODEL_B_FEATURES and k not in FORBIDDEN_COLUMNS
            }

        features_str = (
            json.dumps(clean_features, default=lambda x: x.item() if hasattr(x, "item") else str(x))
            if clean_features is not None
            else None
        )

        with self._get_conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO reviewed_transactions (
                    transaction_id, model_name, model_version, prediction,
                    fraud_probability, risk_level, review_status, ground_truth,
                    training_label, fraud_type, error_type, reviewer_id,
                    reviewed_at, reviewer_notes, step, features_json, used_in_fl_round
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(transaction_id) DO UPDATE SET
                    review_status = excluded.review_status,
                    ground_truth = excluded.ground_truth,
                    training_label = excluded.training_label,
                    error_type = excluded.error_type,
                    reviewer_id = excluded.reviewer_id,
                    reviewed_at = excluded.reviewed_at,
                    reviewer_notes = excluded.reviewer_notes,
                    features_json = COALESCE(excluded.features_json, reviewed_transactions.features_json)
                """,
                (
                    submission.transaction_id,
                    submission.model_name,
                    submission.model_version,
                    submission.prediction,
                    submission.fraud_probability,
                    submission.risk_level,
                    submission.review_status.value,
                    submission.ground_truth.value,
                    submission.training_label,
                    submission.fraud_type,
                    submission.error_type.value if submission.error_type else ErrorType.UNCERTAIN_SKIP.value,
                    submission.reviewer_id,
                    submission.review_timestamp,
                    submission.reviewer_notes,
                    submission.step if submission.step is not None else 550,
                    features_str,
                ),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def add_reviews_batch(self, submissions: List[HumanFeedbackSubmission]) -> int:
        """Batch inserts multiple human feedback records efficiently."""
        rows_to_insert = []
        for s in submissions:
            clean_features = None
            if s.features is not None:
                clean_features = {
                    k: v
                    for k, v in s.features.items()
                    if k in APP_MODEL_B_FEATURES and k not in FORBIDDEN_COLUMNS
                }
            features_str = (
                json.dumps(clean_features, default=lambda x: x.item() if hasattr(x, "item") else str(x))
                if clean_features is not None
                else None
            )
            rows_to_insert.append(
                (
                    s.transaction_id,
                    s.model_name,
                    s.model_version,
                    s.prediction,
                    s.fraud_probability,
                    s.risk_level,
                    s.review_status.value,
                    s.ground_truth.value,
                    s.training_label,
                    s.fraud_type,
                    s.error_type.value if s.error_type else ErrorType.UNCERTAIN_SKIP.value,
                    s.reviewer_id,
                    s.review_timestamp,
                    s.reviewer_notes,
                    s.step if s.step is not None else 550,
                    features_str,
                )
            )

        with self._get_conn() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO reviewed_transactions (
                    transaction_id, model_name, model_version, prediction,
                    fraud_probability, risk_level, review_status, ground_truth,
                    training_label, fraud_type, error_type, reviewer_id,
                    reviewed_at, reviewer_notes, step, features_json, used_in_fl_round
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                rows_to_insert,
            )
            conn.commit()
        return len(rows_to_insert)

    def retrieve_confirmed_labels(
        self,
        only_untrained: bool = False,
        model_version: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieves confirmed human labels (CONFIRMED_FRAUD or LEGITIMATE).
        Strictly excludes UNCERTAIN records and non-REVIEWED records.
        """
        query = """
            SELECT * FROM reviewed_transactions
            WHERE ground_truth IN (?, ?)
              AND review_status = ?
              AND training_label IS NOT NULL
        """
        params: List[Any] = [
            GroundTruthLabel.CONFIRMED_FRAUD.value,
            GroundTruthLabel.LEGITIMATE.value,
            ReviewStatus.REVIEWED.value,
        ]
        if only_untrained:
            query += " AND used_in_fl_round = 0"
        if model_version is not None:
            query += " AND model_version = ?"
            params.append(model_version)

        query += " ORDER BY step ASC, review_id ASC"

        with self._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()

        results = []
        for r in rows:
            d = dict(r)
            if d.get("features_json"):
                d["features"] = json.loads(d["features_json"])
            else:
                d["features"] = None
            results.append(d)
        return results

    def export_labelled_dataframe(self, only_untrained: bool = False) -> pd.DataFrame:
        """
        Exports confirmed feedback records that have complete 39-feature dictionaries
        as a DataFrame ready for the local training dataset builder.
        Strictly excludes UNCERTAIN records.
        """
        records = self.retrieve_confirmed_labels(only_untrained=only_untrained)
        rows = []
        for rec in records:
            feats = rec.get("features")
            if not feats:
                continue
            # Ensure all 39 features exist
            if not all(f in feats for f in APP_MODEL_B_FEATURES):
                continue
            row = {f: feats[f] for f in APP_MODEL_B_FEATURES}
            row["app_fraud_label"] = int(rec["training_label"])
            row["step"] = int(rec.get("step") or 550)
            row["transaction_id"] = rec["transaction_id"]
            rows.append(row)

        if not rows:
            return pd.DataFrame(columns=APP_MODEL_B_FEATURES + ["app_fraud_label", "step", "transaction_id"])
        return pd.DataFrame(rows)

    def mark_used_in_round(self, transaction_ids: List[str], fl_round: int) -> None:
        """Marks feedback records as consumed by a given FL training round."""
        if not transaction_ids:
            return
        with self._get_conn() as conn:
            conn.executemany(
                "UPDATE reviewed_transactions SET used_in_fl_round = ? WHERE transaction_id = ?",
                [(fl_round, tid) for tid in transaction_ids],
            )
            conn.commit()

    def get_feedback_summary(self, model_version: Optional[str] = None) -> Dict[str, Any]:
        """Calculates feedback volume, confirmed counts, UNCERTAIN count, FP, and FN."""
        query = "SELECT ground_truth, error_type, model_version, used_in_fl_round FROM reviewed_transactions"
        params: List[Any] = []
        if model_version:
            query += " WHERE model_version = ?"
            params.append(model_version)

        with self._get_conn() as conn:
            rows = conn.execute(query, params).fetchall()

        total = len(rows)
        confirmed_fraud = sum(1 for r in rows if r["ground_truth"] == GroundTruthLabel.CONFIRMED_FRAUD.value)
        legitimate = sum(1 for r in rows if r["ground_truth"] == GroundTruthLabel.LEGITIMATE.value)
        uncertain = sum(1 for r in rows if r["ground_truth"] == GroundTruthLabel.UNCERTAIN.value)

        fp = sum(1 for r in rows if r["error_type"] == ErrorType.FALSE_POSITIVE.value)
        fn = sum(1 for r in rows if r["error_type"] == ErrorType.FALSE_NEGATIVE.value)
        tp = sum(1 for r in rows if r["error_type"] == ErrorType.TRUE_POSITIVE.value)
        tn = sum(1 for r in rows if r["error_type"] == ErrorType.TRUE_NEGATIVE.value)
        untrained_confirmed = sum(
            1
            for r in rows
            if r["ground_truth"] in (GroundTruthLabel.CONFIRMED_FRAUD.value, GroundTruthLabel.LEGITIMATE.value)
            and r["used_in_fl_round"] == 0
        )

        by_version: Dict[str, int] = {}
        for r in rows:
            mv = r["model_version"]
            by_version[mv] = by_version.get(mv, 0) + 1

        return {
            "site_id": self.site_id,
            "total_reviews": total,
            "confirmed_total": confirmed_fraud + legitimate,
            "confirmed_fraud": confirmed_fraud,
            "confirmed_legitimate": legitimate,
            "uncertain_excluded": uncertain,
            "untrained_confirmed_count": untrained_confirmed,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
            "true_negatives": tn,
            "reviews_by_model_version": by_version,
        }
