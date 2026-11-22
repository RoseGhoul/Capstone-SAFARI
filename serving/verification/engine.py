"""SAFARI Recovery Phase R4 — Three-Bank Delayed Verification & Original-Model Feedback Service.

Connects persisted R3 original-model predictions to three physically isolated simulated-bank
SQLite stores (`client_1`, `client_2`, `client_3`) under `serving/simulation_data/r4_feedback/`.

Strict R4 guarantees:
  - Prediction-first lifecycle: ingests ONLY already persisted R3 predictions; never generates
    new predictions to force verification and never accesses hidden labels before clock due time.
  - Privileged fail-closed verifier access (`VERIFIER_PRIVILEGED_TOKEN`).
  - Zero writes to historical `app_fl/sites_data/client_*/feedback.db`, zero FL training,
    zero model registry mutations, zero Kafka dependencies.
  - Strict bank isolation: a bank-scoped accessor for client_i cannot access client_j raw rows.
  - NPA synthetic contract fixtures stay permanently `NO_AUTHORIZED_GROUND_TRUTH` with zero
    invented labels, zero fabricated TP/TN/FP/FN, and `feedback_training_eligible = False`.
  - Read-only APP FL feedback export adapter validated against `HumanFeedbackSubmission`,
    `FeedbackDatabase.export_labelled_dataframe()`, and `align_and_validate_features()`.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from app_fl.client.validation import align_and_validate_features, validate_labels
from app_fl.common.config import APP_MODEL_B_FEATURES
from app_fl.common.schemas import GroundTruthLabel, HumanFeedbackSubmission, ReviewStatus
from serving.routing.stream_runner import (
    DEFAULT_R3_STORE_PATH,
    R3RoutingPredictionStore,
    get_r3_routing_service,
)
from serving.stream.builder import DEFAULT_STREAM_DIR, MixedEventStreamService, get_stream_service
from serving.stream.contracts import validate_app_features
from serving.stream.label_store import (
    VERIFIER_PRIVILEGED_TOKEN,
    VerifierAccessDeniedError,
    VerifierLabelStore,
)
from serving.stream.schemas import (
    BANK_IDS,
    EventDomain,
    ExperimentPartitionRole,
)

from .bank_store import BankVerificationStore
from .clock import SimulatedVerificationClock, format_utc, parse_utc
from .schemas import (
    APP_DELAY_TIMING_NOTE,
    APP_SIMULATED_VERIFICATION_DELAY_DAYS,
    BankIsolationViolationError,
    NPA_NO_GROUND_TRUTH_NOTE,
    R4_CONTRACT_VERSION,
    VerificationLifecycleStatus,
    compute_classification_outcome,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_R4_ROOT = PROJECT_ROOT / "serving" / "simulation_data" / "r4_feedback"


def _assert_verifier_token(verifier_token: Optional[str]) -> None:
    if not verifier_token or verifier_token != VERIFIER_PRIVILEGED_TOKEN:
        raise VerifierAccessDeniedError(
            "Privileged verifier authorization required for delayed ground-truth release or verified feedback access."
        )


def _compute_app_metrics(rows: List[Dict[str, Any]], *, policy: str) -> Dict[str, Any]:
    """Computes genuine APP-only classification metrics over verified rows for strict or standard threshold."""
    outcome_key = "outcome_strict" if policy == "strict" else "outcome_standard"
    th_key = "threshold_strict" if policy == "strict" else "threshold_standard"

    verified = [r for r in rows if r.get("verified_label") is not None and r.get(outcome_key) is not None]
    if not verified:
        return {
            "policy": policy,
            "verified_count": 0,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "correct": 0,
            "incorrect": 0,
            "precision": None,
            "recall": None,
            "fpr": None,
            "roc_auc": None,
            "pr_auc": None,
            "threshold": None,
        }

    tp = sum(1 for r in verified if r[outcome_key] == "TP")
    tn = sum(1 for r in verified if r[outcome_key] == "TN")
    fp = sum(1 for r in verified if r[outcome_key] == "FP")
    fn = sum(1 for r in verified if r[outcome_key] == "FN")
    y_true = [int(r["verified_label"]) for r in verified]
    y_prob = [float(r["prediction_probability"]) for r in verified]

    precision = round(tp / (tp + fp), 6) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 6) if (tp + fn) > 0 else 0.0
    fpr = round(fp / (fp + tn), 6) if (fp + tn) > 0 else 0.0
    roc_auc = round(float(roc_auc_score(y_true, y_prob)), 6) if len(set(y_true)) == 2 else None
    pr_auc = round(float(average_precision_score(y_true, y_prob)), 6) if len(set(y_true)) == 2 else None

    return {
        "policy": policy,
        "threshold": float(verified[0][th_key]),
        "verified_count": len(verified),
        "positives": sum(y_true),
        "negatives": len(y_true) - sum(y_true),
        "fraud_prevalence": round(sum(y_true) / len(y_true), 6),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "correct": tp + tn,
        "incorrect": fp + fn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


class BankScopedVerificationService:
    """Strictly bank-scoped view guaranteeing client_i cannot read/write client_j raw records."""

    def __init__(self, *, bank_id: str, store: BankVerificationStore, parent: "R4VerificationPipelineService") -> None:
        if bank_id not in BANK_IDS:
            raise ValueError(f"Unknown bank_id '{bank_id}'.")
        self.bank_id = bank_id
        self._store = store
        self._parent = parent

    def _guard_bank(self, target_bank_id: str) -> None:
        if target_bank_id != self.bank_id:
            raise BankIsolationViolationError(
                f"Bank-scoped service for '{self.bank_id}' is forbidden from accessing raw records of '{target_bank_id}'."
            )

    def get_public_summary(self, *, target_bank_id: Optional[str] = None) -> Dict[str, Any]:
        self._guard_bank(target_bank_id or self.bank_id)
        return self._store.get_public_summary()

    def list_app_events_label_free(self, *, target_bank_id: Optional[str] = None) -> List[Dict[str, Any]]:
        self._guard_bank(target_bank_id or self.bank_id)
        return self._store.list_app_events(include_labels=False)

    def list_verified_app_results(
        self,
        *,
        verifier_token: str,
        target_bank_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        self._guard_bank(target_bank_id or self.bank_id)
        _assert_verifier_token(verifier_token)
        return [
            r
            for r in self._store.list_app_events(include_labels=True)
            if r.get("verified_label") is not None
        ]

    def list_npa_events(self, *, target_bank_id: Optional[str] = None) -> List[Dict[str, Any]]:
        self._guard_bank(target_bank_id or self.bank_id)
        return self._store.list_npa_events()

    def export_readonly_app_fl_feedback(
        self,
        *,
        verifier_token: str,
        target_bank_id: Optional[str] = None,
    ) -> Tuple[List[HumanFeedbackSubmission], pd.DataFrame, Dict[str, Any]]:
        self._guard_bank(target_bank_id or self.bank_id)
        return self._parent.export_readonly_app_fl_feedback(self.bank_id, verifier_token=verifier_token)


class R4VerificationPipelineService:
    """Orchestrates three-bank prediction ingestion, simulated clock advancement, privileged delayed verification,
    classification outcome computation, and read-only APP FL feedback export readiness.
    """

    def __init__(
        self,
        *,
        r4_root: Path = DEFAULT_R4_ROOT,
        stream_service: Optional[MixedEventStreamService] = None,
        r3_store: Optional[R3RoutingPredictionStore] = None,
        verifier_db_path: Optional[Path] = None,
        app_delay_days: int = APP_SIMULATED_VERIFICATION_DELAY_DAYS,
    ) -> None:
        self.r4_root = Path(r4_root)
        self.r4_root.mkdir(parents=True, exist_ok=True)
        self._stream_service = stream_service
        self._r3_store = r3_store
        self._verifier_db_path = Path(verifier_db_path) if verifier_db_path else None
        self.app_delay_days = int(app_delay_days)

        self.clock = SimulatedVerificationClock(self.r4_root / "simulation_clock.json")
        self.bank_stores: Dict[str, BankVerificationStore] = {
            bank_id: BankVerificationStore(
                bank_id=bank_id,
                db_path=self.r4_root / bank_id / "bank_verification_feedback.db",
            )
            for bank_id in BANK_IDS
        }

    def _get_stream(self) -> MixedEventStreamService:
        return self._stream_service if self._stream_service is not None else get_stream_service()

    def _get_r3_store(self) -> R3RoutingPredictionStore:
        if self._r3_store is not None:
            return self._r3_store
        return get_r3_routing_service().store

    def _get_verifier_store(self) -> VerifierLabelStore:
        db_path = self._verifier_db_path if self._verifier_db_path is not None else self._get_stream().verifier_db_path
        return VerifierLabelStore(db_path)

    def get_bank_service(self, bank_id: str) -> BankScopedVerificationService:
        if bank_id not in self.bank_stores:
            raise ValueError(f"Unknown bank_id '{bank_id}'. Expected one of {BANK_IDS}.")
        return BankScopedVerificationService(bank_id=bank_id, store=self.bank_stores[bank_id], parent=self)

    def ingest_r3_predictions(self, *, bank_id: Optional[str] = None) -> Dict[str, Any]:
        """Prediction-first ingestion: reads already-persisted R3 predictions + label-free R2.1 feature vectors
        and creates bank-local pending verification records (APP) or NO_AUTHORIZED_GROUND_TRUTH history (NPA).

        NEVER accesses VerifierLabelStore and NEVER generates new predictions.
        Idempotent across retries.
        """
        if bank_id is not None and bank_id not in BANK_IDS:
            raise ValueError(f"Unknown bank_id '{bank_id}'. Expected one of {BANK_IDS}.")

        stream = self._get_stream()
        stream.ensure_loaded()
        r3_store = self._get_r3_store()
        all_r3 = r3_store.list_all_records()

        target_banks = [bank_id] if bank_id else list(BANK_IDS)
        clock_iso = self.clock.current_time_iso()

        counts = {
            "app_newly_recorded_pending": 0,
            "app_newly_recorded_ineligible": 0,
            "app_idempotent_skipped": 0,
            "npa_newly_recorded_no_gt": 0,
            "npa_idempotent_skipped": 0,
            "abstained_skipped": 0,
            "per_bank": {b: {"app_new": 0, "npa_new": 0, "skipped": 0} for b in target_banks},
        }

        for r3_rec in all_r3:
            b_id = str(r3_rec["simulated_bank_id"])
            if b_id not in target_banks:
                continue

            ev = stream.get_event(str(r3_rec["event_id"]))
            if ev is None:
                continue

            # APP executed prediction path (strictly requires already persisted genuine R3 inference)
            if r3_rec["executed_model_family"] == "APP" and r3_rec["executed_real_inference"]:
                pred_prob = float(r3_rec["prediction_probability"])
                th_prov = dict(r3_rec.get("threshold_provenance") or {})
                th_strict = float(th_prov.get("strict_01_fpr") or r3_rec.get("operating_threshold") or 0.998786)
                th_standard = float(th_prov.get("standard_10_fpr") or 0.001162)
                pred_strict = 1 if pred_prob >= th_strict else 0
                pred_standard = 1 if pred_prob >= th_standard else 0

                pred_dt = parse_utc(ev.simulated_arrival_time)
                due_iso = format_utc(pred_dt + timedelta(days=self.app_delay_days))

                # Determine eligibility for delayed verification vs immediate TRAINING_INELIGIBLE
                is_genuine_feedback_candidate = (
                    r3_rec["execution_scope"] == "GENUINE_APP_TEST_ORIGIN_INFERENCE"
                    and ev.experiment_partition_role == ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE
                    and not ev.data_provenance.is_synthetic_fixture
                    and not ev.data_provenance.is_negative_control
                    and isinstance(ev.original_event_time_or_step, int)
                    and ev.original_event_time_or_step > 650
                )
                post_status = (
                    VerificationLifecycleStatus.AWAITING_VERIFICATION
                    if is_genuine_feedback_candidate
                    else VerificationLifecycleStatus.TRAINING_INELIGIBLE
                )
                inelig_reason = (
                    None
                    if is_genuine_feedback_candidate
                    else f"Excluded from delayed verification/FL feedback (scope={r3_rec['execution_scope']}, role={ev.experiment_partition_role.value})."
                )

                app_payload = {
                    "event_id": ev.event_id,
                    "model_version": str(r3_rec["executed_model_version"]),
                    "model_id": "APP_MODEL_B_ABLATED",
                    "source_record_reference": ev.source_record_reference,
                    "simulated_bank_id": b_id,
                    "stream_id": str(r3_rec["stream_id"]),
                    "sequence_index": int(ev.sequence_index),
                    "original_event_time_or_step": int(ev.original_event_time_or_step)
                    if isinstance(ev.original_event_time_or_step, int)
                    else 0,
                    "original_partition_role": ev.original_partition_role.value,
                    "experiment_partition_role": ev.experiment_partition_role.value,
                    "historical_exposure_status": ev.historical_exposure_status,
                    "routing_record_id": str(r3_rec["record_id"]),
                    "routing_policy_version": str(r3_rec["routing_policy_version"]),
                    "routing_outcome": str(r3_rec["routing_outcome"]),
                    "routing_assessment": str(r3_rec["routing_assessment"]),
                    "feature_schema_version": ev.feature_schema_version,
                    "features": dict(ev.features),
                    "prediction_probability": pred_prob,
                    "predicted_class_strict": pred_strict,
                    "predicted_class_standard": pred_standard,
                    "threshold_strict": th_strict,
                    "threshold_standard": th_standard,
                    "threshold_provenance": th_prov,
                    "risk_level": str(r3_rec.get("risk_level") or ""),
                    "decision_label": str(r3_rec.get("decision_label") or ""),
                    "simulated_prediction_time_utc": ev.simulated_arrival_time,
                    "scheduled_verification_due_utc": due_iso,
                    "verification_delay_days": self.app_delay_days,
                    "timing_semantics_note": APP_DELAY_TIMING_NOTE,
                    "data_provenance": ev.data_provenance.model_dump(),
                }
                inserted = self.bank_stores[b_id].record_app_prediction_idempotent(
                    app_payload,
                    simulated_clock_utc=clock_iso,
                    initial_post_record_status=post_status,
                    ineligibility_reason=inelig_reason,
                )
                if inserted:
                    counts["per_bank"][b_id]["app_new"] += 1
                    if post_status == VerificationLifecycleStatus.AWAITING_VERIFICATION:
                        counts["app_newly_recorded_pending"] += 1
                    else:
                        counts["app_newly_recorded_ineligible"] += 1
                else:
                    counts["app_idempotent_skipped"] += 1
                    counts["per_bank"][b_id]["skipped"] += 1

            # NPA event history path (synthetic contract fixtures / unauthorized NPA -> NO_AUTHORIZED_GROUND_TRUTH)
            elif ev.event_domain == EventDomain.CREDIT_RISK_APPLICATION and not ev.data_provenance.is_negative_control:
                npa_payload = {
                    "event_id": ev.event_id,
                    "model_version": str(r3_rec.get("executed_model_version") or r3_rec["active_npa_version"]),
                    "model_id": "NPA_REF_LGBM_50",
                    "source_record_reference": ev.source_record_reference,
                    "simulated_bank_id": b_id,
                    "stream_id": str(r3_rec["stream_id"]),
                    "sequence_index": int(ev.sequence_index),
                    "original_partition_role": ev.original_partition_role.value,
                    "experiment_partition_role": ev.experiment_partition_role.value,
                    "historical_exposure_status": ev.historical_exposure_status,
                    "routing_record_id": str(r3_rec["record_id"]),
                    "routing_policy_version": str(r3_rec["routing_policy_version"]),
                    "routing_outcome": str(r3_rec["routing_outcome"]),
                    "routing_assessment": str(r3_rec["routing_assessment"]),
                    "feature_schema_version": ev.feature_schema_version,
                    "features": dict(ev.features),
                    "execution_scope": str(r3_rec["execution_scope"]),
                    "executed_real_inference": bool(r3_rec["executed_real_inference"]),
                    "prediction_score": r3_rec.get("prediction_probability"),
                    "predicted_class": r3_rec.get("predicted_class"),
                    "operating_threshold": r3_rec.get("operating_threshold"),
                    "risk_band": r3_rec.get("risk_level"),
                    "npa_three_state": dict(r3_rec.get("npa_three_state") or {}),
                    "simulated_prediction_time_utc": ev.simulated_arrival_time,
                    "timing_semantics_note": NPA_NO_GROUND_TRUTH_NOTE,
                    "data_provenance": ev.data_provenance.model_dump(),
                }
                inserted = self.bank_stores[b_id].record_npa_event_idempotent(
                    npa_payload,
                    simulated_clock_utc=clock_iso,
                )
                if inserted:
                    counts["npa_newly_recorded_no_gt"] += 1
                    counts["per_bank"][b_id]["npa_new"] += 1
                else:
                    counts["npa_idempotent_skipped"] += 1
                    counts["per_bank"][b_id]["skipped"] += 1
            else:
                counts["abstained_skipped"] += 1

        return {
            "contract_version": R4_CONTRACT_VERSION,
            "simulated_clock_utc": clock_iso,
            "labels_accessed": False,
            **counts,
        }

    def advance_clock_and_refresh_due(
        self,
        *,
        days: int = 0,
        hours: int = 0,
        minutes: int = 0,
        target_time_utc: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Deterministically advances the simulated clock and transitions due APP records to VERIFICATION_DUE.

        NPA synthetic contract fixtures remain permanently NO_AUTHORIZED_GROUND_TRUTH regardless of clock advance.
        """
        if target_time_utc is not None:
            clock_state = self.clock.advance_to(target_time_utc, note=note)
        else:
            clock_state = self.clock.advance_by(days=days, hours=hours, minutes=minutes, note=note)

        cur_iso = str(clock_state["current_time_utc"])
        due_by_bank: Dict[str, int] = {}
        for b_id, store in self.bank_stores.items():
            due_by_bank[b_id] = store.mark_due_app_events(current_clock_utc=cur_iso)

        return {
            "contract_version": R4_CONTRACT_VERSION,
            "current_time_utc": cur_iso,
            "advancement_count": clock_state["advancement_count"],
            "newly_marked_due_by_bank": due_by_bank,
            "total_newly_marked_due": sum(due_by_bank.values()),
            "npa_fixtures_verified": 0,
            "npa_note": NPA_NO_GROUND_TRUTH_NOTE,
            "labels_accessed": False,
        }

    def verify_due_events(
        self,
        *,
        verifier_token: str,
        bank_id: Optional[str] = None,
        fail_before_commit_hook: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Privileged delayed verification: releases original APP labels ONLY for VERIFICATION_DUE events.

        Enforces:
          - Fail-closed VERIFIER_PRIVILEGED_TOKEN check.
          - Zero early release for AWAITING_VERIFICATION events.
          - Zero verification or fake labels for NPA synthetic fixtures.
          - Atomic commit per event with rollback on failure.
          - Strict idempotency on replays.
        """
        _assert_verifier_token(verifier_token)
        if bank_id is not None and bank_id not in BANK_IDS:
            raise ValueError(f"Unknown bank_id '{bank_id}'. Expected one of {BANK_IDS}.")

        verifier_store = self._get_verifier_store()
        clock_iso = self.clock.current_time_iso()
        target_banks = [bank_id] if bank_id else list(BANK_IDS)

        verified_count = 0
        eligible_count = 0
        ineligible_count = 0
        per_bank_verified: Dict[str, int] = {b: 0 for b in target_banks}

        for b_id in target_banks:
            store = self.bank_stores[b_id]
            due_rows = store.list_due_app_events()
            for row in due_rows:
                lbl_rec = verifier_store.get_label_by_source_ref(
                    row["source_record_reference"],
                    access_token=verifier_token,
                )
                if lbl_rec is None:
                    # Missing ground truth -> fail safely without marking verified!
                    raise LookupError(
                        f"Ground-truth label unavailable for due APP event '{row['event_id']}' "
                        f"(source_ref={row['source_record_reference']})."
                    )

                y_true = int(lbl_rec.ground_truth_label)
                out_strict = compute_classification_outcome(
                    predicted_class=int(row["predicted_class_strict"]),
                    verified_label=y_true,
                )
                out_standard = compute_classification_outcome(
                    predicted_class=int(row["predicted_class_standard"]),
                    verified_label=y_true,
                )

                # Validate full 39-feature contract + disjoint partition eligibility before marking FEEDBACK_CANDIDATE
                val_status, val_errs = validate_app_features(row["features"])
                is_valid_role = (
                    row["experiment_partition_role"] == ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE.value
                    and int(row["original_event_time_or_step"]) > 650
                    and not row["data_provenance"].get("is_synthetic_fixture", False)
                    and not row["data_provenance"].get("is_negative_control", False)
                )
                eligible = (val_status == "VALID_COMPLETE") and is_valid_role
                inelig_reason = None if eligible else (
                    f"Feature contract or partition eligibility failed: status={val_status}, errs={val_errs}"
                )

                hook_fn = (
                    (lambda eid=row["event_id"]: fail_before_commit_hook(eid))
                    if fail_before_commit_hook is not None
                    else None
                )
                committed = store.finalize_app_verification_atomic(
                    event_id=row["event_id"],
                    model_version=row["model_version"],
                    verified_label=y_true,
                    verified_target_name=lbl_rec.target_name,
                    verified_aux_components=dict(lbl_rec.aux_target_components),
                    verification_provenance=lbl_rec.verification_provenance,
                    outcome_strict=out_strict,
                    outcome_standard=out_standard,
                    eligible_for_feedback=eligible,
                    ineligibility_reason=inelig_reason,
                    simulated_clock_utc=clock_iso,
                    fail_before_commit_hook=hook_fn,
                )
                if committed:
                    verified_count += 1
                    per_bank_verified[b_id] += 1
                    if eligible:
                        eligible_count += 1
                    else:
                        ineligible_count += 1

        return {
            "contract_version": R4_CONTRACT_VERSION,
            "simulated_clock_utc": clock_iso,
            "newly_verified_app_events": verified_count,
            "newly_marked_feedback_candidates": eligible_count,
            "newly_marked_ineligible": ineligible_count,
            "per_bank_newly_verified": per_bank_verified,
            "npa_verified_events": 0,
            "npa_status": "NO_AUTHORIZED_GROUND_TRUTH",
            "fl_training_triggered": False,
        }

    def get_public_summary(self) -> Dict[str, Any]:
        """Strictly label-free summary across all 3 banks (zero class/outcome counts or raw labels!)."""
        banks = {b: self.bank_stores[b].get_public_summary() for b in BANK_IDS}
        return {
            "contract_version": R4_CONTRACT_VERSION,
            "labels_exposed": False,
            "simulated_clock": self.clock.get_state(),
            "totals": {
                "app_total_events": sum(b["APP"]["total_events"] for b in banks.values()),
                "app_pending_verification": sum(b["APP"]["pending_verification"] for b in banks.values()),
                "app_verification_due": sum(b["APP"]["verification_due"] for b in banks.values()),
                "app_verified_events": sum(b["APP"]["verified_events"] for b in banks.values()),
                "app_eligible_feedback_rows": sum(b["APP"]["eligible_feedback_rows"] for b in banks.values()),
                "app_ineligible_rows": sum(b["APP"]["ineligible_rows"] for b in banks.values()),
                "app_consumed_feedback_rows": sum(b["APP"]["consumed_feedback_rows"] for b in banks.values()),
                "npa_total_events": sum(b["NPA"]["total_events"] for b in banks.values()),
                "npa_verified_events": 0,
                "npa_eligible_feedback_rows": 0,
            },
            "banks": banks,
            "historical_app_fl_dbs_modified": False,
            "fl_training_executed": False,
            "kafka_required": False,
        }

    def get_privileged_verification_report(
        self,
        *,
        verifier_token: str,
        bank_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Privileged report of genuine APP TP/TN/FP/FN outcomes, precision/recall/FPR, and selection-bias disclosures.

        Requires VERIFIER_PRIVILEGED_TOKEN. Never mixes APP and NPA metrics.
        """
        _assert_verifier_token(verifier_token)
        target_banks = [bank_id] if bank_id else list(BANK_IDS)
        if bank_id is not None and bank_id not in BANK_IDS:
            raise ValueError(f"Unknown bank_id '{bank_id}'.")

        all_app_rows: List[Dict[str, Any]] = []
        per_bank_metrics: Dict[str, Any] = {}
        for b_id in target_banks:
            rows = self.bank_stores[b_id].list_app_events(include_labels=True)
            pub = self.bank_stores[b_id].get_public_summary()
            all_app_rows.extend(rows)
            per_bank_metrics[b_id] = {
                "operational_counts": pub["APP"],
                "strict_01_fpr": _compute_app_metrics(rows, policy="strict"),
                "standard_10_fpr": _compute_app_metrics(rows, policy="standard"),
                "npa_status": "NO_AUTHORIZED_GROUND_TRUTH",
                "npa_events_preserved": pub["NPA"]["total_events"],
            }

        return {
            "contract_version": R4_CONTRACT_VERSION,
            "access_scope": "PRIVILEGED_VERIFIER_ONLY",
            "simulated_clock_utc": self.clock.current_time_iso(),
            "APP_overall_strict_01_fpr": _compute_app_metrics(all_app_rows, policy="strict"),
            "APP_overall_standard_10_fpr": _compute_app_metrics(all_app_rows, policy="standard"),
            "per_bank": per_bank_metrics,
            "NPA": {
                "status": "NO_AUTHORIZED_GROUND_TRUTH",
                "verified_events": 0,
                "eligible_feedback_rows": 0,
                "metrics": None,
                "reason": NPA_NO_GROUND_TRUTH_NOTE,
            },
            "cross_task_combined_metrics": "FORBIDDEN_SEPARATE_TASK_SEMANTICS",
            "scientific_honesty_disclosures": [
                "APP verification delay (7 days) is an illustrative simulated delay, not an observed PaySim confirmation delay.",
                "The 180 PaySim APP test-origin records (step 651..688) come from historically inspected global_test.pkl "
                "and were stratified offline with enriched fraud prevalence (37/180 = 20.56% vs 380/17,407 = 2.18% natural rate). "
                "Do not treat this sample as representative production prevalence or a fresh blind holdout.",
                "R3 already executed a privileged retrospective audit; R4 enforces the operational label-release boundary "
                "without claiming these labels were never inspected during development.",
            ],
        }

    def export_readonly_app_fl_feedback(
        self,
        bank_id: str,
        *,
        verifier_token: str,
    ) -> Tuple[List[HumanFeedbackSubmission], pd.DataFrame, Dict[str, Any]]:
        """Read-only adapter converting one bank's eligible APP FEEDBACK_CANDIDATE records into the exact
        `app_fl/client/feedback_loader.py` (`HumanFeedbackSubmission` & `export_labelled_dataframe`) contract.

        Strictly READ-ONLY:
          - Never writes into `app_fl/sites_data/client_*/feedback.db`.
          - Never marks records CONSUMED_BY_FL.
          - Retains BOTH correct (TP/TN) and incorrect (FP/FN) verified predictions.
          - Strictly rejects any reserved validation/evaluation or NPA records.
        """
        _assert_verifier_token(verifier_token)
        if bank_id not in BANK_IDS:
            raise ValueError(f"Unknown bank_id '{bank_id}'.")

        rows = self.bank_stores[bank_id].list_app_events(include_labels=True)
        eligible_rows = [
            r
            for r in rows
            if r["lifecycle_status"] == VerificationLifecycleStatus.FEEDBACK_CANDIDATE.value
            and r["feedback_training_eligible"] is True
            and r["verified_label"] is not None
            and r["fl_consumption_status"] == "NOT_CONSUMED"
        ]

        submissions: List[HumanFeedbackSubmission] = []
        df_rows: List[Dict[str, Any]] = []

        for r in eligible_rows:
            # Guard: zero reserved validation/evaluation or baseline/tuning rows may ever enter FL feedback export!
            if r["experiment_partition_role"] != ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE.value:
                raise RuntimeError(
                    f"Partition guard triggered: forbidden role '{r['experiment_partition_role']}' in FL feedback export."
                )
            if int(r["original_event_time_or_step"]) <= 650:
                raise RuntimeError(
                    f"Partition guard triggered: step {r['original_event_time_or_step']} <= 650 in FL feedback export."
                )

            feats = dict(r["features"])
            val_status, val_errs = validate_app_features(feats)
            if val_status != "VALID_COMPLETE":
                raise ValueError(f"Feedback record '{r['event_id']}' failed 39-feature check: {val_errs}")

            gt_enum = (
                GroundTruthLabel.CONFIRMED_FRAUD
                if int(r["verified_label"]) == 1
                else GroundTruthLabel.LEGITIMATE
            )
            sub = HumanFeedbackSubmission(
                transaction_id=str(r["event_id"]),
                model_name=str(r["model_id"]),
                model_version=str(r["model_version"]),
                prediction=int(r["predicted_class_strict"]),
                fraud_probability=float(r["prediction_probability"]),
                risk_level=str(r["risk_level"]),
                review_status=ReviewStatus.REVIEWED,
                ground_truth=gt_enum,
                fraud_type="APP",
                reviewer_id="SAFARI_R4_DELAYED_VERIFIER",
                review_timestamp=str(r["verified_at_utc"]),
                reviewer_notes=(
                    f"source_ref={r['source_record_reference']}; "
                    f"exp_role={r['experiment_partition_role']}; "
                    f"hist_exposure={r['historical_exposure_status']}"
                ),
                step=int(r["original_event_time_or_step"]),
                features=feats,
            )
            submissions.append(sub)

            df_row = {f: feats[f] for f in APP_MODEL_B_FEATURES}
            df_row["app_fraud_label"] = int(sub.training_label)
            df_row["step"] = int(r["original_event_time_or_step"])
            df_row["transaction_id"] = str(r["event_id"])
            df_rows.append(df_row)

        if df_rows:
            df_export = pd.DataFrame(df_rows)
            # Validate exact compatibility with app_fl.client.validation!
            X_aligned = align_and_validate_features(df_export)
            y_valid = validate_labels(df_export["app_fraud_label"])
            loader_compatible = (len(X_aligned) == len(df_export)) and (len(y_valid) == len(df_export))
        else:
            df_export = pd.DataFrame(columns=APP_MODEL_B_FEATURES + ["app_fraud_label", "step", "transaction_id"])
            loader_compatible = True

        outcome_counts = {
            "TP": sum(1 for r in eligible_rows if r["outcome_strict"] == "TP"),
            "TN": sum(1 for r in eligible_rows if r["outcome_strict"] == "TN"),
            "FP": sum(1 for r in eligible_rows if r["outcome_strict"] == "FP"),
            "FN": sum(1 for r in eligible_rows if r["outcome_strict"] == "FN"),
        }
        metadata = {
            "bank_id": bank_id,
            "readonly_export": True,
            "historical_feedback_db_modified": False,
            "marked_consumed_by_fl": False,
            "eligible_export_rows": len(submissions),
            "feature_count": len(APP_MODEL_B_FEATURES),
            "app_fl_validation_passed": loader_compatible,
            "retains_both_correct_and_incorrect": (outcome_counts["TP"] + outcome_counts["TN"] > 0),
            "outcome_breakdown_strict": outcome_counts,
            "npa_rows_included": 0,
            "reserved_val_or_eval_rows_included": 0,
        }
        return submissions, df_export, metadata


_r4_service: Optional[R4VerificationPipelineService] = None


def configure_r4_verification_service(service: R4VerificationPipelineService) -> None:
    global _r4_service
    _r4_service = service


def get_r4_verification_service() -> R4VerificationPipelineService:
    global _r4_service
    if _r4_service is None:
        _r4_service = R4VerificationPipelineService()
    return _r4_service
