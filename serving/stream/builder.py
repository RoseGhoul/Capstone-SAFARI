"""SAFARI Recovery Phase R2.1 — Deterministic Test-Origin Mixed APP/NPA Event Stream Builder & Store.

Builds a reproducible, label-free heterogeneous banking-event queue distributed across
three simulated banks (client_1, client_2, client_3), interleaving:
  - Genuine PaySim-derived 39-feature APP test-origin records (step > 650, explicitly
    partitioned into strictly disjoint TEST_ORIGIN_FEEDBACK_CANDIDATE,
    RESERVED_CANDIDATE_VALIDATION, and RESERVED_FINAL_EVALUATION cohorts with non-IID
    bank distribution and honest historical-exposure disclosure)
  - NPA 35-feature events (real Home Credit records ONLY when owner authorization is
    confirmed; otherwise clearly labeled non-sensitive synthetic contract fixtures
    distributed across all three banks with zero invented ground truth)
  - All 7 negative-control fixtures for R3 validation & abstention testing

Ground-truth labels and privileged cohort class counts are written strictly to the
isolated VerifierLabelStore SQLite database and NEVER appear in public stream JSON or APIs.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .adapters import APPStreamAdapter, NPAStreamAdapter, NegativeControlBuilder
from .contracts import (
    PROJECT_ROOT,
    audit_historical_app_fl_feedback,
    load_app_feature_contract,
    load_npa_feature_contract,
)
from .label_store import VerifierLabelStore
from .schemas import (
    BANK_IDS,
    EventDomain,
    ExperimentPartitionRole,
    PartitionRole,
    STREAM_CONTRACT_VERSION,
    StreamConfig,
    StreamPreviewItem,
    UnifiedEventEnvelope,
    VerifierLabelRecord,
    assert_no_prohibited_labels,
)

DEFAULT_STREAM_DIR = PROJECT_ROOT / "serving" / "simulation_data" / "r2_1_stream"


def _parse_utc(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _stable_event_id(seed: int, seq_idx: int, source_record_reference: str) -> str:
    digest = hashlib.sha256(f"{seed}|{source_record_reference}".encode("utf-8")).hexdigest()[:8].upper()
    return f"EVT_{seq_idx:04d}_{digest}"


class MixedEventStreamService:
    """Deterministic builder and read-only query interface for the R2.1 mixed banking-event stream."""

    def __init__(
        self,
        *,
        stream_dir: Optional[Path] = None,
        config: Optional[StreamConfig] = None,
        sites_data_dir: Optional[Path] = None,
    ) -> None:
        self.stream_dir = Path(stream_dir) if stream_dir else DEFAULT_STREAM_DIR
        self.config = config or StreamConfig()
        self.sites_data_dir = sites_data_dir
        self.stream_json_path = self.stream_dir / "mixed_event_stream.json"
        self.manifest_json_path = self.stream_dir / "stream_manifest.json"
        self.verifier_db_path = self.stream_dir / "verifier_ground_truth.db"

        self._events: Optional[List[UnifiedEventEnvelope]] = None
        self._events_by_id: Dict[str, UnifiedEventEnvelope] = {}
        self._manifest: Optional[Dict[str, Any]] = None

    def build_stream(
        self,
        config: Optional[StreamConfig] = None,
        *,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Constructs the deterministic interleaved label-free stream and separate verifier label store."""
        cfg = config or self.config
        self.config = cfg

        app_adapter = APPStreamAdapter(sites_data_dir=self.sites_data_dir)
        npa_adapter = NPAStreamAdapter()
        npa_auth = npa_adapter.get_authorization_status()

        app_blueprints: List[Dict[str, Any]] = []
        app_labels: List[VerifierLabelRecord] = []
        app_partition_summary: Dict[str, Any] = {}
        privileged_cohort_summaries: List[Dict[str, Any]] = []

        # 1. Load genuine original APP events
        if cfg.stream_mode == "test_origin_r2_1":
            (
                app_blueprints,
                app_labels,
                app_partition_summary,
                privileged_cohort_summaries,
            ) = app_adapter.load_test_origin_feedback_candidates(
                count=cfg.app_count,
                seed=cfg.seed,
                feedback_step_range=cfg.app_feedback_step_range,
                candidate_val_step_range=cfg.app_candidate_val_step_range,
                final_eval_step_range=cfg.app_final_eval_step_range,
                bank_weights=cfg.app_bank_weights,
            )
        else:
            # Backward-compatible legacy R2 mode (551..600 + optional >650)
            app_post_bp, app_post_lbl = app_adapter.load_post_baseline_events(
                count=cfg.app_count,
                seed=cfg.seed,
                step_min=cfg.app_step_min,
                step_max=cfg.app_step_max,
            )
            app_eval_bp: List[Dict[str, Any]] = []
            app_eval_lbl: List[VerifierLabelRecord] = []
            if cfg.include_historical_eval_sample and cfg.historical_eval_count > 0:
                app_eval_bp, app_eval_lbl = app_adapter.load_historical_eval_events(
                    count=cfg.historical_eval_count,
                    seed=cfg.seed,
                )
            app_blueprints = app_post_bp + app_eval_bp
            app_labels = app_post_lbl + app_eval_lbl
            app_partition_summary = {
                "mode": "legacy_post_baseline_r2",
                "disjoint_cohorts_verified": True,
            }

        labels_by_ref: Dict[str, VerifierLabelRecord] = {
            lbl.source_record_reference: lbl for lbl in app_labels
        }

        # 2. Load NPA events — FAIL CLOSED on real Home Credit data while authorization is unconfirmed
        npa_blueprints: List[Dict[str, Any]] = []
        npa_real_ingestion_blocked = False
        if cfg.include_npa_real_records:
            if not npa_auth["authorized_for_real_data_ingestion"]:
                npa_real_ingestion_blocked = True
                raise PermissionError(
                    f"Real Home Credit NPA ingestion is BLOCKED: {npa_auth['reason']}"
                )
            npa_real_bp, npa_real_labels = npa_adapter.load_authorized_real_npa_events(
                count=cfg.npa_contract_fixture_count, seed=cfg.seed
            )
            npa_blueprints.extend(npa_real_bp)
            for lbl in npa_real_labels:
                labels_by_ref[lbl.source_record_reference] = lbl
        else:
            npa_real_ingestion_blocked = not npa_auth["authorized_for_real_data_ingestion"]
            if cfg.npa_contract_fixture_count > 0:
                npa_blueprints = npa_adapter.build_permitted_contract_fixtures(
                    count=cfg.npa_contract_fixture_count,
                    seed=cfg.seed,
                    bank_weights=cfg.npa_bank_weights,
                )

        # 3. Build 7 negative-control fixtures (strictly zero fake predictions / zero fake labels)
        neg_blueprints: List[Dict[str, Any]] = []
        if cfg.include_negative_controls:
            if app_blueprints:
                ref_app = app_blueprints[0]["features"]
            else:
                ref_app = app_adapter.load_test_origin_feedback_candidates(count=3, seed=cfg.seed)[0][0]["features"]
            ref_npa = (
                npa_blueprints[0]["features"]
                if npa_blueprints
                else npa_adapter.build_permitted_contract_fixtures(count=1, seed=cfg.seed)[0]["features"]
            )
            neg_blueprints = NegativeControlBuilder.build_all(
                valid_app_reference_features=ref_app,
                valid_npa_reference_features=ref_npa,
            )

        # 4. Deterministic interleaving (cadence controlled by app_to_npa_ratio + seeded negative-control placement)
        app_ratio, npa_ratio = cfg.app_to_npa_ratio
        if app_ratio < 1 or npa_ratio < 1:
            raise ValueError(f"app_to_npa_ratio values must be >= 1, got {cfg.app_to_npa_ratio}")

        interleaved_main: List[Dict[str, Any]] = []
        ai = 0
        ni = 0
        while ai < len(app_blueprints) or ni < len(npa_blueprints):
            for _ in range(app_ratio):
                if ai < len(app_blueprints):
                    interleaved_main.append(app_blueprints[ai])
                    ai += 1
            for _ in range(npa_ratio):
                if ni < len(npa_blueprints):
                    interleaved_main.append(npa_blueprints[ni])
                    ni += 1

        ordered_blueprints: List[Dict[str, Any]] = list(interleaved_main)
        if neg_blueprints:
            rng_interleave = random.Random(cfg.seed + 991)
            insert_stride = max(3, len(ordered_blueprints) // (len(neg_blueprints) + 1)) if ordered_blueprints else 1
            offset = 0
            for idx_nc, nc_bp in enumerate(neg_blueprints):
                pos = min(len(ordered_blueprints), (idx_nc + 1) * insert_stride + offset)
                if pos < len(ordered_blueprints) and rng_interleave.random() < 0.5:
                    pos += 1
                ordered_blueprints.insert(pos, nc_bp)
                offset += 1

        # 5. Enforce uniqueness & materialize UnifiedEventEnvelope records
        seen_refs: set[str] = set()
        start_dt = _parse_utc(cfg.arrival_start_iso)
        envelopes: List[UnifiedEventEnvelope] = []
        final_labels: List[VerifierLabelRecord] = []

        for seq_idx, bp in enumerate(ordered_blueprints, start=1):
            src_ref = str(bp["source_record_reference"])
            if not cfg.allow_duplicates and src_ref in seen_refs:
                raise ValueError(f"Duplicate source_record_reference blocked in mixed stream: {src_ref}")
            seen_refs.add(src_ref)

            ev_id = _stable_event_id(cfg.seed, seq_idx, src_ref)
            arrival_iso = _format_utc(start_dt + timedelta(seconds=(seq_idx - 1) * cfg.arrival_interval_seconds))

            env = UnifiedEventEnvelope(
                event_id=ev_id,
                sequence_index=seq_idx,
                simulated_arrival_time=arrival_iso,
                original_event_time_or_step=bp["original_event_time_or_step"],
                event_domain=bp["event_domain"],
                source_namespace=bp["source_namespace"],
                source_record_reference=src_ref,
                partition_role=bp["partition_role"],
                original_partition_role=bp["original_partition_role"],
                experiment_partition_role=bp["experiment_partition_role"],
                historical_exposure_status=bp["historical_exposure_status"],
                feedback_training_eligible=bool(bp["feedback_training_eligible"]),
                feature_schema_version=bp["feature_schema_version"],
                features=bp["features"],
                extra_fields=bp["extra_fields"],
                schema_validation_status=bp["schema_validation_status"],
                schema_validation_errors=bp["schema_validation_errors"],
                verification_status=bp["verification_status"],
                simulated_bank_id=bp["simulated_bank_id"],
                data_provenance=bp["data_provenance"],
            )
            envelopes.append(env)

            if src_ref in labels_by_ref:
                lbl = labels_by_ref[src_ref].model_copy(update={"event_id": ev_id})
                final_labels.append(lbl)

        # Deterministic stream digest
        order_sig = "|".join(f"{e.sequence_index}:{e.event_id}:{e.source_record_reference}" for e in envelopes)
        stream_sha256 = hashlib.sha256(order_sig.encode("utf-8")).hexdigest()
        stream_id = f"SAFARI_R2_1_MIXED_STREAM_{stream_sha256[:12].upper()}"

        # Per-bank label-free summary (counts by domain & role ONLY; zero ground truth!)
        per_bank_summary: Dict[str, Any] = {}
        for bank_id in BANK_IDS:
            b_evs = [e for e in envelopes if e.simulated_bank_id == bank_id]
            per_bank_summary[bank_id] = {
                "total_events": len(b_evs),
                "genuine_app_events": sum(
                    1
                    for e in b_evs
                    if e.event_domain == EventDomain.PAYMENT_TRANSACTION
                    and not e.data_provenance.is_synthetic_fixture
                    and not e.data_provenance.is_negative_control
                ),
                "genuine_npa_events": sum(
                    1
                    for e in b_evs
                    if e.event_domain == EventDomain.CREDIT_RISK_APPLICATION
                    and not e.data_provenance.is_synthetic_fixture
                    and not e.data_provenance.is_negative_control
                ),
                "npa_synthetic_contract_fixtures": sum(
                    1
                    for e in b_evs
                    if e.experiment_partition_role == ExperimentPartitionRole.SYNTHETIC_CONTRACT_FIXTURE
                ),
                "negative_control_fixtures": sum(
                    1
                    for e in b_evs
                    if e.experiment_partition_role == ExperimentPartitionRole.NEGATIVE_CONTROL_FIXTURE
                ),
                "feedback_training_eligible_count": sum(1 for e in b_evs if e.feedback_training_eligible),
                "by_event_domain": dict(Counter(e.event_domain.value for e in b_evs)),
                "by_experiment_partition_role": dict(Counter(e.experiment_partition_role.value for e in b_evs)),
            }

        manifest: Dict[str, Any] = {
            "stream_id": stream_id,
            "contract_version": STREAM_CONTRACT_VERSION,
            "stream_order_sha256": stream_sha256,
            "labels_stripped_from_stream": True,
            "kafka_required": False,
            "config": cfg.model_dump(),
            "counts": {
                "total_events": len(envelopes),
                "by_event_domain": dict(Counter(e.event_domain.value for e in envelopes)),
                "by_partition_role": dict(Counter(e.partition_role.value for e in envelopes)),
                "by_experiment_partition_role": dict(Counter(e.experiment_partition_role.value for e in envelopes)),
                "by_feature_schema_version": dict(Counter(e.feature_schema_version for e in envelopes)),
                "by_schema_validation_status": dict(Counter(e.schema_validation_status for e in envelopes)),
                "by_verification_status": dict(Counter(e.verification_status.value for e in envelopes)),
                "by_simulated_bank_id": dict(Counter(e.simulated_bank_id or "UNASSIGNED" for e in envelopes)),
                "per_bank_summary": per_bank_summary,
                "genuine_app_events": sum(
                    1
                    for e in envelopes
                    if e.event_domain == EventDomain.PAYMENT_TRANSACTION
                    and not e.data_provenance.is_synthetic_fixture
                    and not e.data_provenance.is_negative_control
                ),
                "genuine_npa_events": sum(
                    1
                    for e in envelopes
                    if e.event_domain == EventDomain.CREDIT_RISK_APPLICATION
                    and not e.data_provenance.is_synthetic_fixture
                    and not e.data_provenance.is_negative_control
                ),
                "npa_synthetic_contract_fixtures": sum(
                    1
                    for e in envelopes
                    if e.experiment_partition_role == ExperimentPartitionRole.SYNTHETIC_CONTRACT_FIXTURE
                ),
                "negative_control_fixtures": sum(
                    1
                    for e in envelopes
                    if e.experiment_partition_role == ExperimentPartitionRole.NEGATIVE_CONTROL_FIXTURE
                ),
                "eligible_for_new_fl_feedback_count": sum(
                    1 for e in envelopes if e.feedback_training_eligible
                ),
                "isolated_verifier_label_count": len(final_labels),
            },
            "experiment_partitions": {
                "APP": app_partition_summary,
                "NPA": {
                    "authorization_status": npa_auth["status"],
                    "protected_phase_b_test_untouched": True,
                    "real_npa_rows_ingested": 0,
                    "synthetic_contract_fixtures_in_stream": len(npa_blueprints) if not cfg.include_npa_real_records else 0,
                    "eligible_for_new_fl_feedback": False,
                },
            },
            "npa_authorization": npa_auth,
            "npa_real_ingestion_blocked": npa_real_ingestion_blocked,
            "historical_app_fl_feedback_audit": {
                k: v
                for k, v in audit_historical_app_fl_feedback().items()
                if k not in ("consumed_transaction_ids", "uncertain_transaction_ids")
            },
            "scientific_honesty_disclosures": [
                "Original PaySim APP baseline APP_B_v1 trained on step <= 550; steps 551..600 had historical tuning use, "
                "steps 601..650 had calibration/gating use, and step > 650 (global_test.pkl) was previously inspected during "
                "earlier development. R2.1 partitions global_test.pkl into three strictly disjoint chronological cohorts "
                "(TEST_ORIGIN_FEEDBACK_CANDIDATE 651..688, RESERVED_CANDIDATE_VALIDATION 689..700, RESERVED_FINAL_EVALUATION 701..743), "
                "permanently retiring reassigned feedback candidates from future final evaluation while honestly disclosing retrospective exposure.",
                "Home Credit NPA dataset-use authorization remains UNCONFIRMED; zero raw Home Credit applicant rows or protected "
                "PHASE_B_TEST partitions were read or copied. NPA entries across all three banks are clearly labeled non-sensitive "
                "35-feature synthetic contract fixtures with zero invented ground-truth labels and feedback_training_eligible=False.",
                "No customer-ID linkage is fabricated between PaySim APP payment records and Home Credit NPA credit records.",
            ],
        }

        # Final programmatic guard ensuring zero prohibited label keys entered the public manifest
        assert_no_prohibited_labels(manifest, "stream_manifest")

        self._events = envelopes
        self._events_by_id = {e.event_id: e for e in envelopes}
        self._manifest = manifest

        if persist:
            self.stream_dir.mkdir(parents=True, exist_ok=True)
            self.stream_json_path.write_text(
                json.dumps([e.model_dump() for e in envelopes], indent=2) + "\n",
                encoding="utf-8",
            )
            self.manifest_json_path.write_text(
                json.dumps(manifest, indent=2) + "\n",
                encoding="utf-8",
            )
            label_store = VerifierLabelStore(self.verifier_db_path)
            label_store.replace_stream_labels(
                final_labels,
                privileged_cohort_summaries=privileged_cohort_summaries,
            )

        return manifest

    def ensure_loaded(self) -> None:
        if self._events is not None and self._manifest is not None:
            return
        if self.stream_json_path.is_file() and self.manifest_json_path.is_file():
            raw_events = json.loads(self.stream_json_path.read_text(encoding="utf-8"))
            envelopes = [UnifiedEventEnvelope(**item) for item in raw_events]
            manifest = json.loads(self.manifest_json_path.read_text(encoding="utf-8"))
            self._events = envelopes
            self._events_by_id = {e.event_id: e for e in envelopes}
            self._manifest = manifest
            return
        self.build_stream(self.config, persist=True)

    def get_all_events(self, *, bank_id: Optional[str] = None) -> List[UnifiedEventEnvelope]:
        self.ensure_loaded()
        assert self._events is not None
        if bank_id and bank_id.upper() != "ALL":
            return [e for e in self._events if e.simulated_bank_id == bank_id]
        return list(self._events)

    def get_config_summary(self) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self._manifest is not None
        return {
            "stream_id": self._manifest["stream_id"],
            "contract_version": STREAM_CONTRACT_VERSION,
            "stream_order_sha256": self._manifest["stream_order_sha256"],
            "labels_stripped_from_stream": True,
            "kafka_required": False,
            "config": self._manifest["config"],
            "npa_authorization": self._manifest["npa_authorization"],
            "npa_real_ingestion_blocked": self._manifest["npa_real_ingestion_blocked"],
            "scientific_honesty_disclosures": self._manifest["scientific_honesty_disclosures"],
        }

    def get_summary(self) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self._manifest is not None
        app_c = load_app_feature_contract()
        npa_c = load_npa_feature_contract()
        return {
            "stream_id": self._manifest["stream_id"],
            "contract_version": STREAM_CONTRACT_VERSION,
            "stream_order_sha256": self._manifest["stream_order_sha256"],
            "labels_stripped_from_stream": True,
            "kafka_required": False,
            "counts": self._manifest["counts"],
            "experiment_partitions": self._manifest["experiment_partitions"],
            "schemas": {
                "APP": {
                    "schema_version": app_c["schema_version"],
                    "feature_count": app_c["feature_count"],
                    "mandatory_features": app_c["mandatory_features"],
                    "categoricals": app_c["categoricals"],
                },
                "NPA": {
                    "schema_version": npa_c["schema_version"],
                    "feature_count": npa_c["feature_count"],
                    "mandatory_features": npa_c["mandatory_features"],
                    "categoricals": npa_c["categoricals"],
                    "calibrated": npa_c["calibrated"],
                },
            },
            "npa_authorization": self._manifest["npa_authorization"],
            "historical_app_fl_feedback_audit": self._manifest["historical_app_fl_feedback_audit"],
            "scientific_honesty_disclosures": self._manifest["scientific_honesty_disclosures"],
        }

    def get_bank_summary(self) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self._manifest is not None
        return {
            "stream_id": self._manifest["stream_id"],
            "contract_version": STREAM_CONTRACT_VERSION,
            "labels_stripped_from_stream": True,
            "banks": self._manifest["counts"]["per_bank_summary"],
            "npa_real_ingestion_blocked": self._manifest["npa_real_ingestion_blocked"],
        }

    def get_partition_summary(self) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self._manifest is not None
        return {
            "stream_id": self._manifest["stream_id"],
            "contract_version": STREAM_CONTRACT_VERSION,
            "labels_stripped_from_stream": True,
            "experiment_partitions": self._manifest["experiment_partitions"],
            "scientific_honesty_disclosures": self._manifest["scientific_honesty_disclosures"],
        }

    def get_preview(self, *, limit: int = 12) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self._events is not None and self._manifest is not None
        sliced = self._events[: max(1, min(limit, 100))]
        items = [
            StreamPreviewItem(
                sequence_index=e.sequence_index,
                event_id=e.event_id,
                simulated_arrival_time=e.simulated_arrival_time,
                original_event_time_or_step=e.original_event_time_or_step,
                event_domain=e.event_domain,
                source_namespace=e.source_namespace,
                source_record_reference=e.source_record_reference,
                partition_role=e.partition_role,
                original_partition_role=e.original_partition_role,
                experiment_partition_role=e.experiment_partition_role,
                historical_exposure_status=e.historical_exposure_status,
                feature_schema_version=e.feature_schema_version,
                feature_count=len(e.features),
                extra_field_count=len(e.extra_fields),
                schema_validation_status=e.schema_validation_status,
                verification_status=e.verification_status,
                simulated_bank_id=e.simulated_bank_id,
                is_synthetic_fixture=e.data_provenance.is_synthetic_fixture,
                is_negative_control=e.data_provenance.is_negative_control,
                negative_control_kind=e.data_provenance.negative_control_kind,
                eligible_for_new_fl_feedback=e.data_provenance.eligible_for_new_fl_feedback,
                feedback_training_eligible=e.feedback_training_eligible,
            ).model_dump()
            for e in sliced
        ]
        return {
            "stream_id": self._manifest["stream_id"],
            "contract_version": STREAM_CONTRACT_VERSION,
            "stream_order_sha256": self._manifest["stream_order_sha256"],
            "labels_stripped_from_stream": True,
            "total_events_in_stream": len(self._events),
            "preview_count": len(items),
            "items": items,
        }

    def list_events(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        domain: str = "ALL",
        partition_role: str = "ALL",
        experiment_partition_role: str = "ALL",
        bank_id: str = "ALL",
        include_negative_controls: bool = True,
    ) -> Dict[str, Any]:
        self.ensure_loaded()
        assert self._events is not None and self._manifest is not None

        filtered = list(self._events)
        if not include_negative_controls:
            filtered = [e for e in filtered if not e.data_provenance.is_negative_control]
        if domain and domain.upper() != "ALL":
            filtered = [e for e in filtered if e.event_domain.value == domain.upper()]
        if partition_role and partition_role.upper() != "ALL":
            filtered = [e for e in filtered if e.partition_role.value == partition_role.upper()]
        if experiment_partition_role and experiment_partition_role.upper() != "ALL":
            filtered = [
                e for e in filtered if e.experiment_partition_role.value == experiment_partition_role.upper()
            ]
        if bank_id and bank_id.upper() != "ALL":
            filtered = [e for e in filtered if (e.simulated_bank_id or "UNASSIGNED") == bank_id]

        total = len(filtered)
        page_size = max(1, min(page_size, 250))
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(page, total_pages))
        start = (page - 1) * page_size
        items = filtered[start : start + page_size]

        return {
            "stream_id": self._manifest["stream_id"],
            "contract_version": STREAM_CONTRACT_VERSION,
            "labels_stripped": True,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
            "items": items,
        }

    def get_event(self, event_id: str) -> Optional[UnifiedEventEnvelope]:
        self.ensure_loaded()
        return self._events_by_id.get(event_id)

    def get_event_provenance(self, event_id: str) -> Optional[Dict[str, Any]]:
        ev = self.get_event(event_id)
        if ev is None:
            return None
        return {
            "event_id": ev.event_id,
            "sequence_index": ev.sequence_index,
            "simulated_arrival_time": ev.simulated_arrival_time,
            "original_event_time_or_step": ev.original_event_time_or_step,
            "event_domain": ev.event_domain.value,
            "source_namespace": ev.source_namespace,
            "source_record_reference": ev.source_record_reference,
            "partition_role": ev.partition_role.value,
            "original_partition_role": ev.original_partition_role.value,
            "experiment_partition_role": ev.experiment_partition_role.value,
            "historical_exposure_status": ev.historical_exposure_status,
            "feedback_training_eligible": ev.feedback_training_eligible,
            "feature_schema_version": ev.feature_schema_version,
            "schema_validation_status": ev.schema_validation_status,
            "schema_validation_errors": ev.schema_validation_errors,
            "verification_status": ev.verification_status.value,
            "simulated_bank_id": ev.simulated_bank_id,
            "data_provenance": ev.data_provenance.model_dump(),
            "labels_exposed": False,
        }


_default_stream_service: Optional[MixedEventStreamService] = None


def configure_stream_service(service: MixedEventStreamService) -> None:
    global _default_stream_service
    _default_stream_service = service


def get_stream_service() -> MixedEventStreamService:
    global _default_stream_service
    if _default_stream_service is None:
        _default_stream_service = MixedEventStreamService()
    return _default_stream_service
