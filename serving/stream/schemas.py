"""SAFARI Recovery Phase R2.1 — Typed Contracts for the Test-Origin Mixed APP/NPA Banking Event Stream.

Defines the transport-level UnifiedEventEnvelope without merging or distorting the
independent 39-feature APP contract or 35-feature NPA contract. Strictly prohibits
ground-truth labels or verification outcomes inside any stream event payload.

R2.1 introduces explicit, non-overlapping experiment partition roles separating:
  - TEST_ORIGIN_FEEDBACK_CANDIDATE (incoming bank events outside baseline training)
  - RESERVED_CANDIDATE_VALIDATION  (disjoint calibration/validation holdout for future FL)
  - RESERVED_FINAL_EVALUATION      (disjoint retrospective evaluation holdout)
  - HISTORICAL_EXPOSURE_ONLY       (baseline training, tuning, or prior consumed FL rows)
  - SYNTHETIC_CONTRACT_FIXTURE     (non-sensitive NPA contract fixtures while real NPA is blocked)
  - NEGATIVE_CONTROL_FIXTURE       (validation & abstention controls)
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

APP_FEATURE_SCHEMA_VERSION = "app_39_ablated_v1"
NPA_FEATURE_SCHEMA_VERSION = "npa_35_v1"
STREAM_CONTRACT_VERSION = "safari-mixed-stream-r2.1-v1"

BANK_IDS: Tuple[str, ...] = ("client_1", "client_2", "client_3")

# All ground-truth label keys, derived target flags, and verification outcomes
# strictly forbidden from appearing inside any label-free stream event payload.
PROHIBITED_STREAM_LABEL_KEYS = frozenset(
    {
        "app_fraud_label",
        "isFraud",
        "app_fraud_suspected",
        "app_fraud_risk_score",
        "scam_type",
        "fraud_category",
        "TARGET",
        "target",
        "FraudLabel",
        "fraud_label",
        "DefaultLabel",
        "default_label",
        "ground_truth",
        "ground_truth_label",
        "observed_label",
        "training_label",
        "label",
        "verification_outcome",
        "classification_outcome",
        "error_type",
        "true_label",
        "actual_label",
        "verified_label",
        "analyst_label",
        "positives",
        "negatives",
        "fraud_rate",
    }
)


class EventDomain(str, Enum):
    PAYMENT_TRANSACTION = "PAYMENT_TRANSACTION"
    CREDIT_RISK_APPLICATION = "CREDIT_RISK_APPLICATION"
    UNSUPPORTED_DOMAIN = "UNSUPPORTED_DOMAIN"


class PartitionRole(str, Enum):
    """Original dataset split & prior-exposure classification (never mislabels historical splits)."""

    BASELINE_TRAINING_HISTORY = "BASELINE_TRAINING_HISTORY"
    HISTORICALLY_CONSUMED_FL_FEEDBACK = "HISTORICALLY_CONSUMED_FL_FEEDBACK"
    PREVIOUSLY_USED_TUNING_CALIBRATION = "PREVIOUSLY_USED_TUNING_CALIBRATION"
    PREVIOUSLY_INSPECTED_EVALUATION = "PREVIOUSLY_INSPECTED_EVALUATION"
    RESERVED_FEEDBACK_ELIGIBLE = "RESERVED_FEEDBACK_ELIGIBLE"
    RESERVED_EVALUATION_ELIGIBLE = "RESERVED_EVALUATION_ELIGIBLE"
    SYNTHETIC_CONTRACT_FIXTURE = "SYNTHETIC_CONTRACT_FIXTURE"
    NEGATIVE_CONTROL_FIXTURE = "NEGATIVE_CONTROL_FIXTURE"


class ExperimentPartitionRole(str, Enum):
    """R2.1 mutually exclusive experiment roles preventing train/feedback/eval overlap."""

    TEST_ORIGIN_FEEDBACK_CANDIDATE = "TEST_ORIGIN_FEEDBACK_CANDIDATE"
    RESERVED_CANDIDATE_VALIDATION = "RESERVED_CANDIDATE_VALIDATION"
    RESERVED_FINAL_EVALUATION = "RESERVED_FINAL_EVALUATION"
    HISTORICAL_EXPOSURE_ONLY = "HISTORICAL_EXPOSURE_ONLY"
    SYNTHETIC_CONTRACT_FIXTURE = "SYNTHETIC_CONTRACT_FIXTURE"
    NEGATIVE_CONTROL_FIXTURE = "NEGATIVE_CONTROL_FIXTURE"


HistoricalExposureStatus = Literal[
    "RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST",
    "RETROSPECTIVE_GLOBAL_TEST_RESERVED",
    "BASELINE_OR_TUNING_EXPOSED",
    "HISTORICALLY_CONSUMED_FL_ROUND",
    "SYNTHETIC_NO_REAL_DATA",
    "NEGATIVE_CONTROL_SYNTHETIC",
]


class VerificationStatus(str, Enum):
    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    UNAVAILABLE_UNAUTHORIZED_SOURCE = "UNAVAILABLE_UNAUTHORIZED_SOURCE"
    NOT_APPLICABLE_CONTRACT_FIXTURE = "NOT_APPLICABLE_CONTRACT_FIXTURE"
    NOT_APPLICABLE_NEGATIVE_CONTROL = "NOT_APPLICABLE_NEGATIVE_CONTROL"


SchemaValidationStatus = Literal[
    "VALID_COMPLETE",
    "INCOMPLETE_MISSING_MANDATORY",
    "INVALID_CATEGORICAL",
    "UNSUPPORTED_DOMAIN",
    "UNKNOWN_SCHEMA",
    "MALFORMED",
]


def assert_no_prohibited_labels(obj: Any, context: str) -> None:
    """Recursively blocks any ground-truth label or outcome keys inside stream payloads."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in PROHIBITED_STREAM_LABEL_KEYS:
                raise ValueError(
                    f"Label isolation violation in {context}: prohibited key '{k}' is not allowed in stream events."
                )
            assert_no_prohibited_labels(v, f"{context}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_prohibited_labels(item, f"{context}[{idx}]")


def assert_finite_numerics(mapping: Dict[str, Any], context: str) -> None:
    for k, v in mapping.items():
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"Non-finite float in {context}.{k}: {v!r}")


class DataProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    source_file: str
    authorization_status: Literal[
        "AUTHORIZED_ACADEMIC_SYNTHETIC",
        "AUTHORIZED_OWNER_APPROVED",
        "BLOCKED_PENDING_OWNER_AUTHORIZATION",
        "PERMITTED_NON_SENSITIVE_CONTRACT_FIXTURE",
    ]
    original_split_name: str
    original_partition_role: PartitionRole = PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION
    experiment_partition_role: ExperimentPartitionRole = ExperimentPartitionRole.HISTORICAL_EXPOSURE_ONLY
    historical_exposure_status: HistoricalExposureStatus = "RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST"
    prior_evaluation_role_retired: bool = False
    prior_exposure_note: str
    permitted_future_use: List[str] = Field(default_factory=list)
    eligible_for_new_fl_feedback: bool = False
    is_synthetic_fixture: bool = False
    is_negative_control: bool = False
    negative_control_kind: Optional[str] = None


class UnifiedEventEnvelope(BaseModel):
    """Common transport & routing envelope preserving independent APP (39) and NPA (35) contracts.

    Strictly label-free: ground truth lives exclusively in VerifierLabelStore.
    """

    model_config = ConfigDict(extra="forbid")

    contract_version: str = STREAM_CONTRACT_VERSION
    event_id: str = Field(..., min_length=1, max_length=128)
    sequence_index: int = Field(..., ge=1)
    simulated_arrival_time: str = Field(..., min_length=1, max_length=64)
    original_event_time_or_step: Optional[Union[int, str]] = None
    event_domain: EventDomain
    source_namespace: str = Field(..., min_length=1, max_length=128)
    source_record_reference: str = Field(..., min_length=1, max_length=256)
    partition_role: PartitionRole
    original_partition_role: PartitionRole
    experiment_partition_role: ExperimentPartitionRole
    historical_exposure_status: HistoricalExposureStatus
    feedback_training_eligible: bool = False
    feature_schema_version: str = Field(..., min_length=1, max_length=64)
    features: Dict[str, Any] = Field(default_factory=dict)
    extra_fields: Dict[str, Any] = Field(default_factory=dict)
    schema_validation_status: SchemaValidationStatus = "VALID_COMPLETE"
    schema_validation_errors: List[str] = Field(default_factory=list)
    verification_status: VerificationStatus = VerificationStatus.PENDING_VERIFICATION
    simulated_bank_id: Optional[str] = None
    data_provenance: DataProvenance

    @field_validator("features", "extra_fields")
    @classmethod
    def _enforce_label_isolation_and_finiteness(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        assert_no_prohibited_labels(value, "UnifiedEventEnvelope")
        assert_finite_numerics(value, "UnifiedEventEnvelope")
        return value

    @field_validator("data_provenance")
    @classmethod
    def _enforce_provenance_isolation(cls, value: DataProvenance) -> DataProvenance:
        assert_no_prohibited_labels(value.model_dump(), "UnifiedEventEnvelope.data_provenance")
        return value


class VerifierLabelRecord(BaseModel):
    """Privileged ground-truth record stored strictly outside public stream APIs."""

    model_config = ConfigDict(extra="forbid")

    source_record_reference: str = Field(..., min_length=1, max_length=256)
    event_id: str = Field(..., min_length=1, max_length=128)
    model_family: Literal["APP", "NPA"]
    target_name: str
    target_semantics: str
    ground_truth_label: int = Field(..., ge=0, le=1)
    aux_target_components: Dict[str, int] = Field(default_factory=dict)
    original_event_time_or_step: Optional[Union[int, str]] = None
    partition_role: PartitionRole
    original_partition_role: PartitionRole = PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION
    experiment_partition_role: ExperimentPartitionRole = ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE
    historical_exposure_status: HistoricalExposureStatus = "RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST"
    simulated_bank_id: Optional[str] = None
    eligible_for_new_fl_feedback: bool = False
    verification_provenance: str


class StreamConfig(BaseModel):
    """Configurable deterministic stream parameters (no hardcoded record counts)."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    stream_mode: Literal["test_origin_r2_1", "legacy_post_baseline_r2"] = "test_origin_r2_1"
    app_count: int = Field(default=180, ge=0, le=5000)
    # R2.1 strictly disjoint chronological test-origin step boundaries within global_test.pkl (651..743)
    app_feedback_step_range: Tuple[int, int] = (651, 688)
    app_candidate_val_step_range: Tuple[int, int] = (689, 700)
    app_final_eval_step_range: Tuple[int, int] = (701, 743)
    # Non-IID bank distribution weights across (client_1, client_2, client_3)
    app_bank_weights: Tuple[float, float, float] = (0.45, 0.30, 0.25)
    npa_bank_weights: Tuple[float, float, float] = (0.20, 0.27, 0.53)
    # Legacy R2 compatibility knobs (only used when stream_mode="legacy_post_baseline_r2")
    app_step_min: int = Field(default=551, ge=1, le=743)
    app_step_max: int = Field(default=600, ge=1, le=743)
    include_historical_eval_sample: bool = False
    historical_eval_count: int = Field(default=0, ge=0, le=500)
    # NPA source controls (real Home Credit ingestion stays fail-closed until authorized)
    include_npa_real_records: bool = False
    npa_contract_fixture_count: int = Field(default=45, ge=0, le=500)
    include_negative_controls: bool = True
    app_to_npa_ratio: Tuple[int, int] = (3, 1)
    allow_duplicates: bool = False
    arrival_start_iso: str = "2026-11-01T09:00:00Z"
    arrival_interval_seconds: int = Field(default=45, ge=1, le=86400)


class StreamPreviewItem(BaseModel):
    sequence_index: int
    event_id: str
    simulated_arrival_time: str
    original_event_time_or_step: Optional[Union[int, str]]
    event_domain: EventDomain
    source_namespace: str
    source_record_reference: str
    partition_role: PartitionRole
    original_partition_role: PartitionRole
    experiment_partition_role: ExperimentPartitionRole
    historical_exposure_status: HistoricalExposureStatus
    feature_schema_version: str
    feature_count: int
    extra_field_count: int
    schema_validation_status: SchemaValidationStatus
    verification_status: VerificationStatus
    simulated_bank_id: Optional[str]
    is_synthetic_fixture: bool
    is_negative_control: bool
    negative_control_kind: Optional[str] = None
    eligible_for_new_fl_feedback: bool
    feedback_training_eligible: bool


class PaginatedStreamEventsResponse(BaseModel):
    stream_id: str
    contract_version: str = STREAM_CONTRACT_VERSION
    labels_stripped: bool = True
    page: int
    page_size: int
    total: int
    total_pages: int
    items: List[UnifiedEventEnvelope]
