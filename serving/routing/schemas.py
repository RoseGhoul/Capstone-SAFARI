"""Typed Pydantic v2 contracts for SAFARI Phase 2 Bidirectional Intelligent Routing (Policy V2).

Preserves 100% backward compatibility with Stage R1 fields while adding:
  - Model-independent canonical banking feature concept inventories
  - Bidirectional metrics: Banking-Entry Coverage (R_m) + Model-Feature Sufficiency (S_m)
  - Explicit separation of frozen-booster gain_weighted_coverage vs shap_weighted_coverage (UNAVAILABLE)
  - Intra-domain absolute / relative / hybrid / baseline shortlisting modes
  - 7-gate inference eligibility report (Gates A-G)
  - 9 explicit routing assessment outcomes separating candidate selection from authorized inference
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

ROUTING_POLICY_VERSION = "SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0"
CANDIDATE_CATALOG_VERSION = "SAFARI_APP_NPA_CATALOG_v1.0"
DEFAULT_COVERAGE_THRESHOLD = 0.80
DEFAULT_BANK_ENTRY_THRESHOLD = 0.80
BANK_IDS: Tuple[str, ...] = ("client_1", "client_2", "client_3")

PROHIBITED_LABEL_KEYS = frozenset(
    {
        "FraudLabel",
        "fraud_label",
        "isFraud",
        "DefaultLabel",
        "default_label",
        "TARGET",
        "target",
        "ground_truth",
        "label",
        "app_fraud_label",
    }
)


class BankingEventType(str, Enum):
    PAYMENT_TRANSACTION = "PAYMENT_TRANSACTION"
    CREDIT_RISK_OBSERVATION = "CREDIT_RISK_OBSERVATION"
    COMPOSITE_CUSTOMER_CONTEXT = "COMPOSITE_CUSTOMER_CONTEXT"


class FeatureAvailabilityClass(str, Enum):
    DIRECT_MATCH = "DIRECT_MATCH"
    DERIVABLE_FROM_PAST_DATA = "DERIVABLE_FROM_PAST_DATA"
    SEMANTICALLY_INCOMPATIBLE = "SEMANTICALLY_INCOMPATIBLE"
    MISSING = "MISSING"
    LEAKAGE_RISK = "LEAKAGE_RISK"
    UNKNOWN = "UNKNOWN"


class ModelServiceReadiness(str, Enum):
    READY = "READY"
    INSUFFICIENT_FEATURES = "INSUFFICIENT_FEATURES"
    DOMAIN_MISMATCH = "DOMAIN_MISMATCH"
    SEMANTIC_MISMATCH = "SEMANTIC_MISMATCH"
    UNAVAILABLE = "UNAVAILABLE"
    RESTRICTED = "RESTRICTED"
    NOT_INTEGRATED = "NOT_INTEGRATED"


class RoutingOutcome(str, Enum):
    """Backward-compatible Stage R1 4-way selection summary."""

    APP_ONLY = "APP_ONLY"
    NPA_ONLY = "NPA_ONLY"
    BOTH_APP_AND_NPA = "BOTH_APP_AND_NPA"
    NEITHER = "NEITHER"


class RoutingAssessmentOutcome(str, Enum):
    """Phase 2 Policy V2 explicit routing assessment outcomes (separates selection from execution)."""

    APP_ONLY = "APP_ONLY"
    NPA_ONLY = "NPA_ONLY"
    MULTI_MODEL = "MULTI_MODEL"
    BEST_AVAILABLE_CANDIDATE = "BEST_AVAILABLE_CANDIDATE"
    NEEDS_ENRICHMENT = "NEEDS_ENRICHMENT"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    NO_RELEVANT_MODEL = "NO_RELEVANT_MODEL"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    INFERENCE_NOT_AUTHORIZED = "INFERENCE_NOT_AUTHORIZED"


class ShortlistingMode(str, Enum):
    ABSOLUTE_ENTRY_80 = "ABSOLUTE_ENTRY_80"
    RELATIVE_ENTRY_80 = "RELATIVE_ENTRY_80"
    HYBRID_ENTRY = "HYBRID_ENTRY"
    BASELINE_MODEL_COVERAGE = "BASELINE_MODEL_COVERAGE"


class ShortlistStatus(str, Enum):
    CANDIDATE = "CANDIDATE"
    BEST_AVAILABLE_CANDIDATE = "BEST_AVAILABLE_CANDIDATE"
    NOT_SHORTLISTED = "NOT_SHORTLISTED"
    NO_RELEVANT_FEATURES = "NO_RELEVANT_FEATURES"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_INTEGRATED = "NOT_INTEGRATED"


class ModelId(str, Enum):
    APP = "APP"
    NPA = "NPA"
    ATO = "ATO"
    MULE = "MULE"


def _assert_no_prohibited_labels(mapping: Optional[Dict[str, Any]], context_name: str) -> None:
    if not mapping:
        return
    leaked = sorted(k for k in mapping.keys() if k in PROHIBITED_LABEL_KEYS)
    if leaked:
        raise ValueError(
            f"Label leakage blocked in {context_name}: prohibited ground-truth keys present: {leaked}"
        )


def _assert_finite_values(mapping: Optional[Dict[str, Any]], context_name: str) -> None:
    if not mapping:
        return
    for k, v in mapping.items():
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"Non-finite float value in {context_name}.{k}: {v}")


class FeatureCompatibilityRecord(BaseModel):
    required_model_feature: str
    expected_type: str
    source_fields: str
    mapping_rule: str
    availability_classification: FeatureAvailabilityClass
    semantic_compatibility: Literal[
        "COMPATIBLE", "PARTIAL", "INCOMPATIBLE", "MISSING", "LEAKAGE_BLOCKED"
    ]
    temporal_leakage_risk: Literal[
        "NONE", "LOW_STRICT_PAST_REQUIRED", "HIGH_STATIC_SNAPSHOT", "HIGH_TARGET_LEAKAGE"
    ]
    mandatory_or_optional: Literal["mandatory", "optional"]
    eligible_for_coverage: bool
    conditional_on_dst_account: bool = False
    explanation: str


class PaymentContext(BaseModel):
    """Payment/transaction feature payload for APP domain routing (no ground-truth labels)."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: Optional[str] = None
    src_account: Optional[str] = None
    dst_account: Optional[str] = None
    channel: Optional[str] = None
    mcc_group: Optional[str] = None
    currency: str = Field(default="USD")
    raw_amount: Optional[float] = None
    session_id: Optional[str] = None
    device_id: Optional[str] = None
    cross_bank_transfer: bool = False
    dst_simulated_bank_id: Optional[str] = None
    app_features: Dict[str, Any] = Field(default_factory=dict)
    unmapped_source_features: Dict[str, Any] = Field(default_factory=dict)
    feature_provenance: Dict[str, str] = Field(default_factory=dict)
    target_domain_aligned_with_app: bool = False

    @field_validator("app_features", "unmapped_source_features")
    @classmethod
    def _validate_clean_payment_dicts(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        _assert_no_prohibited_labels(value, "payment_context")
        _assert_finite_values(value, "payment_context")
        return value


class CreditRiskContext(BaseModel):
    """Credit-risk / customer-panel payload for NPA domain routing (no ground-truth labels)."""

    model_config = ConfigDict(extra="forbid")

    observation_id: Optional[str] = None
    week: Optional[int] = None
    utilisation: Optional[float] = None
    payment_ratio: Optional[float] = None
    hard_inquiries: Optional[int] = None
    credit_score: Optional[float] = None
    currency: str = Field(default="USD")
    npa_features: Dict[str, Any] = Field(default_factory=dict)
    npa_input_mode: Literal["auto", "raw", "engineered", "encoded"] = "engineered"
    unmapped_source_features: Dict[str, Any] = Field(default_factory=dict)
    feature_provenance: Dict[str, str] = Field(default_factory=dict)
    target_domain_aligned_with_npa: bool = False

    @field_validator("npa_features", "unmapped_source_features")
    @classmethod
    def _validate_clean_credit_dicts(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        _assert_no_prohibited_labels(value, "credit_risk_context")
        _assert_finite_values(value, "credit_risk_context")
        return value


class UnifiedBankingEvent(BaseModel):
    """Unified, time-aware event entering SAFARI's intelligent router (strictly label-free)."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(..., min_length=1, max_length=128)
    source_record_id: str = Field(..., min_length=1, max_length=128)
    customer_id: Optional[str] = None
    simulated_bank_id: str = Field(default="client_1", min_length=1, max_length=64)
    event_type: BankingEventType
    event_timestamp: str = Field(..., min_length=1, max_length=64)
    source_dataset: str = Field(default="safari_banking_stream", max_length=128)
    payment_context: Optional[PaymentContext] = None
    credit_risk_context: Optional[CreditRiskContext] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata")
    @classmethod
    def _validate_clean_metadata(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        _assert_no_prohibited_labels(value, "event.metadata")
        return value


class HiddenGroundTruthReference(BaseModel):
    """Ground-truth reference stored strictly outside inference payloads for delayed verification."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    source_record_id: str
    customer_id: str
    simulated_bank_id: str
    event_type: BankingEventType
    event_timestamp: str
    partition_split: Literal["train", "validation", "test", "external_unlabeled_test"]
    app_label_name: Optional[str] = None
    app_ground_truth: Optional[int] = None
    app_label_semantic_note: Optional[str] = None
    npa_label_name: Optional[str] = None
    npa_ground_truth: Optional[int] = None
    npa_label_semantic_note: Optional[str] = None
    compatible_model_targets: List[str] = Field(default_factory=list)
    app_verification_delay_days: Optional[int] = None
    npa_verification_delay_days: Optional[int] = None
    verification_eligibility: Literal[
        "DELAYED_VERIFICATION_ELIGIBLE",
        "UNLABELED_HOLDOUT",
        "NOT_ELIGIBLE",
    ] = "DELAYED_VERIFICATION_ELIGIBLE"
    verification_schedule_note: str = ""


class FeedbackDestinationInfo(BaseModel):
    model_id: str
    simulated_bank_id: str
    bank_local_feedback_queue: str
    target_label_domain: str
    verification_cadence: str
    verification_delay_days: Optional[int] = None
    eligible_for_future_fl: bool
    fl_readiness_note: str


class GateCheckResult(BaseModel):
    passed: bool
    reason: str


class EligibilityGatesReport(BaseModel):
    """Seven-gate post-shortlisting inference eligibility report (Phase 2 Section 8)."""

    gate_a_domain: GateCheckResult
    gate_b_feature_semantics: GateCheckResult
    gate_c_mandatory_inputs: GateCheckResult
    gate_d_feature_engineering: GateCheckResult
    gate_e_missing_value_support: GateCheckResult
    gate_f_model_readiness: GateCheckResult
    gate_g_validated_reliability: GateCheckResult
    all_gates_passed: bool


class DomainRoutingSummary(BaseModel):
    """Independent risk-domain shortlisting & eligibility summary (zero cross-domain suppression)."""

    domain: str
    applicable: bool
    recognized_canonical_concepts: List[str] = Field(default_factory=list)
    total_relevant_supplied_concepts: int = 0
    excluded_identifiers: List[str] = Field(default_factory=list)
    excluded_metadata: List[str] = Field(default_factory=list)
    ignored_irrelevant_fields: List[str] = Field(default_factory=list)
    duplicate_alias_groups: Dict[str, List[str]] = Field(default_factory=dict)
    max_entry_coverage: Optional[float] = None
    relative_entry_threshold: Optional[float] = None
    shortlisted_models: List[str] = Field(default_factory=list)
    best_available_candidate: Optional[str] = None
    eligible_inference_models: List[str] = Field(default_factory=list)
    domain_status: str = "NOT_APPLICABLE"


class ModelRoutingEvaluation(BaseModel):
    # --- Backward-compatible Stage R1 fields ---
    event_id: str
    event_domain: BankingEventType
    model_id: ModelId
    deployed_model_version: Optional[str] = None
    domain_eligible: bool
    model_eligible: bool
    feature_coverage: float = Field(..., ge=0.0, le=1.0)
    compatible_feature_count: int = Field(..., ge=0)
    required_feature_count: int = Field(..., ge=0)
    coverage_threshold: float = Field(..., ge=0.0, le=1.0)
    weighted_feature_coverage: Optional[float] = None
    weighted_coverage_note: str = (
        "SHAP weighted coverage is UNAVAILABLE (no complete validated global SHAP vector). "
        "Frozen-booster gain_weighted_coverage is reported separately as an informational metric only."
    )
    mandatory_features_required: List[str] = Field(default_factory=list)
    mandatory_features_present: List[str] = Field(default_factory=list)
    mandatory_features_missing: List[str] = Field(default_factory=list)
    mandatory_feature_status: Literal["PASSED", "FAILED", "NOT_APPLICABLE"]
    missing_or_incompatible_features: List[str] = Field(default_factory=list)
    incompatible_categorical_values: Dict[str, Any] = Field(default_factory=dict)
    semantic_warnings: List[str] = Field(default_factory=list)
    routing_reason: str
    selected: bool
    model_availability: ModelServiceReadiness
    inference_authorized: bool
    inference_status_label: str
    feedback_destination: FeedbackDestinationInfo
    routing_policy_version: str = ROUTING_POLICY_VERSION

    # --- Phase 2 Policy V2 Bidirectional Routing Fields ---
    applicable_domain: str = "NONE"
    recognized_canonical_concepts: List[str] = Field(default_factory=list)
    total_relevant_supplied_concepts: int = 0
    usable_bank_concepts: List[str] = Field(default_factory=list)
    unusable_bank_concepts: List[str] = Field(default_factory=list)
    unusable_concept_reasons: Dict[str, str] = Field(default_factory=dict)
    banking_entry_coverage: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    banking_entry_coverage_status: Literal[
        "COMPUTED", "NO_RELEVANT_FEATURES", "DOMAIN_NOT_APPLICABLE", "NOT_INTEGRATED"
    ] = "DOMAIN_NOT_APPLICABLE"
    model_feature_sufficiency: float = Field(default=0.0, ge=0.0, le=1.0)
    gain_weighted_coverage: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gain_weighted_coverage_note: str = (
        "Informational normalized split-gain weight from exact frozen LightGBM booster; not SHAP and not a hard gate."
    )
    shap_weighted_coverage: Optional[float] = None
    shap_weighted_coverage_status: str = "UNAVAILABLE"
    absolute_shortlisted: bool = False
    relative_shortlisted: bool = False
    shortlist_status: ShortlistStatus = ShortlistStatus.NOT_APPLICABLE
    selected_policy_mode: ShortlistingMode = ShortlistingMode.HYBRID_ENTRY
    eligibility_gates: Optional[EligibilityGatesReport] = None
    inference_eligible: bool = False
    inference_execution_status: str = "NOT_EVALUATED"
    recommended_enrichment_fields: List[str] = Field(default_factory=list)


class RoutingDecisionResponse(BaseModel):
    # --- Backward-compatible Stage R1 fields ---
    event_id: str
    source_record_id: str
    event_domain: BankingEventType
    simulated_bank_id: str
    event_timestamp: str
    source_dataset: str
    available_feature_count: int
    routing_outcome: RoutingOutcome
    selected_models: List[str]
    authorized_inference_models: List[str]
    routing_policy_version: str = ROUTING_POLICY_VERSION
    coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD
    per_model_decisions: Dict[str, ModelRoutingEvaluation]
    abstention_reason: Optional[str] = None
    feedback_destinations: Dict[str, FeedbackDestinationInfo]

    # --- Phase 2 Policy V2 Top-Level Extensions ---
    routing_assessment: RoutingAssessmentOutcome = RoutingAssessmentOutcome.NO_RELEVANT_MODEL
    selected_policy_mode: ShortlistingMode = ShortlistingMode.HYBRID_ENTRY
    bank_entry_threshold: float = DEFAULT_BANK_ENTRY_THRESHOLD
    shortlisted_models: List[str] = Field(default_factory=list)
    best_available_candidates: List[str] = Field(default_factory=list)
    domain_assessments: Dict[str, DomainRoutingSummary] = Field(default_factory=dict)
    candidate_catalog_version: str = CANDIDATE_CATALOG_VERSION


class RoutePreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: UnifiedBankingEvent
    coverage_threshold: float = Field(default=DEFAULT_COVERAGE_THRESHOLD, gt=0.0, le=1.0)
    bank_entry_threshold: float = Field(default=DEFAULT_BANK_ENTRY_THRESHOLD, gt=0.0, le=1.0)
    shortlisting_mode: ShortlistingMode = Field(default=ShortlistingMode.HYBRID_ENTRY)


class RouteAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: UnifiedBankingEvent
    coverage_threshold: float = Field(default=DEFAULT_COVERAGE_THRESHOLD, gt=0.0, le=1.0)
    bank_entry_threshold: float = Field(default=DEFAULT_BANK_ENTRY_THRESHOLD, gt=0.0, le=1.0)
    shortlisting_mode: ShortlistingMode = Field(default=ShortlistingMode.HYBRID_ENTRY)


class ModelInferenceOutcome(BaseModel):
    model_id: str
    status: Literal[
        "PREDICTED",
        "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED",
        "ABSTAINED",
        "UNAVAILABLE",
        "NOT_INTEGRATED",
    ]
    status_label: str
    executed_real_inference: bool
    model_version: Optional[str] = None
    reason: str
    prediction: Optional[Dict[str, Any]] = None


class RouteAnalyzeResponse(BaseModel):
    routing: RoutingDecisionResponse
    predictions: Dict[str, ModelInferenceOutcome]
    audit_notice: str
    test_classification: str = "ROUTER_AND_AUTHORIZED_INFERENCE_EXECUTION"
