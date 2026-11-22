"""
SAFARI Stage D1-B — Versioned Unified SOC Event, Prediction, Alert, Case,
Model Health, and Workbench Pydantic Contracts.

Strict Design Rules:
- APP fraud probabilities and NPA credit-risk scores are strictly separate domains
  and are NEVER averaged or blended into a fake combined probability.
- Every synthetic demonstration entity carries demo_mode=True and explicit provenance.
- No Home Credit applicant records, protected NPA partitions, PHASE_B_TEST data,
  governance signing keys, or protected DP ledgers may be exposed through these contracts.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


SOC_CONTRACT_VERSION = "safari-soc-v1"


class EventDomain(str, Enum):
    APP_TRANSACTION = "APP_TRANSACTION"
    NPA_APPLICATION = "NPA_APPLICATION"
    ATO_SESSION = "ATO_SESSION"
    MULE_NETWORK = "MULE_NETWORK"
    SYSTEM_EVENT = "SYSTEM_EVENT"


class AlertStatus(str, Enum):
    NEW = "NEW"
    INVESTIGATING = "INVESTIGATING"
    ESCALATED = "ESCALATED"
    RESOLVED = "RESOLVED"
    FALSE_POSITIVE = "FALSE_POSITIVE"


class AlertSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFORMATIONAL = "INFORMATIONAL"


class EvaluationStatus(str, Enum):
    EVALUATED = "EVALUATED"
    SYNTHETIC_DEMO = "SYNTHETIC_DEMO"
    PENDING_INTEGRATION = "PENDING_INTEGRATION"
    SERVICE_DEGRADED = "SERVICE_DEGRADED"
    ERROR = "ERROR"


class ModelPrediction(BaseModel):
    """Domain-separated model prediction output (never cross-domain averaged)."""

    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    model_version: str
    provenance: str
    prediction_type: str = Field(
        ...,
        description=(
            "Explicit domain prediction type, e.g. 'APP_FRAUD_PROBABILITY', "
            "'NPA_CREDIT_RISK_SYNTHETIC_SCORE', 'ATO_PREVIEW_UNINTEGRATED', "
            "'MULE_PREVIEW_UNINTEGRATED', or 'SYSTEM_HEALTH_CHECK'."
        ),
    )
    raw_model_score: Optional[float] = None
    score_semantics: str
    calibrated: bool = False
    threshold: Optional[float] = None
    threshold_source: str
    prediction_status: str
    explainability_status: str = Field(
        ...,
        description=(
            "Honest explainability label, e.g. 'RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP', "
            "'SYNTHETIC_DEMO_DRIVERS_NOT_SHAP', or 'UNAVAILABLE'."
        ),
    )
    decision: Optional[str] = None
    operating_band: Optional[str] = None
    risk_drivers: List[str] = Field(default_factory=list)


class SOCEvent(BaseModel):
    """Unified versioned SOC event record."""

    model_config = ConfigDict(protected_namespaces=())

    contract_version: str = SOC_CONTRACT_VERSION
    event_id: str
    event_type: EventDomain
    timestamp: str
    source: str
    bank_id: Optional[str] = None
    model_id: str
    model_version: str
    model_provenance: str
    demo_mode: bool = True
    evaluation_status: EvaluationStatus
    prediction: ModelPrediction
    scenario_key: Optional[str] = None
    summary: str = ""
    payload_preview: Dict[str, Any] = Field(default_factory=dict)
    created_at: str
    source_namespace: str = "soc_demo"
    source_event_id: Optional[str] = None
    replay_run_id: Optional[str] = None
    archived: bool = False


class SOCAlert(BaseModel):
    """SOC alert with explicit severity policy, idempotency key, and incident linkage."""

    model_config = ConfigDict(protected_namespaces=())

    contract_version: str = SOC_CONTRACT_VERSION
    alert_id: str
    event_id: str
    source_model: str
    timestamp: str
    severity: AlertSeverity
    reason: str
    policy_id: str = "DEMO_SEVERITY_POLICY_v1"
    policy_label: str = "DEMONSTRATION_POLICY"
    model_score: Optional[float] = None
    score_semantics: str = ""
    status: AlertStatus = AlertStatus.NEW
    assigned_analyst: Optional[str] = None
    bank_id: Optional[str] = None
    demo_mode: bool = True
    updated_at: str
    source_namespace: str = "soc_demo"
    source_event_id: Optional[str] = None
    model_version: str = ""
    dedup_key: Optional[str] = None
    incident_id: Optional[str] = None
    incident_key: Optional[str] = None
    verification_state: str = "MODEL_FLAGGED"
    occurrence_count: int = 1
    archived: bool = False


class CaseNote(BaseModel):
    note_id: str
    case_id: str
    author: str
    content: str
    created_at: str


class StatusHistoryEntry(BaseModel):
    history_id: str
    entity_type: Literal["ALERT", "CASE"]
    entity_id: str
    from_status: Optional[str] = None
    to_status: str
    changed_by: str
    reason: Optional[str] = None
    changed_at: str


class InvestigationCase(BaseModel):
    contract_version: str = SOC_CONTRACT_VERSION
    case_id: str
    alert_id: str
    incident_id: Optional[str] = None
    status: AlertStatus
    assigned_to: Optional[str] = None
    created_at: str
    updated_at: str
    notes: List[CaseNote] = Field(default_factory=list)
    disposition: Optional[str] = None
    status_history: List[StatusHistoryEntry] = Field(default_factory=list)
    related_alert_count: int = 1
    related_alert_ids: List[str] = Field(default_factory=list)
    source_model: Optional[str] = None
    severity: Optional[AlertSeverity] = None
    bank_id: Optional[str] = None


class SOCIncidentSummary(BaseModel):
    """Grouped operational incident linking related alerts without deleting underlying events."""

    model_config = ConfigDict(protected_namespaces=())

    incident_id: str
    incident_key: str
    primary_alert_id: str
    source_model: str
    model_version: str = ""
    bank_id: Optional[str] = None
    policy_id: str
    highest_severity: AlertSeverity
    status: AlertStatus
    verification_state: str = "MODEL_FLAGGED"
    reason: str
    latest_score: Optional[float] = None
    decision_threshold: Optional[float] = None
    occurrence_count: int
    first_seen: str
    last_seen: str
    case_id: Optional[str] = None
    case_status: Optional[AlertStatus] = None
    alert_ids: List[str] = Field(default_factory=list)
    underlying_alerts: List[SOCAlert] = Field(default_factory=list)


class PaginatedIncidentsResponse(BaseModel):
    items: List[SOCIncidentSummary]
    total: int
    total_underlying_alerts: int
    page: int
    page_size: int
    total_pages: int


class AlertDetailResponse(BaseModel):
    alert: SOCAlert
    event: SOCEvent
    related_case: Optional[InvestigationCase] = None
    timeline: List[Dict[str, Any]] = Field(default_factory=list)
    detection_policy: Dict[str, Any] = Field(default_factory=dict)
    incident: Optional[SOCIncidentSummary] = None
    related_alerts: List[SOCAlert] = Field(default_factory=list)


class CaseDetailResponse(BaseModel):
    case: InvestigationCase
    alert: Optional[SOCAlert] = None
    event: Optional[SOCEvent] = None
    related_alerts: List[SOCAlert] = Field(default_factory=list)
    related_events: List[SOCEvent] = Field(default_factory=list)


class UpdateAlertRequest(BaseModel):
    status: Optional[AlertStatus] = None
    assigned_analyst: Optional[str] = Field(default=None, max_length=120)
    reason: Optional[str] = Field(default=None, max_length=500)
    changed_by: str = Field(default="soc_analyst", min_length=1, max_length=120)


class CreateCaseRequest(BaseModel):
    alert_id: str = Field(..., min_length=1, max_length=120)
    assigned_to: Optional[str] = Field(default="analyst_tier1", max_length=120)
    initial_note: Optional[str] = Field(default=None, max_length=2000)
    created_by: str = Field(default="analyst_tier1", min_length=1, max_length=120)


class UpdateCaseRequest(BaseModel):
    status: Optional[AlertStatus] = None
    assigned_to: Optional[str] = Field(default=None, max_length=120)
    disposition: Optional[str] = Field(default=None, max_length=500)
    reason: Optional[str] = Field(default=None, max_length=500)
    changed_by: str = Field(default="soc_analyst", min_length=1, max_length=120)


class AddNoteRequest(BaseModel):
    author: str = Field(default="soc_analyst", min_length=1, max_length=120)
    content: str = Field(..., min_length=1, max_length=4000)


class AnalystFeedbackRequest(BaseModel):
    event_id: str = Field(..., min_length=1, max_length=120)
    alert_id: Optional[str] = Field(default=None, max_length=120)
    case_id: Optional[str] = Field(default=None, max_length=120)
    model_id: str = Field(..., min_length=1, max_length=64)
    verdict: Literal["CONFIRMED_FRAUD", "FALSE_POSITIVE", "NEEDS_REVIEW", "ESCALATED"]
    analyst_id: str = Field(default="soc_analyst", min_length=1, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=2000)


class PaginatedEventsResponse(BaseModel):
    items: List[SOCEvent]
    total: int
    page: int
    page_size: int
    total_pages: int


class PaginatedAlertsResponse(BaseModel):
    items: List[SOCAlert]
    total: int
    page: int
    page_size: int
    total_pages: int


class PaginatedCasesResponse(BaseModel):
    items: List[InvestigationCase]
    total: int
    page: int
    page_size: int
    total_pages: int


class ModelHealthCard(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    model_name: str
    domain: str
    model_version: Optional[str] = None
    deployed_inference_version: Optional[str] = None
    available_fl_candidate: Optional[str] = None
    fl_candidate_deployed: bool = False
    integration_status: str
    serving_ready: bool
    dashboard_demo_ready: bool
    provenance: str
    last_successful_inference: Optional[str] = None
    availability_error: Optional[str] = None
    metrics_scope_notice: str
    verified_historical_metrics: Dict[str, Any] = Field(default_factory=dict)
    federated_learning_status: str
    data_rights_notice: Optional[str] = None
    endpoint: Optional[str] = None


class ModelMonitoringResponse(BaseModel):
    generated_at: str
    demo_mode_banner: str
    models: List[ModelHealthCard]


class SOCOverviewKPIs(BaseModel):
    total_analyzed_events: int
    total_generated_alerts: int
    open_alerts: int
    high_critical_alerts: int
    active_investigations: int
    resolved_cases: int
    models_online_live: int
    models_demo_only: int
    models_pending_integration: int
    models_total: int


class SOCOverviewResponse(BaseModel):
    generated_at: str
    filters_applied: Dict[str, Optional[str]]
    kpis: SOCOverviewKPIs
    data_source_breakdown: Dict[str, int]
    events_over_time: List[Dict[str, Any]]
    alerts_over_time: List[Dict[str, Any]]
    severity_distribution: List[Dict[str, Any]]
    events_by_model: List[Dict[str, Any]]
    alerts_by_model: List[Dict[str, Any]]
    status_distribution: List[Dict[str, Any]]
    bank_distribution: List[Dict[str, Any]]
    recent_alerts: List[SOCAlert]


class FLGovernanceResponse(BaseModel):
    generated_at: str
    read_only_notice: str
    app_federation: Dict[str, Any]
    npa_federation: Dict[str, Any]
    governance_posture: Dict[str, Any]


class WorkbenchAPPRequest(BaseModel):
    preset_id: Optional[str] = None
    bank_id: Optional[str] = Field(default="client_1", max_length=64)
    record_to_soc: bool = True
    transaction: Dict[str, Any]


class WorkbenchAPPResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    demo_mode: bool = True
    live_api_invoked: bool
    service_status: str
    model_id: str = "APP"
    model_version: str
    provenance: str
    fraud_score: Optional[float] = None
    risk_level: Optional[str] = None
    decision: Optional[str] = None
    threshold_strict_01_fpr: Optional[float] = None
    threshold_standard_10_fpr: Optional[float] = None
    calibrated: bool = False
    explainability_status: str
    explainability_notice: str
    risk_drivers: List[str] = Field(default_factory=list)
    recorded_event_id: Optional[str] = None
    recorded_alert_id: Optional[str] = None
    error: Optional[str] = None


class WorkbenchNPADemoRequest(BaseModel):
    preset_id: Optional[str] = None
    bank_id: Optional[str] = Field(default="client_2", max_length=64)
    threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    record_to_soc: bool = True
    features: Dict[str, Any] = Field(default_factory=dict)


class WorkbenchNPADemoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    demo_mode: bool = True
    banner: str = "SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE"
    model_id: str = "NPA"
    model_version: str = "NPA_SYNTHETIC_DEMO_ADAPTER_v1"
    provenance: str = "SYNTHETIC_DEMONSTRATION_ONLY"
    raw_score: float
    score_semantics: str
    calibrated: bool = False
    threshold_used: float
    prediction: int
    operating_band: str
    explainability_status: str = "SYNTHETIC_DEMO_DRIVERS_NOT_SHAP"
    explainability_notice: str
    synthetic_drivers: List[str] = Field(default_factory=list)
    data_rights_notice: str
    recorded_event_id: Optional[str] = None
    recorded_alert_id: Optional[str] = None


class DemoSeedRequest(BaseModel):
    reset_first: bool = True
    seed: int = 42
    seed_namespace: str = Field(default="soc_demo_seed", min_length=1, max_length=64)


class DemoReplayRequest(BaseModel):
    scenario_key: str = Field(..., min_length=1, max_length=64)
    bank_id: Optional[str] = Field(default=None, max_length=64)
    invoke_live_app_if_available: bool = True
    replay_run_id: Optional[str] = Field(default=None, max_length=80)
    customer_ref: Optional[str] = Field(default=None, max_length=80)
