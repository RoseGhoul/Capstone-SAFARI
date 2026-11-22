export type EventDomain =
  | "APP_TRANSACTION"
  | "NPA_APPLICATION"
  | "ATO_SESSION"
  | "MULE_NETWORK"
  | "SYSTEM_EVENT";

export type AlertStatus =
  | "NEW"
  | "INVESTIGATING"
  | "ESCALATED"
  | "RESOLVED"
  | "FALSE_POSITIVE";

export type AlertSeverity =
  | "CRITICAL"
  | "HIGH"
  | "MEDIUM"
  | "LOW"
  | "INFORMATIONAL";

export interface ModelPrediction {
  model_id: string;
  model_version: string;
  provenance: string;
  prediction_type: string;
  raw_model_score: number | null;
  score_semantics: string;
  calibrated: boolean;
  threshold: number | null;
  threshold_source: string;
  prediction_status: string;
  explainability_status: string;
  decision?: string | null;
  operating_band?: string | null;
  risk_drivers: string[];
}

export interface SOCEvent {
  contract_version: string;
  event_id: string;
  event_type: EventDomain;
  timestamp: string;
  source: string;
  bank_id: string | null;
  model_id: string;
  model_version: string;
  model_provenance: string;
  demo_mode: boolean;
  evaluation_status: string;
  prediction: ModelPrediction;
  scenario_key?: string | null;
  summary: string;
  payload_preview: Record<string, unknown>;
  created_at: string;
}

export interface SOCAlert {
  contract_version: string;
  alert_id: string;
  event_id: string;
  source_model: string;
  timestamp: string;
  severity: AlertSeverity;
  reason: string;
  policy_id: string;
  policy_label: string;
  model_score: number | null;
  score_semantics: string;
  status: AlertStatus;
  assigned_analyst: string | null;
  bank_id: string | null;
  demo_mode: boolean;
  updated_at: string;
  source_namespace?: string;
  source_event_id?: string | null;
  model_version?: string;
  dedup_key?: string | null;
  incident_id?: string | null;
  incident_key?: string | null;
  verification_state?: string;
  occurrence_count?: number;
  archived?: boolean;
}

export interface CaseNote {
  note_id: string;
  case_id: string;
  author: string;
  content: string;
  created_at: string;
}

export interface StatusHistoryEntry {
  history_id: string;
  entity_type: "ALERT" | "CASE";
  entity_id: string;
  from_status: string | null;
  to_status: string;
  changed_by: string;
  reason: string | null;
  changed_at: string;
}

export interface InvestigationCase {
  contract_version: string;
  case_id: string;
  alert_id: string;
  incident_id?: string | null;
  status: AlertStatus;
  assigned_to: string | null;
  created_at: string;
  updated_at: string;
  notes: CaseNote[];
  disposition: string | null;
  status_history: StatusHistoryEntry[];
  related_alert_count?: number;
  related_alert_ids?: string[];
  source_model?: string | null;
  severity?: AlertSeverity | null;
  bank_id?: string | null;
}

export interface SOCIncidentSummary {
  incident_id: string;
  incident_key: string;
  primary_alert_id: string;
  source_model: string;
  model_version: string;
  bank_id: string | null;
  policy_id: string;
  highest_severity: AlertSeverity;
  status: AlertStatus;
  verification_state: string;
  reason: string;
  latest_score: number | null;
  decision_threshold: number | null;
  occurrence_count: number;
  first_seen: string;
  last_seen: string;
  case_id: string | null;
  case_status: AlertStatus | null;
  alert_ids: string[];
  underlying_alerts: SOCAlert[];
}

export interface PaginatedIncidentsResponse {
  items: SOCIncidentSummary[];
  total: number;
  total_underlying_alerts: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface AlertDetailResponse {
  alert: SOCAlert;
  event: SOCEvent;
  related_case: InvestigationCase | null;
  timeline: Array<{
    timestamp: string;
    kind: string;
    actor: string;
    detail: string;
  }>;
  detection_policy: Record<string, unknown>;
  incident?: SOCIncidentSummary | null;
  related_alerts?: SOCAlert[];
}

export interface CaseDetailResponse {
  case: InvestigationCase;
  alert: SOCAlert | null;
  event: SOCEvent | null;
  related_alerts?: SOCAlert[];
  related_events?: SOCEvent[];
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface SOCOverviewResponse {
  generated_at: string;
  filters_applied: Record<string, string | null>;
  kpis: {
    total_analyzed_events: number;
    total_generated_alerts: number;
    open_alerts: number;
    high_critical_alerts: number;
    active_investigations: number;
    resolved_cases: number;
    models_online_live: number;
    models_demo_only: number;
    models_pending_integration: number;
    models_total: number;
  };
  data_source_breakdown: {
    synthetic_demo_events: number;
    live_api_evaluated_events: number;
  };
  events_over_time: Array<{ bucket: string; count: number }>;
  alerts_over_time: Array<{ bucket: string; count: number }>;
  severity_distribution: Array<{ severity: string; count: number }>;
  events_by_model: Array<{ model: string; events: number; alerts: number }>;
  alerts_by_model: Array<{ model: string; count: number }>;
  status_distribution: Array<{ status: string; count: number }>;
  bank_distribution: Array<{ bank_id: string; events: number; alerts: number }>;
  recent_alerts: SOCAlert[];
}

export interface ModelHealthCard {
  model_id: string;
  model_name: string;
  domain: string;
  model_version: string | null;
  deployed_inference_version: string | null;
  available_fl_candidate: string | null;
  fl_candidate_deployed: boolean;
  integration_status: string;
  serving_ready: boolean;
  dashboard_demo_ready: boolean;
  provenance: string;
  last_successful_inference: string | null;
  availability_error: string | null;
  metrics_scope_notice: string;
  verified_historical_metrics: Record<string, unknown>;
  federated_learning_status: string;
  data_rights_notice: string | null;
  endpoint: string | null;
}

export interface ModelMonitoringResponse {
  generated_at: string;
  demo_mode_banner: string;
  models: ModelHealthCard[];
}

export interface FLGovernanceResponse {
  generated_at: string;
  read_only_notice: string;
  app_federation: Record<string, any>;
  npa_federation: Record<string, any>;
  governance_posture: Record<string, any>;
}

export interface WorkbenchAPPResponse {
  demo_mode: boolean;
  live_api_invoked: boolean;
  service_status: string;
  model_id: string;
  model_version: string;
  provenance: string;
  fraud_score: number | null;
  risk_level: string | null;
  decision: string | null;
  threshold_strict_01_fpr: number | null;
  threshold_standard_10_fpr: number | null;
  calibrated: boolean;
  explainability_status: string;
  explainability_notice: string;
  risk_drivers: string[];
  recorded_event_id: string | null;
  recorded_alert_id: string | null;
  error: string | null;
}

export interface WorkbenchNPADemoResponse {
  demo_mode: boolean;
  banner: string;
  model_id: string;
  model_version: string;
  provenance: string;
  raw_score: number;
  score_semantics: string;
  calibrated: boolean;
  threshold_used: number;
  prediction: number;
  operating_band: string;
  explainability_status: string;
  explainability_notice: string;
  synthetic_drivers: string[];
  data_rights_notice: string;
  recorded_event_id: string | null;
  recorded_alert_id: string | null;
}

export interface DemoScenario {
  scenario_key: string;
  title: string;
  domain: string;
  model_id: string;
  default_bank_id: string | null;
  expected_severity: string;
  description: string;
}

export type BankingEventType =
  | "PAYMENT_TRANSACTION"
  | "CREDIT_RISK_OBSERVATION"
  | "COMPOSITE_CUSTOMER_CONTEXT";

export type ModelServiceReadiness =
  | "READY"
  | "INSUFFICIENT_FEATURES"
  | "DOMAIN_MISMATCH"
  | "SEMANTIC_MISMATCH"
  | "UNAVAILABLE"
  | "RESTRICTED"
  | "NOT_INTEGRATED";

export type RoutingOutcome =
  | "APP_ONLY"
  | "NPA_ONLY"
  | "BOTH_APP_AND_NPA"
  | "NEITHER";

export interface UnifiedBankingEvent {
  event_id: string;
  source_record_id: string;
  customer_id?: string | null;
  simulated_bank_id: string;
  event_type: BankingEventType;
  event_timestamp: string;
  source_dataset: string;
  payment_context?: Record<string, any> | null;
  credit_risk_context?: Record<string, any> | null;
  metadata?: Record<string, any>;
}

export interface FeedbackDestinationInfo {
  model_id: string;
  simulated_bank_id: string;
  bank_local_feedback_queue: string;
  target_label_domain: string;
  verification_cadence: string;
  verification_delay_days: number | null;
  eligible_for_future_fl: boolean;
  fl_readiness_note: string;
}

export interface ModelRoutingEvaluation {
  event_id: string;
  event_domain: BankingEventType;
  model_id: "APP" | "NPA" | "ATO" | "MULE";
  deployed_model_version: string | null;
  domain_eligible: boolean;
  model_eligible: boolean;
  feature_coverage: number;
  compatible_feature_count: number;
  required_feature_count: number;
  coverage_threshold: number;
  weighted_feature_coverage: number | null;
  weighted_coverage_note: string;
  mandatory_features_required: string[];
  mandatory_features_present: string[];
  mandatory_features_missing: string[];
  mandatory_feature_status: "PASSED" | "FAILED" | "NOT_APPLICABLE";
  missing_or_incompatible_features: string[];
  incompatible_categorical_values: Record<string, string>;
  semantic_warnings: string[];
  routing_reason: string;
  selected: boolean;
  model_availability: ModelServiceReadiness;
  inference_authorized: boolean;
  inference_status_label: string;
  feedback_destination: FeedbackDestinationInfo;
  routing_policy_version: string;
}

export interface RoutingDecisionResponse {
  event_id: string;
  source_record_id: string;
  event_domain: BankingEventType;
  simulated_bank_id: string;
  event_timestamp: string;
  source_dataset: string;
  available_feature_count: number;
  routing_outcome: RoutingOutcome;
  selected_models: string[];
  authorized_inference_models: string[];
  routing_policy_version: string;
  coverage_threshold: number;
  per_model_decisions: Record<string, ModelRoutingEvaluation>;
  abstention_reason: string | null;
  feedback_destinations: Record<string, FeedbackDestinationInfo>;
}

export interface ModelInferenceOutcome {
  model_id: string;
  status:
    | "PREDICTED"
    | "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED"
    | "ABSTAINED"
    | "UNAVAILABLE"
    | "NOT_INTEGRATED";
  status_label: string;
  executed_real_inference: boolean;
  model_version: string | null;
  reason: string;
  prediction: Record<string, any> | null;
}

export interface RouteAnalyzeResponse {
  routing: RoutingDecisionResponse;
  predictions: Record<string, ModelInferenceOutcome>;
  audit_notice: string;
  test_classification: string;
}

export interface RoutingSampleItem {
  sample_id: string;
  label: string;
  category: string;
  event: UnifiedBankingEvent;
}

export interface RoutingSamplesResponse {
  routing_policy_version: string;
  dataset_source: string;
  labels_stripped: boolean;
  samples: RoutingSampleItem[];
}
