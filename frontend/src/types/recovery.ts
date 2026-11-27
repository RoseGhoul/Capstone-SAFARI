export interface HybridEvaluationSummary {
  available: boolean;
  reason?: string;
  algorithm?: string;
  privacy_classification?: string;
  dp_enabled?: boolean;
  candidate_version?: string;
  parent_model_version?: string;
  deployed_production_version?: string;
  trees_before?: number;
  trees_after?: number;
  residual_trees_added?: number;
  shared_changed_leaves?: number;
  shared_total_leaves?: number;
  shared_leaf_delta_l2?: number;
  all_technical_checks_passed?: boolean;
  governed_decision?: string;
  nominal_target_fpr?: number;
  validation_parent_fpr?: number;
  validation_candidate_fpr?: number;
  final_parent_measured_fpr?: number;
  final_candidate_measured_fpr?: number;
  final_candidate_fixed_confusion?: { tp: number; fp: number; tn: number; fn: number };
  final_candidate_calibrated_confusion?: { tp: number; fp: number; tn: number; fn: number };
  final_parent_confusion?: { tp: number; fp: number; tn: number; fn: number };
  final_sample_count?: number;
  final_positives?: number;
  final_negatives?: number;
  final_prevalence?: number;
  evaluation_designation?: string;
  blind_holdout_claim?: boolean;
  fixed_recall_delta?: number;
  calibrated_recall_delta?: number;
  pr_auc_delta?: number;
  fpr_and_threshold_explanation?: string;
  final_cohort_enrichment_explanation?: string;
}

export interface RecoveryOverviewResponse {
  generated_at: string;
  architecture_status: string;
  retired_agentds_active: boolean;
  obsolete_r5_dp_active: boolean;
  kafka_active: boolean;
  ato_mule_status: string;
  stream_summary: {
    stream_id: string;
    provenance_badge: string;
    total_events: number;
    app_test_origin_events: number;
    npa_synthetic_fixtures: number;
    negative_controls: number;
    simulated_banks: string[];
    per_bank_counts: Record<string, Record<string, unknown>>;
  };
  routing_inference_summary: {
    total_persisted_records: number;
    app_original_inferences: number;
    app_strict_threshold_flagged: number;
    npa_fixture_only_inferences: number;
    abstained_negative_controls: number;
    deployed_app_model: string;
    npa_reference_model: string;
    npa_restriction_status: string;
  };
  verification_summary: {
    historical_completed_state: boolean;
    simulated_clock_utc: string;
    app_verified_feedback_records: number;
    app_pending_verification: number;
    app_verification_due: number;
    npa_no_authorized_ground_truth: number;
    npa_authorized?: boolean;
    npa_authorization_status?: string;
    npa_verified_bank_local_records?: number;
    historical_strict_confusion: { tp: number; tn: number; fp: number; fn: number };
    per_bank: Record<
      string,
      { app_eligible: number; app_total: number; npa_fixtures: number; npa_status: string }
    >;
  };
  fl_and_governance_summary: {
    hybrid_report_available: boolean;
    fl_algorithm: string;
    privacy_classification: string;
    dp_enabled: boolean;
    completed_hybrid_rounds: number;
    hybrid_candidate_version: string | null;
    hybrid_candidate_deployed: boolean;
    deployed_app_version: string;
    trees_before: number | null;
    trees_after: number | null;
    residual_trees_added: number | null;
    hybrid_training_verified_rows: number;
    hybrid_governed_decision: string;
    npa_fl_verdict: string;
    npa_authorized?: boolean;
    npa_authorization_status?: string;
    npa_historical_sim_available?: boolean;
    npa_historical_sim_rounds?: number;
    npa_historical_sim_lgbm50_roc_auc?: number | null;
    npa_historical_sim_lgbm100_roc_auc?: number | null;
    historical_app_registry_count: number;
  };
  soc_operational_summary: {
    synthetic_demo_db_events: number;
    synthetic_demo_db_alerts: number;
    active_investigations: number;
    resolved_cases: number;
    separation_note: string;
  };
  hybrid_evaluation_summary: HybridEvaluationSummary;
}

export interface RecoveryStreamEventItem {
  event_id: string;
  sequence_index: number;
  simulated_arrival_time: string;
  original_event_time_or_step: number | string | null;
  simulated_bank_id: string;
  event_domain: string;
  source_provenance: string;
  source_namespace: string;
  original_partition_role: string;
  experiment_partition_role: string;
  historical_exposure_status: string;
  feature_schema_version: string;
  feature_compatibility: string;
  feature_count: number;
  schema_validation_status: string;
  routing_status: string;
  routing_assessment: string;
  executed_model_version: string | null;
  verification_status: string;
  is_synthetic_fixture: boolean;
  is_negative_control: boolean;
  labels_stripped: boolean;
  features_preview: Record<string, unknown>;
  all_features: Record<string, unknown>;
  data_provenance: Record<string, unknown>;
}

export interface RecoveryStreamEventsResponse {
  stream_id: string;
  labels_stripped: boolean;
  npa_provenance_notice: string;
  counts: Record<string, unknown>;
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: RecoveryStreamEventItem[];
}

export interface RecoveryRoutingRecordItem {
  record_id: string;
  event_id: string;
  sequence_index: number;
  simulated_bank_id: string;
  event_domain: string;
  execution_category:
    | "ORIGINAL_APP_INFERENCE"
    | "NPA_FIXTURE_ONLY_INFERENCE"
    | "INCOMPATIBLE_INPUTS_ABSTAINED"
    | "UNAUTHORIZED_MODEL_EXECUTION";
  provenance_badge: string;
  routing_policy_version: string;
  routing_outcome: string;
  routing_assessment: string;
  eligible_model_families: string[];
  selected_models: string[];
  executed_model_family: string | null;
  executed_model_version: string | null;
  executed_real_inference: boolean;
  execution_scope: string;
  domain_compatibility: { APP: boolean; NPA: boolean };
  feature_sufficiency: {
    APP: { coverage: number | null; compatible: number | null; required: number | null; mandatory_status: string | null };
    NPA: { coverage: number | null; compatible: number | null; required: number | null; mandatory_status: string | null };
  };
  routing_explanation: string;
  app_fraud_probability: number | null;
  npa_fixture_score_uncalibrated: number | null;
  score_semantics: string;
  operating_threshold: number | null;
  predicted_class: number | null;
  decision_label: string | null;
  risk_level: string | null;
  abstention_status: string | null;
  abstention_reason: string | null;
  failed_gates: string[];
  npa_three_state: Record<string, unknown> | null;
  labels_used_in_routing: boolean;
}

export interface RecoveryRoutingRecordsResponse {
  labels_used_in_routing: boolean;
  cross_model_probability_warning: string;
  summary_counts: Record<string, number>;
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: RecoveryRoutingRecordItem[];
}

export interface RecoveryVerificationPublicResponse {
  labels_exposed: boolean;
  privileged_audit_required_for_outcomes: boolean;
  simulated_clock: { current_time_utc: string; [key: string]: unknown };
  totals: Record<string, number>;
  per_bank_summary: Record<
    string,
    {
      bank_id: string;
      app_total_events: number;
      app_eligible_feedback: number;
      app_training_ineligible: number;
      app_pending_verification: number;
      app_verification_due: number;
      npa_synthetic_fixtures: number;
      npa_ground_truth_status: string;
      npa_eligible_feedback: number;
      hybrid_fl_total_verified_rows: number;
      hybrid_local_residual_trees: number;
      hybrid_local_update_executed: boolean;
      npa_c2_3_sim_applicants?: number;
      npa_c2_3_sim_defaults?: number;
      npa_c2_3_sim_default_rate?: number | null;
      npa_c2_3_sim_sample_share?: number | null;
      npa_c2_3_sim_hess_share?: number | null;
      npa_c2_3_sim_rounds_completed?: number;
      npa_c2_3_outbound_kb?: number;
      npa_c2_3_inbound_kb?: number;
      bank_isolation_note: string;
    }
  >;
  npa_authorized?: boolean;
  npa_authorization_status?: string;
  npa_policy_notice: string;
  npa_c2_3_simulation_summary?: {
    available: boolean;
    authorized?: boolean;
    authorization_status?: string;
    privacy_classification?: string;
    isolated_from_r4_live: boolean;
    total_applicants: number;
    total_defaults?: number;
    rounds_completed: number;
    validation_monitor_samples: number;
    protected_test_accessed: boolean;
    protected_pilot_b_executed: boolean;
    note: string;
  };
  app_events_total: number;
  page: number;
  page_size: number;
  total_pages: number;
  app_events: Array<{
    event_id: string;
    simulated_bank_id: string;
    model_version: string;
    original_prediction_probability: number;
    predicted_class_strict: number;
    predicted_class_standard: number;
    operating_threshold_strict: number;
    lifecycle_status: string;
    simulated_prediction_time_utc: string;
    scheduled_verification_due_utc: string;
    feedback_training_eligible: boolean;
    fl_consumption_status: string;
    fl_consumption_provenance: string;
  }>;
  npa_fixtures_count: number;
  npa_fixtures_preview: Array<{
    event_id: string;
    simulated_bank_id: string;
    model_version: string;
    fixture_score_uncalibrated: number | null;
    lifecycle_status: string;
    ground_truth_status: string;
    feedback_training_eligible: boolean;
    fl_consumption_status: string;
  }>;
}

export interface PrivilegedVerifiedItem {
  event_id: string;
  simulated_bank_id: string;
  original_step: number;
  model_version: string;
  original_prediction_probability: number;
  operating_threshold_strict: number;
  operating_threshold_standard: number;
  predicted_class_strict: number;
  predicted_class_standard: number;
  verified_label: number;
  classification_outcome_strict: string;
  classification_outcome_standard: string;
  correct_strict: boolean;
  scheduled_verification_due_utc: string;
  verified_at_utc: string | null;
  feedback_training_eligible: boolean;
  fl_consumption_provenance: string;
}

export interface RecoveryVerificationAuditResponse {
  authorization_mode: string;
  historical_r4_completed_evidence: boolean;
  overall_strict_confusion: { TP: number; TN: number; FP: number; FN: number };
  overall_strict_metrics: Record<string, unknown>;
  overall_standard_metrics: Record<string, unknown>;
  per_bank_outcomes: Record<
    string,
    {
      verified_app_count: number;
      strict_metrics: Record<string, unknown>;
      standard_metrics: Record<string, unknown>;
      npa_events_preserved: number;
      npa_ground_truth_status: string;
    }
  >;
  strict_false_negatives_count: number;
  strict_false_negatives: PrivilegedVerifiedItem[];
  verified_records: PrivilegedVerifiedItem[];
  npa_ground_truth_status: string;
  npa_authorized?: boolean;
  npa_verified_audit?: {
    available: boolean;
    authorization_status: string;
    default_model: string | null;
    models: Record<
      string,
      {
        model_name: string;
        operating_point: string;
        total_verified_applicants: number;
        confirmed_defaults: number;
        default_rate: number;
        overall_pre_fl_confusion: { TP: number; TN: number; FP: number; FN: number };
        overall_post_fl_confusion: { TP: number; TN: number; FP: number; FN: number };
        per_bank_local_verification: Record<string, NpaPerBankLocalVerification>;
      }
    >;
  };
}

export interface NpaOperatingPointMetric {
  threshold: number;
  recall: number;
  precision: number;
  fpr: number;
  f1: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface NpaValidationOverallEntry {
  sample_count: number;
  positives: number;
  negatives: number;
  prevalence: number;
  roc_auc: number;
  pr_auc: number;
  at_05_fpr: NpaOperatingPointMetric;
  at_01_fpr: NpaOperatingPointMetric;
}

export interface NpaPerBankValidationEntry {
  sample_count: number;
  positives: number;
  prevalence: number;
  parent_roc_auc: number;
  candidate_roc_auc: number;
  parent_pr_auc: number;
  candidate_pr_auc: number;
  parent_recall_05_fpr: number;
  candidate_recall_05_fpr_cal: number;
  candidate_recall_05_fpr_fixed: number;
  parent_fpr_05: number;
  candidate_fpr_05_cal: number;
  candidate_fpr_05_fixed: number;
  parent_recall_01_fpr: number;
  candidate_recall_01_fpr_cal: number;
  parent_fpr_01: number;
  candidate_fpr_01_cal: number;
  parent_confusion_05: { tp: number; fp: number; tn: number; fn: number };
  candidate_confusion_05_cal: { tp: number; fp: number; tn: number; fn: number };
}

export interface NpaPerBankLocalVerification {
  bank_id: string;
  total_verified_applicants: number;
  confirmed_defaults: number;
  non_defaults: number;
  default_rate: number;
  pre_fl_round0_at_05_fpr: NpaOperatingPointMetric;
  post_fl_round5_at_05_fpr: NpaOperatingPointMetric;
  pre_fl_roc_auc: number;
  post_fl_roc_auc: number;
}

export interface RegistryLineageVersion {
  model_version: string;
  cohort_group: string;
  parent_model_version: string | null;
  promotion_status: string;
  is_deployed: boolean;
  is_active_fl: boolean;
  num_trees: number | null;
  training_round: number | null;
  training_method: string;
  created_at: string | null;
  val_pr_auc: number | null;
  val_roc_auc: number | null;
}

export interface NpaFLRoundPoint {
  round_id: number;
  stage_note: string;
  status: string;
  accepted: boolean;
  model_changed: boolean;
  model_version: string;
  roc_auc: number;
  pr_auc: number;
  weighted_log_loss: number;
  weighted_loss_delta: number;
  max_abs_leaf_delta: number;
  num_clipped_leaves: number;
  max_abs_margin_shift: number;
  mean_abs_margin_shift: number;
  recall_at_01_fpr: number;
  recall_at_05_fpr: number;
  recall_at_10_fpr: number;
  precision_at_05_fpr: number;
  round_runtime_sec: number;
  outbound_proto_bytes: number;
  inbound_proto_bytes: number;
}

export interface NpaFLBankContribution {
  bank_id: string;
  num_samples: number;
  num_positives: number;
  default_rate: number | null;
  sample_share: number;
  hess_curvature_share: number;
  grad_l1_share: number;
  client_compute_sec_last_round: number;
  outbound_proto_bytes: number;
  inbound_proto_bytes: number;
}

export interface NpaFLModelSeries {
  model_name: string;
  stage_label: string;
  notice: string;
  num_trees: number;
  total_leaves: number;
  base_eta: number;
  effective_step_size: number;
  l2_reg: number;
  max_abs_leaf_delta_cap: number;
  scale_pos_weight: number;
  dp_enabled: boolean;
  topology_fingerprint: string;
  reference_model_sha256: string;
  final_model_version: string;
  rounds_completed: number;
  rounds_accepted: number;
  total_clipped_leaves: number;
  total_runtime_sec: number;
  validation_monitor_samples: number;
  validation_monitor_positives: number;
  summary_deltas: {
    baseline_roc_auc: number;
    final_roc_auc: number;
    roc_auc_delta: number;
    baseline_pr_auc: number;
    final_pr_auc: number;
    pr_auc_delta: number;
    baseline_weighted_log_loss: number;
    final_weighted_log_loss: number;
    weighted_log_loss_delta: number;
  };
  flower_runtime: Record<string, unknown>;
  three_bank_clients: Record<string, NpaFLBankContribution>;
  rounds: NpaFLRoundPoint[];
  thresholds?: {
    parent_05_fpr: number;
    candidate_05_fpr: number;
    parent_01_fpr: number;
    candidate_01_fpr: number;
  };
  validation_overall?: {
    parent: NpaValidationOverallEntry;
    candidate_calibrated: NpaValidationOverallEntry;
    candidate_fixed: NpaValidationOverallEntry;
  };
  per_bank_validation?: Record<string, NpaPerBankValidationEntry>;
  per_bank_local_verification?: Record<string, NpaPerBankLocalVerification>;
}

export interface NpaPilotADPRun {
  run_id: string;
  label: string;
  notice: string;
  dp_enabled: boolean;
  target_epsilon_add_remove: number | null;
  certified_epsilon_add_remove: number | null;
  certified_epsilon_replacement: number | null;
  sigma_grad: number | null;
  sigma_hess: number | null;
  rounds_completed: number;
  rounds_accepted: number;
  val_samples: number;
  baseline_roc_auc: number;
  final_roc_auc: number;
  roc_auc_delta: number;
  baseline_pr_auc: number;
  final_pr_auc: number;
  pr_auc_delta: number;
  baseline_log_loss: number;
  final_log_loss: number;
  log_loss_delta: number;
  final_model_version: string;
}

export interface NpaHistoricalFLRounds {
  available: boolean;
  data_authorization_status?: string;
  authorized?: boolean;
  phase_reference: string;
  algorithm: string;
  privacy_classification: string;
  dp_enabled_in_c2_3: boolean;
  protected_pilot_b_executed: boolean;
  protected_test_accessed: boolean;
  deployed_in_production: boolean;
  total_bank_local_samples: number;
  total_bank_local_positives: number;
  provenance_disclosure: string;
  default_model: string | null;
  models: Record<string, NpaFLModelSeries>;
  pilot_a_synthetic_dp: {
    available: boolean;
    scope: string;
    protected_cohort_data_accessed: boolean;
    runs: NpaPilotADPRun[];
  };
}

export interface AppHistoricalMultiRoundPoint {
  round_id: number;
  model_version: string;
  stage_note: string;
  status: string;
  num_trees: number;
  val_roc_auc: number;
  val_pr_auc: number;
  val_recall_01_fpr: number;
  val_precision_01_fpr: number;
  val_fpr_01: number;
  test_cal_recall_01_fpr: number | null;
  test_cal_fpr_01: number | null;
  selected_shared_leaf_step: number | null;
  selected_residual_tree_scale: number | null;
  communication_bytes: number;
  model_size_bytes: number;
  aggregation_time_sec: number;
}

export interface AppHistoricalMultiRound {
  available: boolean;
  rounds_completed: number;
  training_method: string;
  rounds: AppHistoricalMultiRoundPoint[];
  three_bank_clients: Record<
    string,
    {
      bank_id: string;
      train_samples: number;
      train_positives: number;
      confirmed_feedback_rows: number;
      post_val_roc_auc: number;
      post_val_pr_auc: number;
      payload_bytes: number;
      trees_after: number;
    }
  >;
}

export interface RecoveryFLShowcaseResponse {
  generated_at: string;
  read_only_historical_evidence: boolean;
  training_executed_by_this_request: boolean;
  algorithm: string;
  privacy_classification: string;
  dp_enabled: boolean;
  deployed_inference_version: string;
  original_app_lineage: {
    deployed_inference_version: string;
    active_fl_version: string | null;
    historical_versions: RegistryLineageVersion[];
    hybrid_experiment_candidate: Record<string, unknown> | null;
    historical_vs_hybrid_distinction: string;
  };
  hybrid_experiment: {
    available: boolean;
    executed_at_utc?: string;
    preregistered_plan?: Record<string, unknown>;
    sufficiency_and_expansion_audit?: Record<string, unknown>;
    three_bank_clients?: Record<string, Record<string, unknown>>;
    fl_round_evidence?: Record<string, unknown>;
    evaluation?: Record<string, unknown>;
    governance_decision?: Record<string, unknown>;
  };
  hybrid_evaluation_summary: HybridEvaluationSummary;
  app_historical_multi_round?: AppHistoricalMultiRound;
  npa_fl_readiness: Record<string, unknown>;
  npa_fl_rounds?: NpaHistoricalFLRounds;
}

export interface RecoveryGovernanceResponse {
  generated_at: string;
  auto_promotion_enabled: boolean;
  bypass_promote_button_allowed: boolean;
  deployed_inference_version: string;
  hybrid_candidate_version: string | null;
  privacy_classification: string;
  dp_enabled: boolean;
  hybrid_governed_decision: string;
  hybrid_governed_rationale: string | null;
  four_stage_separation: Array<{
    stage_id: string;
    title: string;
    status: string;
    detail: string;
  }>;
  hybrid_evaluation_summary: HybridEvaluationSummary;
  historical_app_experiments: RegistryLineageVersion[];
  baseline_model: RegistryLineageVersion | null;
  npa_governance: {
    verdict: string;
    authorized?: boolean;
    npa_governed_decision?: string;
    npa_governed_rationale?: string;
    reference_model: string;
    data_authorization: Record<string, unknown>;
    protected_data_requirements: string[];
    npa_four_stage_separation?: Array<{
      stage_id: string;
      title: string;
      status: string;
      detail: string;
    }>;
    npa_evaluation_summary?: {
      available: boolean;
      model_name?: string;
      algorithm?: string;
      privacy_classification?: string;
      dp_enabled?: boolean;
      num_trees?: number;
      total_leaves?: number;
      rounds_completed?: number;
      validation_sample_count?: number;
      validation_positives?: number;
      validation_negatives?: number;
      validation_prevalence?: number;
      nominal_target_fpr?: number;
      parent_measured_fpr?: number;
      candidate_calibrated_measured_fpr?: number;
      candidate_fixed_measured_fpr?: number;
      parent_confusion?: { tp: number; fp: number; tn: number; fn: number };
      candidate_calibrated_confusion?: { tp: number; fp: number; tn: number; fn: number };
      candidate_fixed_confusion?: { tp: number; fp: number; tn: number; fn: number };
      roc_auc_delta?: number;
      pr_auc_delta?: number;
      calibrated_recall_delta?: number;
      fixed_recall_delta?: number;
      parent_threshold_05_fpr?: number;
      candidate_threshold_05_fpr?: number;
      evaluation_designation?: string;
      blind_holdout_claim?: boolean;
      fpr_and_threshold_explanation?: string;
      validation_scope_explanation?: string;
    };
    npa_evaluation_summary_100?: Record<string, unknown>;
    historical_c2_3_simulation?: {
      available: boolean;
      privacy_classification?: string;
      rounds_completed_per_model?: number;
      validation_monitor_samples?: number;
      lgbm50_summary?: NpaFLModelSeries["summary_deltas"] | null;
      lgbm100_summary?: NpaFLModelSeries["summary_deltas"] | null;
      pilot_a_synthetic_dp_runs?: number;
      pilot_a_runs?: NpaPilotADPRun[];
      protected_pilot_b_executed?: boolean;
    };
  };
}

export interface ResearchAppAlertItem {
  alert_id: string;
  dedup_key: string;
  source_namespace: string;
  event_id: string;
  simulated_bank_id: string;
  model_family: string;
  model_version: string;
  policy_id: string;
  severity: "CRITICAL" | "HIGH";
  prediction_probability: number;
  operating_threshold: number;
  verification_state: string;
  delayed_verification_lifecycle: string;
  provenance_badge: string;
  reason: string;
  inference_timestamp_utc: string;
  labels_exposed: boolean;
}

export interface ResearchAppAlertsResponse {
  source_namespace: string;
  labels_exposed: boolean;
  separation_notice: string;
  total: number;
  critical_count: number;
  high_count: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: ResearchAppAlertItem[];
}

export interface RecoveryDemoStateResponse {
  session_id: string;
  sandbox_isolated: boolean;
  modifies_r2_r5_artifacts: boolean;
  triggers_new_fl_training: boolean;
  selected_bank: string;
  current_step: number;
  stream_replayed: boolean;
  routing_inspected: boolean;
  sandbox_clock_utc: string;
  clock_advanced_days: number;
  sandbox_verification_executed: boolean;
  replay_count: number;
  reset_count: number;
  updated_at_utc: string;
  visible_events: Array<{
    sandbox_seq: number;
    event_id: string;
    simulated_bank_id: string;
    event_domain: string;
    provenance_badge: string;
    feature_schema_version: string;
    execution_category: string;
    routing_outcome: string;
    executed_model_version: string | null;
    app_fraud_probability: number | null;
    npa_fixture_score_uncalibrated: number | null;
    operating_threshold: number | null;
    decision_label: string | null;
    abstention_reason: string | null;
    routing_explanation: string | null;
    sandbox_verification_status: string;
    scheduled_due_utc: string | null;
    sandbox_verified_outcome_strict: string | null;
    sandbox_feedback_eligible: boolean;
  }>;
  visible_summary: {
    total: number;
    app_real: number;
    npa_fixtures: number;
    abstained: number;
    awaiting_verification: number;
    verification_due: number;
    feedback_candidates: number;
    npa_no_ground_truth: number;
    sandbox_outcomes_strict: { TP: number; TN: number; FP: number; FN: number };
  };
  completed_hybrid_fl_reference: {
    notice: string;
    algorithm: string;
    privacy_classification: string;
    candidate_version: string | null;
    parent_model_version: string;
    deployed_inference_version: string;
    trees_before: number | null;
    trees_after: number | null;
    residual_trees_added: number | null;
    governed_decision: string;
    final_calibrated_recall_delta: number | null;
    final_fixed_recall_delta: number | null;
    final_candidate_measured_fpr: number | null;
  };
}
