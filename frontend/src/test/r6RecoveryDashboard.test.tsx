import React from "react";
import { MemoryRouter } from "react-router-dom";
import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { socApi } from "../api/socClient";

vi.mock("../api/socClient", () => ({
  socApi: {
    getOverview: vi.fn(),
    listIncidents: vi.fn(),
    getIncidentDetail: vi.fn(),
    listAlerts: vi.fn(),
    getAlertDetail: vi.fn(),
    updateAlert: vi.fn(),
    listCases: vi.fn(),
    createCase: vi.fn(),
    getCaseDetail: vi.fn(),
    updateCase: vi.fn(),
    addCaseNote: vi.fn(),
    getModels: vi.fn(),
    getGovernance: vi.fn(),
    getWorkbenchPresets: vi.fn(),
    runAppWorkbench: vi.fn(),
    runNpaDemoWorkbench: vi.fn(),
    listDemoScenarios: vi.fn(),
    getDemoHistory: vi.fn(),
    seedDemo: vi.fn(),
    replayScenario: vi.fn(),
    resetDemo: vi.fn(),
    getRoutingPolicy: vi.fn(),
    getRoutingSamples: vi.fn(),
    previewRouting: vi.fn(),
    analyzeRouting: vi.fn(),
    getRecoveryOverview: vi.fn(),
    listRecoveryStreamEvents: vi.fn(),
    listRecoveryRoutingRecords: vi.fn(),
    getRecoveryVerificationPublic: vi.fn(),
    authorizeHistoricalVerificationAudit: vi.fn(),
    getRecoveryFLShowcase: vi.fn(),
    getRecoveryGovernance: vi.fn(),
    listResearchAppAlerts: vi.fn(),
    getRecoveryDemoState: vi.fn(),
    executeRecoveryDemoStep: vi.fn(),
  },
}));

const MOCK_HYBRID_SUMMARY = {
  available: true,
  algorithm: "FedGBDT-Hybrid",
  privacy_classification: "NON_DP_FEDGBDT_HYBRID",
  dp_enabled: false,
  candidate_version: "APP_FL_HYBRID_R5_v1",
  parent_model_version: "APP_B_v1",
  deployed_production_version: "APP_B_v1",
  trees_before: 4,
  trees_after: 10,
  residual_trees_added: 6,
  shared_changed_leaves: 50,
  shared_total_leaves: 124,
  shared_leaf_delta_l2: 0.035566,
  all_technical_checks_passed: true,
  governed_decision: "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED",
  nominal_target_fpr: 0.001,
  validation_parent_fpr: 0.000903,
  validation_candidate_fpr: 0.000339,
  final_parent_measured_fpr: 0.001500375,
  final_candidate_measured_fpr: 0.0007501875,
  final_candidate_fixed_confusion: { tp: 437, fp: 3, tn: 3996, fn: 49 },
  final_candidate_calibrated_confusion: { tp: 476, fp: 3, tn: 3996, fn: 10 },
  final_parent_confusion: { tp: 444, fp: 6, tn: 3993, fn: 42 },
  final_sample_count: 4485,
  final_positives: 486,
  final_negatives: 3999,
  final_prevalence: 0.108361,
  evaluation_designation: "PREVIOUSLY_EXPOSED_RETROSPECTIVE_FINAL_EVALUATION",
  blind_holdout_claim: false,
  fixed_recall_delta: -0.014403,
  calibrated_recall_delta: 0.065844,
  pr_auc_delta: 0.002486,
  fpr_and_threshold_explanation: "Halves final FPR (0.1500% -> 0.0750%); calibrated recall 91.36% -> 97.94%.",
  final_cohort_enrichment_explanation: "PaySim tail volume collapse + 39-feature filter.",
};

const MOCK_RECOVERY_OV = {
  generated_at: "2026-11-22T00:00:00Z",
  architecture_status: "SAFARI_ORIGINAL_FEDGBDT_HYBRID_RESTORED",
  retired_agentds_active: false,
  obsolete_r5_dp_active: false,
  kafka_active: false,
  ato_mule_status: "OFFLINE_NOT_INTEGRATED",
  stream_summary: {
    stream_id: "SAFARI_R2_1_MIXED_STREAM_D914454D1277",
    provenance_badge: "ORIGINAL DATASET + SYNTHETIC CONTRACT FIXTURE",
    total_events: 232,
    app_test_origin_events: 180,
    npa_synthetic_fixtures: 45,
    negative_controls: 7,
    simulated_banks: ["client_1", "client_2", "client_3"],
    per_bank_counts: {},
  },
  routing_inference_summary: {
    total_persisted_records: 232,
    app_original_inferences: 181,
    app_strict_threshold_flagged: 34,
    npa_fixture_only_inferences: 45,
    abstained_negative_controls: 6,
    deployed_app_model: "APP_B_v1",
    npa_reference_model: "NPA_REF_LGBM_50",
    npa_restriction_status: "BLOCKED_PENDING_OWNER_AUTHORIZATION",
  },
  verification_summary: {
    historical_completed_state: true,
    simulated_clock_utc: "2026-11-09T12:00:00Z",
    app_verified_feedback_records: 180,
    app_pending_verification: 0,
    app_verification_due: 0,
    npa_no_authorized_ground_truth: 45,
    historical_strict_confusion: { tp: 34, tn: 143, fp: 0, fn: 3 },
    per_bank: {
      client_1: { app_eligible: 81, app_total: 82, npa_fixtures: 9, npa_status: "NO_AUTHORIZED_GROUND_TRUTH" },
      client_2: { app_eligible: 54, app_total: 54, npa_fixtures: 12, npa_status: "NO_AUTHORIZED_GROUND_TRUTH" },
      client_3: { app_eligible: 45, app_total: 45, npa_fixtures: 24, npa_status: "NO_AUTHORIZED_GROUND_TRUTH" },
    },
  },
  fl_and_governance_summary: {
    hybrid_report_available: true,
    fl_algorithm: "FedGBDT-Hybrid",
    privacy_classification: "NON_DP_FEDGBDT_HYBRID",
    dp_enabled: false,
    completed_hybrid_rounds: 1,
    hybrid_candidate_version: "APP_FL_HYBRID_R5_v1",
    hybrid_candidate_deployed: false,
    deployed_app_version: "APP_B_v1",
    trees_before: 4,
    trees_after: 10,
    residual_trees_added: 6,
    hybrid_training_verified_rows: 17407,
    hybrid_governed_decision: "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED",
    npa_fl_verdict: "NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK",
    historical_app_registry_count: 14,
  },
  soc_operational_summary: {
    synthetic_demo_db_events: 16,
    synthetic_demo_db_alerts: 10,
    active_investigations: 2,
    resolved_cases: 2,
    separation_note: "Isolated synthetic demo DB.",
  },
  hybrid_evaluation_summary: MOCK_HYBRID_SUMMARY,
};

function setupR6Mocks() {
  vi.mocked(socApi.getOverview).mockResolvedValue({
    generated_at: "2026-11-22T00:00:00Z",
    filters_applied: {},
    kpis: {
      total_analyzed_events: 16,
      total_generated_alerts: 10,
      open_alerts: 8,
      high_critical_alerts: 7,
      active_investigations: 2,
      resolved_cases: 2,
      models_online_live: 1,
      models_demo_only: 1,
      models_pending_integration: 0,
      models_total: 2,
    },
    data_source_breakdown: { synthetic_demo_events: 4, live_api_evaluated_events: 12 },
    events_over_time: [{ bucket: "2026-11-22", count: 16 }],
    alerts_over_time: [{ bucket: "2026-11-22", count: 10 }],
    severity_distribution: [{ severity: "CRITICAL", count: 4 }],
    events_by_model: [{ model: "APP", events: 12, alerts: 6 }],
    alerts_by_model: [{ model: "APP", count: 6 }],
    status_distribution: [{ status: "NEW", count: 6 }],
    bank_distribution: [{ bank_id: "client_1", events: 6, alerts: 4 }],
    recent_alerts: [],
  });

  vi.mocked(socApi.getRecoveryOverview).mockResolvedValue(MOCK_RECOVERY_OV);

  vi.mocked(socApi.listRecoveryStreamEvents).mockResolvedValue({
    stream_id: "SAFARI_R2_1_MIXED_STREAM_D914454D1277",
    labels_stripped: true,
    npa_provenance_notice: "Synthetic NPA fixtures.",
    counts: { total_events: 232, genuine_app_events: 180, npa_synthetic_contract_fixtures: 45, negative_control_fixtures: 7 },
    total: 2,
    page: 1,
    page_size: 20,
    total_pages: 1,
    items: [
      {
        event_id: "EVT_0002_BABEE011",
        sequence_index: 2,
        simulated_arrival_time: "2026-11-01T12:05:00Z",
        original_event_time_or_step: 652,
        simulated_bank_id: "client_2",
        event_domain: "PAYMENT_TRANSACTION",
        source_provenance: "ORIGINAL DATASET",
        source_namespace: "paysim_original_test_origin",
        original_partition_role: "ORIGINAL_GLOBAL_TEST",
        experiment_partition_role: "TEST_ORIGIN_FEEDBACK_CANDIDATE",
        historical_exposure_status: "PREVIOUSLY_INSPECTED_TEST",
        feature_schema_version: "app_39_ablated_v1",
        feature_compatibility: "APP 39-feature (39/39)",
        feature_count: 39,
        schema_validation_status: "VALID_COMPLETE",
        routing_status: "APP_ONLY",
        routing_assessment: "ELIGIBLE_APP",
        executed_model_version: "APP_B_v1",
        verification_status: "FEEDBACK_CANDIDATE",
        is_synthetic_fixture: false,
        is_negative_control: false,
        labels_stripped: true,
        features_preview: { amount: 25000 },
        all_features: { amount: 25000 },
        data_provenance: {},
      },
    ],
  });

  vi.mocked(socApi.listRecoveryRoutingRecords).mockResolvedValue({
    labels_used_in_routing: false,
    cross_model_probability_warning: "Never compare APP and NPA scores.",
    summary_counts: {
      total: 232,
      ORIGINAL_APP_INFERENCE: 181,
      NPA_FIXTURE_ONLY_INFERENCE: 45,
      INCOMPATIBLE_INPUTS_ABSTAINED: 6,
      UNAUTHORIZED_MODEL_EXECUTION: 0,
    },
    total: 1,
    page: 1,
    page_size: 20,
    total_pages: 1,
    items: [
      {
        record_id: "REC_1",
        event_id: "EVT_0002_BABEE011",
        sequence_index: 2,
        simulated_bank_id: "client_2",
        event_domain: "PAYMENT_TRANSACTION",
        execution_category: "ORIGINAL_APP_INFERENCE",
        provenance_badge: "ORIGINAL DATASET",
        routing_policy_version: "SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0",
        routing_outcome: "APP_ONLY",
        routing_assessment: "ELIGIBLE_APP",
        eligible_model_families: ["APP"],
        selected_models: ["APP"],
        executed_model_family: "APP",
        executed_model_version: "APP_B_v1",
        executed_real_inference: true,
        execution_scope: "GENUINE_APP_TEST_ORIGIN_INFERENCE",
        domain_compatibility: { APP: true, NPA: false },
        feature_sufficiency: {
          APP: { coverage: 1, compatible: 39, required: 39, mandatory_status: "PASSED" },
          NPA: { coverage: 0, compatible: 0, required: 35, mandatory_status: "FAILED" },
        },
        routing_explanation: "Routed to APP_B_v1.",
        app_fraud_probability: 0.998653,
        npa_fixture_score_uncalibrated: null,
        score_semantics: "APP LightGBM fraud probability (APP_B_v1)",
        operating_threshold: 0.998786,
        predicted_class: 0,
        decision_label: "CHALLENGE",
        risk_level: "HIGH",
        abstention_status: null,
        abstention_reason: null,
        failed_gates: [],
        npa_three_state: null,
        labels_used_in_routing: false,
      },
    ],
  });

  vi.mocked(socApi.getRecoveryVerificationPublic).mockResolvedValue({
    labels_exposed: false,
    privileged_audit_required_for_outcomes: true,
    simulated_clock: { current_time_utc: "2026-11-09T12:00:00Z" },
    totals: {
      app_eligible_feedback_rows: 180,
      app_pending_verification: 0,
      app_verification_due: 0,
      npa_total_events: 45,
    },
    per_bank_summary: {
      client_1: {
        bank_id: "client_1",
        app_total_events: 82,
        app_eligible_feedback: 81,
        app_training_ineligible: 1,
        app_pending_verification: 0,
        app_verification_due: 0,
        npa_synthetic_fixtures: 9,
        npa_ground_truth_status: "NO_AUTHORIZED_GROUND_TRUTH",
        npa_eligible_feedback: 0,
        hybrid_fl_total_verified_rows: 5453,
        hybrid_local_residual_trees: 2,
        hybrid_local_update_executed: true,
        bank_isolation_note: "Isolated SQLite.",
      },
      client_2: {
        bank_id: "client_2",
        app_total_events: 54,
        app_eligible_feedback: 54,
        app_training_ineligible: 0,
        app_pending_verification: 0,
        app_verification_due: 0,
        npa_synthetic_fixtures: 12,
        npa_ground_truth_status: "NO_AUTHORIZED_GROUND_TRUTH",
        npa_eligible_feedback: 0,
        hybrid_fl_total_verified_rows: 7077,
        hybrid_local_residual_trees: 2,
        hybrid_local_update_executed: true,
        bank_isolation_note: "Isolated SQLite.",
      },
      client_3: {
        bank_id: "client_3",
        app_total_events: 45,
        app_eligible_feedback: 45,
        app_training_ineligible: 0,
        app_pending_verification: 0,
        app_verification_due: 0,
        npa_synthetic_fixtures: 24,
        npa_ground_truth_status: "NO_AUTHORIZED_GROUND_TRUTH",
        npa_eligible_feedback: 0,
        hybrid_fl_total_verified_rows: 4877,
        hybrid_local_residual_trees: 2,
        hybrid_local_update_executed: true,
        bank_isolation_note: "Isolated SQLite.",
      },
    },
    npa_policy_notice: "NO_AUTHORIZED_GROUND_TRUTH",
    app_events_total: 1,
    page: 1,
    page_size: 20,
    total_pages: 1,
    app_events: [],
    npa_fixtures_count: 45,
    npa_fixtures_preview: [],
  });

  vi.mocked(socApi.authorizeHistoricalVerificationAudit).mockResolvedValue({
    authorization_mode: "SERVER_VERIFIED_PRIVILEGED_AUDIT",
    historical_r4_completed_evidence: true,
    overall_strict_confusion: { TP: 34, TN: 143, FP: 0, FN: 3 },
    overall_strict_metrics: {},
    overall_standard_metrics: {},
    per_bank_outcomes: {},
    strict_false_negatives_count: 3,
    strict_false_negatives: [
      {
        event_id: "EVT_0002_BABEE011",
        simulated_bank_id: "client_2",
        original_step: 652,
        model_version: "APP_B_v1",
        original_prediction_probability: 0.998653,
        operating_threshold_strict: 0.998786,
        operating_threshold_standard: 0.001162,
        predicted_class_strict: 0,
        predicted_class_standard: 1,
        verified_label: 1,
        classification_outcome_strict: "FN",
        classification_outcome_standard: "TP",
        correct_strict: false,
        scheduled_verification_due_utc: "2026-11-08T12:00:00Z",
        verified_at_utc: "2026-11-09T12:00:00Z",
        feedback_training_eligible: true,
        fl_consumption_provenance: "READ_ONLY_FEDGBDT_HYBRID_APP_FL_HYBRID_R5_v1",
      },
    ],
    verified_records: [],
    npa_ground_truth_status: "NO_AUTHORIZED_GROUND_TRUTH",
  });

  vi.mocked(socApi.getRecoveryFLShowcase).mockResolvedValue({
    generated_at: "2026-11-22T00:00:00Z",
    read_only_historical_evidence: true,
    training_executed_by_this_request: false,
    algorithm: "FedGBDT-Hybrid",
    privacy_classification: "NON_DP_FEDGBDT_HYBRID",
    dp_enabled: false,
    deployed_inference_version: "APP_B_v1",
    original_app_lineage: {
      deployed_inference_version: "APP_B_v1",
      active_fl_version: "APP_FL_v1",
      historical_versions: [
        {
          model_version: "APP_B_v1",
          cohort_group: "ORIGINAL_BASELINE",
          parent_model_version: null,
          promotion_status: "deployed",
          is_deployed: true,
          is_active_fl: false,
          num_trees: 4,
          training_round: 0,
          training_method: "Original Centralized Baseline",
          created_at: null,
          val_pr_auc: null,
          val_roc_auc: null,
        },
        {
          model_version: "APP_FL_v1",
          cohort_group: "HISTORICAL_ORIGINAL_FL",
          parent_model_version: "APP_B_v1",
          promotion_status: "validated",
          is_deployed: false,
          is_active_fl: true,
          num_trees: 10,
          training_round: 1,
          training_method: "Original FedGBDT-Hybrid",
          created_at: null,
          val_pr_auc: null,
          val_roc_auc: null,
        },
      ],
      hybrid_experiment_candidate: {
        model_version: "APP_FL_HYBRID_R5_v1",
        parent_model_version: "APP_B_v1",
        governed_decision: "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED",
        trees_before: 4,
        trees_after: 10,
        privacy_classification: "NON_DP_FEDGBDT_HYBRID",
        dp_enabled: false,
        is_deployed: false,
      },
      historical_vs_hybrid_distinction: "Separated cleanly.",
    },
    hybrid_experiment: {
      available: true,
      preregistered_plan: {
        local_trees_per_round: 2,
        privacy_disclosure: "NON_DP_FEDGBDT_HYBRID: raw bank data stays bank-local, not formally DP.",
      },
      sufficiency_and_expansion_audit: {
        approved_pool_expansion_plan: {
          expansion_applied: true,
          total_pool_rows: 17407,
          existing_r4_verified_rows_preserved: 180,
          additional_unused_pool_rows: 17227,
          natural_prevalence: 0.02183,
        },
      },
      three_bank_clients: {
        client_1: {
          r4_original_180_rows: 81,
          approved_pool_expansion_rows: 5372,
          total_verified_rows: 5453,
          positives: 77,
          negatives: 5376,
          prevalence: 0.014121,
          local_update_executed: true,
          local_trees_before: 4,
          local_trees_after: 6,
          local_residual_trees_trained: 2,
          local_shared_changed_leaves: 42,
          verified_strict_outcomes_pre_fl: { TP: 72, TN: 5373, FP: 3, FN: 5 },
        },
      },
      fl_round_evidence: {
        candidate_artifacts: {
          candidate_version: "APP_FL_HYBRID_R5_v1",
          parent_model_version: "APP_B_v1",
          model_txt_sha256: "066807c3176128003bdfcf2b05a71c17be51db25",
          strategy_validation_gate_passed: true,
          promotion_status_in_sandbox: "validated",
          reload_max_abs_diff: 0.0,
          flower_elapsed_sec: 9.39,
          aggregation_metadata: {
            leaf_aggregation_mode: "hessian",
            selected_shared_leaf_step: 0.1,
            selected_residual_tree_scale: 0.5,
            trees_pruned_count: 0,
            normalized_client_weights: [0.313265, 0.406561, 0.280175],
          },
        },
        model_diff: {
          parent_num_trees: 4,
          candidate_num_trees: 10,
          residual_trees_added: 6,
          shared_changed_leaves: 50,
          shared_total_leaves: 124,
          shared_leaf_delta_l2_norm: 0.035566,
          shared_leaf_delta_linf_norm: 0.024618,
        },
      },
      evaluation: {
        candidate_validation_cohort: {
          sample_count: 9012,
          positives: 152,
          class_prevalence: 0.016866,
          calibrated_operating_point_comparison: {
            parent: { roc_auc: 0.999575, pr_auc: 0.951765, at_01_fpr: { threshold: 0.998786, recall: 0.9605, precision: 0.9481, fpr: 0.000903, tp: 146, fp: 8, tn: 8852, fn: 6 } },
            candidate: { roc_auc: 0.999668, pr_auc: 0.949168, at_01_fpr: { threshold: 0.997426, recall: 1.0, precision: 0.9806, fpr: 0.000339, tp: 152, fp: 3, tn: 8857, fn: 0 } },
            pr_auc_delta: -0.002597,
            recall_01_delta: 0.039474,
          },
          fixed_threshold_comparison: {
            parent: { roc_auc: 0.999575, pr_auc: 0.951765, at_01_fpr: { threshold: 0.998786, recall: 0.9605, precision: 0.9481, fpr: 0.000903, tp: 146, fp: 8, tn: 8852, fn: 6 } },
            candidate: { roc_auc: 0.999668, pr_auc: 0.949168, at_01_fpr: { threshold: 0.998786, recall: 0.9539, precision: 0.9797, fpr: 0.000339, tp: 145, fp: 3, tn: 8857, fn: 7 } },
            pr_auc_delta: -0.002597,
            recall_01_delta: -0.006579,
          },
        },
        retrospective_final_evaluation: {
          designation: "PREVIOUSLY_EXPOSED_RETROSPECTIVE_FINAL_EVALUATION",
          sample_count: 4485,
          positives: 486,
          class_prevalence: 0.108361,
          calibrated_operating_point_comparison: {
            parent: { roc_auc: 0.995093, pr_auc: 0.978485, at_01_fpr: { threshold: 0.998786, recall: 0.91358, precision: 0.98667, fpr: 0.0015, tp: 444, fp: 6, tn: 3993, fn: 42 } },
            candidate: { roc_auc: 0.996965, pr_auc: 0.980972, at_01_fpr: { threshold: 0.997426, recall: 0.979424, precision: 0.99374, fpr: 0.00075, tp: 476, fp: 3, tn: 3996, fn: 10 } },
            pr_auc_delta: 0.002486,
            recall_01_delta: 0.065844,
          },
          fixed_threshold_comparison: {
            parent: { roc_auc: 0.995093, pr_auc: 0.978485, at_01_fpr: { threshold: 0.998786, recall: 0.91358, precision: 0.98667, fpr: 0.0015, tp: 444, fp: 6, tn: 3993, fn: 42 } },
            candidate: { roc_auc: 0.996965, pr_auc: 0.980972, at_01_fpr: { threshold: 0.998786, recall: 0.899177, precision: 0.99318, fpr: 0.00075, tp: 437, fp: 3, tn: 3996, fn: 49 } },
            pr_auc_delta: 0.002486,
            recall_01_delta: -0.014403,
          },
          bootstrap_95_ci: {},
          per_bank_calibrated_breakdown: {},
        },
      },
      governance_decision: {
        governed_candidate_decision: "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED",
        shadow_inference_comparisons: [],
      },
    },
    hybrid_evaluation_summary: MOCK_HYBRID_SUMMARY,
    npa_fl_readiness: {
      npa_fl_readiness_verdict: "NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK",
      fl_executed: false,
      parent_model: { model_id: "NPA_REF_LGBM_50", provenance: "NON_PRIVATE_REFERENCE" },
      infrastructure_inventory: { all_core_modules_present: true },
      data_authorization: { status: "BLOCKED_PENDING_OWNER_AUTHORIZATION", reason: "Owner authorization unconfirmed." },
      r4_npa_feedback_state: { synthetic_contract_fixtures_preserved: 45 },
    },
  });

  vi.mocked(socApi.getRecoveryGovernance).mockResolvedValue({
    generated_at: "2026-11-22T00:00:00Z",
    auto_promotion_enabled: false,
    bypass_promote_button_allowed: false,
    deployed_inference_version: "APP_B_v1",
    hybrid_candidate_version: "APP_FL_HYBRID_R5_v1",
    privacy_classification: "NON_DP_FEDGBDT_HYBRID",
    dp_enabled: false,
    hybrid_governed_decision: "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED",
    hybrid_governed_rationale: "Non-DP promotion blocked by production policy allow_non_dp_promotion=False.",
    four_stage_separation: [
      { stage_id: "STRUCTURAL_VERIFICATION", title: "1. Model Structural, Lineage & 39-Feature Verification", status: "PASSED", detail: "Verified 4 -> 10 trees." },
      { stage_id: "PRODUCTION_PROMOTION_AUTHORIZATION", title: "4. Production Promotion Policy Authorization", status: "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED", detail: "APP_B_v1 retained." },
    ],
    hybrid_evaluation_summary: MOCK_HYBRID_SUMMARY,
    historical_app_experiments: [],
    baseline_model: null,
    npa_governance: {
      verdict: "NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK",
      reference_model: "NPA_REF_LGBM_50",
      data_authorization: { status: "BLOCKED_PENDING_OWNER_AUTHORIZATION" },
      protected_data_requirements: ["Owner data-use attestation required."],
    },
  });

  vi.mocked(socApi.getRecoveryDemoState).mockResolvedValue({
    session_id: "r6_demo_test",
    sandbox_isolated: true,
    modifies_r2_r5_artifacts: false,
    triggers_new_fl_training: false,
    selected_bank: "ALL",
    current_step: 1,
    stream_replayed: false,
    routing_inspected: false,
    sandbox_clock_utc: "2026-11-01T12:00:00Z",
    clock_advanced_days: 0,
    sandbox_verification_executed: false,
    replay_count: 0,
    reset_count: 0,
    updated_at_utc: "2026-11-22T00:00:00Z",
    visible_events: [],
    visible_summary: {
      total: 18,
      app_real: 9,
      npa_fixtures: 6,
      abstained: 3,
      awaiting_verification: 9,
      verification_due: 0,
      feedback_candidates: 0,
      npa_no_ground_truth: 6,
      sandbox_outcomes_strict: { TP: 0, TN: 0, FP: 0, FN: 0 },
    },
    completed_hybrid_fl_reference: {
      notice: "Completed original FedGBDT-Hybrid experiment.",
      algorithm: "FedGBDT-Hybrid",
      privacy_classification: "NON_DP_FEDGBDT_HYBRID",
      candidate_version: "APP_FL_HYBRID_R5_v1",
      parent_model_version: "APP_B_v1",
      deployed_inference_version: "APP_B_v1",
      trees_before: 4,
      trees_after: 10,
      residual_trees_added: 6,
      governed_decision: "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED",
      final_calibrated_recall_delta: 0.065844,
      final_fixed_recall_delta: -0.014403,
      final_candidate_measured_fpr: 0.00075,
    },
  });
}

describe("SAFARI Restored FedGBDT-Hybrid & Original APP/NPA SOC Dashboard", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setupR6Mocks();
  });

  it("renders Restored Overview with FedGBDT-Hybrid metrics and zero AgentDS or obsolete R5 DP references", async () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("restored-pipeline-overview")).toBeInTheDocument();
    expect(screen.getByText(/232 events/i)).toBeInTheDocument();
    expect(screen.getAllByText(/APP_FL_HYBRID_R5_v1/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED/i)).toBeInTheDocument();
    expect(screen.queryByText(/AGENTDS/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/APP_FL_R5_v1/i)).not.toBeInTheDocument();
  });

  it("renders Banking Event Stream, R3 Routing Records, and Three-Bank Verification with server-authorized 3 FNs", async () => {
    const { unmount } = render(
      <MemoryRouter initialEntries={["/stream"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("stream-events-table")).toBeInTheDocument();
    expect(screen.getByText("EVT_0002_BABEE011")).toBeInTheDocument();
    unmount();

    const r3 = render(
      <MemoryRouter initialEntries={["/routing"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("r3-routing-table")).toBeInTheDocument();
    expect(screen.getByText("0.998653")).toBeInTheDocument();
    r3.unmount();

    render(
      <MemoryRouter initialEntries={["/verification"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("three-bank-cards")).toBeInTheDocument();
    expect(screen.getByText(/5453 rows/i)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("load-authorized-audit-btn"));
    expect(await screen.findByTestId("strict-fn-table")).toBeInTheDocument();
    expect(screen.getByText("EVT_0002_BABEE011")).toBeInTheDocument();
  });

  it("renders FedGBDT-Hybrid FL Showcase, Honest Non-DP Governance (no Promote bypass), and End-to-End Demo modes", async () => {
    const fl = render(
      <MemoryRouter initialEntries={["/federated-learning"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("federated-learning-page")).toBeInTheDocument();
    expect(screen.getAllByText(/NON_DP_FEDGBDT_HYBRID/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/0\.0750%/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/97\.94%/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/APP_FL_R5_v1/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("eval-mode-fixed"));
    expect(screen.getAllByText(/89\.92%/).length).toBeGreaterThan(0);
    fl.unmount();

    const gov = render(
      <MemoryRouter initialEntries={["/governance"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("four-stage-governance")).toBeInTheDocument();
    expect(screen.getAllByText(/NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED/).length).toBeGreaterThan(0);
    expect(screen.queryByRole("button", { name: /promote/i })).not.toBeInTheDocument();
    gov.unmount();

    render(
      <MemoryRouter initialEntries={["/demo-walkthrough"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("historical-evidence-view")).toBeInTheDocument();
    expect(screen.getAllByText(/APP_FL_HYBRID_R5_v1/).length).toBeGreaterThan(0);
    fireEvent.click(screen.getByTestId("mode-interactive-btn"));
    expect(await screen.findByTestId("interactive-demo-view")).toBeInTheDocument();
  });
});
