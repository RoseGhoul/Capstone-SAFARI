import React from "react";
import { MemoryRouter } from "react-router-dom";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";
import { socApi } from "../api/socClient";

vi.mock("../api/socClient", () => ({
  socApi: {
    getOverview: vi.fn(),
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
  },
}));

const MOCK_SAMPLES = {
  routing_policy_version: "SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0",
  dataset_source: "safari_native_schema_controls (APP 39-feature & NPA 35-feature)",
  labels_stripped: true,
  samples: [
    {
      sample_id: "control_sparse_payment_enrichment",
      label: "Sparse Payment Event (Missing Mandatory CoP & Balance Features)",
      category: "NATIVE_CONTROL",
      event: {
        event_id: "CTRL_SPARSE_PAY_001",
        source_record_id: "CTRL_SPARSE_PAY_001",
        customer_id: "SYN_CUST_SPARSE_01",
        simulated_bank_id: "client_1",
        event_type: "PAYMENT_TRANSACTION" as const,
        event_timestamp: "2026-11-21T14:22:00",
        source_dataset: "safari_native_schema_control",
      },
    },
    {
      sample_id: "control_native_composite",
      label: "Native Control — Composite Customer Context",
      category: "NATIVE_CONTROL",
      event: {
        event_id: "CTRL_NATIVE_BOTH_001",
        source_record_id: "CTRL_NATIVE_BOTH_001",
        customer_id: "SYN_CUST_COMP_01",
        simulated_bank_id: "client_3",
        event_type: "COMPOSITE_CUSTOMER_CONTEXT" as const,
        event_timestamp: "2025-05-12T23:59:59",
        source_dataset: "safari_native_schema_control",
      },
    },
  ],
};

const MOCK_SPARSE_PREVIEW = {
  event_id: "CTRL_SPARSE_PAY_001",
  source_record_id: "CTRL_SPARSE_PAY_001",
  event_domain: "PAYMENT_TRANSACTION" as const,
  simulated_bank_id: "client_1",
  event_timestamp: "2026-11-21T14:22:00",
  source_dataset: "safari_native_schema_control",
  available_feature_count: 20,
  routing_outcome: "NEITHER" as const,
  selected_models: [],
  authorized_inference_models: [],
  routing_policy_version: "SAFARI_R1_ROUTER_v1.0",
  coverage_threshold: 0.8,
  abstention_reason: "Neither APP nor NPA passed routing eligibility.",
  per_model_decisions: {
    APP: {
      event_id: "AGT_TXN_001",
      event_domain: "PAYMENT_TRANSACTION" as const,
      model_id: "APP" as const,
      deployed_model_version: "APP_B_v1",
      domain_eligible: true,
      model_eligible: false,
      feature_coverage: 0.3846,
      compatible_feature_count: 15,
      required_feature_count: 39,
      coverage_threshold: 0.8,
      weighted_feature_coverage: null,
      weighted_coverage_note: "Not computed.",
      mandatory_features_required: ["amount", "type", "cop_result"],
      mandatory_features_present: ["amount"],
      mandatory_features_missing: ["type", "cop_result"],
      mandatory_feature_status: "FAILED" as const,
      missing_or_incompatible_features: ["type", "cop_result", "call_before_transaction"],
      incompatible_categorical_values: { type: "Channel='ATM' incompatible" },
      semantic_warnings: ["General retail fraud != APP scam fraud."],
      routing_reason: "Mandatory APP features failed (type, cop_result); feature coverage=38.5%.",
      selected: false,
      model_availability: "INSUFFICIENT_FEATURES" as const,
      inference_authorized: false,
      inference_status_label: "ABSTAIN — INSUFFICIENT_FEATURES",
      feedback_destination: {
        model_id: "APP",
        simulated_bank_id: "client_1",
        bank_local_feedback_queue: "client_1.app_feedback_ledger",
        target_label_domain: "APP_CONFIRMED_SCAM_OR_LEGITIMATE",
        verification_cadence: "weekly_analyst_investigation",
        verification_delay_days: 7,
        eligible_for_future_fl: true,
        fl_readiness_note: "Read-only in Stage R1.",
      },
      routing_policy_version: "SAFARI_R1_ROUTER_v1.0",
    },
    NPA: {
      event_id: "AGT_TXN_001",
      event_domain: "PAYMENT_TRANSACTION" as const,
      model_id: "NPA" as const,
      deployed_model_version: "NPA_REF_LGBM_50_v1",
      domain_eligible: false,
      model_eligible: false,
      feature_coverage: 0.0,
      compatible_feature_count: 0,
      required_feature_count: 35,
      coverage_threshold: 0.8,
      weighted_feature_coverage: null,
      weighted_coverage_note: "Not computed.",
      mandatory_features_required: ["EXT_SOURCE_2", "AGE_YEARS", "AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL"],
      mandatory_features_present: [],
      mandatory_features_missing: ["EXT_SOURCE_2", "AGE_YEARS", "AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL"],
      mandatory_feature_status: "NOT_APPLICABLE" as const,
      missing_or_incompatible_features: ["EXT_SOURCE_2", "AMT_CREDIT"],
      incompatible_categorical_values: {},
      semantic_warnings: [],
      routing_reason: "DOMAIN_MISMATCH: PAYMENT_TRANSACTION is outside NPA credit-risk domain.",
      selected: false,
      model_availability: "DOMAIN_MISMATCH" as const,
      inference_authorized: false,
      inference_status_label: "ABSTAIN — DOMAIN_MISMATCH",
      feedback_destination: {
        model_id: "NPA",
        simulated_bank_id: "client_1",
        bank_local_feedback_queue: "client_1.npa_credit_performance_ledger",
        target_label_domain: "CREDIT_DEFAULT_OR_PERFORMING_LONG_HORIZON",
        verification_cadence: "long_term_delinquency_performance_window_30_to_180_days",
        verification_delay_days: 90,
        eligible_for_future_fl: false,
        fl_readiness_note: "Not routed to NPA.",
      },
      routing_policy_version: "SAFARI_R1_ROUTER_v1.0",
    },
  },
  feedback_destinations: {
    APP: {
      model_id: "APP",
      simulated_bank_id: "client_1",
      bank_local_feedback_queue: "client_1.app_feedback_ledger",
      target_label_domain: "APP_CONFIRMED_SCAM_OR_LEGITIMATE",
      verification_cadence: "weekly_analyst_investigation",
      verification_delay_days: 7,
      eligible_for_future_fl: true,
      fl_readiness_note: "Read-only in Stage R1.",
    },
    NPA: {
      model_id: "NPA",
      simulated_bank_id: "client_1",
      bank_local_feedback_queue: "client_1.npa_credit_performance_ledger",
      target_label_domain: "CREDIT_DEFAULT_OR_PERFORMING_LONG_HORIZON",
      verification_cadence: "long_term_delinquency_performance_window_30_to_180_days",
      verification_delay_days: 90,
      eligible_for_future_fl: false,
      fl_readiness_note: "Not routed to NPA.",
    },
  },
};

const MOCK_COMPOSITE_ANALYZE = {
  routing: {
    ...MOCK_SPARSE_PREVIEW,
    event_id: "CTRL_NATIVE_BOTH_001",
    event_domain: "COMPOSITE_CUSTOMER_CONTEXT" as const,
    simulated_bank_id: "client_3",
    routing_outcome: "BOTH_APP_AND_NPA" as const,
    selected_models: ["APP", "NPA"],
    authorized_inference_models: ["APP"],
    abstention_reason: null,
    per_model_decisions: {
      APP: {
        ...MOCK_SPARSE_PREVIEW.per_model_decisions.APP,
        model_eligible: true,
        feature_coverage: 1.0,
        compatible_feature_count: 39,
        mandatory_feature_status: "PASSED" as const,
        mandatory_features_present: ["amount", "type", "cop_result"],
        mandatory_features_missing: [],
        missing_or_incompatible_features: [],
        model_availability: "READY" as const,
        inference_authorized: true,
        inference_status_label: "READY — LIVE INFERENCE AUTHORIZED",
      },
      NPA: {
        ...MOCK_SPARSE_PREVIEW.per_model_decisions.NPA,
        domain_eligible: true,
        model_eligible: true,
        feature_coverage: 1.0,
        compatible_feature_count: 35,
        mandatory_feature_status: "PASSED" as const,
        mandatory_features_present: ["EXT_SOURCE_2", "AGE_YEARS", "AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL"],
        mandatory_features_missing: [],
        missing_or_incompatible_features: [],
        model_availability: "RESTRICTED" as const,
        inference_authorized: false,
        inference_status_label: "ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED",
      },
    },
  },
  predictions: {
    APP: {
      model_id: "APP",
      status: "PREDICTED" as const,
      status_label: "LIVE PREDICTION EXECUTED",
      executed_real_inference: true,
      model_version: "APP_B_v1",
      reason: "Executed live inference via authorized APPFraudPredictor.",
      prediction: {
        model_version: "APP_B_v1",
        fraud_probability: 0.9994,
        decision: "BLOCK_TRANSACTION",
        risk_level: "CRITICAL_RISK",
        key_risk_drivers: ["Confirmation of Payee (CoP) mismatch warning was manually bypassed"],
      },
    },
    NPA: {
      model_id: "NPA",
      status: "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED" as const,
      status_label: "ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED",
      executed_real_inference: false,
      model_version: "NPA_REF_LGBM_50_v1",
      reason: "Home Credit NPA_REF_LGBM_50 is restricted.",
      prediction: null,
    },
  },
  audit_notice: "Authorized models only.",
  test_classification: "ROUTER_AND_AUTHORIZED_INFERENCE_EXECUTION",
};

describe("SAFARI Routing Inspector (APP & NPA Policy V2)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(socApi.getRoutingSamples).mockResolvedValue(MOCK_SAMPLES);
    vi.mocked(socApi.previewRouting).mockResolvedValue(MOCK_SPARSE_PREVIEW);
    vi.mocked(socApi.analyzeRouting).mockResolvedValue(MOCK_COMPOSITE_ANALYZE);
  });

  it("renders incoming banking event, side-by-side APP/NPA eligibility, honest abstention, and read-only feedback destinations", async () => {
    render(
      <MemoryRouter initialEntries={["/routing"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByTestId("incoming-event-panel")).toBeInTheDocument();
    });

    expect(screen.getByText("CTRL_SPARSE_PAY_001")).toBeInTheDocument();
    expect(screen.getByText("PAYMENT_TRANSACTION")).toBeInTheDocument();
    expect(screen.getByText("client_1")).toBeInTheDocument();
    expect(screen.getByTestId("eligibility-card-APP")).toBeInTheDocument();
    expect(screen.getByTestId("eligibility-card-NPA")).toBeInTheDocument();
    expect(screen.getAllByText(/38\.5%/).length).toBeGreaterThan(0);
    expect(screen.getAllByText(/ABSTAIN — INSUFFICIENT_FEATURES/).length).toBeGreaterThan(0);
    expect(screen.getByText("client_1.app_feedback_ledger")).toBeInTheDocument();
    expect(screen.getByText("client_1.npa_credit_performance_ledger")).toBeInTheDocument();
    expect(screen.getByText(/NO FEEDBACK SUBMISSION OR FL TRAINING IN STAGE R1/)).toBeInTheDocument();
  });

  it("displays live APP prediction and ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED for restricted NPA on composite analyze", async () => {
    render(
      <MemoryRouter initialEntries={["/routing"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Run Authorized Analysis" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Run Authorized Analysis" }));

    await waitFor(() => {
      expect(screen.getByText("BLOCK_TRANSACTION")).toBeInTheDocument();
    });

    expect(screen.getByText("99.94%")).toBeInTheDocument();
    expect(screen.getAllByText("ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED").length).toBeGreaterThan(0);
  });
});
