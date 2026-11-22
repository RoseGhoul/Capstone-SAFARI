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
  },
}));

const MOCK_ALERT = {
  contract_version: "safari-soc-v1",
  alert_id: "ALT-DEMO0001",
  event_id: "EVT-DEMO000001",
  source_model: "APP",
  timestamp: "2026-11-20T12:00:00Z",
  severity: "CRITICAL" as const,
  reason: "APP fraud probability (0.9994) reached strict 0.1% FPR block threshold.",
  policy_id: "APP_VERIFIED_STRICT_01_FPR_POLICY",
  policy_label: "VERIFIED_APP_THRESHOLD_POLICY",
  model_score: 0.9994,
  score_semantics: "APP LightGBM fraud probability score (0..1)",
  status: "NEW" as const,
  assigned_analyst: null,
  bank_id: "client_2",
  demo_mode: true,
  updated_at: "2026-11-20T12:00:00Z",
};

const MOCK_CASE = {
  contract_version: "safari-soc-v1",
  case_id: "CASE-1001",
  alert_id: "ALT-DEMO0001",
  status: "INVESTIGATING" as const,
  assigned_to: "analyst_tier1",
  created_at: "2026-11-20T12:02:00Z",
  updated_at: "2026-11-20T12:05:00Z",
  disposition: null,
  notes: [
    {
      note_id: "note_1",
      case_id: "CASE-1001",
      author: "analyst_tier1",
      content: "Synthetic callback verification pending.",
      created_at: "2026-11-20T12:03:00Z",
    },
  ],
  status_history: [
    {
      history_id: "hist_1",
      entity_type: "CASE" as const,
      entity_id: "CASE-1001",
      from_status: null,
      to_status: "INVESTIGATING",
      changed_by: "analyst_tier1",
      reason: "Investigation opened",
      changed_at: "2026-11-20T12:02:00Z",
    },
  ],
};

function setupDefaultMocks() {
  vi.mocked(socApi.getOverview).mockResolvedValue({
    generated_at: "2026-11-20T12:10:00Z",
    filters_applied: {},
    kpis: {
      total_analyzed_events: 20,
      total_generated_alerts: 12,
      open_alerts: 9,
      high_critical_alerts: 7,
      active_investigations: 2,
      resolved_cases: 2,
      models_online_live: 1,
      models_demo_only: 1,
      models_pending_integration: 2,
      models_total: 4,
    },
    data_source_breakdown: { synthetic_demo_events: 14, live_api_evaluated_events: 6 },
    events_over_time: [{ bucket: "2026-11-20", count: 20 }],
    alerts_over_time: [{ bucket: "2026-11-20", count: 12 }],
    severity_distribution: [
      { severity: "CRITICAL", count: 4 },
      { severity: "HIGH", count: 3 },
      { severity: "MEDIUM", count: 5 },
    ],
    events_by_model: [
      { model: "APP", events: 11, alerts: 5 },
      { model: "NPA", events: 3, alerts: 3 },
    ],
    alerts_by_model: [
      { model: "APP", count: 5 },
      { model: "NPA", count: 3 },
    ],
    status_distribution: [{ status: "NEW", count: 7 }],
    bank_distribution: [{ bank_id: "client_1", events: 8, alerts: 4 }],
    recent_alerts: [MOCK_ALERT],
  });

  vi.mocked(socApi.listAlerts).mockResolvedValue({
    items: [MOCK_ALERT],
    total: 1,
    page: 1,
    page_size: 10,
    total_pages: 1,
  });

  vi.mocked(socApi.getAlertDetail).mockResolvedValue({
    alert: MOCK_ALERT,
    event: {
      contract_version: "safari-soc-v1",
      event_id: "EVT-DEMO000001",
      event_type: "APP_TRANSACTION",
      timestamp: "2026-11-20T12:00:00Z",
      source: "LIVE_APP_API",
      bank_id: "client_2",
      model_id: "APP",
      model_version: "APP_B_v1",
      model_provenance: "LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT",
      demo_mode: true,
      evaluation_status: "EVALUATED",
      summary: "Synthetic coached APP transfer",
      payload_preview: { amount_inr: 95000 },
      created_at: "2026-11-20T12:00:00Z",
      prediction: {
        model_id: "APP",
        model_version: "APP_B_v1",
        provenance: "LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT",
        prediction_type: "APP_FRAUD_PROBABILITY",
        raw_model_score: 0.9994,
        score_semantics: "APP LightGBM fraud probability score",
        calibrated: false,
        threshold: 0.998786,
        threshold_source: "APP_B_v1 strict_01_fpr",
        prediction_status: "FLAGGED",
        explainability_status: "RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP",
        risk_drivers: ["CoP mismatch override"],
      },
    },
    related_case: null,
    timeline: [],
    detection_policy: { policy_id: "APP_VERIFIED_STRICT_01_FPR_POLICY" },
  });

  vi.mocked(socApi.listCases).mockResolvedValue({
    items: [MOCK_CASE],
    total: 1,
    page: 1,
    page_size: 50,
    total_pages: 1,
  });

  vi.mocked(socApi.getCaseDetail).mockResolvedValue({
    case: MOCK_CASE,
    alert: MOCK_ALERT,
    event: null,
  });

  vi.mocked(socApi.updateCase).mockResolvedValue({
    ...MOCK_CASE,
    status: "ESCALATED",
    disposition: "ESCALATED_TIER2_FRAUD_OPS",
  });

  vi.mocked(socApi.addCaseNote).mockResolvedValue({
    note_id: "note_2",
    case_id: "CASE-1001",
    author: "analyst_tier1",
    content: "Escalated after review",
    created_at: "2026-11-20T12:08:00Z",
  });

  vi.mocked(socApi.getModels).mockResolvedValue({
    generated_at: "2026-11-20T12:10:00Z",
    demo_mode_banner: "LOCAL SOC DEMO MODE — Read-Only Registry",
    models: [
      {
        model_id: "APP",
        model_name: "Authorized Push Payment Fraud Detector",
        domain: "Payment Fraud",
        model_version: "APP_B_v1",
        deployed_inference_version: "APP_B_v1",
        available_fl_candidate: "APP_FL_v1",
        fl_candidate_deployed: false,
        integration_status: "ONLINE_ACTIVE",
        serving_ready: true,
        dashboard_demo_ready: true,
        provenance: "LIVE_LOCAL_BASELINE_INFERENCE",
        last_successful_inference: "2026-11-20T12:00:00Z",
        availability_error: null,
        metrics_scope_notice: "Historical offline metrics — NOT real-time.",
        verified_historical_metrics: {},
        federated_learning_status: "APP_FL_v1 validated, not deployed.",
        data_rights_notice: null,
        endpoint: "/predict/app",
      },
      {
        model_id: "NPA",
        model_name: "Non-Performing Asset Credit Risk Detector",
        domain: "Credit Default Risk",
        model_version: "NPA_REF_LGBM_50",
        deployed_inference_version: "NPA_SYNTHETIC_DEMO_ADAPTER_v1 (SOC Demo)",
        available_fl_candidate: "PENDING (Protected DP-FL Run 1 NOT EXECUTED)",
        fl_candidate_deployed: false,
        integration_status: "REFERENCE_READY_SOC_DEMO_MOCKED",
        serving_ready: true,
        dashboard_demo_ready: true,
        provenance: "NON_PRIVATE_REFERENCE | SYNTHETIC_DEMONSTRATION_ONLY",
        last_successful_inference: null,
        availability_error: null,
        metrics_scope_notice: "Synthetic demo adapter used in SOC UI.",
        verified_historical_metrics: {},
        federated_learning_status: "Protected DP-FL Run 1: PENDING.",
        data_rights_notice: "Home Credit competition rules unresolved.",
        endpoint: "/api/v1/soc/workbench/npa-demo",
      },
      {
        model_id: "ATO",
        model_name: "Account Takeover Detector",
        domain: "ATO",
        model_version: null,
        deployed_inference_version: null,
        available_fl_candidate: null,
        fl_candidate_deployed: false,
        integration_status: "OFFLINE_ARTIFACT_ONLY",
        serving_ready: false,
        dashboard_demo_ready: false,
        provenance: "OFFLINE_ARTIFACT_NOT_INTEGRATED",
        last_successful_inference: null,
        availability_error: "No live /predict/ato endpoint.",
        metrics_scope_notice: "Not integrated.",
        verified_historical_metrics: {},
        federated_learning_status: "NOT_STARTED",
        data_rights_notice: null,
        endpoint: "/predict/ato",
      },
      {
        model_id: "MULE",
        model_name: "Mule-Account Detector",
        domain: "Graph",
        model_version: null,
        deployed_inference_version: null,
        available_fl_candidate: null,
        fl_candidate_deployed: false,
        integration_status: "OFFLINE_ARTIFACT_ONLY",
        serving_ready: false,
        dashboard_demo_ready: false,
        provenance: "OFFLINE_ARTIFACT_NOT_INTEGRATED",
        last_successful_inference: null,
        availability_error: "No live /predict/mule endpoint.",
        metrics_scope_notice: "Not integrated.",
        verified_historical_metrics: {},
        federated_learning_status: "NOT_STARTED",
        data_rights_notice: null,
        endpoint: "/predict/mule",
      },
    ],
  });

  vi.mocked(socApi.getGovernance).mockResolvedValue({
    generated_at: "2026-11-20T12:10:00Z",
    read_only_notice: "READ-ONLY GOVERNANCE VIEW",
    app_federation: {
      deployed_inference_version: "APP_B_v1",
      active_fl_candidate: "APP_FL_v1",
      fl_candidate_deployed: false,
      deployment_distinction_notice: "APP_FL_v1 is validated, deployed remains APP_B_v1.",
      federation_topology: "3 simulated banks",
      training_method: "FedGBDT-Hybrid",
      client_count: 3,
      training_round: 1,
      training_sample_count: 159567,
      positive_sample_count: 8127,
      verified_historical_metrics: {},
    },
    npa_federation: {
      simulation_topology: "Three simulated non-IID banks",
      architecture: "LightGBM + Flower",
      reference_model: { model_id: "NPA_REF_LGBM_50", provenance: "NON_PRIVATE_REFERENCE" },
      historical_nonprivate_fl_result: { val_roc_auc: 0.740559, val_pr_auc: 0.22651 },
      dp_verification_status: {
        mechanism: "separate_clip_split_gaussian",
        dp_clip_grad: 8.0,
        dp_clip_hess: "35701 / 13004",
        synthetic_rehearsal_status: "VERIFIED",
      },
      projected_privacy_expenditure_not_spent: {
        is_projection_only: true,
        actual_privacy_spent: 0.0,
        projected_add_remove_epsilon: 4.0,
      },
      dataset_rights_status: "UNRESOLVED",
    },
    governance_posture: {
      administrative_controls: "DISABLED_IN_SOC_MVP (Read-Only)",
    },
  });

  vi.mocked(socApi.getWorkbenchPresets).mockResolvedValue({
    demo_mode: true,
    app_presets: {
      app_coached_scam_critical: {
        label: "Coached Scam",
        bank_id: "client_2",
        transaction: { amount: 95000, cop_result: "FAIL", cop_override: 1, call_before_transaction: 1 },
      },
    },
    npa_demo_presets: {
      npa_high_leverage_elevated: {
        label: "Elevated Leverage",
        bank_id: "client_3",
        features: { EXT_SOURCE_2: 0.19, EXT_SOURCE_3: 0.22, LOAN_TO_INCOME_RATIO: 6.78 },
      },
    },
    ato_status: "PENDING_INTEGRATION",
    mule_status: "PENDING_INTEGRATION",
  });

  vi.mocked(socApi.runNpaDemoWorkbench).mockResolvedValue({
    demo_mode: true,
    banner: "SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE",
    model_id: "NPA",
    model_version: "NPA_SYNTHETIC_DEMO_ADAPTER_v1",
    provenance: "SYNTHETIC_DEMONSTRATION_ONLY",
    raw_score: 0.8123,
    score_semantics: "SYNTHETIC DEMONSTRATION SCORE",
    calibrated: false,
    threshold_used: 0.5,
    prediction: 1,
    operating_band: "HIGH_RISK_SYNTHETIC_DEMO",
    explainability_status: "SYNTHETIC_DEMO_DRIVERS_NOT_SHAP",
    explainability_notice: "Heuristic synthetic drivers — NOT SHAP",
    synthetic_drivers: ["High synthetic loan-to-income leverage"],
    data_rights_notice: "Home Credit rights unresolved.",
    recorded_event_id: "EVT-NPA1",
    recorded_alert_id: "ALT-NPA1",
  });

  vi.mocked(socApi.listDemoScenarios).mockResolvedValue({
    demo_mode: true,
    scenarios: [
      {
        scenario_key: "suspicious_app_transfer",
        title: "Suspicious APP Transfer",
        domain: "APP_TRANSACTION",
        model_id: "APP",
        default_bank_id: "client_2",
        expected_severity: "CRITICAL",
        description: "Coached APP transfer",
      },
    ],
  });

  vi.mocked(socApi.getDemoHistory).mockResolvedValue({ items: [] });
}

describe("SAFARI Stage D1 SOC Dashboard Frontend", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setupDefaultMocks();
  });

  it("renders Overview KPIs, synthetic demo banner, recent alerts, and reacts to filters", async () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByText("ALT-DEMO0001")).toBeInTheDocument();
    expect(screen.getByText(/SYNTHETIC DEMO MODE/i)).toBeInTheDocument();
    expect(screen.getByText("20")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Model Filter"), { target: { value: "APP" } });
    await waitFor(() => {
      expect(socApi.getOverview).toHaveBeenCalledWith(expect.objectContaining({ model: "APP" }));
    });
  });

  it("renders Alert Center, supports search/filter, and displays alert details", async () => {
    render(
      <MemoryRouter initialEntries={["/alerts?selected=ALT-DEMO0001"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByText(/APP_VERIFIED_STRICT_01_FPR_POLICY/)).toBeInTheDocument();
    expect(screen.getByText(/RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP/)).toBeInTheDocument();
  });

  it("renders Investigations workbench and persists case escalation and analyst notes", async () => {
    render(
      <MemoryRouter initialEntries={["/investigations?case=CASE-1001"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByText("Synthetic callback verification pending.")).toBeInTheDocument();
    fireEvent.click(screen.getByText("Escalate Case"));
    await waitFor(() => {
      expect(socApi.updateCase).toHaveBeenCalledWith(
        "CASE-1001",
        expect.objectContaining({ status: "ESCALATED" })
      );
    });

    fireEvent.change(screen.getByLabelText("Investigation Note Content"), {
      target: { value: "Escalated after review" },
    });
    fireEvent.click(screen.getByText("Persist Note"));
    await waitFor(() => {
      expect(socApi.addCaseNote).toHaveBeenCalledWith(
        "CASE-1001",
        expect.objectContaining({ content: "Escalated after review" })
      );
    });
  });

  it("renders Model Monitoring with honest APP_B_v1 vs APP_FL_v1, NPA non-deployed DP-FL, and ATO/Mule offline states", async () => {
    render(
      <MemoryRouter initialEntries={["/models"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByText("Authorized Push Payment Fraud Detector")).toBeInTheDocument();
    expect(screen.getAllByText("NOT DEPLOYED").length).toBeGreaterThan(0);
    expect(screen.getByText(/PENDING \(Protected DP-FL Run 1 NOT EXECUTED\)/)).toBeInTheDocument();
    expect(screen.getAllByText("OFFLINE_ARTIFACT_ONLY").length).toBe(2);
    expect(screen.queryByText(/DP_FL_VALIDATED/)).not.toBeInTheDocument();
  });

  it("renders Workbench NPA tab with explicit synthetic demonstration warning", async () => {
    render(
      <MemoryRouter initialEntries={["/workbench"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    fireEvent.click(await screen.findByText("NPA (Synthetic Demo Adapter)"));
    fireEvent.click(screen.getByText("Run Synthetic NPA Demo"));

    expect(
      await screen.findAllByText(/SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE/i)
    ).not.toHaveLength(0);
  });

  it("renders Governance and Demo Controls pages and handles API errors gracefully", async () => {
    render(
      <MemoryRouter initialEntries={["/governance"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByText(/PROJECTION ONLY — ACTUAL DP SPEND = 0/)).toBeInTheDocument();
    expect(screen.getByText(/PROTECTED RUN 1: NOT EXECUTED/)).toBeInTheDocument();

    // Navigate to Demo Controls via collapsible Advanced Tools sidebar group
    fireEvent.click(screen.getByText("Advanced Tools"));
    fireEvent.click(screen.getByText("Demo Controls"));
    expect(await screen.findByText(/Supported Synthetic Scenarios/i)).toBeInTheDocument();

    // Verify error handling on Overview when backend fails
    vi.mocked(socApi.getOverview).mockRejectedValueOnce(new Error("Simulated backend offline"));
    fireEvent.click(screen.getByText("Overview"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Simulated backend offline");
  });
});
