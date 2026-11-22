import React from "react";
import { MemoryRouter } from "react-router-dom";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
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
  },
}));

const MOCK_ALERT_APP = {
  contract_version: "safari-soc-v1",
  alert_id: "ALT-APP001",
  event_id: "EVT-APP001",
  source_model: "APP",
  timestamp: "2026-11-21T12:00:00Z",
  severity: "CRITICAL" as const,
  reason: "APP fraud probability (0.9994) reached strict 0.1% FPR threshold.",
  policy_id: "APP_VERIFIED_STRICT_01_FPR_POLICY",
  policy_label: "VERIFIED_APP_THRESHOLD_POLICY",
  model_score: 0.9994,
  score_semantics: "APP LightGBM fraud probability score",
  status: "NEW" as const,
  assigned_analyst: null,
  bank_id: "client_2",
  demo_mode: true,
  updated_at: "2026-11-21T12:00:00Z",
  incident_id: "INC-GROUP01",
  verification_state: "MODEL_FLAGGED",
  occurrence_count: 2,
};

function setupMocks() {
  vi.mocked(socApi.getOverview).mockResolvedValue({
    generated_at: "2026-11-21T12:10:00Z",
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
    events_over_time: [{ bucket: "2026-11-21", count: 16 }],
    alerts_over_time: [{ bucket: "2026-11-21", count: 10 }],
    severity_distribution: [{ severity: "CRITICAL", count: 4 }],
    events_by_model: [
      { model: "APP", events: 12, alerts: 6 },
      { model: "NPA", events: 3, alerts: 3 },
      { model: "SYSTEM", events: 1, alerts: 1 },
    ],
    alerts_by_model: [
      { model: "APP", count: 6 },
      { model: "NPA", count: 3 },
      { model: "SYSTEM", count: 1 },
    ],
    status_distribution: [{ status: "NEW", count: 6 }],
    bank_distribution: [{ bank_id: "client_2", events: 6, alerts: 4 }],
    recent_alerts: [MOCK_ALERT_APP],
  });

  vi.mocked(socApi.listIncidents).mockResolvedValue({
    items: [
      {
        incident_id: "INC-GROUP01",
        incident_key: "client_2|CUST_C2_ESC|APP|APP_VERIFIED_STRICT_01_FPR_POLICY|2026-11-21",
        primary_alert_id: "ALT-APP001",
        source_model: "APP",
        model_version: "APP_B_v1",
        bank_id: "client_2",
        policy_id: "APP_VERIFIED_STRICT_01_FPR_POLICY",
        highest_severity: "CRITICAL",
        status: "NEW",
        verification_state: "MODEL_FLAGGED",
        reason: "APP fraud probability (0.9994) reached strict 0.1% FPR threshold.",
        latest_score: 0.9994,
        decision_threshold: 0.998786,
        occurrence_count: 2,
        first_seen: "2026-11-21T10:00:00Z",
        last_seen: "2026-11-21T12:00:00Z",
        case_id: null,
        case_status: null,
        alert_ids: ["ALT-APP001", "ALT-APP002"],
        underlying_alerts: [MOCK_ALERT_APP],
      },
    ],
    total: 1,
    total_underlying_alerts: 2,
    page: 1,
    page_size: 10,
    total_pages: 1,
  });

  vi.mocked(socApi.listAlerts).mockResolvedValue({
    items: [MOCK_ALERT_APP],
    total: 1,
    page: 1,
    page_size: 10,
    total_pages: 1,
  });

  vi.mocked(socApi.getAlertDetail).mockResolvedValue({
    alert: MOCK_ALERT_APP,
    event: {
      contract_version: "safari-soc-v1",
      event_id: "EVT-APP001",
      event_type: "APP_TRANSACTION",
      timestamp: "2026-11-21T12:00:00Z",
      source: "LIVE_APP_API",
      bank_id: "client_2",
      model_id: "APP",
      model_version: "APP_B_v1",
      model_provenance: "LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT",
      demo_mode: true,
      evaluation_status: "EVALUATED",
      summary: "Suspicious APP transfer",
      payload_preview: { amount_inr: 95000 },
      created_at: "2026-11-21T12:00:00Z",
      prediction: {
        model_id: "APP",
        model_version: "APP_B_v1",
        provenance: "LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT",
        prediction_type: "APP_FRAUD_PROBABILITY",
        raw_model_score: 0.9994,
        score_semantics: "APP LightGBM score",
        calibrated: false,
        threshold: 0.998786,
        threshold_source: "APP_B_v1 strict",
        prediction_status: "FLAGGED",
        explainability_status: "RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP",
        risk_drivers: ["CoP mismatch override"],
      },
    },
    related_case: null,
    related_alerts: [
      MOCK_ALERT_APP,
      { ...MOCK_ALERT_APP, alert_id: "ALT-APP002", event_id: "EVT-APP002" },
    ],
    timeline: [
      { timestamp: "2026-11-21T12:00:00Z", kind: "EVENT_INGESTED", actor: "LIVE_APP_API", detail: "Ingested" },
    ],
    detection_policy: { policy_id: "APP_VERIFIED_STRICT_01_FPR_POLICY" },
  });

  vi.mocked(socApi.getWorkbenchPresets).mockResolvedValue({
    demo_mode: true,
    app_presets: {
      app_coached_scam_critical: { label: "Coached Scam", bank_id: "client_2", transaction: { amount: 95000 } },
    },
    npa_demo_presets: {
      npa_high_leverage_elevated: { label: "High Leverage", bank_id: "client_3", features: { EXT_SOURCE_2: 0.19 } },
    },
    ato_status: "OFFLINE_ARTIFACT_ONLY",
    mule_status: "OFFLINE_ARTIFACT_ONLY",
  });
}

describe("SAFARI Post-Cleanup & R1 AgentDS Retirement UI Verification", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setupMocks();
  });

  it("renders clean APP/NPA navigation, retires AgentDS nav items, removes stale AgentDS status, and redirects retired URLs", async () => {
    const { unmount } = render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByTestId("overview-kpis")).toBeInTheDocument();
    expect(screen.getAllByText("Evaluation & Governance").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Federated Learning").length).toBeGreaterThan(0);
    expect(screen.getByText("Advanced Tools")).toBeInTheDocument();

    // AgentDS nav items and stale AgentDS/SynSEPA model status references are retired
    expect(screen.queryByText("Research Demo")).not.toBeInTheDocument();
    expect(screen.queryByText("Model Inference")).not.toBeInTheDocument();
    expect(screen.queryByText("AGENTDS_TXN_FRAUD")).not.toBeInTheDocument();
    expect(screen.queryByText("AGENTDS_CREDIT_DEFAULT")).not.toBeInTheDocument();
    expect(screen.queryByText(/SynSEPA/i)).not.toBeInTheDocument();

    // Advanced Tools collapsed by default on Overview
    expect(screen.queryByText("Demo Controls")).not.toBeInTheDocument();
    fireEvent.click(screen.getByText("Advanced Tools"));
    expect(screen.getByText("Demo Controls")).toBeInTheDocument();

    // ATO & Mule excluded from Overview model filter dropdown
    const modelSelect = screen.getByLabelText("Model Filter");
    expect(modelSelect).not.toHaveTextContent("ATO");
    expect(modelSelect).not.toHaveTextContent("MULE");
    unmount();

    // Retired AgentDS route safely redirects to Overview without crashing
    render(
      <MemoryRouter initialEntries={["/research-inference"]}>
        <AppRoutes />
      </MemoryRouter>
    );
    expect(await screen.findByTestId("overview-kpis")).toBeInTheDocument();
  });

  it("preserves grouped incidents, search/filters without ATO/Mule, and incident detail drawer in Alert Center", async () => {
    render(
      <MemoryRouter initialEntries={["/alerts"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByTestId("incidents-table")).toBeInTheDocument();
    expect(screen.getByText("INC-GROUP01")).toBeInTheDocument();
    expect(screen.getByText("2 alerts")).toBeInTheDocument();

    // Verify ATO/Mule excluded from Model filter
    const modelFilter = screen.getByLabelText("Filter by Model");
    expect(modelFilter).not.toHaveTextContent("ATO");
    expect(modelFilter).not.toHaveTextContent("MULE");

    // Search triggers backend query
    fireEvent.change(screen.getByLabelText("Search Alerts"), { target: { value: "INC-GROUP01" } });
    await waitFor(() => {
      expect(socApi.listIncidents).toHaveBeenCalledWith(expect.objectContaining({ search: "INC-GROUP01" }));
    });

    // Open detail drawer and inspect related underlying alerts
    fireEvent.click(screen.getByRole("button", { name: "Inspect" }));
    expect(await screen.findByTestId("alert-detail-drawer")).toBeInTheDocument();
    expect(screen.getByText(/Related Incident Alerts \(2 underlying events\)/)).toBeInTheDocument();
    expect(screen.getByText("ALT-APP002")).toBeInTheDocument();
  });

  it("preserves APP & NPA Workbench while excluding ATO and Mule operational tabs", async () => {
    render(
      <MemoryRouter initialEntries={["/workbench"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByRole("tab", { name: /APP \(Live Local Inference\)/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /NPA \(Synthetic Demo Adapter\)/i })).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: /ATO/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: /MULE/i })).not.toBeInTheDocument();
  });

  it("displays explicit error alert on backend API failure with zero fabricated metrics", async () => {
    vi.mocked(socApi.listIncidents).mockResolvedValueOnce(null as any);
    vi.mocked(socApi.listAlerts).mockRejectedValueOnce(new Error("Alert service unreachable"));

    render(
      <MemoryRouter initialEntries={["/alerts"]}>
        <AppRoutes />
      </MemoryRouter>
    );

    expect(await screen.findByRole("alert")).toHaveTextContent("Alert service unreachable");
  });
});
