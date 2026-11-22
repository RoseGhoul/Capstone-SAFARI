import type {
  AlertDetailResponse,
  AlertStatus,
  CaseDetailResponse,
  CaseNote,
  DemoScenario,
  FLGovernanceResponse,
  InvestigationCase,
  ModelMonitoringResponse,
  PaginatedIncidentsResponse,
  PaginatedResponse,
  SOCAlert,
  SOCEvent,
  SOCIncidentSummary,
  SOCOverviewResponse,
  WorkbenchAPPResponse,
  WorkbenchNPADemoResponse,
  RouteAnalyzeResponse,
  RoutingDecisionResponse,
  RoutingSamplesResponse,
  UnifiedBankingEvent,
} from "../types/soc";
import type {
  RecoveryDemoStateResponse,
  RecoveryFLShowcaseResponse,
  RecoveryGovernanceResponse,
  RecoveryOverviewResponse,
  RecoveryRoutingRecordsResponse,
  RecoveryStreamEventsResponse,
  RecoveryVerificationAuditResponse,
  RecoveryVerificationPublicResponse,
  ResearchAppAlertsResponse,
} from "../types/recovery";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "";

function buildQuery(params: Record<string, string | number | undefined | null>): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && String(v).trim() !== "") {
      qs.set(k, String(v));
    }
  }
  const str = qs.toString();
  return str ? `?${str}` : "";
}

async function apiRequest<T>(path: string, init?: RequestInit, timeoutMs = 20000): Promise<T> {
  const controller = typeof AbortController !== "undefined" ? new AbortController() : undefined;
  const timer =
    controller && !init?.signal
      ? setTimeout(() => controller.abort(), timeoutMs)
      : undefined;

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers || {}),
      },
      signal: init?.signal || controller?.signal,
      ...init,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s (${path}).`);
    }
    throw err;
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail || body);
    } catch {
      detail = res.statusText || detail;
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const socApi = {
  getOverview(filters: {
    window?: string;
    model?: string;
    severity?: string;
    status?: string;
    bank_id?: string;
  }): Promise<SOCOverviewResponse> {
    return apiRequest(`/api/v1/soc/overview${buildQuery(filters)}`);
  },

  listEvents(params: {
    model?: string;
    event_type?: string;
    bank_id?: string;
    window?: string;
    page?: number;
    page_size?: number;
  }): Promise<PaginatedResponse<SOCEvent>> {
    return apiRequest(`/api/v1/soc/events${buildQuery(params)}`);
  },

  listIncidents(params: {
    search?: string;
    model?: string;
    severity?: string;
    status?: string;
    bank_id?: string;
    window?: string;
    page?: number;
    page_size?: number;
  }): Promise<PaginatedIncidentsResponse> {
    return apiRequest(`/api/v1/soc/incidents${buildQuery(params)}`);
  },

  getIncidentDetail(incidentId: string): Promise<SOCIncidentSummary> {
    return apiRequest(`/api/v1/soc/incidents/${encodeURIComponent(incidentId)}`);
  },

  listAlerts(params: {
    search?: string;
    model?: string;
    severity?: string;
    status?: string;
    bank_id?: string;
    window?: string;
    sort_by?: string;
    sort_dir?: string;
    page?: number;
    page_size?: number;
  }): Promise<PaginatedResponse<SOCAlert>> {
    return apiRequest(`/api/v1/soc/alerts${buildQuery(params)}`);
  },

  getAlertDetail(alertId: string): Promise<AlertDetailResponse> {
    return apiRequest(`/api/v1/soc/alerts/${encodeURIComponent(alertId)}`);
  },

  updateAlert(
    alertId: string,
    payload: { status?: AlertStatus; assigned_analyst?: string; reason?: string; changed_by?: string }
  ): Promise<SOCAlert> {
    return apiRequest(`/api/v1/soc/alerts/${encodeURIComponent(alertId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  },

  listCases(params: {
    status?: string;
    assigned_to?: string;
    page?: number;
    page_size?: number;
  }): Promise<PaginatedResponse<InvestigationCase>> {
    return apiRequest(`/api/v1/soc/cases${buildQuery(params)}`);
  },

  createCase(payload: {
    alert_id: string;
    assigned_to?: string;
    initial_note?: string;
    created_by?: string;
  }): Promise<InvestigationCase> {
    return apiRequest("/api/v1/soc/cases", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  getCaseDetail(caseId: string): Promise<CaseDetailResponse> {
    return apiRequest(`/api/v1/soc/cases/${encodeURIComponent(caseId)}`);
  },

  updateCase(
    caseId: string,
    payload: {
      status?: AlertStatus;
      assigned_to?: string;
      disposition?: string;
      reason?: string;
      changed_by?: string;
    }
  ): Promise<InvestigationCase> {
    return apiRequest(`/api/v1/soc/cases/${encodeURIComponent(caseId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  },

  addCaseNote(caseId: string, payload: { author: string; content: string }): Promise<CaseNote> {
    return apiRequest(`/api/v1/soc/cases/${encodeURIComponent(caseId)}/notes`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  submitFeedback(payload: {
    event_id: string;
    alert_id?: string | null;
    case_id?: string | null;
    model_id: string;
    verdict: "CONFIRMED_FRAUD" | "FALSE_POSITIVE" | "NEEDS_REVIEW" | "ESCALATED";
    analyst_id: string;
    notes?: string;
  }): Promise<Record<string, unknown>> {
    return apiRequest("/api/v1/soc/feedback", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  getModels(): Promise<ModelMonitoringResponse> {
    return apiRequest("/api/v1/soc/models");
  },

  getGovernance(): Promise<FLGovernanceResponse> {
    return apiRequest("/api/v1/soc/governance");
  },

  getWorkbenchPresets(): Promise<{
    demo_mode: boolean;
    app_presets: Record<string, { label: string; bank_id: string; transaction: Record<string, any> }>;
    npa_demo_presets: Record<string, { label: string; bank_id: string; features: Record<string, any> }>;
    ato_status: string;
    mule_status: string;
  }> {
    return apiRequest("/api/v1/soc/workbench/presets");
  },

  runAppWorkbench(payload: {
    preset_id?: string;
    bank_id?: string;
    record_to_soc: boolean;
    transaction: Record<string, any>;
  }): Promise<WorkbenchAPPResponse> {
    return apiRequest("/api/v1/soc/workbench/app", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  runNpaDemoWorkbench(payload: {
    preset_id?: string;
    bank_id?: string;
    threshold: number;
    record_to_soc: boolean;
    features: Record<string, any>;
  }): Promise<WorkbenchNPADemoResponse> {
    return apiRequest("/api/v1/soc/workbench/npa-demo", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  listDemoScenarios(): Promise<{ demo_mode: boolean; scenarios: DemoScenario[] }> {
    return apiRequest("/api/v1/soc/demo/scenarios");
  },

  getDemoHistory(): Promise<{ items: Array<Record<string, any>> }> {
    return apiRequest("/api/v1/soc/demo/history");
  },

  seedDemo(resetFirst = true, seed = 42): Promise<Record<string, any>> {
    return apiRequest("/api/v1/soc/demo/seed", {
      method: "POST",
      body: JSON.stringify({ reset_first: resetFirst, seed }),
    });
  },

  replayScenario(scenarioKey: string, bankId?: string): Promise<Record<string, any>> {
    return apiRequest("/api/v1/soc/demo/replay", {
      method: "POST",
      body: JSON.stringify({
        scenario_key: scenarioKey,
        bank_id: bankId || null,
        invoke_live_app_if_available: true,
      }),
    });
  },

  resetDemo(): Promise<Record<string, any>> {
    return apiRequest("/api/v1/soc/demo/reset", { method: "POST" });
  },

  getRoutingPolicy(): Promise<Record<string, any>> {
    return apiRequest("/api/v1/soc/route/policy");
  },

  getRoutingSamples(): Promise<RoutingSamplesResponse> {
    return apiRequest("/api/v1/soc/route/samples");
  },

  previewRouting(
    event: UnifiedBankingEvent,
    coverageThreshold = 0.8
  ): Promise<RoutingDecisionResponse> {
    return apiRequest("/api/v1/soc/route/preview", {
      method: "POST",
      body: JSON.stringify({ event, coverage_threshold: coverageThreshold }),
    });
  },

  analyzeRouting(
    event: UnifiedBankingEvent,
    coverageThreshold = 0.8
  ): Promise<RouteAnalyzeResponse> {
    return apiRequest("/api/v1/soc/route/analyze", {
      method: "POST",
      body: JSON.stringify({ event, coverage_threshold: coverageThreshold }),
    });
  },

  // =========================================================================
  // Recovery Phase R6 — Restored Original APP/NPA Pipeline Aggregation APIs
  // =========================================================================
  getRecoveryOverview(): Promise<RecoveryOverviewResponse> {
    return apiRequest("/api/v1/recovery/overview");
  },

  listRecoveryStreamEvents(params: {
    bank_id?: string;
    domain?: string;
    provenance?: string;
    search?: string;
    page?: number;
    page_size?: number;
  }): Promise<RecoveryStreamEventsResponse> {
    return apiRequest(`/api/v1/recovery/stream/events${buildQuery(params)}`);
  },

  listRecoveryRoutingRecords(params: {
    bank_id?: string;
    category?: string;
    domain?: string;
    search?: string;
    page?: number;
    page_size?: number;
  }): Promise<RecoveryRoutingRecordsResponse> {
    return apiRequest(`/api/v1/recovery/routing/records${buildQuery(params)}`);
  },

  getRecoveryVerificationPublic(params: {
    bank_id?: string;
    page?: number;
    page_size?: number;
  }): Promise<RecoveryVerificationPublicResponse> {
    return apiRequest(`/api/v1/recovery/verification/public${buildQuery(params)}`);
  },

  authorizeHistoricalVerificationAudit(bankId = "ALL"): Promise<RecoveryVerificationAuditResponse> {
    return apiRequest(`/api/v1/recovery/verification/authorize-historical-audit${buildQuery({ bank_id: bankId })}`, {
      method: "POST",
    });
  },

  getRecoveryFLShowcase(): Promise<RecoveryFLShowcaseResponse> {
    return apiRequest("/api/v1/recovery/fl/showcase");
  },

  getRecoveryGovernance(): Promise<RecoveryGovernanceResponse> {
    return apiRequest("/api/v1/recovery/governance");
  },

  listResearchAppAlerts(params: {
    bank_id?: string;
    severity?: string;
    search?: string;
    page?: number;
    page_size?: number;
  }): Promise<ResearchAppAlertsResponse> {
    return apiRequest(`/api/v1/recovery/alerts/research${buildQuery(params)}`);
  },

  getRecoveryDemoState(): Promise<RecoveryDemoStateResponse> {
    return apiRequest("/api/v1/recovery/demo/state");
  },

  executeRecoveryDemoStep(payload: {
    action: "select_bank" | "replay_stream" | "run_routing" | "advance_clock" | "verify_due_sandbox" | "reset_sandbox";
    bank_id?: string;
    advance_days?: number;
  }): Promise<RecoveryDemoStateResponse> {
    return apiRequest("/api/v1/recovery/demo/step", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
};
