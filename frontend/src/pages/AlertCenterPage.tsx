import React, { useCallback, useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Layers, List, RotateCcw, Search, ShieldAlert } from "lucide-react";
import { socApi } from "../api/socClient";
import type {
  AlertDetailResponse,
  AlertStatus,
  PaginatedIncidentsResponse,
  PaginatedResponse,
  SOCAlert,
  SOCOverviewResponse,
} from "../types/soc";
import type { ResearchAppAlertsResponse } from "../types/recovery";
import {
  DemoBadge,
  EmptyState,
  ErrorState,
  LoadingState,
  ModelBadge,
  SeverityBadge,
  StatusBadge,
  formatScore,
  formatUtc,
} from "../components/Badges";

function verificationBadgeLabel(state?: string, status?: AlertStatus): { text: string; cls: string } {
  if (state === "VERIFIED_POSITIVE") return { text: "VERIFIED POSITIVE", cls: "badge pill-blocked" };
  if (state === "VERIFIED_NEGATIVE" || status === "FALSE_POSITIVE") {
    return { text: "VERIFIED NEGATIVE", cls: "badge pill-live" };
  }
  if (state === "AWAITING_VERIFICATION") return { text: "AWAITING VERIFICATION", cls: "badge pill-pending" };
  return { text: "MODEL-FLAGGED", cls: "badge pill-demo" };
}

export const AlertCenterPage: React.FC = () => {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();

  const [viewMode, setViewMode] = useState<"incidents" | "alerts" | "research">("incidents");
  const [incidentsPage, setIncidentsPage] = useState<PaginatedIncidentsResponse | null>(null);
  const [alertsPage, setAlertsPage] = useState<PaginatedResponse<SOCAlert> | null>(null);
  const [researchPage, setResearchPage] = useState<ResearchAppAlertsResponse | null>(null);
  const [overviewKpis, setOverviewKpis] = useState<SOCOverviewResponse["kpis"] | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [model, setModel] = useState("ALL");
  const [bankId, setBankId] = useState("ALL");
  const [severity, setSeverity] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [windowFilter, setWindowFilter] = useState("all");
  const [page, setPage] = useState(1);

  const selectedId = searchParams.get("selected");
  const [detail, setDetail] = useState<AlertDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [actionBusy, setActionBusy] = useState(false);
  const [actionMsg, setActionMsg] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const commonFilters = {
        search,
        model,
        severity,
        status: statusFilter,
        bank_id: bankId,
        window: windowFilter,
        page,
        page_size: 10,
      };
      const [ovRes, listRes] = await Promise.all([
        typeof socApi.getOverview === "function"
          ? socApi
              .getOverview({ model, severity, status: statusFilter, bank_id: bankId, window: windowFilter })
              .catch(() => null)
          : Promise.resolve(null),
        viewMode === "incidents" && typeof socApi.listIncidents === "function"
          ? socApi.listIncidents(commonFilters).catch(() => null)
          : Promise.resolve(null),
      ]);

      if (ovRes?.kpis) setOverviewKpis(ovRes.kpis);

      if (viewMode === "research" && typeof socApi.listResearchAppAlerts === "function") {
        const resAl = await socApi.listResearchAppAlerts({
          bank_id: bankId,
          severity,
          search: search || undefined,
          page,
          page_size: 15,
        });
        setResearchPage(resAl);
        setIncidentsPage(null);
        setAlertsPage(null);
      } else if (viewMode === "incidents" && listRes) {
        setIncidentsPage(listRes);
        setAlertsPage(null);
        setResearchPage(null);
      } else {
        setResearchPage(null);
        const alRes = await socApi.listAlerts({
          ...commonFilters,
          sort_by: "timestamp",
          sort_dir: "desc",
        });
        setAlertsPage(alRes);
        setIncidentsPage(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Alert Center.");
    } finally {
      setLoading(false);
    }
  }, [search, model, bankId, severity, statusFilter, windowFilter, page, viewMode]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const loadDetail = useCallback(async (alertId: string) => {
    setDetailLoading(true);
    setActionMsg(null);
    try {
      const res = await socApi.getAlertDetail(alertId);
      setDetail(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load alert details.");
    } finally {
      setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    if (selectedId) {
      void loadDetail(selectedId);
    } else {
      setDetail(null);
    }
  }, [selectedId, loadDetail]);

  const selectAlert = (alertId: string) => {
    setSearchParams({ selected: alertId });
  };

  const resetFilters = () => {
    setSearch("");
    setModel("ALL");
    setBankId("ALL");
    setSeverity("ALL");
    setStatusFilter("ALL");
    setWindowFilter("all");
    setPage(1);
  };

  const handleStartOrReuseInvestigation = async () => {
    if (!detail) return;
    setActionBusy(true);
    setActionMsg(null);
    try {
      const caseObj = await socApi.createCase({
        alert_id: detail.alert.alert_id,
        assigned_to: "analyst_tier1",
        initial_note: `Investigation initiated from Alert Center for ${detail.alert.alert_id}.`,
        created_by: "analyst_tier1",
      });
      setActionMsg(`Case ${caseObj.case_id} linked (reuses existing incident case if already open).`);
      await Promise.all([loadData(), loadDetail(detail.alert.alert_id)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not open investigation case.");
    } finally {
      setActionBusy(false);
    }
  };

  const handleQuickStatus = async (nextStatus: AlertStatus) => {
    if (!detail) return;
    setActionBusy(true);
    setActionMsg(null);
    try {
      await socApi.updateAlert(detail.alert.alert_id, {
        status: nextStatus,
        reason: `Status set to ${nextStatus} from Alert Center`,
        changed_by: "analyst_tier1",
      });
      setActionMsg(`Alert updated to ${nextStatus}.`);
      await Promise.all([loadData(), loadDetail(detail.alert.alert_id)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update alert status.");
    } finally {
      setActionBusy(false);
    }
  };

  const totalActionable =
    incidentsPage?.total_underlying_alerts ??
    overviewKpis?.total_generated_alerts ??
    alertsPage?.total ??
    0;

  return (
    <>
      {/* Heading */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: 10 }}>
        <div>
          <h2 style={{ margin: 0, fontSize: 18 }}>Alert Center</h2>
          <p style={{ margin: "2px 0 0", fontSize: 13, color: "var(--text-secondary)" }}>
            Review and investigate model-flagged banking risks (ATO &amp; Mule excluded · deduplicated &amp; incident-grouped)
          </p>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            className={`btn btn-sm${viewMode === "incidents" ? " btn-primary" : ""}`}
            onClick={() => { setViewMode("incidents"); setPage(1); }}
          >
            <Layers size={13} /> Grouped Incidents
          </button>
          <button
            type="button"
            className={`btn btn-sm${viewMode === "alerts" ? " btn-primary" : ""}`}
            onClick={() => { setViewMode("alerts"); setPage(1); }}
          >
            <List size={13} /> Underlying Alerts
          </button>
          {typeof socApi.listResearchAppAlerts === "function" && (
            <button
              type="button"
              className={`btn btn-sm${viewMode === "research" ? " btn-primary" : ""}`}
              onClick={() => { setViewMode("research"); setPage(1); }}
              data-testid="tab-research-app-alerts"
            >
              <ShieldAlert size={13} /> R3 Research APP Alerts (Model-Flagged)
            </button>
          )}
        </div>
      </div>

      {/* 4 Concise Backend-Driven KPI Cards */}
      <section className="kpi-grid" aria-label="Alert Center KPIs" data-testid="alert-center-kpis">
        <div className="kpi-card">
          <span className="kpi-label">Unique Actionable Alerts</span>
          <span className="kpi-value mono">{totalActionable}</span>
          <span className="kpi-sub">
            {incidentsPage ? `${incidentsPage.total} grouped incident(s)` : "Deduplicated active alerts"}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Open Alerts</span>
          <span className="kpi-value mono" style={{ color: "#fbbf24" }}>
            {overviewKpis?.open_alerts ?? "—"}
          </span>
          <span className="kpi-sub">NEW · INVESTIGATING · ESCALATED</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">High / Critical Alerts</span>
          <span className="kpi-value mono" style={{ color: "#f87171" }}>
            {overviewKpis?.high_critical_alerts ?? "—"}
          </span>
          <span className="kpi-sub">Active supported domains only</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Active Investigations</span>
          <span className="kpi-value mono" style={{ color: "#60a5fa" }}>
            {overviewKpis?.active_investigations ?? "—"}
          </span>
          <span className="kpi-sub">1 primary case per incident</span>
        </div>
      </section>

      {/* Filters (Zero ATO/Mule Options) */}
      <div className="filter-bar" aria-label="Alert Filters">
        <div style={{ display: "flex", alignItems: "center", gap: 6, flex: "1 1 220px" }}>
          <Search size={14} color="#9bb0cb" />
          <input
            aria-label="Search Alerts"
            className="input"
            style={{ width: "100%" }}
            placeholder="Search alert, incident, event ID, or reason..."
            value={search}
            onChange={(e) => { setSearch(e.target.value); setPage(1); }}
          />
        </div>

        <select
          aria-label="Filter by Model"
          className="select"
          value={model}
          onChange={(e) => { setModel(e.target.value); setPage(1); }}
        >
          <option value="ALL">Model: All Active</option>
          <option value="APP">APP (Live Local)</option>
          <option value="NPA">NPA (Synthetic Demo)</option>
          <option value="SYSTEM">SYSTEM</option>
        </select>

        <select
          aria-label="Filter by Bank"
          className="select"
          value={bankId}
          onChange={(e) => { setBankId(e.target.value); setPage(1); }}
        >
          <option value="ALL">Bank: All</option>
          <option value="client_1">client_1</option>
          <option value="client_2">client_2</option>
          <option value="client_3">client_3</option>
        </select>

        <select
          aria-label="Filter by Severity"
          className="select"
          value={severity}
          onChange={(e) => { setSeverity(e.target.value); setPage(1); }}
        >
          <option value="ALL">Severity: All</option>
          <option value="CRITICAL">CRITICAL</option>
          <option value="HIGH">HIGH</option>
          <option value="MEDIUM">MEDIUM</option>
          <option value="LOW">LOW</option>
        </select>

        <select
          aria-label="Filter by Status"
          className="select"
          value={statusFilter}
          onChange={(e) => { setStatusFilter(e.target.value); setPage(1); }}
        >
          <option value="ALL">Status: All</option>
          <option value="NEW">NEW</option>
          <option value="INVESTIGATING">INVESTIGATING</option>
          <option value="ESCALATED">ESCALATED</option>
          <option value="RESOLVED">RESOLVED</option>
          <option value="FALSE_POSITIVE">FALSE_POSITIVE</option>
        </select>

        <select
          aria-label="Filter by Time Range"
          className="select"
          value={windowFilter}
          onChange={(e) => { setWindowFilter(e.target.value); setPage(1); }}
        >
          <option value="all">Range: All Time</option>
          <option value="1h">Last 1h</option>
          <option value="24h">Last 24h</option>
          <option value="7d">Last 7d</option>
        </select>

        <button type="button" className="btn btn-sm" onClick={resetFilters}>
          <RotateCcw size={13} /> Reset Filters
        </button>
      </div>

      {error && <ErrorState message={error} onRetry={() => void loadData()} />}
      {loading && !incidentsPage && !alertsPage && <LoadingState label="Loading Alert Center..." />}

      {/* Main Table + Detail Drawer Split */}
      <div style={{ display: "grid", gridTemplateColumns: detail ? "minmax(0, 1.35fr) minmax(340px, 1fr)" : "1fr", gap: 16, alignItems: "start" }}>
        <section className="card">
          {viewMode === "incidents" && incidentsPage ? (
            incidentsPage.items.length === 0 ? (
              <EmptyState title="No incidents match current filters" detail="Try resetting filters or seeding SOC demo data." />
            ) : (
              <>
                <div className="table-wrap">
                  <table className="soc-table" data-testid="incidents-table">
                    <thead>
                      <tr>
                        <th>Alert / Incident</th>
                        <th>Model</th>
                        <th>Bank</th>
                        <th>Severity</th>
                        <th>Risk</th>
                        <th>First Seen</th>
                        <th>Occurrences</th>
                        <th>Status</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {incidentsPage.items.map((inc) => {
                        const ver = verificationBadgeLabel(inc.verification_state, inc.status);
                        const isSelected = selectedId === inc.primary_alert_id || inc.alert_ids.includes(selectedId || "");
                        return (
                          <tr
                            key={inc.incident_id}
                            style={{ background: isSelected ? "rgba(59,130,246,0.1)" : undefined }}
                          >
                            <td>
                              <div className="mono" style={{ fontWeight: 600, fontSize: 12 }}>
                                {inc.incident_id}
                              </div>
                              <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 2 }}>
                                {inc.reason.length > 72 ? `${inc.reason.slice(0, 72)}…` : inc.reason}
                              </div>
                            </td>
                            <td>
                              <ModelBadge modelId={inc.source_model} />
                              <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)", marginTop: 2 }}>
                                {inc.model_version || inc.source_model}
                              </div>
                            </td>
                            <td className="mono">{inc.bank_id || "GLOBAL"}</td>
                            <td><SeverityBadge severity={inc.highest_severity} /></td>
                            <td className="mono" style={{ fontSize: 12 }}>
                              {inc.latest_score !== null ? formatScore(inc.latest_score) : "N/A"}
                              {inc.decision_threshold !== null && (
                                <div style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                                  thr {formatScore(inc.decision_threshold)}
                                </div>
                              )}
                            </td>
                            <td className="mono" style={{ fontSize: 11.5 }}>{formatUtc(inc.first_seen)}</td>
                            <td className="mono">
                              <span className={inc.occurrence_count > 1 ? "badge pill-research" : "badge pill-pending"}>
                                {inc.occurrence_count} {inc.occurrence_count === 1 ? "alert" : "alerts"}
                              </span>
                            </td>
                            <td>
                              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                                <StatusBadge status={inc.status} />
                                <span className={ver.cls} style={{ fontSize: 10 }}>{ver.text}</span>
                              </div>
                            </td>
                            <td>
                              <button
                                type="button"
                                className="btn btn-sm"
                                onClick={() => selectAlert(inc.primary_alert_id)}
                              >
                                Inspect
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 12 }}>
                  <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    Page {incidentsPage.page} of {incidentsPage.total_pages} · {incidentsPage.total} incident(s) ({incidentsPage.total_underlying_alerts} underlying alert(s))
                  </span>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button className="btn btn-sm" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>Prev</button>
                    <button className="btn btn-sm" disabled={page >= incidentsPage.total_pages} onClick={() => setPage((p) => p + 1)}>Next</button>
                  </div>
                </div>
              </>
            )
          ) : viewMode === "research" && researchPage ? (
            researchPage.items.length === 0 ? (
              <EmptyState title="No R3 research APP alerts match filters" detail="Adjust bank, severity, or search filters." />
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="banner banner-info" style={{ fontSize: 12 }}>
                  <div>
                    <strong>R3 Original APP Prediction Alerts ({researchPage.total} idempotent alerts · {researchPage.critical_count} CRITICAL / {researchPage.high_count} HIGH):</strong>{" "}
                    {researchPage.separation_notice}
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="soc-table" data-testid="research-app-alerts-table">
                    <thead>
                      <tr>
                        <th>Alert ID / Dedup Key</th>
                        <th>Event ID</th>
                        <th>Bank</th>
                        <th>Model Version</th>
                        <th>Policy ID</th>
                        <th>Severity</th>
                        <th>APP Prob</th>
                        <th>Verification State</th>
                      </tr>
                    </thead>
                    <tbody>
                      {researchPage.items.map((a) => (
                        <tr key={a.dedup_key}>
                          <td>
                            <div className="mono" style={{ fontWeight: 600, fontSize: 12 }}>{a.alert_id}</div>
                            <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>{a.dedup_key.slice(0, 14)}…</div>
                          </td>
                          <td className="mono">{a.event_id}</td>
                          <td className="mono">{a.simulated_bank_id}</td>
                          <td className="mono">{a.model_version}</td>
                          <td className="mono" style={{ fontSize: 11 }}>{a.policy_id}</td>
                          <td><SeverityBadge severity={a.severity} /></td>
                          <td className="mono">{formatScore(a.prediction_probability, 6)}</td>
                          <td>
                            <span className="prov-tag prov-tag-caution">{a.verification_state}</span>
                            <div className="mono" style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 2 }}>
                              {a.delayed_verification_lifecycle}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", paddingTop: 6 }}>
                  <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    Namespace: <code className="mono">{researchPage.source_namespace}</code> · Labels exposed: {String(researchPage.labels_exposed)}
                  </span>
                  <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                    <button type="button" className="btn btn-sm" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>Prev</button>
                    <span className="mono" style={{ fontSize: 12 }}>Page {researchPage.page} / {researchPage.total_pages}</span>
                    <button type="button" className="btn btn-sm" disabled={page >= researchPage.total_pages} onClick={() => setPage((p) => p + 1)}>Next</button>
                  </div>
                </div>
              </div>
            )
          ) : alertsPage ? (
            alertsPage.items.length === 0 ? (
              <EmptyState title="No alerts match current filters" detail="Adjust search or filter selections." />
            ) : (
              <>
                <div className="table-wrap">
                  <table className="soc-table" data-testid="alerts-table">
                    <thead>
                      <tr>
                        <th>Alert ID</th>
                        <th>Model</th>
                        <th>Bank</th>
                        <th>Severity</th>
                        <th>Score</th>
                        <th>Timestamp</th>
                        <th>Status</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {alertsPage.items.map((a) => (
                        <tr
                          key={a.alert_id}
                          style={{ background: selectedId === a.alert_id ? "rgba(59,130,246,0.1)" : undefined }}
                        >
                          <td>
                            <div className="mono" style={{ fontWeight: 600, fontSize: 12 }}>{a.alert_id}</div>
                            {a.incident_id && (
                              <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>{a.incident_id}</div>
                            )}
                          </td>
                          <td><ModelBadge modelId={a.source_model} /></td>
                          <td className="mono">{a.bank_id || "GLOBAL"}</td>
                          <td><SeverityBadge severity={a.severity} /></td>
                          <td className="mono">{formatScore(a.model_score)}</td>
                          <td className="mono" style={{ fontSize: 11.5 }}>{formatUtc(a.timestamp)}</td>
                          <td><StatusBadge status={a.status} /></td>
                          <td>
                            <button type="button" className="btn btn-sm" onClick={() => selectAlert(a.alert_id)}>
                              Inspect
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 12 }}>
                  <span style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    Page {alertsPage.page} of {alertsPage.total_pages} · {alertsPage.total} alert(s)
                  </span>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button className="btn btn-sm" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>Prev</button>
                    <button className="btn btn-sm" disabled={page >= alertsPage.total_pages} onClick={() => setPage((p) => p + 1)}>Next</button>
                  </div>
                </div>
              </>
            )
          ) : null}
        </section>

        {/* Detail Drawer */}
        {selectedId && (
          <aside className="card" data-testid="alert-detail-drawer" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            {detailLoading && <LoadingState label="Loading alert & incident details..." />}
            {!detailLoading && detail && (() => {
              const ver = verificationBadgeLabel(detail.alert.verification_state, detail.alert.status);
              const relatedAlerts = detail.related_alerts || [];
              return (
                <>
                  <div className="card-header" style={{ marginBottom: 0 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <ShieldAlert size={16} color="#f59e0b" />
                      <div>
                        <h3 className="card-title mono">{detail.alert.alert_id}</h3>
                        <div className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                          {detail.alert.incident_id ? `Incident: ${detail.alert.incident_id}` : `Event: ${detail.alert.event_id}`}
                        </div>
                      </div>
                    </div>
                    <button type="button" className="btn btn-sm" onClick={() => setSearchParams({})}>
                      Close
                    </button>
                  </div>

                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    <ModelBadge modelId={detail.alert.source_model} />
                    <SeverityBadge severity={detail.alert.severity} />
                    <StatusBadge status={detail.alert.status} />
                    <span className={ver.cls}>{ver.text}</span>
                    {detail.alert.demo_mode && <DemoBadge />}
                  </div>

                  <div className="kv-grid">
                    <div>
                      <div className="kv-label">Source Event ID</div>
                      <div className="kv-value mono">{detail.event.event_id}</div>
                    </div>
                    <div>
                      <div className="kv-label">Model Version</div>
                      <div className="kv-value mono">{detail.event.model_version}</div>
                    </div>
                    <div>
                      <div className="kv-label">Actual Model Score</div>
                      <div className="kv-value mono">{formatScore(detail.event.prediction.raw_model_score)}</div>
                    </div>
                    <div>
                      <div className="kv-label">Decision Threshold</div>
                      <div className="kv-value mono">{formatScore(detail.event.prediction.threshold)}</div>
                    </div>
                    <div>
                      <div className="kv-label">Policy</div>
                      <div className="kv-value mono" style={{ fontSize: 11.5 }}>{detail.alert.policy_id}</div>
                    </div>
                    <div>
                      <div className="kv-label">Explainability</div>
                      <div className="kv-value mono" style={{ fontSize: 11.5 }}>{detail.event.prediction.explainability_status}</div>
                    </div>
                  </div>

                  <div style={{ fontSize: 12.5, color: "var(--text-secondary)", lineHeight: 1.5 }}>
                    <strong>Reason:</strong> {detail.alert.reason}
                  </div>

                  {detail.event.prediction.risk_drivers.length > 0 && (
                    <div>
                      <div className="kv-label" style={{ marginBottom: 4 }}>Grounded Risk Drivers</div>
                      <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12, color: "var(--text-secondary)" }}>
                        {detail.event.prediction.risk_drivers.map((d, i) => (
                          <li key={i}>{d}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Actions */}
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {detail.related_case ? (
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() => navigate(`/investigations?case=${encodeURIComponent(detail.related_case!.case_id)}`)}
                      >
                        Open Case {detail.related_case.case_id}
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        disabled={actionBusy}
                        onClick={() => void handleStartOrReuseInvestigation()}
                      >
                        Open Investigation Case
                      </button>
                    )}
                    <button type="button" className="btn btn-sm" disabled={actionBusy} onClick={() => void handleQuickStatus("ESCALATED")}>
                      Escalate
                    </button>
                    <button type="button" className="btn btn-sm" disabled={actionBusy} onClick={() => void handleQuickStatus("FALSE_POSITIVE")}>
                      Mark False Positive
                    </button>
                    <button type="button" className="btn btn-sm" disabled={actionBusy} onClick={() => void handleQuickStatus("RESOLVED")}>
                      Resolve
                    </button>
                  </div>

                  {actionMsg && <div className="banner banner-ok" style={{ fontSize: 12 }}>{actionMsg}</div>}

                  {/* Expandable Related Transactions / Underlying Alerts in Incident */}
                  {relatedAlerts.length > 1 && (
                    <details className="advanced-details" open>
                      <summary>Related Incident Alerts ({relatedAlerts.length} underlying events)</summary>
                      <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 8 }}>
                        {relatedAlerts.map((ra) => (
                          <div
                            key={ra.alert_id}
                            style={{
                              display: "flex",
                              justifyContent: "space-between",
                              alignItems: "center",
                              padding: "6px 8px",
                              borderRadius: 6,
                              background: "var(--bg-elevated)",
                              fontSize: 11.5,
                            }}
                          >
                            <div>
                              <span className="mono" style={{ fontWeight: 600 }}>{ra.alert_id}</span>{" "}
                              <span className="mono" style={{ color: "var(--text-muted)" }}>({ra.event_id})</span>
                              <div style={{ color: "var(--text-muted)" }}>{formatUtc(ra.timestamp)}</div>
                            </div>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => selectAlert(ra.alert_id)}
                              disabled={ra.alert_id === detail.alert.alert_id}
                            >
                              {ra.alert_id === detail.alert.alert_id ? "Viewing" : "View"}
                            </button>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}

                  {/* Audit Timeline */}
                  {detail.timeline.length > 0 && (
                    <details className="advanced-details">
                      <summary>Audit Timeline ({detail.timeline.length} entries)</summary>
                      <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 8, fontSize: 11.5 }}>
                        {detail.timeline.map((t, i) => (
                          <div key={i} style={{ borderLeft: "2px solid var(--border-strong)", paddingLeft: 8 }}>
                            <div className="mono" style={{ color: "var(--text-muted)" }}>
                              {formatUtc(t.timestamp)} · {t.kind} ({t.actor})
                            </div>
                            <div>{t.detail}</div>
                          </div>
                        ))}
                      </div>
                    </details>
                  )}
                </>
              );
            })()}
          </aside>
        )}
      </div>
    </>
  );
};
