import React, { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight, RefreshCw, Sparkles } from "lucide-react";
import { socApi } from "../api/socClient";
import type { SOCOverviewResponse } from "../types/soc";
import type { RecoveryOverviewResponse } from "../types/recovery";
import {
  EmptyState,
  ErrorState,
  InfoBanner,
  LoadingState,
  ModelBadge,
  SeverityBadge,
  StatusBadge,
  formatScore,
  formatUtc,
} from "../components/Badges";

export const OverviewPage: React.FC = () => {
  const navigate = useNavigate();
  const [data, setData] = useState<SOCOverviewResponse | null>(null);
  const [recovery, setRecovery] = useState<RecoveryOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [seeding, setSeeding] = useState(false);

  const [windowFilter, setWindowFilter] = useState("all");
  const [modelFilter, setModelFilter] = useState("ALL");
  const [bankFilter, setBankFilter] = useState("ALL");

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [res, recRes] = await Promise.all([
        socApi.getOverview({
          window: windowFilter,
          model: modelFilter,
          bank_id: bankFilter,
        }),
        typeof socApi.getRecoveryOverview === "function"
          ? socApi.getRecoveryOverview().catch(() => null)
          : Promise.resolve(null),
      ]);
      setData(res);
      if (recRes) setRecovery(recRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load SOC overview.");
    } finally {
      setLoading(false);
    }
  }, [windowFilter, modelFilter, bankFilter]);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  const handleQuickSeed = async () => {
    setSeeding(true);
    setError(null);
    try {
      await socApi.seedDemo(true, 42);
      await loadOverview();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to seed synthetic demo data.");
    } finally {
      setSeeding(false);
    }
  };

  const mergedTimeSeries = React.useMemo(() => {
    if (!data) return [];
    const map = new Map<string, { bucket: string; events: number; alerts: number }>();
    for (const pt of data.events_over_time) {
      map.set(pt.bucket, { bucket: pt.bucket, events: pt.count, alerts: 0 });
    }
    for (const pt of data.alerts_over_time) {
      const existing = map.get(pt.bucket) || { bucket: pt.bucket, events: 0, alerts: 0 };
      existing.alerts = pt.count;
      map.set(pt.bucket, existing);
    }
    return Array.from(map.values()).sort((a, b) => a.bucket.localeCompare(b.bucket));
  }, [data]);

  const activeAlertsTop5 = React.useMemo(() => {
    if (!data) return [];
    return data.recent_alerts
      .filter((a) => a.source_model !== "ATO" && a.source_model !== "MULE")
      .slice(0, 5);
  }, [data]);

  return (
    <>
      {/* Restored Original APP & NPA Architecture Summary (Backend-Derived R2.1-R5 Evidence) */}
      {recovery && (
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
          data-testid="restored-pipeline-overview"
        >
          <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap" }}>
            <div>
              <h2 className="card-title">Restored Original SAFARI Architecture (R2.1–R5 Completed Evidence)</h2>
              <div className="card-sub">
                Historical completed experiment counts below are fetched live from R2.1–R5 backend artifacts and are
                strictly separate from active operational SOC demo alerts.
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <span className="prov-tag">ORIGINAL DATASET</span>
              <span className="prov-tag prov-tag-caution">SYNTHETIC CONTRACT FIXTURE</span>
              <span className="prov-tag prov-tag-deployed">
                CURRENTLY DEPLOYED: {recovery.fl_and_governance_summary.deployed_app_version}
              </span>
              <span
                className={`prov-tag${
                  recovery.fl_and_governance_summary.npa_authorized ? " prov-tag-deployed" : " prov-tag-restricted"
                }`}
              >
                {recovery.fl_and_governance_summary.npa_authorized
                  ? "NPA DATA: AUTHORIZED"
                  : "NPA FL: NOT AUTHORIZED"}
              </span>
            </div>
          </div>

          <div className="arch-strip" aria-label="Restored SAFARI Data Flow">
            <span className="arch-node">PaySim APP + NPA Fixtures</span>
            <span>→</span>
            <span className="arch-node">Mixed Stream ({recovery.stream_summary.total_events})</span>
            <span>→</span>
            <span className="arch-node">3 Banks</span>
            <span>→</span>
            <span className="arch-node">Intelligent Router</span>
            <span>→</span>
            <span className="arch-node">{recovery.routing_inference_summary.deployed_app_model} / {recovery.routing_inference_summary.npa_reference_model}</span>
            <span>→</span>
            <span className="arch-node">Delayed Verification ({recovery.verification_summary.app_verified_feedback_records})</span>
            <span>→</span>
            <span className="arch-node">
              FedGBDT-Hybrid ({recovery.fl_and_governance_summary.hybrid_candidate_version} ·{" "}
              {recovery.fl_and_governance_summary.trees_before}→{recovery.fl_and_governance_summary.trees_after} trees)
            </span>
            <span>→</span>
            <span className="arch-node">Governance (Baseline Retained)</span>
          </div>

          <div className="grid-3">
            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">R2.1 Mixed Stream (Completed)</div>
              <div className="kpi-value mono">{recovery.stream_summary.total_events} events</div>
              <div className="kpi-sub">
                {recovery.stream_summary.app_test_origin_events} APP original ·{" "}
                {recovery.stream_summary.npa_synthetic_fixtures} NPA fixtures ·{" "}
                {recovery.stream_summary.negative_controls} controls
              </div>
            </div>

            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">R3 Original-Model Inference</div>
              <div className="kpi-value mono">
                {recovery.routing_inference_summary.app_original_inferences} APP /{" "}
                {recovery.routing_inference_summary.npa_fixture_only_inferences} NPA
              </div>
              <div className="kpi-sub">
                {recovery.routing_inference_summary.deployed_app_model} live · NPA fixture-only ·{" "}
                {recovery.routing_inference_summary.abstained_negative_controls} abstained
              </div>
            </div>

            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">R4 Three-Bank Verified Feedback</div>
              <div className="kpi-value mono">
                {recovery.verification_summary.app_verified_feedback_records} APP ({recovery.verification_summary.historical_strict_confusion.fn} FN)
              </div>
              <div className="kpi-sub">
                Strict TP={recovery.verification_summary.historical_strict_confusion.tp}, TN=
                {recovery.verification_summary.historical_strict_confusion.tn}, FP=
                {recovery.verification_summary.historical_strict_confusion.fp} · NPA NO_AUTHORIZED_GROUND_TRUTH
              </div>
            </div>

            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">Restored FedGBDT-Hybrid FL</div>
              <div className="kpi-value mono">
                {recovery.fl_and_governance_summary.hybrid_candidate_version || "APP_FL_HYBRID_R5_v1"}
              </div>
              <div className="kpi-sub">
                {recovery.fl_and_governance_summary.trees_before}→{recovery.fl_and_governance_summary.trees_after} trees
                (+{recovery.fl_and_governance_summary.residual_trees_added} residual) ·{" "}
                {recovery.fl_and_governance_summary.privacy_classification} · Not Deployed
              </div>
            </div>

            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">Hybrid Governance Outcome</div>
              <div className="kpi-value mono" style={{ fontSize: 12.5, color: "#fde68a" }}>
                {recovery.fl_and_governance_summary.hybrid_governed_decision}
              </div>
              <div className="kpi-sub">
                RETROSPECTIVE · Cal Recall Δ=+
                {((recovery.hybrid_evaluation_summary.calibrated_recall_delta || 0) * 100).toFixed(2)} pp · FPR=
                {((recovery.hybrid_evaluation_summary.final_candidate_measured_fpr || 0) * 100).toFixed(4)}% · Deployed:{" "}
                {recovery.fl_and_governance_summary.deployed_app_version}
              </div>
            </div>

            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">NPA FL Rounds &amp; Authorization</div>
              <div
                className="kpi-value mono"
                style={{
                  fontSize: 13,
                  color: recovery.fl_and_governance_summary.npa_authorized ? "#34d399" : "#fecaca",
                }}
              >
                {recovery.fl_and_governance_summary.npa_authorized
                  ? `AUTHORIZED · ${recovery.fl_and_governance_summary.npa_historical_sim_rounds || 5}r FL COMPLETE`
                  : recovery.fl_and_governance_summary.npa_historical_sim_available
                  ? `${recovery.fl_and_governance_summary.npa_historical_sim_rounds}r SIM · PILOT-B BLOCKED`
                  : "NPA FL BLOCKED"}
              </div>
              <div className="kpi-sub">
                {recovery.fl_and_governance_summary.npa_historical_sim_available
                  ? `50t: ${recovery.fl_and_governance_summary.npa_historical_sim_lgbm50_roc_auc?.toFixed(4)}, 100t: ${recovery.fl_and_governance_summary.npa_historical_sim_lgbm100_roc_auc?.toFixed(4)} AUC · Non-DP auto-deploy blocked · ATO/Mule offline`
                  : `Home Credit authorization unresolved · ATO/Mule offline (${recovery.ato_mule_status})`}
              </div>
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <Link to="/stream" className="btn">
              Banking Event Stream
            </Link>
            <Link to="/verification" className="btn">
              Three-Bank Verification
            </Link>
            <Link to="/federated-learning" className="btn btn-primary">
              Federated Learning Showcase <ArrowRight size={13} />
            </Link>
            <Link to="/demo-walkthrough" className="btn">
              End-to-End Demo
            </Link>
          </div>
        </section>
      )}

      {/* Concise Data-Source Separation Notice */}
      <InfoBanner kind="demo">
        <strong>SYNTHETIC DEMO MODE · APP &amp; NPA Scope:</strong> Operational SOC counts below come from the
        isolated synthetic demo store (<code className="mono">safari_soc_demo.db</code>, ATO/Mule excluded). Active
        serving is restricted to SAFARI&apos;s original <strong>APP</strong> (<code className="mono">APP_B_v1</code>)
        and <strong>NPA</strong> (<code className="mono">NPA_REF_LGBM_50</code>) model families.
      </InfoBanner>

      {/* Compact Filter Bar */}
      <div className="filter-bar" aria-label="Overview Filters">
        <select
          aria-label="Time Window"
          className="select"
          value={windowFilter}
          onChange={(e) => setWindowFilter(e.target.value)}
        >
          <option value="all">Window: All Time</option>
          <option value="1h">Last 1 Hour</option>
          <option value="6h">Last 6 Hours</option>
          <option value="24h">Last 24 Hours</option>
          <option value="7d">Last 7 Days</option>
        </select>

        <select
          aria-label="Model Filter"
          className="select"
          value={modelFilter}
          onChange={(e) => setModelFilter(e.target.value)}
        >
          <option value="ALL">Model: All Active</option>
          <option value="APP">APP (Live Local)</option>
          <option value="NPA">NPA (Synthetic Demo)</option>
          <option value="SYSTEM">SYSTEM</option>
        </select>

        <select
          aria-label="Bank Filter"
          className="select"
          value={bankFilter}
          onChange={(e) => setBankFilter(e.target.value)}
        >
          <option value="ALL">Simulated Bank: All</option>
          <option value="client_1">client_1</option>
          <option value="client_2">client_2</option>
          <option value="client_3">client_3</option>
        </select>

        <button className="btn" onClick={() => void loadOverview()} disabled={loading}>
          <RefreshCw size={14} /> Refresh
        </button>

        {data && data.kpis.total_analyzed_events === 0 && (
          <button className="btn btn-primary" onClick={() => void handleQuickSeed()} disabled={seeding}>
            <Sparkles size={14} /> {seeding ? "Seeding..." : "Seed SOC Demo Data"}
          </button>
        )}
      </div>

      {error && <ErrorState message={error} onRetry={() => void loadOverview()} />}
      {loading && !data && <LoadingState label="Loading SAFARI SOC overview..." />}

      {data && (
        <>
          {/* Four Concise Operational KPIs */}
          <section className="kpi-grid" aria-label="Operational Summary KPIs" data-testid="overview-kpis">
            <div className="kpi-card">
              <span className="kpi-label">Analyzed Events (SOC Demo)</span>
              <span className="kpi-value mono">{data.kpis.total_analyzed_events}</span>
              <span className="kpi-sub">
                Live APP API: {data.data_source_breakdown.live_api_evaluated_events} · Synthetic:{" "}
                {data.data_source_breakdown.synthetic_demo_events}
              </span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">Open Actionable Alerts (SOC Demo)</span>
              <span className="kpi-value mono" style={{ color: "#f87171" }}>
                {data.kpis.open_alerts}
              </span>
              <span className="kpi-sub">
                {data.kpis.high_critical_alerts} High/Critical · Deduplicated &amp; grouped · ATO/Mule excluded
              </span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">Active Investigations</span>
              <span className="kpi-value mono" style={{ color: "#22d3ee" }}>
                {data.kpis.active_investigations}
              </span>
              <span className="kpi-sub">
                {data.kpis.resolved_cases} resolved case(s) · Incident-linked triage workflow
              </span>
            </div>

            <div className="kpi-card">
              <span className="kpi-label">Active Operational Models</span>
              <span className="kpi-value mono" style={{ color: "#34d399" }}>
                {data.kpis.models_online_live}
              </span>
              <span className="kpi-sub">
                APP_B_v1 (live) · NPA_REF_LGBM_50 (reference/demo) · ATO/Mule excluded
              </span>
            </div>
          </section>

          {/* Recent Actionable Alerts (Top 5) + Single Trend Chart */}
          <div className="grid-2">
            <section className="card" data-testid="overview-recent-alerts">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Recent Actionable Alerts</h2>
                  <p className="card-sub">
                    Top 5 unique incidents/alerts from SOC demo store (ATO &amp; Mule excluded)
                  </p>
                </div>
                <Link to="/alerts" className="btn btn-sm">
                  Alert Center <ArrowRight size={13} />
                </Link>
              </div>

              {activeAlertsTop5.length === 0 ? (
                <EmptyState
                  title="No active alerts match current filters"
                  detail="Use Demo Controls to seed supported APP / NPA demo scenarios."
                />
              ) : (
                <div className="table-wrap">
                  <table className="soc-table">
                    <thead>
                      <tr>
                        <th>Alert / Incident</th>
                        <th>Model</th>
                        <th>Severity</th>
                        <th>Score</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeAlertsTop5.map((a) => (
                        <tr
                          key={a.alert_id}
                          style={{ cursor: "pointer" }}
                          onClick={() => navigate(`/alerts?selected=${encodeURIComponent(a.alert_id)}`)}
                        >
                          <td>
                            <div className="mono" style={{ fontWeight: 600, fontSize: 12 }}>
                              {a.alert_id}
                              {(a.occurrence_count ?? 1) > 1 && (
                                <span className="badge pill-research" style={{ marginLeft: 6 }}>
                                  {a.occurrence_count} alerts
                                </span>
                              )}
                            </div>
                            <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                              {a.bank_id || "GLOBAL"} · {formatUtc(a.timestamp)}
                            </div>
                          </td>
                          <td><ModelBadge modelId={a.source_model} /></td>
                          <td><SeverityBadge severity={a.severity} /></td>
                          <td className="mono">{formatScore(a.model_score)}</td>
                          <td><StatusBadge status={a.status} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            <section className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Model-Flagged Events Over Time</h2>
                  <p className="card-sub">SOC demo events vs. actionable alerts (real backend counts)</p>
                </div>
              </div>
              {mergedTimeSeries.length === 0 ? (
                <EmptyState title="No timeline data" detail="Adjust time window or seed SOC demo events." />
              ) : (
                <div style={{ width: "100%", height: 245 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={mergedTimeSeries}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                      <XAxis dataKey="bucket" stroke="#9bb0cb" tick={{ fontSize: 11 }} />
                      <YAxis allowDecimals={false} stroke="#9bb0cb" tick={{ fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }} />
                      <Legend />
                      <Area type="monotone" dataKey="events" name="Analyzed Events" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.2} />
                      <Area type="monotone" dataKey="alerts" name="Flagged Alerts" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.28} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              )}
            </section>
          </div>

          {/* Compact Original Model Status + Governance Summary */}
          <div className="grid-2">
            <section className="card" data-testid="overview-model-status">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Active Model Status</h2>
                  <p className="card-sub">Original SAFARI APP &amp; NPA model families (ATO &amp; Mule offline)</p>
                </div>
                <Link to="/models" className="btn btn-sm">
                  Details <ArrowRight size={13} />
                </Link>
              </div>
              <div className="table-wrap">
                <table className="soc-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Active Version</th>
                      <th>Role</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td className="mono">APP</td>
                      <td className="mono">APP_B_v1</td>
                      <td>Payment Fraud (39-Feature Live Local)</td>
                      <td><span className="badge pill-live">ACTIVE</span></td>
                    </tr>
                    <tr>
                      <td className="mono">NPA</td>
                      <td className="mono">NPA_REF_LGBM_50</td>
                      <td>Credit Risk Reference (35-Feature · 5r FL Verified)</td>
                      <td>
                        <span
                          className={`badge ${
                            recovery?.fl_and_governance_summary.npa_authorized ? "pill-live" : "pill-demo"
                          }`}
                        >
                          {recovery?.fl_and_governance_summary.npa_authorized ? "AUTHORIZED" : "RESTRICTED"}
                        </span>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </section>

            <section className="card" data-testid="overview-governance-summary">
              <div className="card-header">
                <div>
                  <h2 className="card-title">APP &amp; NPA Governance Summary</h2>
                  <p className="card-sub">Read-only model lineage &amp; FL posture</p>
                </div>
                <Link to="/governance" className="btn btn-sm">
                  FL &amp; Governance <ArrowRight size={13} />
                </Link>
              </div>
              <div className="kv-grid">
                <div>
                  <div className="kv-label">APP Deployed Baseline</div>
                  <div className="kv-value mono">APP_B_v1 (4 trees · Live Local)</div>
                </div>
                <div>
                  <div className="kv-label">APP FL Registry</div>
                  <div className="kv-value mono">APP_FL_v1..v12 preserved (read-only)</div>
                </div>
                <div>
                  <div className="kv-label">NPA Reference Model</div>
                  <div className="kv-value mono">NPA_REF_LGBM_50 (NON_PRIVATE_REFERENCE)</div>
                </div>
                <div>
                  <div className="kv-label">NPA Authorization &amp; FL</div>
                  <div className="kv-value mono">
                    {recovery?.fl_and_governance_summary.npa_authorized
                      ? "AUTHORIZED · 5r FL complete (non-DP gate active)"
                      : "NOT EXECUTED (data-rights pending)"}
                  </div>
                </div>
              </div>
              <div style={{ display: "flex", gap: 8, marginTop: 12, flexWrap: "wrap" }}>
                <Link to="/routing" className="btn btn-sm">Intelligent Routing</Link>
                <Link to="/workbench" className="btn btn-sm">APP / NPA Workbench</Link>
                <Link to="/models" className="btn btn-sm btn-primary">Model Monitoring</Link>
              </div>
            </section>
          </div>
        </>
      )}
    </>
  );
};
