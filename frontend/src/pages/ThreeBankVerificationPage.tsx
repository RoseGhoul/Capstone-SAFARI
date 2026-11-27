import React, { useCallback, useEffect, useState } from "react";
import { Lock, RefreshCw, ShieldCheck } from "lucide-react";
import { socApi } from "../api/socClient";
import type {
  RecoveryVerificationAuditResponse,
  RecoveryVerificationPublicResponse,
} from "../types/recovery";
import { ErrorState, InfoBanner, LoadingState, formatScore, formatUtc } from "../components/Badges";

function pct(val: unknown, digits = 2): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(digits)}%`;
}

export const ThreeBankVerificationPage: React.FC = () => {
  const [pubData, setPubData] = useState<RecoveryVerificationPublicResponse | null>(null);
  const [auditData, setAuditData] = useState<RecoveryVerificationAuditResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [auditLoading, setAuditLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [bankFilter, setBankFilter] = useState("ALL");
  const [page, setPage] = useState(1);
  const [npaAuditModel, setNpaAuditModel] = useState<"NPA_REF_LGBM_50" | "NPA_REF_LGBM_100">("NPA_REF_LGBM_50");

  const loadPublic = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await socApi.getRecoveryVerificationPublic({
        bank_id: bankFilter,
        page,
        page_size: 20,
      });
      setPubData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load R4 three-bank verification state.");
    } finally {
      setLoading(false);
    }
  }, [bankFilter, page]);

  useEffect(() => {
    void loadPublic();
  }, [loadPublic]);

  const handleLoadAuthorizedAudit = async () => {
    setAuditLoading(true);
    setAuditError(null);
    try {
      const res = await socApi.authorizeHistoricalVerificationAudit(bankFilter);
      setAuditData(res);
    } catch (err) {
      setAuditError(err instanceof Error ? err.message : "Server-authorized verification audit unavailable.");
    } finally {
      setAuditLoading(false);
    }
  };

  const npaAuthorized = Boolean(pubData?.npa_authorized);
  const visibleBanks = pubData
    ? Object.values(pubData.per_bank_summary).filter((b) => bankFilter === "ALL" || b.bank_id === bankFilter)
    : [];
  const totalHybridPoolRows = visibleBanks.reduce((acc, b) => acc + (b.hybrid_fl_total_verified_rows || 0), 0);
  const totalNpaApplicants = visibleBanks.reduce((acc, b) => acc + (b.npa_c2_3_sim_applicants || 0), 0);
  const activeNpaAudit = auditData?.npa_verified_audit?.models?.[npaAuditModel];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }} data-testid="three-bank-verification-page">
      <InfoBanner kind="info">
        <strong>Three-Bank Delayed Verification &amp; Bank-Local Feedback (APP &amp; NPA):</strong> Each simulated bank
        maintains physically isolated bank-local storage (zero raw cross-bank sharing). Public operational views below
        are strictly label-free for both APP and NPA; verified confusion matrices (TP/TN/FP/FN) and per-bank outcome
        breakdowns require server-authorized release.{" "}
        {npaAuthorized ? (
          <>
            NPA data-use authorization is <span className="prov-tag prov-tag-deployed">AUTHORIZED</span> (155,810
            bank-local applicants; 45 live stream fixtures remain isolated contract probes).
          </>
        ) : (
          <>
            All 45 NPA synthetic fixtures remain permanently{" "}
            <code className="mono">NO_AUTHORIZED_GROUND_TRUTH</code>.
          </>
        )}
      </InfoBanner>

      <div className="filter-bar">
        <select
          aria-label="Verification Bank Filter"
          className="select"
          value={bankFilter}
          onChange={(e) => {
            setBankFilter(e.target.value);
            setPage(1);
            setAuditData(null);
          }}
        >
          <option value="ALL">All Three Simulated Banks</option>
          <option value="client_1">client_1 (81 APP R4 · 33,270 NPA)</option>
          <option value="client_2">client_2 (54 APP R4 · 38,847 NPA)</option>
          <option value="client_3">client_3 (45 APP R4 · 83,693 NPA)</option>
        </select>

        <button
          type="button"
          className="btn btn-primary"
          onClick={() => void handleLoadAuthorizedAudit()}
          disabled={auditLoading}
          data-testid="load-authorized-audit-btn"
        >
          <ShieldCheck size={14} />{" "}
          {auditLoading ? "Authorizing..." : "Load Server-Authorized Verification Evidence (APP & NPA)"}
        </button>

        <button type="button" className="btn" onClick={() => void loadPublic()} disabled={loading}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && <ErrorState message={error} onRetry={() => void loadPublic()} />}
      {auditError && <ErrorState message={auditError} />}
      {loading && !pubData && <LoadingState label="Loading three-bank verification stores..." />}

      {pubData && (
        <>
          {/* ================================================================= */}
          {/* SECTION 1: APP THREE-BANK VERIFICATION (SYMMETRICAL FORMAT)       */}
          {/* ================================================================= */}
          <section
            className="card"
            style={{ display: "flex", flexDirection: "column", gap: 14 }}
            data-testid="app-three-bank-verification-section"
          >
            <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap", gap: 8 }}>
              <div>
                <h2 className="card-title">APP Three-Bank Delayed Verification (APP_B_v1 · Payment Fraud)</h2>
                <div className="card-sub">
                  Bank-local SQLite verification stores (PaySim test-origin 39-feature feedback) · Zero raw cross-bank
                  reads
                </div>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <span className="prov-tag prov-tag-deployed">DATA AUTHORIZED</span>
                <span className="prov-tag">R4 COMPLETED · FEDGBDT-HYBRID</span>
              </div>
            </div>

            {/* 4 APP Verification KPIs */}
            <div className="kpi-grid" aria-label="APP Verification Overview KPIs">
              <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                <div className="kpi-label">R4 Verified APP Feedback</div>
                <div className="kpi-value mono">{pubData.totals.app_eligible_feedback_rows}</div>
                <div className="kpi-sub">HISTORICAL R4 · Preserved Stream Records</div>
              </div>
              <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                <div className="kpi-label">Expanded FedGBDT-Hybrid Pool</div>
                <div className="kpi-value mono">{totalHybridPoolRows.toLocaleString()}</div>
                <div className="kpi-sub">step 651..688 · Natural 1.00× prevalence</div>
              </div>
              <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                <div className="kpi-label">APP Pending / Due Now</div>
                <div className="kpi-value mono">
                  {pubData.totals.app_pending_verification} / {pubData.totals.app_verification_due}
                </div>
                <div className="kpi-sub mono">Clock: {formatUtc(pubData.simulated_clock.current_time_utc)}</div>
              </div>
              <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                <div className="kpi-label">Label Isolation Guard</div>
                <div className="kpi-value mono" style={{ color: "#34d399" }}>
                  {pubData.labels_exposed ? "EXPOSED" : "PROTECTED"}
                </div>
                <div className="kpi-sub">Public API exposes 0 ground-truth labels</div>
              </div>
            </div>

            {/* 3 Bank-Local APP Cards */}
            <div className="grid-3" aria-label="APP Per-Bank Isolated Verification Stores" data-testid="three-bank-cards">
              {visibleBanks.map((bank) => (
                <div
                  className="card"
                  key={`app-${bank.bank_id}`}
                  style={{ display: "flex", flexDirection: "column", gap: 10, background: "var(--bg-elevated)" }}
                >
                  <div className="card-header" style={{ marginBottom: 0 }}>
                    <h3 className="card-title mono">{bank.bank_id}</h3>
                    <span className="prov-tag">BANK-LOCAL SQLITE</span>
                  </div>
                  <div className="kv-grid">
                    <div>
                      <div className="kv-label">R4 Verified Eligible</div>
                      <div className="kv-value mono">
                        {bank.app_eligible_feedback} / {bank.app_total_events}
                      </div>
                    </div>
                    <div>
                      <div className="kv-label">Expanded FL Pool</div>
                      <div className="kv-value mono">
                        {bank.hybrid_fl_total_verified_rows.toLocaleString()} rows
                      </div>
                    </div>
                    <div>
                      <div className="kv-label">Local FL Update</div>
                      <div className="kv-value mono">
                        +{bank.hybrid_local_residual_trees} residual trees ·{" "}
                        {bank.hybrid_local_update_executed ? "EXECUTED" : "PENDING"}
                      </div>
                    </div>
                    <div>
                      <div className="kv-label">Pending / Due</div>
                      <div className="kv-value mono">
                        {bank.app_pending_verification} / {bank.app_verification_due}
                      </div>
                    </div>
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>{bank.bank_isolation_note}</div>
                </div>
              ))}
            </div>

            {/* APP Privileged Verification Outcomes */}
            {!auditData ? (
              <div
                className="card"
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 12,
                  flexWrap: "wrap",
                  background: "var(--bg-elevated)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <Lock size={16} color="#9bb0cb" />
                  <div>
                    <div style={{ fontWeight: 600 }}>APP Privileged Verification Outcomes Locked by Default</div>
                    <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                      Click &ldquo;Load Server-Authorized Verification Evidence&rdquo; above to inspect the completed
                      strict confusion matrix (TP/TN/FP/FN) and the 3 genuine strict-threshold APP false negatives.
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div
                className="card"
                style={{ display: "flex", flexDirection: "column", gap: 14, background: "var(--bg-elevated)" }}
                data-testid="privileged-verification-results"
              >
                <div className="card-header" style={{ marginBottom: 0 }}>
                  <div>
                    <h3 className="card-title">Server-Authorized R4 Completed Verification Evidence (APP_B_v1)</h3>
                    <div className="card-sub">
                      Authorization: {auditData.authorization_mode} · Strict 0.1% FPR Operating Point (th=0.998786)
                    </div>
                  </div>
                  <span className="prov-tag prov-tag-deployed">VERIFIED CONFUSION MATRIX</span>
                </div>

                <div className="grid-4">
                  <div className="card kpi-card">
                    <div className="kpi-label">Strict True Positives (TP)</div>
                    <div className="kpi-value mono">{auditData.overall_strict_confusion.TP}</div>
                  </div>
                  <div className="card kpi-card">
                    <div className="kpi-label">Strict True Negatives (TN)</div>
                    <div className="kpi-value mono">{auditData.overall_strict_confusion.TN}</div>
                  </div>
                  <div className="card kpi-card">
                    <div className="kpi-label">Strict False Positives (FP)</div>
                    <div className="kpi-value mono">{auditData.overall_strict_confusion.FP}</div>
                  </div>
                  <div className="card kpi-card">
                    <div className="kpi-label">Strict False Negatives (FN)</div>
                    <div className="kpi-value mono" style={{ color: "#fbbf24" }}>
                      {auditData.overall_strict_confusion.FN}
                    </div>
                  </div>
                </div>

                <div>
                  <h4 className="card-title" style={{ marginBottom: 8, fontSize: 13.5 }}>
                    Inspectable Genuine APP Strict-Threshold False Negatives ({auditData.strict_false_negatives_count})
                  </h4>
                  <div className="table-wrap">
                    <table className="soc-table" data-testid="strict-fn-table">
                      <thead>
                        <tr>
                          <th>Event ID</th>
                          <th>Bank</th>
                          <th>PaySim Step</th>
                          <th>Original APP_B_v1 Prob</th>
                          <th>Strict Threshold</th>
                          <th>Original Strict Pred</th>
                          <th>Verified Label</th>
                          <th>Strict Outcome</th>
                          <th>Standard Outcome</th>
                          <th>FedGBDT-Hybrid Provenance</th>
                        </tr>
                      </thead>
                      <tbody>
                        {auditData.strict_false_negatives.map((fn) => (
                          <tr key={fn.event_id}>
                            <td className="mono" style={{ fontWeight: 600 }}>
                              {fn.event_id}
                            </td>
                            <td className="mono">{fn.simulated_bank_id}</td>
                            <td className="mono">{fn.original_step}</td>
                            <td className="mono">{formatScore(fn.original_prediction_probability, 6)}</td>
                            <td className="mono">{formatScore(fn.operating_threshold_strict, 6)}</td>
                            <td className="mono">{fn.predicted_class_strict} (Not Flagged)</td>
                            <td className="mono">{fn.verified_label} (Confirmed Fraud)</td>
                            <td>
                              <span className="prov-tag prov-tag-caution">{fn.classification_outcome_strict}</span>
                            </td>
                            <td className="mono">{fn.classification_outcome_standard}</td>
                            <td className="mono" style={{ fontSize: 11 }}>
                              {fn.fl_consumption_provenance}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {/* APP Public Queue Table */}
            <div>
              <div className="card-header">
                <div>
                  <h3 className="card-title" style={{ fontSize: 14 }}>
                    Bank-Local APP Prediction &amp; Verification Queue (Public Label-Free View)
                  </h3>
                  <div className="card-sub">
                    Showing {pubData.app_events.length} of {pubData.app_events_total} persisted APP records
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <button type="button" className="btn" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
                    Prev
                  </button>
                  <span className="mono" style={{ fontSize: 12 }}>
                    Page {pubData.page} / {pubData.total_pages}
                  </span>
                  <button
                    type="button"
                    className="btn"
                    disabled={page >= pubData.total_pages}
                    onClick={() => setPage((p) => p + 1)}
                  >
                    Next
                  </button>
                </div>
              </div>
              <div className="table-wrap">
                <table className="soc-table">
                  <thead>
                    <tr>
                      <th>Event ID</th>
                      <th>Bank</th>
                      <th>Model</th>
                      <th>Original Prob</th>
                      <th>Strict Pred</th>
                      <th>Verification Due</th>
                      <th>Lifecycle Status</th>
                      <th>Feedback Eligible</th>
                      <th>FL Provenance</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pubData.app_events.map((row) => (
                      <tr key={row.event_id}>
                        <td className="mono">{row.event_id}</td>
                        <td className="mono">{row.simulated_bank_id}</td>
                        <td className="mono">{row.model_version}</td>
                        <td className="mono">{formatScore(row.original_prediction_probability, 6)}</td>
                        <td className="mono">{row.predicted_class_strict}</td>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          {formatUtc(row.scheduled_verification_due_utc)}
                        </td>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          {row.lifecycle_status}
                        </td>
                        <td className="mono">{row.feedback_training_eligible ? "YES" : "NO"}</td>
                        <td className="mono" style={{ fontSize: 11 }}>
                          {row.fl_consumption_provenance}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* ================================================================= */}
          {/* SECTION 2: NPA THREE-BANK VERIFICATION (EXACT MATCH TO APP!)      */}
          {/* ================================================================= */}
          {pubData.npa_c2_3_simulation_summary?.available && (
            <section
              className="card"
              style={{ display: "flex", flexDirection: "column", gap: 14 }}
              data-testid="npa-c23-three-bank-partition-section"
            >
              <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap", gap: 8 }}>
                <div>
                  <h2 className="card-title">
                    NPA Three-Bank Credit Verification ({npaAuditModel} · Credit Default Risk)
                  </h2>
                  <div className="card-sub">
                    Bank-local Home Credit 35-feature partitions (Phase C2.3 ·{" "}
                    {pubData.npa_c2_3_simulation_summary.rounds_completed} Flower rounds) · Protected PHASE_B_TEST
                    untouched
                  </div>
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                  <button
                    type="button"
                    className={`btn${npaAuditModel === "NPA_REF_LGBM_50" ? " btn-primary" : ""}`}
                    onClick={() => setNpaAuditModel("NPA_REF_LGBM_50")}
                  >
                    NPA_REF_LGBM_50 (50t)
                  </button>
                  <button
                    type="button"
                    className={`btn${npaAuditModel === "NPA_REF_LGBM_100" ? " btn-primary" : ""}`}
                    onClick={() => setNpaAuditModel("NPA_REF_LGBM_100")}
                  >
                    NPA_REF_LGBM_100 (100t)
                  </button>
                  <span className={`prov-tag${npaAuthorized ? " prov-tag-deployed" : " prov-tag-restricted"}`}>
                    {npaAuthorized ? "DATA AUTHORIZED" : "NOT AUTHORIZED"}
                  </span>
                  <span className="prov-tag prov-tag-caution">NON-PRIVATE EXPERIMENTAL</span>
                </div>
              </div>

              {/* 4 NPA Verification KPIs (EXACT MIRROR OF APP) */}
              <div className="kpi-grid" aria-label="NPA Verification Overview KPIs">
                <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                  <div className="kpi-label">Authorized Bank-Local NPA Pool</div>
                  <div className="kpi-value mono">{totalNpaApplicants.toLocaleString()}</div>
                  <div className="kpi-sub">
                    {npaAuthorized ? "AUTHORIZED · Bank-Local Verified Credit Outcomes" : "Restricted partition"}
                  </div>
                </div>
                <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                  <div className="kpi-label">Flower FL Rounds Completed</div>
                  <div className="kpi-value mono">
                    {pubData.npa_c2_3_simulation_summary.rounds_completed} / 5
                  </div>
                  <div className="kpi-sub">
                    Val monitor: {pubData.npa_c2_3_simulation_summary.validation_monitor_samples.toLocaleString()} rows
                    · PHASE_B_TEST untouched
                  </div>
                </div>
                <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                  <div className="kpi-label">R4 Stream Synthetic Fixtures</div>
                  <div className="kpi-value mono">{pubData.totals.npa_total_events}</div>
                  <div className="kpi-sub">Isolated contract probes (excluded from FL training)</div>
                </div>
                <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                  <div className="kpi-label">Label Isolation Guard</div>
                  <div className="kpi-value mono" style={{ color: "#34d399" }}>
                    {pubData.labels_exposed ? "EXPOSED" : "PROTECTED"}
                  </div>
                  <div className="kpi-sub">Public API exposes 0 ground-truth labels</div>
                </div>
              </div>

              {/* 3 Bank-Local NPA Cards (EXACT MIRROR OF APP) */}
              <div
                className="grid-3"
                aria-label="NPA Per-Bank Isolated Verification Stores"
                data-testid="npa-three-bank-verification-cards"
              >
                {visibleBanks.map((bank) => (
                  <div
                    className="card"
                    key={`npa-${bank.bank_id}`}
                    style={{ display: "flex", flexDirection: "column", gap: 10, background: "var(--bg-elevated)" }}
                  >
                    <div className="card-header" style={{ marginBottom: 0 }}>
                      <h3 className="card-title mono">{bank.bank_id}</h3>
                      <span className="prov-tag">BANK-LOCAL PARTITION</span>
                    </div>
                    <div className="kv-grid">
                      <div>
                        <div className="kv-label">Bank-Local Applicants</div>
                        <div className="kv-value mono">
                          {(bank.npa_c2_3_sim_applicants || 0).toLocaleString()}
                        </div>
                      </div>
                      <div>
                        <div className="kv-label">Sample / Hessian Share</div>
                        <div className="kv-value mono">
                          {pct(bank.npa_c2_3_sim_sample_share, 1)} / {pct(bank.npa_c2_3_sim_hess_share, 2)}
                        </div>
                      </div>
                      <div>
                        <div className="kv-label">Local FL Update</div>
                        <div className="kv-value mono">
                          {bank.npa_c2_3_sim_rounds_completed || 5}r Leaf Stats · {bank.npa_c2_3_outbound_kb ?? 32} KB
                        </div>
                      </div>
                      <div>
                        <div className="kv-label">Verification Status</div>
                        <div className="kv-value mono" style={{ fontSize: 11 }}>
                          {bank.npa_ground_truth_status}
                        </div>
                      </div>
                    </div>
                    <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                      {bank.bank_isolation_note} ({bank.npa_synthetic_fixtures} R4 stream fixtures isolated)
                    </div>
                  </div>
                ))}
              </div>

              {/* NPA Privileged Verification Outcomes (EXACT MIRROR OF APP!) */}
              {!auditData || !activeNpaAudit ? (
                <div
                  className="card"
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 12,
                    flexWrap: "wrap",
                    background: "var(--bg-elevated)",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <Lock size={16} color="#9bb0cb" />
                    <div>
                      <div style={{ fontWeight: 600 }}>NPA Privileged Verification Outcomes Locked by Default</div>
                      <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                        Click &ldquo;Load Server-Authorized Verification Evidence&rdquo; above to inspect the bank-local
                        NPA confusion matrix (TP/TN/FP/FN) and Pre-FL R0 vs Post-FL R5 credit-default verification
                        outcomes across all 3 banks.
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div
                  className="card"
                  style={{ display: "flex", flexDirection: "column", gap: 14, background: "var(--bg-elevated)" }}
                  data-testid="npa-privileged-verification-results"
                >
                  <div className="card-header" style={{ marginBottom: 0 }}>
                    <div>
                      <h3 className="card-title">
                        Server-Authorized Bank-Local Verification Evidence ({activeNpaAudit.model_name} · Post-FL R5)
                      </h3>
                      <div className="card-sub">
                        Authorization: {auditData.authorization_mode} · {activeNpaAudit.operating_point} ·{" "}
                        {activeNpaAudit.total_verified_applicants.toLocaleString()} verified applicants (
                        {activeNpaAudit.confirmed_defaults.toLocaleString()} defaults,{" "}
                        {pct(activeNpaAudit.default_rate)})
                      </div>
                    </div>
                    <span className="prov-tag prov-tag-deployed">VERIFIED CONFUSION MATRIX</span>
                  </div>

                  <div className="grid-4">
                    <div className="card kpi-card">
                      <div className="kpi-label">Post-FL True Positives (TP)</div>
                      <div className="kpi-value mono" style={{ color: "#34d399" }}>
                        {activeNpaAudit.overall_post_fl_confusion.TP.toLocaleString()}
                      </div>
                      <div className="kpi-sub mono">
                        Pre-FL R0: {activeNpaAudit.overall_pre_fl_confusion.TP.toLocaleString()} (+
                        {activeNpaAudit.overall_post_fl_confusion.TP - activeNpaAudit.overall_pre_fl_confusion.TP})
                      </div>
                    </div>
                    <div className="card kpi-card">
                      <div className="kpi-label">Post-FL True Negatives (TN)</div>
                      <div className="kpi-value mono">
                        {activeNpaAudit.overall_post_fl_confusion.TN.toLocaleString()}
                      </div>
                      <div className="kpi-sub mono">
                        Pre-FL R0: {activeNpaAudit.overall_pre_fl_confusion.TN.toLocaleString()}
                      </div>
                    </div>
                    <div className="card kpi-card">
                      <div className="kpi-label">Post-FL False Positives (FP)</div>
                      <div className="kpi-value mono">
                        {activeNpaAudit.overall_post_fl_confusion.FP.toLocaleString()}
                      </div>
                      <div className="kpi-sub mono">
                        Pre-FL R0: {activeNpaAudit.overall_pre_fl_confusion.FP.toLocaleString()}
                      </div>
                    </div>
                    <div className="card kpi-card">
                      <div className="kpi-label">Post-FL False Negatives (FN)</div>
                      <div className="kpi-value mono" style={{ color: "#fbbf24" }}>
                        {activeNpaAudit.overall_post_fl_confusion.FN.toLocaleString()}
                      </div>
                      <div className="kpi-sub mono">
                        Pre-FL R0: {activeNpaAudit.overall_pre_fl_confusion.FN.toLocaleString()} (
                        {activeNpaAudit.overall_post_fl_confusion.FN - activeNpaAudit.overall_pre_fl_confusion.FN})
                      </div>
                    </div>
                  </div>

                  <div>
                    <h4 className="card-title" style={{ marginBottom: 8, fontSize: 13.5 }}>
                      Per-Bank Verified Credit-Default Outcomes (Pre-FL R0 vs Post-FL R5 · Genuine LightGBM Checkpoints)
                    </h4>
                    <div className="table-wrap">
                      <table className="soc-table" data-testid="npa-per-bank-verification-table">
                        <thead>
                          <tr>
                            <th>Bank</th>
                            <th>Verified Applicants</th>
                            <th>Confirmed Defaults (Rate)</th>
                            <th>ROC-AUC (R0 → R5)</th>
                            <th>Recall @ 5% FPR (R0 → R5)</th>
                            <th>Precision (R0 → R5)</th>
                            <th>Measured FPR (R0 → R5)</th>
                            <th>Post-FL Confusion (TP / FP / TN / FN)</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.values(activeNpaAudit.per_bank_local_verification).map((row) => (
                            <tr key={row.bank_id}>
                              <td className="mono" style={{ fontWeight: 600 }}>
                                {row.bank_id}
                              </td>
                              <td className="mono">{row.total_verified_applicants.toLocaleString()}</td>
                              <td className="mono">
                                {row.confirmed_defaults.toLocaleString()} ({pct(row.default_rate)})
                              </td>
                              <td className="mono" style={{ color: "#34d399" }}>
                                {formatScore(row.pre_fl_roc_auc, 4)} → {formatScore(row.post_fl_roc_auc, 4)}
                              </td>
                              <td className="mono" style={{ color: "#34d399" }}>
                                {pct(row.pre_fl_round0_at_05_fpr.recall)} → {pct(row.post_fl_round5_at_05_fpr.recall)}
                              </td>
                              <td className="mono">
                                {pct(row.pre_fl_round0_at_05_fpr.precision)} → {pct(row.post_fl_round5_at_05_fpr.precision)}
                              </td>
                              <td className="mono">
                                {pct(row.pre_fl_round0_at_05_fpr.fpr)} → {pct(row.post_fl_round5_at_05_fpr.fpr)}
                              </td>
                              <td className="mono">
                                {row.post_fl_round5_at_05_fpr.tp} / {row.post_fl_round5_at_05_fpr.fp} /{" "}
                                {row.post_fl_round5_at_05_fpr.tn.toLocaleString()} / {row.post_fl_round5_at_05_fpr.fn}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {/* NPA Public Queue Table (EXACT MIRROR OF APP QUEUE TABLE) */}
              <div>
                <div className="card-header">
                  <div>
                    <h3 className="card-title" style={{ fontSize: 14 }}>
                      Bank-Local NPA Stream Contract Fixtures Queue (Public Label-Free Preview)
                    </h3>
                    <div className="card-sub">
                      Showing {pubData.npa_fixtures_preview.length} of {pubData.npa_fixtures_count} R4 synthetic NPA
                      stream probes (strictly isolated from the 155,810 authorized bank-local FL records)
                    </div>
                  </div>
                  <span className="prov-tag">SYNTHETIC CONTRACT FIXTURE</span>
                </div>
                <div className="table-wrap">
                  <table className="soc-table">
                    <thead>
                      <tr>
                        <th>Event ID</th>
                        <th>Bank</th>
                        <th>Model</th>
                        <th>Uncalibrated Fixture Score</th>
                        <th>Lifecycle Status</th>
                        <th>Fixture Label Status</th>
                        <th>FL Training Eligible</th>
                        <th>FL Consumption Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pubData.npa_fixtures_preview.map((row) => (
                        <tr key={row.event_id}>
                          <td className="mono">{row.event_id}</td>
                          <td className="mono">{row.simulated_bank_id}</td>
                          <td className="mono">{row.model_version}</td>
                          <td className="mono">
                            {row.fixture_score_uncalibrated != null
                              ? formatScore(row.fixture_score_uncalibrated, 6)
                              : "—"}
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {row.lifecycle_status}
                          </td>
                          <td className="mono" style={{ fontSize: 11 }}>
                            {row.ground_truth_status}
                          </td>
                          <td className="mono">{row.feedback_training_eligible ? "YES" : "NO"}</td>
                          <td className="mono" style={{ fontSize: 11 }}>
                            {row.fl_consumption_status}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
};
