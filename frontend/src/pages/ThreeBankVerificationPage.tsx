import React, { useCallback, useEffect, useState } from "react";
import { Lock, RefreshCw, ShieldCheck } from "lucide-react";
import { socApi } from "../api/socClient";
import type {
  RecoveryVerificationAuditResponse,
  RecoveryVerificationPublicResponse,
} from "../types/recovery";
import { ErrorState, InfoBanner, LoadingState, formatScore, formatUtc } from "../components/Badges";

export const ThreeBankVerificationPage: React.FC = () => {
  const [pubData, setPubData] = useState<RecoveryVerificationPublicResponse | null>(null);
  const [auditData, setAuditData] = useState<RecoveryVerificationAuditResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [auditLoading, setAuditLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [bankFilter, setBankFilter] = useState("ALL");
  const [page, setPage] = useState(1);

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

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }} data-testid="three-bank-verification-page">
      <InfoBanner kind="info">
        <strong>R4 Three-Bank Delayed Verification &amp; Bank-Local Feedback:</strong> Each simulated bank maintains a
        physically isolated SQLite verification store (zero raw cross-bank sharing). Public operational views below are
        strictly label-free; verified outcomes and the 3 strict APP false negatives require server-authorized release.
        All 45 NPA synthetic fixtures remain permanently{" "}
        <code className="mono">NO_AUTHORIZED_GROUND_TRUTH</code>.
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
          <option value="client_1">client_1 (81 APP / 9 NPA)</option>
          <option value="client_2">client_2 (54 APP / 12 NPA)</option>
          <option value="client_3">client_3 (45 APP / 24 NPA)</option>
        </select>

        <button
          type="button"
          className="btn btn-primary"
          onClick={() => void handleLoadAuthorizedAudit()}
          disabled={auditLoading}
          data-testid="load-authorized-audit-btn"
        >
          <ShieldCheck size={14} />{" "}
          {auditLoading ? "Authorizing..." : "Load Server-Authorized R4 Verification Evidence"}
        </button>

        <button type="button" className="btn" onClick={() => void loadPublic()} disabled={loading}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && <ErrorState message={error} onRetry={() => void loadPublic()} />}
      {loading && !pubData && <LoadingState label="Loading three-bank verification stores..." />}

      {pubData && (
        <>
          <section className="kpi-grid" aria-label="Verification Overview KPIs">
            <div className="card kpi-card">
              <div className="kpi-label">Verified Eligible APP Feedback</div>
              <div className="kpi-value mono">{pubData.totals.app_eligible_feedback_rows}</div>
              <div className="kpi-sub">HISTORICAL EXPERIMENT · R4 Completed</div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">APP Pending / Due Now</div>
              <div className="kpi-value mono">
                {pubData.totals.app_pending_verification} / {pubData.totals.app_verification_due}
              </div>
              <div className="kpi-sub mono">Clock: {formatUtc(pubData.simulated_clock.current_time_utc)}</div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">NPA Synthetic Fixtures</div>
              <div className="kpi-value mono">{pubData.totals.npa_total_events}</div>
              <div className="kpi-sub">NO_AUTHORIZED_GROUND_TRUTH (0 FL rows)</div>
            </div>
            <div className="card kpi-card">
              <div className="kpi-label">Label Isolation Guard</div>
              <div className="kpi-value mono">{pubData.labels_exposed ? "EXPOSED" : "PROTECTED"}</div>
              <div className="kpi-sub">Public API exposes 0 ground-truth labels</div>
            </div>
          </section>

          <section className="grid-3" aria-label="Per-Bank Isolated Verification Stores" data-testid="three-bank-cards">
            {Object.values(pubData.per_bank_summary).map((bank) => (
              <div className="card" key={bank.bank_id} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="card-header" style={{ marginBottom: 0 }}>
                  <h2 className="card-title mono">{bank.bank_id}</h2>
                  <span className="prov-tag">BANK-LOCAL SQLITE</span>
                </div>
                <div className="kv-grid">
                  <div>
                    <div className="kv-label">APP Eligible Feedback</div>
                    <div className="kv-value mono">{bank.app_eligible_feedback}</div>
                  </div>
                  <div>
                    <div className="kv-label">NPA Synthetic Fixtures</div>
                    <div className="kv-value mono">{bank.npa_synthetic_fixtures}</div>
                  </div>
                  <div>
                    <div className="kv-label">FedGBDT-Hybrid Pool / Trees</div>
                    <div className="kv-value mono">
                      {bank.hybrid_fl_total_verified_rows} rows · +{bank.hybrid_local_residual_trees} res trees
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">NPA Label Status</div>
                    <div className="kv-value mono" style={{ fontSize: 11 }}>
                      {bank.npa_ground_truth_status}
                    </div>
                  </div>
                </div>
                <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>{bank.bank_isolation_note}</div>
              </div>
            ))}
          </section>

          {auditError && <ErrorState message={auditError} />}

          {!auditData ? (
            <section className="card" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <Lock size={16} color="#9bb0cb" />
                <div>
                  <div style={{ fontWeight: 600 }}>Privileged Verification Outcomes Locked by Default</div>
                  <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                    Click &ldquo;Load Server-Authorized R4 Verification Evidence&rdquo; to inspect the completed strict
                    confusion matrix (TP/TN/FP/FN) and the 3 genuine strict-threshold APP false negatives. No verifier
                    secrets are embedded in frontend code.
                  </div>
                </div>
              </div>
            </section>
          ) : (
            <section className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }} data-testid="privileged-verification-results">
              <div className="card-header" style={{ marginBottom: 0 }}>
                <div>
                  <h2 className="card-title">Server-Authorized R4 Completed Verification Evidence (APP_B_v1)</h2>
                  <div className="card-sub">
                    Authorization: {auditData.authorization_mode} · NPA Ground Truth: {auditData.npa_ground_truth_status}
                  </div>
                </div>
                <span className="prov-tag">HISTORICAL EXPERIMENT</span>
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
                <h3 className="card-title" style={{ marginBottom: 8 }}>
                  Inspectable Genuine APP Strict-Threshold False Negatives ({auditData.strict_false_negatives_count})
                </h3>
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
            </section>
          )}

          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Bank-Local APP Prediction &amp; Verification Queue (Public Label-Free View)</h2>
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
          </section>
        </>
      )}
    </div>
  );
};
