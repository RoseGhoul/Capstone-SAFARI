import React, { useCallback, useEffect, useState } from "react";
import { RefreshCw, Search } from "lucide-react";
import { socApi } from "../api/socClient";
import type { RecoveryRoutingRecordItem, RecoveryRoutingRecordsResponse } from "../types/recovery";
import { EmptyState, ErrorState, InfoBanner, LoadingState, formatScore } from "./Badges";

const CATEGORY_LABELS: Record<string, string> = {
  ORIGINAL_APP_INFERENCE: "Original APP Inference",
  NPA_FIXTURE_ONLY_INFERENCE: "NPA Fixture-Only Inference",
  INCOMPATIBLE_INPUTS_ABSTAINED: "Incompatible Inputs (Abstained)",
  UNAUTHORIZED_MODEL_EXECUTION: "Unauthorized Execution",
};

export const R3RoutingRecordsPanel: React.FC = () => {
  const [data, setData] = useState<RecoveryRoutingRecordsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [bankId, setBankId] = useState("ALL");
  const [category, setCategory] = useState("ALL");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<RecoveryRoutingRecordItem | null>(null);

  const loadRecords = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await socApi.listRecoveryRoutingRecords({
        bank_id: bankId,
        category,
        search: search || undefined,
        page,
        page_size: 20,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load R3 routing and inference records.");
    } finally {
      setLoading(false);
    }
  }, [bankId, category, search, page]);

  useEffect(() => {
    void loadRecords();
  }, [loadRecords]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }} data-testid="r3-routing-records-panel">
      <InfoBanner kind="info">
        <strong>R3 Persisted Policy V2 Routing &amp; Genuine Model Inference:</strong> Differentiates original APP
        LightGBM inferences (<code className="mono">APP_B_v1</code>) from synthetic NPA contract-fixture inferences (
        <code className="mono">NPA_REF_LGBM_50</code>, uncalibrated — NOT measured default-detection performance) and
        abstained incompatible inputs. Zero hidden labels are used during routing; APP fraud probabilities and NPA
        fixture scores are never compared directly.
      </InfoBanner>

      {data && (
        <section className="kpi-grid" aria-label="R3 Routing Category Breakdown">
          <div className="card kpi-card">
            <div className="kpi-label">Original APP Inference</div>
            <div className="kpi-value mono">{data.summary_counts.ORIGINAL_APP_INFERENCE ?? 0}</div>
            <div className="kpi-sub">APP_B_v1 · 39-feature contract</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">NPA Fixture-Only Inference</div>
            <div className="kpi-value mono">{data.summary_counts.NPA_FIXTURE_ONLY_INFERENCE ?? 0}</div>
            <div className="kpi-sub">SYNTHETIC CONTRACT FIXTURE · Uncalibrated</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">Incompatible Inputs Abstained</div>
            <div className="kpi-value mono">{data.summary_counts.INCOMPATIBLE_INPUTS_ABSTAINED ?? 0}</div>
            <div className="kpi-sub">Fail-closed mandatory/schema gates</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">Unauthorized Executions</div>
            <div className="kpi-value mono">{data.summary_counts.UNAUTHORIZED_MODEL_EXECUTION ?? 0}</div>
            <div className="kpi-sub">Zero unauthorized real-data NPA runs</div>
          </div>
        </section>
      )}

      <div className="filter-bar">
        <div style={{ position: "relative", flex: "1 1 220px" }}>
          <Search size={14} style={{ position: "absolute", left: 10, top: 10, color: "var(--text-muted)" }} />
          <input
            type="text"
            className="input"
            aria-label="Search R3 Routing Records"
            placeholder="Search event ID, bank, model, or explanation..."
            style={{ paddingLeft: 30, width: "100%" }}
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
          />
        </div>

        <select
          aria-label="R3 Bank Filter"
          className="select"
          value={bankId}
          onChange={(e) => {
            setBankId(e.target.value);
            setPage(1);
          }}
        >
          <option value="ALL">All Banks</option>
          <option value="client_1">client_1</option>
          <option value="client_2">client_2</option>
          <option value="client_3">client_3</option>
        </select>

        <select
          aria-label="R3 Execution Category Filter"
          className="select"
          value={category}
          onChange={(e) => {
            setCategory(e.target.value);
            setPage(1);
          }}
        >
          <option value="ALL">All Categories</option>
          <option value="ORIGINAL_APP_INFERENCE">Original APP Inference</option>
          <option value="NPA_FIXTURE_ONLY_INFERENCE">NPA Fixture-Only Inference</option>
          <option value="INCOMPATIBLE_INPUTS_ABSTAINED">Incompatible / Abstained</option>
          <option value="UNAUTHORIZED_MODEL_EXECUTION">Unauthorized Execution</option>
        </select>

        <button type="button" className="btn" onClick={() => void loadRecords()} disabled={loading}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && <ErrorState message={error} onRetry={() => void loadRecords()} />}
      {loading && !data && <LoadingState label="Loading persisted R3 routing decisions..." />}
      {data && data.items.length === 0 && (
        <EmptyState title="No routing records match filters" detail="Clear search or category filters." />
      )}

      {data && data.items.length > 0 && (
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Persisted R3 Routing &amp; Genuine Model Predictions</h2>
              <div className="card-sub">
                Showing {data.items.length} of {data.total} persisted records · Labels used in routing: false
              </div>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <button type="button" className="btn" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
                Prev
              </button>
              <span className="mono" style={{ fontSize: 12 }}>
                Page {data.page} / {data.total_pages}
              </span>
              <button
                type="button"
                className="btn"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          </div>

          <div className="table-wrap">
            <table className="soc-table" data-testid="r3-routing-table">
              <thead>
                <tr>
                  <th>Event ID</th>
                  <th>Bank</th>
                  <th>Category</th>
                  <th>Selected Model</th>
                  <th>Feature Sufficiency</th>
                  <th>APP Fraud Prob</th>
                  <th>NPA Fixture Score (Uncal.)</th>
                  <th>Threshold / Outcome</th>
                  <th>Abstention / Explanation</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((r) => {
                  const appCov = r.feature_sufficiency.APP;
                  const npaCov = r.feature_sufficiency.NPA;
                  return (
                    <tr
                      key={r.record_id}
                      onClick={() => setSelected(r)}
                      style={{
                        cursor: "pointer",
                        background: selected?.record_id === r.record_id ? "rgba(59, 130, 246, 0.1)" : undefined,
                      }}
                    >
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {r.event_id}
                      </td>
                      <td className="mono">{r.simulated_bank_id}</td>
                      <td>
                        <span
                          className={`prov-tag${
                            r.execution_category === "NPA_FIXTURE_ONLY_INFERENCE"
                              ? " prov-tag-caution"
                              : r.execution_category === "INCOMPATIBLE_INPUTS_ABSTAINED"
                              ? " prov-tag-restricted"
                              : ""
                          }`}
                        >
                          {CATEGORY_LABELS[r.execution_category] || r.execution_category}
                        </span>
                      </td>
                      <td className="mono">{r.executed_model_version || "ABSTAINED"}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>
                        {r.executed_model_family === "APP"
                          ? `APP ${appCov.compatible ?? 0}/${appCov.required ?? 39} (${appCov.mandatory_status})`
                          : r.executed_model_family === "NPA"
                          ? `NPA ${npaCov.compatible ?? 0}/${npaCov.required ?? 35} (${npaCov.mandatory_status})`
                          : `APP ${appCov.mandatory_status || "FAIL"} / NPA ${npaCov.mandatory_status || "FAIL"}`}
                      </td>
                      <td className="mono">
                        {r.app_fraud_probability !== null ? formatScore(r.app_fraud_probability, 6) : "—"}
                      </td>
                      <td className="mono" style={{ color: "var(--text-secondary)" }}>
                        {r.npa_fixture_score_uncalibrated !== null
                          ? `${formatScore(r.npa_fixture_score_uncalibrated, 4)} (fixture)`
                          : "—"}
                      </td>
                      <td className="mono" style={{ fontSize: 11.5 }}>
                        {r.executed_real_inference
                          ? `${r.decision_label || r.risk_level || "SCORED"} (${formatScore(r.operating_threshold, 4)})`
                          : "ABSTAINED"}
                      </td>
                      <td style={{ fontSize: 12, maxWidth: 260 }}>
                        {r.abstention_reason || r.routing_explanation}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {selected && (
        <section className="card">
          <div className="card-header">
            <h3 className="card-title">Routing Detail — {selected.event_id}</h3>
            <button type="button" className="btn" onClick={() => setSelected(null)}>
              Close
            </button>
          </div>
          <div className="kv-grid">
            <div>
              <div className="kv-label">Eligible Model Families</div>
              <div className="kv-value mono">
                {selected.eligible_model_families.length ? selected.eligible_model_families.join(", ") : "None"}
              </div>
            </div>
            <div>
              <div className="kv-label">Domain Compatibility</div>
              <div className="kv-value mono">
                APP={String(selected.domain_compatibility.APP)} · NPA={String(selected.domain_compatibility.NPA)}
              </div>
            </div>
            <div>
              <div className="kv-label">Score Semantics</div>
              <div className="kv-value">{selected.score_semantics}</div>
            </div>
            <div>
              <div className="kv-label">Failed Gates</div>
              <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                {selected.failed_gates.length ? selected.failed_gates.join(", ") : "None"}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
