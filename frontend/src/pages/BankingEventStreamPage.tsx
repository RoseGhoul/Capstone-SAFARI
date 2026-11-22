import React, { useCallback, useEffect, useState } from "react";
import { RefreshCw, Search, X } from "lucide-react";
import { socApi } from "../api/socClient";
import type { RecoveryStreamEventItem, RecoveryStreamEventsResponse } from "../types/recovery";
import { EmptyState, ErrorState, InfoBanner, LoadingState, formatUtc } from "../components/Badges";

export const BankingEventStreamPage: React.FC = () => {
  const [data, setData] = useState<RecoveryStreamEventsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [bankId, setBankId] = useState("ALL");
  const [domain, setDomain] = useState("ALL");
  const [provenance, setProvenance] = useState("ALL");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [replayCursor, setReplayCursor] = useState<number | null>(null);
  const [selectedEvent, setSelectedEvent] = useState<RecoveryStreamEventItem | null>(null);

  const loadStream = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await socApi.listRecoveryStreamEvents({
        bank_id: bankId,
        domain,
        provenance,
        search: search || undefined,
        page,
        page_size: 20,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load R2.1 banking event stream.");
    } finally {
      setLoading(false);
    }
  }, [bankId, domain, provenance, search, page]);

  useEffect(() => {
    void loadStream();
  }, [loadStream]);

  const handleStepReplay = () => {
    if (!data || data.items.length === 0) return;
    const nextIdx = replayCursor === null ? 0 : (replayCursor + 1) % data.items.length;
    setReplayCursor(nextIdx);
    setSelectedEvent(data.items[nextIdx]);
  };

  const counts = (data?.counts || {}) as Record<string, number>;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }} data-testid="banking-stream-page">
      <InfoBanner kind="info">
        <strong>R2.1 Heterogeneous Banking Event Stream (Label-Free):</strong> Interleaves original PaySim APP
        test-origin records (<span className="prov-tag">ORIGINAL DATASET</span>, 39-feature contract) with{" "}
        <span className="prov-tag prov-tag-caution">SYNTHETIC CONTRACT FIXTURE</span> NPA events (35-feature contract,
        NOT genuine labeled Home Credit records) and negative controls. Ground-truth labels are stripped before
        authorized verification.
      </InfoBanner>

      {data && (
        <section className="kpi-grid" aria-label="Stream Summary KPIs">
          <div className="card kpi-card">
            <div className="kpi-label">Total Mixed Stream Events</div>
            <div className="kpi-value mono">{counts.total_events ?? data.total}</div>
            <div className="kpi-sub mono">{data.stream_id}</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">Genuine APP Test-Origin</div>
            <div className="kpi-value mono">{counts.genuine_app_events ?? 180}</div>
            <div className="kpi-sub">ORIGINAL DATASET · 39 features</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">NPA Synthetic Fixtures</div>
            <div className="kpi-value mono">{counts.npa_synthetic_contract_fixtures ?? 45}</div>
            <div className="kpi-sub">SYNTHETIC CONTRACT FIXTURE · 35 features</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">Negative Controls</div>
            <div className="kpi-value mono">{counts.negative_control_fixtures ?? 7}</div>
            <div className="kpi-sub">Schema / domain abstention tests</div>
          </div>
        </section>
      )}

      <div className="filter-bar" aria-label="Stream Filters">
        <div style={{ position: "relative", flex: "1 1 220px" }}>
          <Search size={14} style={{ position: "absolute", left: 10, top: 10, color: "var(--text-muted)" }} />
          <input
            type="text"
            className="input"
            aria-label="Search Stream Events"
            placeholder="Search event ID, bank, partition role..."
            style={{ paddingLeft: 30, width: "100%" }}
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
          />
        </div>

        <select
          aria-label="Stream Bank Filter"
          className="select"
          value={bankId}
          onChange={(e) => {
            setBankId(e.target.value);
            setPage(1);
          }}
        >
          <option value="ALL">All Banks (3)</option>
          <option value="client_1">client_1</option>
          <option value="client_2">client_2</option>
          <option value="client_3">client_3</option>
        </select>

        <select
          aria-label="Stream Domain Filter"
          className="select"
          value={domain}
          onChange={(e) => {
            setDomain(e.target.value);
            setPage(1);
          }}
        >
          <option value="ALL">All Domains</option>
          <option value="APP">APP Payment (39-feat)</option>
          <option value="NPA">NPA Credit Fixture (35-feat)</option>
          <option value="CONTROL">Negative Controls</option>
        </select>

        <select
          aria-label="Stream Provenance Filter"
          className="select"
          value={provenance}
          onChange={(e) => {
            setProvenance(e.target.value);
            setPage(1);
          }}
        >
          <option value="ALL">All Provenance</option>
          <option value="ORIGINAL DATASET">ORIGINAL DATASET</option>
          <option value="SYNTHETIC CONTRACT FIXTURE">SYNTHETIC CONTRACT FIXTURE</option>
          <option value="NEGATIVE_CONTROL">NEGATIVE_CONTROL</option>
        </select>

        <button type="button" className="btn btn-primary" onClick={handleStepReplay} disabled={!data?.items.length}>
          Replay Next Event
        </button>

        <button type="button" className="btn" onClick={() => void loadStream()} disabled={loading}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && <ErrorState message={error} onRetry={() => void loadStream()} />}
      {loading && !data && <LoadingState label="Loading R2.1 mixed banking event stream..." />}

      {data && data.items.length === 0 && (
        <EmptyState title="No matching stream events" detail="Adjust bank, domain, or search filters." />
      )}

      {data && data.items.length > 0 && (
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Interleaved Mixed Event Stream</h2>
              <div className="card-sub">
                Showing {data.items.length} of {data.total} events · Labels strictly stripped ({String(data.labels_stripped)})
              </div>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <button
                type="button"
                className="btn"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                Prev
              </button>
              <span className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                Page {data.page} / {data.total_pages}
              </span>
              <button
                type="button"
                className="btn"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
              >
                Next
              </button>
            </div>
          </div>

          <div className="table-wrap">
            <table className="soc-table" data-testid="stream-events-table">
              <thead>
                <tr>
                  <th>Event ID</th>
                  <th>Arrival Time</th>
                  <th>Bank</th>
                  <th>Domain</th>
                  <th>Source Provenance</th>
                  <th>Partition Role</th>
                  <th>Feature Contract</th>
                  <th>Routing</th>
                  <th>Verification</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((ev) => (
                  <tr
                    key={ev.event_id}
                    onClick={() => setSelectedEvent(ev)}
                    style={{
                      cursor: "pointer",
                      background:
                        selectedEvent?.event_id === ev.event_id ? "rgba(59, 130, 246, 0.1)" : undefined,
                    }}
                  >
                    <td className="mono" style={{ fontWeight: 600 }}>
                      {ev.event_id}
                    </td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {formatUtc(ev.simulated_arrival_time)}
                    </td>
                    <td className="mono">{ev.simulated_bank_id}</td>
                    <td>{ev.event_domain === "PAYMENT_TRANSACTION" ? "APP Payment" : ev.event_domain === "CREDIT_RISK_APPLICATION" ? "NPA Credit" : ev.event_domain}</td>
                    <td>
                      <span
                        className={`prov-tag${
                          ev.is_synthetic_fixture
                            ? " prov-tag-caution"
                            : ev.is_negative_control
                            ? " prov-tag-restricted"
                            : ""
                        }`}
                      >
                        {ev.source_provenance}
                      </span>
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {ev.experiment_partition_role}
                    </td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {ev.feature_compatibility}
                    </td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {ev.routing_status}
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {ev.verification_status}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {selectedEvent && (
        <section className="card" data-testid="stream-event-inspector">
          <div className="card-header">
            <div>
              <h3 className="card-title">Event Inspector — {selectedEvent.event_id}</h3>
              <div className="card-sub">
                {selectedEvent.simulated_bank_id} · {selectedEvent.feature_compatibility} · Ground-truth labels stripped
              </div>
            </div>
            <button type="button" className="btn" onClick={() => setSelectedEvent(null)}>
              <X size={14} /> Close
            </button>
          </div>

          <div className="kv-grid" style={{ marginBottom: 12 }}>
            <div>
              <div className="kv-label">Source Provenance</div>
              <div className="kv-value">{selectedEvent.source_provenance}</div>
            </div>
            <div>
              <div className="kv-label">Source Namespace</div>
              <div className="kv-value mono">{selectedEvent.source_namespace}</div>
            </div>
            <div>
              <div className="kv-label">Original / Experiment Partition</div>
              <div className="kv-value mono" style={{ fontSize: 12 }}>
                {selectedEvent.original_partition_role} → {selectedEvent.experiment_partition_role}
              </div>
            </div>
            <div>
              <div className="kv-label">Historical Exposure</div>
              <div className="kv-value mono" style={{ fontSize: 12 }}>
                {selectedEvent.historical_exposure_status}
              </div>
            </div>
            <div>
              <div className="kv-label">Schema Validation</div>
              <div className="kv-value mono">{selectedEvent.schema_validation_status}</div>
            </div>
            <div>
              <div className="kv-label">Verification Lifecycle (Label-Free)</div>
              <div className="kv-value mono">{selectedEvent.verification_status}</div>
            </div>
          </div>

          <details className="tech-details">
            <summary>
              Expand Full Feature Vector ({selectedEvent.feature_count} fields · {selectedEvent.feature_schema_version})
            </summary>
            <div className="kv-grid">
              {Object.entries(selectedEvent.all_features).map(([k, v]) => (
                <div key={k}>
                  <div className="kv-label mono">{k}</div>
                  <div className="kv-value mono" style={{ fontSize: 12 }}>
                    {v === null || v === undefined ? "null" : String(v)}
                  </div>
                </div>
              ))}
            </div>
          </details>
        </section>
      )}
    </div>
  );
};
