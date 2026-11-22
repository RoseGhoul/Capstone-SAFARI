import React, { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { socApi } from "../api/socClient";
import type { ModelHealthCard, ModelMonitoringResponse } from "../types/soc";
import { ErrorState, InfoBanner, LoadingState, ModelBadge, formatUtc } from "../components/Badges";

function integrationBadgeClass(status: string): string {
  if (status === "ONLINE_ACTIVE") return "pill-live";
  if (status.includes("DEMO") || status.includes("REFERENCE")) return "pill-demo";
  return "pill-pending";
}

const ModelCard: React.FC<{ card: ModelHealthCard }> = ({ card }) => (
  <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
    <div className="card-header" style={{ marginBottom: 0 }}>
      <div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <ModelBadge modelId={card.model_id} />
          <h2 className="card-title">{card.model_name}</h2>
        </div>
        <p className="card-sub">{card.domain}</p>
      </div>
      <span className={`badge ${integrationBadgeClass(card.integration_status)}`}>
        {card.integration_status}
      </span>
    </div>

    <div className="kv-grid">
      <div>
        <div className="kv-label">Deployed Inference Version</div>
        <div className="kv-value mono">{card.deployed_inference_version || "NONE (Not Integrated)"}</div>
      </div>
      <div>
        <div className="kv-label">Available FL Candidate</div>
        <div className="kv-value mono">
          {card.available_fl_candidate || "None"}
          {card.model_id === "APP" && card.available_fl_candidate && (
            <span
              className={`badge ${card.fl_candidate_deployed ? "pill-live" : "pill-demo"}`}
              style={{ marginLeft: 6 }}
            >
              {card.fl_candidate_deployed ? "DEPLOYED" : "NOT DEPLOYED"}
            </span>
          )}
        </div>
      </div>
      <div>
        <div className="kv-label">Serving Readiness</div>
        <div className="kv-value mono">
          {card.serving_ready ? "READY (Local API)" : "NOT LIVE"}
          {card.model_id === "NPA" && (
            <span style={{ color: "#fcd34d", marginLeft: 6 }}>
              | SOC Demo Adapter: {card.dashboard_demo_ready ? "READY" : "OFF"}
            </span>
          )}
        </div>
      </div>
      <div>
        <div className="kv-label">Last Recorded Inference</div>
        <div className="kv-value mono">{formatUtc(card.last_successful_inference)}</div>
      </div>
      <div style={{ gridColumn: "1 / -1" }}>
        <div className="kv-label">Provenance</div>
        <div className="kv-value mono" style={{ fontSize: 11.5 }}>
          {card.provenance}
        </div>
      </div>
      <div style={{ gridColumn: "1 / -1" }}>
        <div className="kv-label">Federated Learning Status</div>
        <div className="kv-value">{card.federated_learning_status}</div>
      </div>
      <div style={{ gridColumn: "1 / -1" }}>
        <div className="kv-label">Endpoint</div>
        <div className="kv-value mono" style={{ fontSize: 11.5 }}>
          {card.endpoint || "—"}
        </div>
      </div>
    </div>

    <div className="banner banner-info" style={{ fontSize: 12 }}>
      <div>{card.metrics_scope_notice}</div>
    </div>

    {card.data_rights_notice && (
      <div className="banner banner-demo" style={{ fontSize: 12 }}>
        <div>
          <strong>Dataset-Use Rights Notice:</strong> {card.data_rights_notice}
        </div>
      </div>
    )}

    {card.availability_error && (
      <div className="banner banner-error" style={{ fontSize: 12 }}>
        <div>
          <strong>Availability / Integration Status:</strong> {card.availability_error}
        </div>
      </div>
    )}

    {Object.keys(card.verified_historical_metrics).length > 0 && (
      <div>
        <div className="kv-label" style={{ marginBottom: 4 }}>
          Verified Historical Offline Validation / Test Metadata (NOT Live Performance)
        </div>
        <pre className="code-block">
          {JSON.stringify(card.verified_historical_metrics, null, 2)}
        </pre>
      </div>
    )}
  </div>
);

export const ModelMonitoringPage: React.FC = () => {
  const [data, setData] = useState<ModelMonitoringResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadModels = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await socApi.getModels();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model monitoring status.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadModels();
  }, [loadModels]);

  const activeModels = (data?.models || []).filter((m) => m.model_id === "APP");
  const restrictedModels = (data?.models || []).filter((m) => m.model_id === "NPA");
  const unintegratedModels = (data?.models || []).filter((m) => m.model_id === "ATO" || m.model_id === "MULE");

  return (
    <>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <InfoBanner kind="info">
          {data?.demo_mode_banner ||
            "Model registry promotion and rollback remain read-only. Active operational models are separated from restricted references and future unintegrated work."}
        </InfoBanner>
        <button className="btn" onClick={() => void loadModels()} disabled={loading}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {error && <ErrorState message={error} onRetry={() => void loadModels()} />}
      {loading && !data && <LoadingState label="Inspecting live model health & registry..." />}

      {data && (
        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          <section>
            <h2 style={{ fontSize: 14, color: "var(--text-secondary)", margin: "0 0 10px", textTransform: "uppercase", letterSpacing: "0.05em" }}>
              Active &amp; Available Models
            </h2>
            <div className="grid-2">
              {activeModels.map((card) => (
                <ModelCard key={card.model_id} card={card} />
              ))}
            </div>
          </section>

          <section>
            <h2 style={{ fontSize: 14, color: "var(--text-secondary)", margin: "0 0 10px", textTransform: "uppercase", letterSpacing: "0.05em" }}>
              Restricted / Reference Models
            </h2>
            <div className="grid-2">
              {restrictedModels.map((card) => (
                <ModelCard key={card.model_id} card={card} />
              ))}
            </div>
          </section>

          {unintegratedModels.length > 0 && (
            <details className="advanced-details" data-testid="future-unintegrated-models">
              <summary>
                Future Work / Unintegrated Models ({unintegratedModels.map((m) => m.model_id).join(", ")} — Excluded from Active SOC Operations)
              </summary>
              <div className="grid-2" style={{ marginTop: 12 }}>
                {unintegratedModels.map((card) => (
                  <ModelCard key={card.model_id} card={card} />
                ))}
              </div>
            </details>
          )}
        </div>
      )}
    </>
  );
};
