import React from "react";
import { AlertTriangle, CheckCircle2, Info, Loader2 } from "lucide-react";
import type { AlertSeverity, AlertStatus } from "../types/soc";

export const SeverityBadge: React.FC<{ severity: AlertSeverity | string }> = ({ severity }) => (
  <span className={`badge sev-${severity}`}>{severity}</span>
);

export const StatusBadge: React.FC<{ status: AlertStatus | string }> = ({ status }) => (
  <span className={`badge st-${status}`}>{status.replace("_", " ")}</span>
);

export const ModelBadge: React.FC<{ modelId: string }> = ({ modelId }) => (
  <span className="badge pill-model mono">{modelId}</span>
);

export const DemoBadge: React.FC<{ demoMode?: boolean; liveApi?: boolean }> = ({
  demoMode = true,
  liveApi = false,
}) => {
  if (liveApi) {
    return <span className="badge pill-live">LIVE API (SYNTHETIC INPUT)</span>;
  }
  return <span className="badge pill-demo">{demoMode ? "SYNTHETIC DEMO" : "CONNECTED"}</span>;
};

export const LoadingState: React.FC<{ label?: string }> = ({ label = "Loading SOC telemetry..." }) => (
  <div className="empty-state" role="status">
    <Loader2 size={20} style={{ verticalAlign: "middle", marginRight: 8 }} />
    <span>{label}</span>
  </div>
);

export const ErrorState: React.FC<{ message: string; onRetry?: () => void }> = ({ message, onRetry }) => (
  <div className="banner banner-error" role="alert">
    <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
    <div style={{ flex: 1 }}>
      <strong>Backend Request Failed:</strong> {message}
    </div>
    {onRetry && (
      <button className="btn btn-sm" onClick={onRetry}>
        Retry
      </button>
    )}
  </div>
);

export const InfoBanner: React.FC<{
  kind?: "demo" | "info" | "ok" | "error";
  children: React.ReactNode;
}> = ({ kind = "demo", children }) => {
  const Icon = kind === "ok" ? CheckCircle2 : kind === "info" ? Info : AlertTriangle;
  return (
    <div className={`banner banner-${kind}`}>
      <Icon size={15} style={{ flexShrink: 0, marginTop: 2 }} />
      <div>{children}</div>
    </div>
  );
};

export const EmptyState: React.FC<{ title: string; detail?: string }> = ({ title, detail }) => (
  <div className="empty-state" style={{ padding: "22px 14px", textAlign: "center" }}>
    <div style={{ fontWeight: 600, color: "var(--text-primary)", marginBottom: detail ? 4 : 0 }}>{title}</div>
    {detail && <div style={{ fontSize: 12.5, color: "var(--text-muted)" }}>{detail}</div>}
  </div>
);

export function formatUtc(ts?: string | null): string {
  if (!ts) return "—";
  return ts.replace("T", " ").replace("Z", " UTC");
}

export function formatScore(score?: number | null, digits = 4): string {
  if (score === null || score === undefined || Number.isNaN(score)) return "N/A";
  return score.toFixed(digits);
}
