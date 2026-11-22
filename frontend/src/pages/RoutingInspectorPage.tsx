import React, { useEffect, useState } from "react";
import { socApi } from "../api/socClient";
import { R3RoutingRecordsPanel } from "../components/R3RoutingRecordsPanel";
import type {
  ModelInferenceOutcome,
  ModelRoutingEvaluation,
  RouteAnalyzeResponse,
  RoutingDecisionResponse,
  RoutingSampleItem,
} from "../types/soc";

const READINESS_BADGE_CLASS: Record<string, string> = {
  READY: "badge pill-live",
  RESTRICTED: "badge pill-demo",
  INSUFFICIENT_FEATURES: "badge pill-pending",
  DOMAIN_MISMATCH: "badge pill-pending",
  SEMANTIC_MISMATCH: "badge pill-demo",
  UNAVAILABLE: "badge pill-pending",
  NOT_INTEGRATED: "badge pill-pending",
};

const OUTCOME_LABELS: Record<string, string> = {
  APP_ONLY: "APP ONLY",
  NPA_ONLY: "NPA ONLY",
  BOTH_APP_AND_NPA: "BOTH APP & NPA",
  NEITHER: "NEITHER (ABSTAINED)",
};

const GATE_LABELS: Array<[string, string]> = [
  ["gate_a_domain", "Gate A · Domain"],
  ["gate_b_feature_semantics", "Gate B · Semantics"],
  ["gate_c_mandatory_inputs", "Gate C · Mandatory"],
  ["gate_d_feature_engineering", "Gate D · Engineering"],
  ["gate_e_missing_value_support", "Gate E · Missing/Sufficiency"],
  ["gate_f_model_readiness", "Gate F · Readiness"],
  ["gate_g_validated_reliability", "Gate G · Reliability"],
];

const ModelEligibilityCard: React.FC<{
  title: string;
  evaluation: ModelRoutingEvaluation & Record<string, any>;
}> = ({ title, evaluation }) => {
  const pct = Math.round(evaluation.feature_coverage * 1000) / 10;
  const thresholdPct = Math.round(evaluation.coverage_threshold * 100);
  const badgeClass = READINESS_BADGE_CLASS[evaluation.model_availability] || "badge pill-pending";
  const bankEntryCov = typeof evaluation.banking_entry_coverage === "number" ? Math.round(evaluation.banking_entry_coverage * 1000) / 10 : null;
  const shapCov = typeof evaluation.shap_weighted_coverage === "number" ? Math.round(evaluation.shap_weighted_coverage * 1000) / 10 : null;
  const gainCov = typeof evaluation.gain_weighted_coverage === "number" ? Math.round(evaluation.gain_weighted_coverage * 1000) / 10 : null;
  const gates = evaluation.eligibility_gates as Record<string, { passed: boolean; reason: string }> | undefined;
  const recommendedEnrich = (evaluation.recommended_enrichment_fields as string[] | undefined) || [];
  const shortlistStatus = evaluation.shortlist_status as string | undefined;

  return (
    <div className="panel" data-testid={`eligibility-card-${evaluation.model_id}`}>
      <div className="panel-header" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <div>
          <h3 className="panel-title" style={{ margin: 0 }}>{title}</h3>
          <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
            Deployed / Reference: <span className="mono">{evaluation.deployed_model_version || "None"}</span>
            {evaluation.applicable_domain ? ` · Domain: ${evaluation.applicable_domain}` : ""}
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {shortlistStatus && (
            <span className={shortlistStatus === "SHORTLISTED" ? "badge pill-research" : "badge pill-pending"}>
              Shortlist: {shortlistStatus}
            </span>
          )}
          <span className={evaluation.model_eligible ? "badge pill-live" : "badge pill-pending"}>
            {evaluation.model_eligible ? "ELIGIBLE" : "INELIGIBLE"}
          </span>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 12, paddingTop: 8 }}>
        {/* Bidirectional Denominator 1: Banking-Entry Coverage R_m */}
        {bankEntryCov !== null && (
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
              <span style={{ color: "var(--text-secondary)" }}>Banking-Entry Coverage (R_m = usable / relevant supplied)</span>
              <span className="mono">
                <strong>{bankEntryCov.toFixed(1)}%</strong> ({(evaluation.usable_bank_concepts || []).length}/
                {evaluation.total_relevant_supplied_concepts ?? 0})
              </span>
            </div>
            <div className="cov-bar-track">
              <div
                className="cov-bar-fill"
                style={{
                  width: `${Math.min(100, bankEntryCov)}%`,
                  background: bankEntryCov >= 60 ? "var(--accent-cyan)" : "var(--warn-amber)",
                }}
              />
            </div>
          </div>
        )}

        {/* Bidirectional Denominator 2: Model-Feature Sufficiency S_m */}
        <div>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 4 }}>
            <span style={{ color: "var(--text-secondary)" }}>Model-Feature Sufficiency (S_m = valid / required)</span>
            <span className="mono">
              <strong>{pct.toFixed(1)}%</strong> ({evaluation.compatible_feature_count}/
              {evaluation.required_feature_count}) · Target ≥ {thresholdPct}%
            </span>
          </div>
          <div className="cov-bar-track">
            <div
              className="cov-bar-fill"
              style={{
                width: `${Math.min(100, pct)}%`,
                background:
                  pct >= thresholdPct ? "var(--ok-green)" : pct >= 35 ? "var(--warn-amber)" : "var(--sev-critical)",
              }}
            />
          </div>
        </div>

        {/* All Seven Inference Eligibility Gates & Weighted Coverage (Collapsible Advanced Details) */}
        {(gates || shapCov !== null || gainCov !== null || recommendedEnrich.length > 0) && (
          <details className="advanced-details" data-testid={`advanced-details-${evaluation.model_id}`}>
            <summary>Advanced Details — 7 Eligibility Gates, SHAP/Gain Coverage &amp; Enrichment</summary>
            <div style={{ display: "flex", flexDirection: "column", gap: 10, marginTop: 10 }}>
              {(shapCov !== null || gainCov !== null) && (
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", fontSize: 11.5 }}>
                  <span className="badge pill-model mono">
                    SHAP-Weighted: {shapCov !== null ? `${shapCov.toFixed(1)}% (${evaluation.shap_weighted_coverage_status || "VERIFIED"})` : "UNAVAILABLE"}
                  </span>
                  <span className="badge pill-pending mono">
                    Gain-Weighted (Info): {gainCov !== null ? `${gainCov.toFixed(1)}%` : "N/A"}
                  </span>
                </div>
              )}

              {gates && (
                <div data-testid={`seven-gates-${evaluation.model_id}`}>
                  <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginBottom: 6 }}>
                    Seven Inference Eligibility Gates (All 7 Required for Inference)
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                    {GATE_LABELS.map(([key, label]) => {
                      const g = gates[key];
                      if (!g) return null;
                      return (
                        <span
                          key={key}
                          title={g.reason}
                          className="mono"
                          style={{
                            fontSize: 11,
                            padding: "2px 7px",
                            borderRadius: 4,
                            border: `1px solid ${g.passed ? "rgba(16,185,129,0.4)" : "rgba(239,68,68,0.45)"}`,
                            background: g.passed ? "rgba(16,185,129,0.12)" : "rgba(239,68,68,0.12)",
                            color: g.passed ? "#6ee7b7" : "#fca5a5",
                          }}
                        >
                          {g.passed ? "PASS" : "FAIL"} · {label}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}

              {recommendedEnrich.length > 0 && (
                <div style={{ fontSize: 12, color: "var(--accent-cyan)" }} data-testid={`enrichment-${evaluation.model_id}`}>
                  <strong>Recommended Enrichment Fields:</strong>{" "}
                  <span className="mono">{recommendedEnrich.join(", ")}</span>
                </div>
              )}
            </div>
          </details>
        )}

        {/* Mandatory Features */}
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            padding: "8px 10px",
            background: "var(--bg-elevated)",
            borderRadius: 6,
            border: "1px solid var(--border-subtle)",
          }}
        >
          <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>Mandatory Features</span>
          <span
            className={
              evaluation.mandatory_feature_status === "PASSED"
                ? "badge pill-live"
                : "badge pill-pending"
            }
          >
            {evaluation.mandatory_feature_status}
          </span>
        </div>

        {evaluation.mandatory_features_required.length > 0 && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {evaluation.mandatory_features_required.map((feat) => {
              const present = evaluation.mandatory_features_present.includes(feat);
              return (
                <span
                  key={feat}
                  className="mono"
                  style={{
                    fontSize: 11.5,
                    padding: "2px 7px",
                    borderRadius: 4,
                    border: `1px solid ${present ? "rgba(16,185,129,0.4)" : "rgba(239,68,68,0.45)"}`,
                    background: present ? "rgba(16,185,129,0.12)" : "rgba(239,68,68,0.12)",
                    color: present ? "#6ee7b7" : "#fca5a5",
                  }}
                >
                  {present ? "✓" : "✗"} {feat}
                </span>
              );
            })}
          </div>
        )}

        {/* Service Readiness */}
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12.5 }}>
          <span style={{ color: "var(--text-secondary)" }}>Actual Inference Readiness</span>
          <span className={badgeClass}>{evaluation.model_availability}</span>
        </div>

        {/* Routing Reason */}
        <div
          style={{
            fontSize: 12.5,
            color: "var(--text-primary)",
            background: "var(--bg-canvas)",
            border: "1px solid var(--border-subtle)",
            borderRadius: 6,
            padding: "8px 10px",
          }}
        >
          <div style={{ fontSize: 11, textTransform: "uppercase", color: "var(--text-muted)", marginBottom: 3 }}>
            Routing Reason
          </div>
          {evaluation.routing_reason}
        </div>

        {/* Missing / Incompatible Requirements */}
        <div>
          <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 4 }}>
            Missing / Incompatible Requirements ({evaluation.missing_or_incompatible_features.length})
          </div>
          {evaluation.missing_or_incompatible_features.length === 0 ? (
            <div style={{ fontSize: 12, color: "var(--ok-green)" }}>None — all required features satisfied.</div>
          ) : (
            <div
              className="mono"
              style={{
                fontSize: 11.5,
                color: "var(--text-muted)",
                background: "var(--bg-elevated)",
                borderRadius: 6,
                padding: "6px 8px",
                maxHeight: 92,
                overflowY: "auto",
                lineHeight: 1.5,
              }}
            >
              {evaluation.missing_or_incompatible_features.join(", ")}
            </div>
          )}
        </div>

        {/* Semantic / Categorical Warnings */}
        {Object.keys(evaluation.incompatible_categorical_values).length > 0 && (
          <div style={{ fontSize: 12, color: "#fbbf24" }}>
            <strong>Incompatible Categoricals:</strong>{" "}
            {Object.entries(evaluation.incompatible_categorical_values)
              .map(([k, v]) => `${k} (${v})`)
              .join("; ")}
          </div>
        )}
        {evaluation.semantic_warnings.length > 0 && (
          <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            <strong>Semantic Notes:</strong> {evaluation.semantic_warnings.join(" ")}
          </div>
        )}
      </div>
    </div>
  );
};

const PredictionOutcomeCard: React.FC<{
  title: string;
  outcome: ModelInferenceOutcome | null;
  evaluation: ModelRoutingEvaluation;
}> = ({ title, outcome, evaluation }) => {
  const statusLabel = outcome ? outcome.status_label : evaluation.inference_status_label;
  const pred = outcome?.prediction || null;

  return (
    <div className="panel" data-testid={`prediction-card-${evaluation.model_id}`}>
      <div className="panel-header" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h3 className="panel-title" style={{ margin: 0 }}>{title}</h3>
        <span className={outcome?.executed_real_inference ? "badge pill-live" : "badge pill-demo"}>
          {statusLabel}
        </span>
      </div>

      {outcome?.executed_real_inference && pred ? (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 10, paddingTop: 8 }}>
          <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Model Version</div>
            <div className="mono" style={{ fontWeight: 700, fontSize: 14 }}>{String(pred.model_version || outcome.model_version)}</div>
          </div>
          <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Fraud Probability</div>
            <div className="mono" style={{ fontWeight: 700, fontSize: 14 }}>
              {typeof pred.fraud_probability === "number" ? `${(pred.fraud_probability * 100).toFixed(2)}%` : "N/A"}
            </div>
          </div>
          <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Decision</div>
            <div style={{ fontWeight: 600 }}>{String(pred.decision || "N/A")}</div>
          </div>
          <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Risk Level</div>
            <div style={{ fontWeight: 600 }}>{String(pred.risk_level || "N/A")}</div>
          </div>
          {Array.isArray(pred.key_risk_drivers) && pred.key_risk_drivers.length > 0 && (
            <div style={{ gridColumn: "1 / -1", fontSize: 12.5, color: "var(--text-secondary)" }}>
              <strong>Rule-Based Risk Drivers:</strong> {pred.key_risk_drivers.join(" · ")}
            </div>
          )}
        </div>
      ) : (
        <div
          style={{
            marginTop: 8,
            padding: 12,
            borderRadius: 6,
            background: "var(--bg-canvas)",
            border: "1px dashed var(--border-strong)",
          }}
        >
          <div style={{ fontWeight: 700, color: "#fbbf24", marginBottom: 4 }}>{statusLabel}</div>
          <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
            {outcome ? outcome.reason : evaluation.routing_reason}
          </div>
          <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 6 }}>
            No synthetic or fabricated prediction is displayed when live model inference is abstained or unauthorized.
          </div>
        </div>
      )}
    </div>
  );
};

export const RoutingInspectorPage: React.FC = () => {
  const hasR3Api = typeof socApi.listRecoveryRoutingRecords === "function";
  const [activeTab, setActiveTab] = useState<"r3" | "inspector">(hasR3Api ? "r3" : "inspector");
  const [samples, setSamples] = useState<RoutingSampleItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string>("");
  const [coverageThreshold, setCoverageThreshold] = useState<number>(0.8);
  const [previewResult, setPreviewResult] = useState<RoutingDecisionResponse | null>(null);
  const [analyzeResult, setAnalyzeResult] = useState<RouteAnalyzeResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const selectedSample = samples.find((s) => s.sample_id === selectedSampleId) || samples[0] || null;
  const activeRouting: RoutingDecisionResponse | null = analyzeResult?.routing || previewResult;

  useEffect(() => {
    if (activeTab !== "inspector") {
      setLoading(false);
      return;
    }
    let active = true;
    setLoading(true);
    const req = typeof socApi.getRoutingSamples === "function" ? socApi.getRoutingSamples() : undefined;
    if (!req || typeof req.then !== "function") {
      setLoading(false);
      return;
    }
    req
      .then((res) => {
        if (!active) return;
        setSamples(res.samples || []);
        if (res.samples && res.samples.length > 0) {
          const first = res.samples[0];
          setSelectedSampleId(first.sample_id);
          return socApi.previewRouting(first.event, 0.8).then((dec) => {
            if (!active) return;
            setPreviewResult(dec);
            setAnalyzeResult(null);
          });
        }
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [activeTab]);

  const handleSelectSample = async (sampleId: string) => {
    setSelectedSampleId(sampleId);
    setError(null);
    const chosen = samples.find((s) => s.sample_id === sampleId);
    if (!chosen) return;
    setRunning(true);
    try {
      const dec = await socApi.previewRouting(chosen.event, coverageThreshold);
      setPreviewResult(dec);
      setAnalyzeResult(null);
    } catch (err: any) {
      setError(err?.message || "Failed to preview routing");
    } finally {
      setRunning(false);
    }
  };

  const handlePreview = async () => {
    if (!selectedSample) return;
    setRunning(true);
    setError(null);
    try {
      const dec = await socApi.previewRouting(selectedSample.event, coverageThreshold);
      setPreviewResult(dec);
      setAnalyzeResult(null);
    } catch (err: any) {
      setError(err?.message || "Routing preview failed");
    } finally {
      setRunning(false);
    }
  };

  const handleAnalyze = async () => {
    if (!selectedSample) return;
    setRunning(true);
    setError(null);
    try {
      const res = await socApi.analyzeRouting(selectedSample.event, coverageThreshold);
      setAnalyzeResult(res);
      setPreviewResult(res.routing);
    } catch (err: any) {
      setError(err?.message || "Authorized routing analysis failed");
    } finally {
      setRunning(false);
    }
  };

  if (hasR3Api && activeTab === "r3") {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="btn btn-primary" onClick={() => setActiveTab("r3")}>
            R3 Persisted Stream Routing &amp; Inference (232 Records)
          </button>
          <button type="button" className="btn" onClick={() => setActiveTab("inspector")}>
            Live Policy V2 Interactive Inspector
          </button>
        </div>
        <R3RoutingRecordsPanel />
      </div>
    );
  }

  if (loading) {
    return <div className="panel">Loading SAFARI Routing Inspector &amp; APP/NPA control samples...</div>;
  }

  const appEval = activeRouting?.per_model_decisions?.APP;
  const npaEval = activeRouting?.per_model_decisions?.NPA;
  const policyVersion = activeRouting?.routing_policy_version || "SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {hasR3Api && (
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button type="button" className="btn" onClick={() => setActiveTab("r3")}>
            R3 Persisted Stream Routing &amp; Inference (232 Records)
          </button>
          <button type="button" className="btn btn-primary" onClick={() => setActiveTab("inspector")}>
            Live Policy V2 Interactive Inspector
          </button>
        </div>
      )}
      {/* Policy V2 Bidirectional Routing Banner */}
      <div
        className="panel"
        style={{
          borderColor: "rgba(59, 130, 246, 0.4)",
          background: "linear-gradient(90deg, rgba(29,78,216,0.14), rgba(15,23,38,0.95))",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
          <div>
            <div style={{ fontWeight: 700, fontSize: 15 }}>
              SAFARI Intelligent Model Routing Inspector (Policy V2 — Bidirectional Feature Matching)
            </div>
            <div style={{ fontSize: 12.5, color: "var(--text-secondary)", marginTop: 3 }}>
              Evaluates Banking-Entry Coverage (R_m), Model-Feature Sufficiency (S_m), SHAP/Gain weighted coverage,
              80%-of-best dynamic shortlisting, and all 7 independent eligibility gates (A–G). ATO &amp; Mule remain
              NOT_INTEGRATED. Ground-truth labels are stripped from all incoming payloads.
            </div>
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <span className="badge pill-research">POLICY: {policyVersion}</span>
          </div>
        </div>
        <details className="advanced-details" style={{ marginTop: 10 }} data-testid="other-unavailable-models">
          <summary>Other unavailable models (ATO, Mule — Excluded from Active Operations)</summary>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 8, fontSize: 12, color: "var(--text-secondary)" }}>
            <span className="badge pill-pending">ATO: NOT_INTEGRATED</span>
            <span className="badge pill-pending">MULE: NOT_INTEGRATED</span>
            <span>Backend fail-closed exclusion remains enforced; no ATO/Mule eligibility is fabricated.</span>
          </div>
        </details>
      </div>

      {/* Event Selector & Controls */}
      <div className="panel">
        <div style={{ display: "flex", flexWrap: "wrap", gap: 12, alignItems: "flex-end" }}>
          <div style={{ flex: "1 1 360px" }}>
            <label htmlFor="routing-sample-select" style={{ display: "block", fontSize: 12, color: "var(--text-secondary)", marginBottom: 4 }}>
              Select Sanitized Banking Event (APP / NPA Native &amp; Sparse Controls)
            </label>
            <select
              id="routing-sample-select"
              value={selectedSampleId}
              onChange={(e) => handleSelectSample(e.target.value)}
              style={{
                width: "100%",
                padding: "8px 10px",
                borderRadius: 6,
                background: "var(--bg-elevated)",
                color: "var(--text-primary)",
                border: "1px solid var(--border-strong)",
              }}
            >
              {samples.map((s) => (
                <option key={s.sample_id} value={s.sample_id}>
                  [Control] {s.label}
                </option>
              ))}
            </select>
          </div>

          <div style={{ width: 170 }}>
            <label htmlFor="coverage-threshold-input" style={{ display: "block", fontSize: 12, color: "var(--text-secondary)", marginBottom: 4 }}>
              Coverage Threshold ({Math.round(coverageThreshold * 100)}%)
            </label>
            <input
              id="coverage-threshold-input"
              type="number"
              min={0.1}
              max={1.0}
              step={0.05}
              value={coverageThreshold}
              onChange={(e) => setCoverageThreshold(Math.max(0.1, Math.min(1.0, Number(e.target.value) || 0.8)))}
              style={{
                width: "100%",
                padding: "8px 10px",
                borderRadius: 6,
                background: "var(--bg-elevated)",
                color: "var(--text-primary)",
                border: "1px solid var(--border-strong)",
              }}
            />
          </div>

          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="btn btn-secondary" onClick={handlePreview} disabled={running || !selectedSample}>
              {running ? "Evaluating..." : "Preview Routing"}
            </button>
            <button type="button" className="btn btn-primary" onClick={handleAnalyze} disabled={running || !selectedSample}>
              {running ? "Running..." : "Run Authorized Analysis"}
            </button>
          </div>
        </div>

        {error && (
          <div style={{ marginTop: 10, color: "#fca5a5", fontSize: 13 }}>
            Error: {error}
          </div>
        )}
      </div>

      {/* Section 1: Incoming Banking Event */}
      {activeRouting && (
        <div className="panel" data-testid="incoming-event-panel">
          <div className="panel-header" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 className="panel-title" style={{ margin: 0 }}>1. Incoming Banking Event</h2>
            <span className={activeRouting.routing_outcome === "NEITHER" ? "badge pill-pending" : "badge pill-live"}>
              Routing Decision: {OUTCOME_LABELS[activeRouting.routing_outcome] || activeRouting.routing_outcome}
            </span>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
              gap: 10,
              paddingTop: 8,
            }}
          >
            <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Event ID</div>
              <div className="mono" style={{ fontSize: 12.5, wordBreak: "break-all" }}>{activeRouting.event_id}</div>
            </div>
            <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Event Type</div>
              <div className="mono" style={{ fontWeight: 600 }}>{activeRouting.event_domain}</div>
            </div>
            <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Simulated Bank</div>
              <div className="mono" style={{ fontWeight: 600 }}>{activeRouting.simulated_bank_id}</div>
            </div>
            <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Timestamp</div>
              <div className="mono" style={{ fontSize: 12.5 }}>{activeRouting.event_timestamp}</div>
            </div>
            <div style={{ background: "var(--bg-elevated)", padding: 10, borderRadius: 6 }}>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Available Feature Count</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 15 }}>{activeRouting.available_feature_count}</div>
            </div>
          </div>
        </div>
      )}

      {/* Section 2: Model Eligibility Side-by-Side (APP vs NPA) */}
      {appEval && npaEval && (
        <div>
          <h2 style={{ fontSize: 14, color: "var(--text-secondary)", margin: "0 0 8px 2px", textTransform: "uppercase", letterSpacing: "0.05em" }}>
            2. Model Eligibility (APP vs NPA) · ATO &amp; Mule Disabled (NOT_INTEGRATED)
          </h2>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 14 }}>
            <ModelEligibilityCard title="APP — Authorized Push Payment Fraud" evaluation={appEval} />
            <ModelEligibilityCard title="NPA — Credit Default / Non-Performing Asset" evaluation={npaEval} />
          </div>
        </div>
      )}

      {/* Section 3: Prediction Panel */}
      {appEval && npaEval && (
        <div>
          <h2 style={{ fontSize: 14, color: "var(--text-secondary)", margin: "0 0 8px 2px", textTransform: "uppercase", letterSpacing: "0.05em" }}>
            3. Model Prediction Output (Authorized Models Only)
          </h2>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 14 }}>
            <PredictionOutcomeCard
              title="APP Live Inference Result"
              outcome={analyzeResult?.predictions?.APP || null}
              evaluation={appEval}
            />
            <PredictionOutcomeCard
              title="NPA Inference Status"
              outcome={analyzeResult?.predictions?.NPA || null}
              evaluation={npaEval}
            />
          </div>
        </div>
      )}

      {/* Section 4: Future Bank-Local Feedback Destination (Read-Only) */}
      {activeRouting && (
        <div className="panel" data-testid="feedback-destination-panel">
          <div className="panel-header" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 className="panel-title" style={{ margin: 0 }}>
              4. Future Bank-Local Feedback Destination (Read-Only)
            </h2>
            <span className="badge pill-pending">NO FEEDBACK SUBMISSION OR FL TRAINING IN STAGE R1</span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: 12, paddingTop: 8 }}>
            {Object.values(activeRouting.feedback_destinations).map((fb) => (
              <div
                key={fb.model_id}
                style={{
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: 6,
                  padding: 12,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                  <strong>{fb.model_id} Feedback Pipeline</strong>
                  <span className="mono" style={{ fontSize: 12, color: "var(--accent-cyan)" }}>
                    {fb.bank_local_feedback_queue}
                  </span>
                </div>
                <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 4 }}>
                  Target Domain: <span className="mono">{fb.target_label_domain}</span>
                </div>
                <div style={{ fontSize: 12, color: "var(--text-secondary)", marginBottom: 6 }}>
                  Verification Delay:{" "}
                  <span className="mono">
                    {fb.verification_delay_days !== null ? `${fb.verification_delay_days} days` : "N/A"} ({fb.verification_cadence})
                  </span>
                </div>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>{fb.fl_readiness_note}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Optional Raw JSON Technical Detail (Collapsed by Default) */}
      {selectedSample && activeRouting && (
        <details className="panel">
          <summary style={{ cursor: "pointer", fontWeight: 600, color: "var(--text-secondary)" }}>
            Technical Detail — Raw Event &amp; Routing JSON (Optional)
          </summary>
          <pre
            className="mono"
            style={{
              marginTop: 10,
              padding: 12,
              background: "var(--bg-canvas)",
              borderRadius: 6,
              overflowX: "auto",
              fontSize: 11.5,
              maxHeight: 340,
            }}
          >
            {JSON.stringify({ event: selectedSample.event, routing: activeRouting, predictions: analyzeResult?.predictions || null }, null, 2)}
          </pre>
        </details>
      )}
    </div>
  );
};
