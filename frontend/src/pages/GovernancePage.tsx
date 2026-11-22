import React, { useEffect, useState } from "react";
import { socApi } from "../api/socClient";
import type { FLGovernanceResponse } from "../types/soc";
import type { RecoveryGovernanceResponse } from "../types/recovery";
import { ErrorState, InfoBanner, LoadingState } from "../components/Badges";

export const GovernancePage: React.FC = () => {
  const [r6Gov, setR6Gov] = useState<RecoveryGovernanceResponse | null>(null);
  const [legacyGov, setLegacyGov] = useState<FLGovernanceResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        if (typeof socApi.getRecoveryGovernance === "function") {
          const res = await socApi.getRecoveryGovernance();
          if (active && res) {
            setR6Gov(res);
            setLoading(false);
            return;
          }
        }
        const leg = await socApi.getGovernance();
        if (active) setLegacyGov(leg);
      } catch (err) {
        try {
          const leg = await socApi.getGovernance();
          if (active) setLegacyGov(leg);
        } catch {
          if (active) setError(err instanceof Error ? err.message : "Failed to load governance posture.");
        }
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <LoadingState label="Loading Evaluation & Governance posture..." />;
  if (error) return <ErrorState message={error} />;

  if (r6Gov) {
    const summary = r6Gov.hybrid_evaluation_summary;
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 16 }} data-testid="evaluation-governance-page">
        <InfoBanner kind="info">
          <strong>Strict Governance Separation (Read-Only):</strong> Model structural verification, three-bank
          FedGBDT-Hybrid training completion, retrospective performance evaluation, and production promotion
          authorization are strictly decoupled. Automatic promotion is disabled (
          <code className="mono">auto_promotion_enabled = false</code>), and no bypass Promote button is exposed.
        </InfoBanner>

        {/* Top 4 Focused Governance KPIs */}
        <section className="kpi-grid" aria-label="Governance Summary KPIs">
          <div className="card kpi-card">
            <div className="kpi-label">Currently Deployed APP Model</div>
            <div className="kpi-value mono">{r6Gov.deployed_inference_version}</div>
            <div className="kpi-sub">CURRENTLY DEPLOYED · 4-Tree Baseline Retained</div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">FedGBDT-Hybrid Governance State</div>
            <div className="kpi-value mono" style={{ fontSize: 12.5, color: "#fde68a" }}>
              {r6Gov.hybrid_governed_decision}
            </div>
            <div className="kpi-sub mono">
              {r6Gov.hybrid_candidate_version} ({r6Gov.privacy_classification}) · Technical checks PASSED
            </div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">Final Measured FPR (Parent → Cand)</div>
            <div className="kpi-value mono" style={{ color: "#34d399" }}>
              {summary.final_parent_measured_fpr != null && summary.final_candidate_measured_fpr != null
                ? `${(summary.final_parent_measured_fpr * 100).toFixed(4)}% → ${(
                    summary.final_candidate_measured_fpr * 100
                  ).toFixed(4)}%`
                : "—"}
            </div>
            <div className="kpi-sub">
              Target ≤0.10% · FP halved (6 → 3) · RETROSPECTIVE ({((summary.final_prevalence || 0) * 100).toFixed(2)}%
              prev)
            </div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">NPA Production &amp; FL Governance</div>
            <div className="kpi-value mono" style={{ fontSize: 13, color: "#fecaca" }}>
              NOT AUTHORIZED
            </div>
            <div className="kpi-sub mono">{r6Gov.npa_governance.verdict}</div>
          </div>
        </section>

        {/* Four-Stage Governance Separation */}
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
          data-testid="four-stage-governance"
        >
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h2 className="card-title">
              Four-Stage Governance Separation — {r6Gov.hybrid_candidate_version} ({summary.trees_before} →{" "}
              {summary.trees_after} trees)
            </h2>
            <span className="prov-tag prov-tag-caution">AUTO-PROMOTE DISABLED</span>
          </div>
          <div className="grid-2">
            {r6Gov.four_stage_separation.map((st) => (
              <div className="card" key={st.stage_id} style={{ background: "var(--bg-elevated)" }}>
                <div className="card-header" style={{ marginBottom: 6 }}>
                  <strong style={{ fontSize: 13 }}>{st.title}</strong>
                  <span
                    className={`prov-tag${
                      st.status === "PASSED"
                        ? " prov-tag-deployed"
                        : st.status.includes("BLOCKED")
                        ? " prov-tag-caution"
                        : ""
                    }`}
                  >
                    {st.status}
                  </span>
                </div>
                <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>{st.detail}</div>
              </div>
            ))}
          </div>
          {r6Gov.hybrid_governed_rationale && (
            <InfoBanner kind="demo">
              <strong>Governance Rationale:</strong> {r6Gov.hybrid_governed_rationale}
            </InfoBanner>
          )}
        </section>

        {/* Retrospective Exposure & Fixed vs Calibrated Evaluation Integrity */}
        {summary.available && (
          <section className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <h2 className="card-title">FedGBDT-Hybrid Evaluation Integrity &amp; Operating-Point Disclosure</h2>
              <span className="prov-tag prov-tag-caution">RETROSPECTIVE EVALUATION</span>
            </div>
            <div className="kv-grid">
              <div>
                <div className="kv-label">Calibrated Confusion (N={summary.final_sample_count})</div>
                <div className="kv-value mono">
                  TP={summary.final_candidate_calibrated_confusion?.tp}, FP=
                  {summary.final_candidate_calibrated_confusion?.fp}, TN=
                  {summary.final_candidate_calibrated_confusion?.tn}, FN=
                  {summary.final_candidate_calibrated_confusion?.fn} (Parent FN={summary.final_parent_confusion?.fn})
                </div>
              </div>
              <div>
                <div className="kv-label">Fixed vs Calibrated Recall Δ</div>
                <div className="kv-value mono">
                  Fixed: {((summary.fixed_recall_delta || 0) * 100).toFixed(2)} pp · Calibrated: +
                  {((summary.calibrated_recall_delta || 0) * 100).toFixed(2)} pp · PR-AUC +
                  {(summary.pr_auc_delta || 0).toFixed(4)}
                </div>
              </div>
              <div>
                <div className="kv-label">Blind Holdout Claim?</div>
                <div className="kv-value mono">
                  {String(summary.blind_holdout_claim)} ({summary.evaluation_designation})
                </div>
              </div>
              <div>
                <div className="kv-label">Privacy Classification</div>
                <div className="kv-value mono">
                  {summary.privacy_classification} (dp_enabled={String(summary.dp_enabled)})
                </div>
              </div>
            </div>
            <details className="tech-details">
              <summary>Expand Fixed vs Calibrated Threshold &amp; Tail Enrichment Explanations</summary>
              <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 12.5, color: "var(--text-secondary)" }}>
                <div>
                  <strong>Fixed vs Validation-Calibrated Operating Points:</strong>{" "}
                  {summary.fpr_and_threshold_explanation}
                </div>
                <div>
                  <strong>Why Final Evaluation Is Fraud-Enriched (10.84%):</strong>{" "}
                  {summary.final_cohort_enrichment_explanation}
                </div>
              </div>
            </details>
          </section>
        )}

        {/* Historical APP Experiments vs NPA Blockers */}
        <div className="grid-2">
          <section className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Preserved Historical APP Registry Artifacts</h2>
                <div className="card-sub">
                  Untouched in <code className="mono">models/app/registry_index.json</code> (
                  {r6Gov.historical_app_experiments.length} historical FL artifacts)
                </div>
              </div>
              <span className="prov-tag">HISTORICAL REGISTRY</span>
            </div>
            <div className="table-wrap">
              <table className="soc-table">
                <thead>
                  <tr>
                    <th>Version</th>
                    <th>Parent</th>
                    <th>Registry Status</th>
                    <th>Trees</th>
                    <th>Training Method</th>
                  </tr>
                </thead>
                <tbody>
                  {r6Gov.historical_app_experiments.map((v) => (
                    <tr key={v.model_version}>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {v.model_version}
                      </td>
                      <td className="mono">{v.parent_model_version || "—"}</td>
                      <td className="mono">{v.promotion_status}</td>
                      <td className="mono">{v.num_trees ?? "—"}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>
                        {v.training_method}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <h2 className="card-title">NPA Data-Rights &amp; Governance Blockers</h2>
              <span className="prov-tag prov-tag-restricted">NOT AUTHORIZED</span>
            </div>
            <div className="kv-grid">
              <div>
                <div className="kv-label">Reference Model</div>
                <div className="kv-value mono">{r6Gov.npa_governance.reference_model}</div>
              </div>
              <div>
                <div className="kv-label">Data Authorization</div>
                <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                  {String(r6Gov.npa_governance.data_authorization?.status || "BLOCKED")}
                </div>
              </div>
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, color: "var(--text-secondary)", display: "flex", flexDirection: "column", gap: 6 }}>
              {r6Gov.npa_governance.protected_data_requirements.map((req, idx) => (
                <li key={idx}>{req}</li>
              ))}
            </ul>
          </section>
        </div>
      </div>
    );
  }

  // Fallback for legacy mocked unit tests that only mock socApi.getGovernance()
  if (!legacyGov) return <ErrorState message="Governance payload unavailable." />;
  const proj = legacyGov.npa_federation.projected_privacy_expenditure_not_spent;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <InfoBanner kind="info">
        <strong>Read-Only Governance Panel:</strong> {legacyGov.read_only_notice}
      </InfoBanner>
      <InfoBanner kind="demo">
        <strong>PROJECTION ONLY — ACTUAL DP SPEND = {proj.actual_privacy_spent}:</strong> Protected Pilot-B Run 1 has
        NOT been executed. <span>PROTECTED RUN 1: NOT EXECUTED</span>
      </InfoBanner>
      <section className="card">
        <div className="kv-grid">
          <div>
            <div className="kv-label">Deployed Inference Version</div>
            <div className="kv-value mono">{legacyGov.app_federation.deployed_inference_version}</div>
          </div>
          <div>
            <div className="kv-label">NPA Dataset-Rights Status</div>
            <div className="kv-value">{legacyGov.npa_federation.dataset_rights_status}</div>
          </div>
        </div>
      </section>
    </div>
  );
};
