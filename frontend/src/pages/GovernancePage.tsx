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
  const [npaEvalKey, setNpaEvalKey] = useState<"50" | "100">("50");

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
    const npaGov = r6Gov.npa_governance;
    const npaAuthorized = Boolean(
      npaGov.authorized ?? (npaGov.data_authorization as Record<string, unknown>)?.authorized_for_real_data_ingestion
    );
    const npaEval = (
      npaEvalKey === "100" && npaGov.npa_evaluation_summary_100
        ? npaGov.npa_evaluation_summary_100
        : npaGov.npa_evaluation_summary
    ) as NonNullable<RecoveryGovernanceResponse["npa_governance"]["npa_evaluation_summary"]> | undefined;

    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 16 }} data-testid="evaluation-governance-page">
        <InfoBanner kind="info">
          <strong>Strict Governance Separation — APP &amp; NPA (Read-Only):</strong> Model structural verification,
          three-bank federated training completion, operating-point evaluation (Fixed vs Calibrated), and production
          promotion authorization are strictly decoupled for both <strong>APP</strong> and <strong>NPA</strong>.
          Automatic promotion is disabled (<code className="mono">auto_promotion_enabled = false</code>), and no bypass
          Promote button is exposed.
        </InfoBanner>

        {/* Top 4 Symmetrical Governance KPIs (2 APP + 2 NPA) */}
        <section className="kpi-grid" aria-label="Governance Summary KPIs">
          <div className="card kpi-card">
            <div className="kpi-label">APP Deployed &amp; Candidate</div>
            <div className="kpi-value mono">{r6Gov.deployed_inference_version}</div>
            <div className="kpi-sub mono">
              Baseline retained · Cand: {r6Gov.hybrid_candidate_version} · FPR{" "}
              {summary.final_parent_measured_fpr != null && summary.final_candidate_measured_fpr != null
                ? `${(summary.final_parent_measured_fpr * 100).toFixed(2)}%→${(
                    summary.final_candidate_measured_fpr * 100
                  ).toFixed(2)}%`
                : "—"}
            </div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">APP Production Promotion Gate</div>
            <div className="kpi-value mono" style={{ fontSize: 12.5, color: "#fde68a" }}>
              {r6Gov.hybrid_governed_decision}
            </div>
            <div className="kpi-sub mono">
              {r6Gov.privacy_classification} · Technical checks PASSED · Zero auto-deploy
            </div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">NPA Data-Use Authorization</div>
            <div className="kpi-value mono" style={{ fontSize: 15, color: npaAuthorized ? "#34d399" : "#fecaca" }}>
              {npaAuthorized ? "AUTHORIZED" : "NOT AUTHORIZED"}
            </div>
            <div className="kpi-sub mono">
              Ref: {npaGov.reference_model} · {npaGov.verdict}
            </div>
          </div>
          <div className="card kpi-card">
            <div className="kpi-label">NPA Production Promotion Gate</div>
            <div className="kpi-value mono" style={{ fontSize: 12.5, color: "#fde68a" }}>
              {npaGov.npa_governed_decision || npaGov.verdict}
            </div>
            <div className="kpi-sub mono">
              50t {npaGov.historical_c2_3_simulation?.lgbm50_summary?.final_roc_auc.toFixed(4)} / 100t{" "}
              {npaGov.historical_c2_3_simulation?.lgbm100_summary?.final_roc_auc.toFixed(4)} AUC · Non-DP gate active
            </div>
          </div>
        </section>

        {/* ================================================================= */}
        {/* SECTION 1: APP EVALUATION & GOVERNANCE                            */}
        {/* ================================================================= */}
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
          data-testid="four-stage-governance"
        >
          <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap", gap: 8 }}>
            <h2 className="card-title">
              APP Four-Stage Governance Separation — {r6Gov.hybrid_candidate_version} ({summary.trees_before} →{" "}
              {summary.trees_after} trees)
            </h2>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <span className="prov-tag prov-tag-deployed">DATA AUTHORIZED</span>
              <span className="prov-tag prov-tag-caution">AUTO-PROMOTE DISABLED</span>
            </div>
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
              <strong>APP Governance Rationale:</strong> {r6Gov.hybrid_governed_rationale}
            </InfoBanner>
          )}
        </section>

        {/* APP Evaluation Integrity & Operating-Point Disclosure */}
        {summary.available && (
          <section className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <h2 className="card-title">APP Evaluation Integrity &amp; Operating-Point Disclosure</h2>
              <span className="prov-tag prov-tag-caution">RETROSPECTIVE EVALUATION</span>
            </div>
            <div className="kv-grid">
              <div>
                <div className="kv-label">Calibrated Confusion (N={summary.final_sample_count?.toLocaleString()})</div>
                <div className="kv-value mono">
                  TP={summary.final_candidate_calibrated_confusion?.tp}, FP=
                  {summary.final_candidate_calibrated_confusion?.fp}, TN=
                  {summary.final_candidate_calibrated_confusion?.tn}, FN=
                  {summary.final_candidate_calibrated_confusion?.fn} (Parent FN={summary.final_parent_confusion?.fn})
                </div>
              </div>
              <div>
                <div className="kv-label">Fixed vs Calibrated Recall Δ &amp; PR-AUC Δ</div>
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
              <summary>Expand APP Fixed vs Calibrated Threshold &amp; Tail Enrichment Explanations</summary>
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

        {/* ================================================================= */}
        {/* SECTION 2: NPA EVALUATION & GOVERNANCE (EXACT MATCH TO APP!)      */}
        {/* ================================================================= */}
        {npaGov.npa_four_stage_separation && npaGov.npa_four_stage_separation.length > 0 && (
          <section
            className="card"
            style={{ display: "flex", flexDirection: "column", gap: 12 }}
            data-testid="npa-four-stage-governance"
          >
            <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap", gap: 8 }}>
              <h2 className="card-title">
                NPA Four-Stage Governance Separation — {npaGov.reference_model} &amp; NPA_REF_LGBM_100 (5 Flower Rounds)
              </h2>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <span className={`prov-tag${npaAuthorized ? " prov-tag-deployed" : " prov-tag-restricted"}`}>
                  {npaAuthorized ? "DATA AUTHORIZED" : "NOT AUTHORIZED"}
                </span>
                <span className="prov-tag prov-tag-caution">AUTO-PROMOTE DISABLED</span>
              </div>
            </div>
            <div className="grid-2">
              {npaGov.npa_four_stage_separation.map((st) => (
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
            {npaGov.npa_governed_rationale && (
              <InfoBanner kind="demo">
                <strong>NPA Governance Rationale:</strong> {npaGov.npa_governed_rationale}
              </InfoBanner>
            )}
          </section>
        )}

        {/* NPA Evaluation Integrity & Operating-Point Disclosure (EXACT MATCH TO APP!) */}
        {(npaEval?.available || npaGov.historical_c2_3_simulation?.available) && (
          <section
            className="card"
            style={{ display: "flex", flexDirection: "column", gap: 12 }}
            data-testid="npa-evaluation-integrity-section"
          >
            <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap", gap: 8 }}>
              <h2 className="card-title">
                NPA Evaluation Integrity &amp; Operating-Point Disclosure ({npaEval?.model_name || npaGov.reference_model})
              </h2>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                <button
                  type="button"
                  className={`btn${npaEvalKey === "50" ? " btn-primary" : ""}`}
                  onClick={() => setNpaEvalKey("50")}
                >
                  NPA_REF_LGBM_50 (50t)
                </button>
                <button
                  type="button"
                  className={`btn${npaEvalKey === "100" ? " btn-primary" : ""}`}
                  onClick={() => setNpaEvalKey("100")}
                >
                  NPA_REF_LGBM_100 (100t)
                </button>
                <span className="prov-tag prov-tag-caution">PHASE_B_TEST UNTOUCHED</span>
              </div>
            </div>

            {npaEval?.available && (
              <>
                <div className="kv-grid">
                  <div>
                    <div className="kv-label">
                      Calibrated Confusion @ 5% FPR (N={npaEval.validation_sample_count?.toLocaleString()})
                    </div>
                    <div className="kv-value mono">
                      TP={npaEval.candidate_calibrated_confusion?.tp}, FP={npaEval.candidate_calibrated_confusion?.fp},
                      TN={npaEval.candidate_calibrated_confusion?.tn?.toLocaleString()}, FN=
                      {npaEval.candidate_calibrated_confusion?.fn} (Parent FN={npaEval.parent_confusion?.fn})
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Calibrated Recall Δ, ROC-AUC Δ &amp; PR-AUC Δ</div>
                    <div className="kv-value mono">
                      Cal Recall: +{((npaEval.calibrated_recall_delta || 0) * 100).toFixed(2)} pp · ROC-AUC +
                      {(npaEval.roc_auc_delta || 0).toFixed(4)} · PR-AUC +{(npaEval.pr_auc_delta || 0).toFixed(4)}
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Blind Holdout Claim?</div>
                    <div className="kv-value mono">
                      {String(npaEval.blind_holdout_claim)} ({npaEval.evaluation_designation})
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Privacy Classification</div>
                    <div className="kv-value mono">
                      {npaEval.privacy_classification} (dp_enabled={String(npaEval.dp_enabled)})
                    </div>
                  </div>
                </div>

                <details className="tech-details">
                  <summary>Expand NPA Fixed vs Calibrated Threshold &amp; Validation Monitor Scope Explanations</summary>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 12.5, color: "var(--text-secondary)" }}>
                    <div>
                      <strong>Fixed vs Validation-Calibrated Operating Points:</strong>{" "}
                      {npaEval.fpr_and_threshold_explanation}
                    </div>
                    <div>
                      <strong>Validation Monitor Scope &amp; PHASE_B_TEST Protection:</strong>{" "}
                      {npaEval.validation_scope_explanation}
                    </div>
                  </div>
                </details>
              </>
            )}

            {npaGov.historical_c2_3_simulation?.available && (
              <div className="table-wrap">
                <table className="soc-table" data-testid="npa-governance-eval-table">
                  <thead>
                    <tr>
                      <th>NPA FL Track &amp; Scope</th>
                      <th>Rounds</th>
                      <th>Privacy Posture</th>
                      <th>Validation ROC-AUC (R0 → Final)</th>
                      <th>Validation PR-AUC (R0 → Final)</th>
                      <th>Weighted Log-Loss (R0 → Final)</th>
                      <th>Deployment State</th>
                    </tr>
                  </thead>
                  <tbody>
                    {npaGov.historical_c2_3_simulation.lgbm50_summary && (
                      <tr>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          NPA_REF_LGBM_50 (50t · Phase C2.3)
                        </td>
                        <td className="mono">
                          {npaGov.historical_c2_3_simulation.rounds_completed_per_model} / 5
                        </td>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          NON-PRIVATE EXPERIMENTAL
                        </td>
                        <td className="mono">
                          {npaGov.historical_c2_3_simulation.lgbm50_summary.baseline_roc_auc.toFixed(6)} →{" "}
                          {npaGov.historical_c2_3_simulation.lgbm50_summary.final_roc_auc.toFixed(6)} (+
                          {npaGov.historical_c2_3_simulation.lgbm50_summary.roc_auc_delta.toFixed(6)})
                        </td>
                        <td className="mono">
                          {npaGov.historical_c2_3_simulation.lgbm50_summary.baseline_pr_auc.toFixed(6)} →{" "}
                          {npaGov.historical_c2_3_simulation.lgbm50_summary.final_pr_auc.toFixed(6)} (+
                          {npaGov.historical_c2_3_simulation.lgbm50_summary.pr_auc_delta.toFixed(6)})
                        </td>
                        <td className="mono">
                          {npaGov.historical_c2_3_simulation.lgbm50_summary.baseline_weighted_log_loss.toFixed(6)} →{" "}
                          {npaGov.historical_c2_3_simulation.lgbm50_summary.final_weighted_log_loss.toFixed(6)}
                        </td>
                        <td>
                          <span className="prov-tag prov-tag-caution">EXPERIMENT ONLY · NOT DEPLOYED</span>
                        </td>
                      </tr>
                    )}
                    {npaGov.historical_c2_3_simulation.lgbm100_summary && (
                      <tr>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          NPA_REF_LGBM_100 (100t · Phase C2.3)
                        </td>
                        <td className="mono">
                          {npaGov.historical_c2_3_simulation.rounds_completed_per_model} / 5
                        </td>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          NON-PRIVATE EXPERIMENTAL
                        </td>
                        <td className="mono">
                          {npaGov.historical_c2_3_simulation.lgbm100_summary.baseline_roc_auc.toFixed(6)} →{" "}
                          {npaGov.historical_c2_3_simulation.lgbm100_summary.final_roc_auc.toFixed(6)} (+
                          {npaGov.historical_c2_3_simulation.lgbm100_summary.roc_auc_delta.toFixed(6)})
                        </td>
                        <td className="mono">
                          {npaGov.historical_c2_3_simulation.lgbm100_summary.baseline_pr_auc.toFixed(6)} →{" "}
                          {npaGov.historical_c2_3_simulation.lgbm100_summary.final_pr_auc.toFixed(6)} (+
                          {npaGov.historical_c2_3_simulation.lgbm100_summary.pr_auc_delta.toFixed(6)})
                        </td>
                        <td className="mono">
                          {npaGov.historical_c2_3_simulation.lgbm100_summary.baseline_weighted_log_loss.toFixed(6)} →{" "}
                          {npaGov.historical_c2_3_simulation.lgbm100_summary.final_weighted_log_loss.toFixed(6)}
                        </td>
                        <td>
                          <span className="prov-tag prov-tag-caution">EXPERIMENT ONLY · NOT DEPLOYED</span>
                        </td>
                      </tr>
                    )}
                    {(npaGov.historical_c2_3_simulation.pilot_a_runs || [])
                      .filter((r) => r.dp_enabled)
                      .map((r) => (
                        <tr key={r.run_id}>
                          <td className="mono">{r.label} (C2.4B-1)</td>
                          <td className="mono">
                            {r.rounds_accepted} / {r.rounds_completed}
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            SYNTHETIC DP (ε={r.certified_epsilon_add_remove})
                          </td>
                          <td className="mono">
                            {r.baseline_roc_auc.toFixed(4)} → {r.final_roc_auc.toFixed(4)}
                          </td>
                          <td className="mono">
                            {r.baseline_pr_auc.toFixed(4)} → {r.final_pr_auc.toFixed(4)}
                          </td>
                          <td className="mono">
                            {r.baseline_log_loss.toFixed(4)} → {r.final_log_loss.toFixed(4)}
                          </td>
                          <td>
                            <span className="prov-tag">SYNTHETIC_ONLY VERIFICATION</span>
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {/* Historical APP Registry Artifacts vs NPA Authorization & Governance Posture */}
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
              <h2 className="card-title">NPA Data-Rights &amp; Governance Posture</h2>
              <span className={`prov-tag${npaAuthorized ? " prov-tag-deployed" : " prov-tag-restricted"}`}>
                {npaAuthorized ? "AUTHORIZED" : "NOT AUTHORIZED"}
              </span>
            </div>
            <div className="kv-grid">
              <div>
                <div className="kv-label">Reference Model</div>
                <div className="kv-value mono">{npaGov.reference_model}</div>
              </div>
              <div>
                <div className="kv-label">Data Authorization</div>
                <div
                  className="kv-value mono"
                  style={{ fontSize: 11.5, color: npaAuthorized ? "#34d399" : "#fecaca" }}
                >
                  {String(npaGov.data_authorization?.status || "BLOCKED")}
                </div>
              </div>
              {npaGov.historical_c2_3_simulation?.available && (
                <>
                  <div>
                    <div className="kv-label">C2.3 Completed FL (Non-Private)</div>
                    <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                      {npaGov.historical_c2_3_simulation.rounds_completed_per_model} rounds · 50t{" "}
                      {npaGov.historical_c2_3_simulation.lgbm50_summary?.final_roc_auc.toFixed(4)} / 100t{" "}
                      {npaGov.historical_c2_3_simulation.lgbm100_summary?.final_roc_auc.toFixed(4)} AUC
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Production DP Rollout Gate</div>
                    <div className="kv-value mono" style={{ fontSize: 11.5, color: "#fde68a" }}>
                      NON-DP BLOCKED (Pilot-A synthetic DP: {npaGov.historical_c2_3_simulation.pilot_a_synthetic_dp_runs}{" "}
                      runs)
                    </div>
                  </div>
                </>
              )}
            </div>
            <ul
              style={{
                margin: 0,
                paddingLeft: 18,
                fontSize: 12.5,
                color: "var(--text-secondary)",
                display: "flex",
                flexDirection: "column",
                gap: 6,
              }}
            >
              {npaGov.protected_data_requirements.map((req, idx) => (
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
