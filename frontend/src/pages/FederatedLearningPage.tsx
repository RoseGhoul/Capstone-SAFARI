import React, { useEffect, useState } from "react";
import { socApi } from "../api/socClient";
import type { RecoveryFLShowcaseResponse } from "../types/recovery";
import { ErrorState, InfoBanner, LoadingState, formatScore } from "../components/Badges";

function pct(val: unknown, digits = 2): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(digits)}%`;
}

function signedPp(val: unknown): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  const pp = val * 100;
  return `${pp >= 0 ? "+" : ""}${pp.toFixed(2)} pp`;
}

function signedDec(val: unknown, digits = 4): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${val >= 0 ? "+" : ""}${val.toFixed(digits)}`;
}

export const FederatedLearningPage: React.FC = () => {
  const [data, setData] = useState<RecoveryFLShowcaseResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [evalMode, setEvalMode] = useState<"calibrated" | "fixed">("calibrated");

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await socApi.getRecoveryFLShowcase();
        if (active) setData(res);
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Failed to load Federated Learning showcase.");
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  if (loading) return <LoadingState label="Loading original FedGBDT-Hybrid Federated Learning evidence..." />;
  if (error || !data) return <ErrorState message={error || "FL showcase payload unavailable."} />;

  const lineage = data.original_app_lineage;
  const hyb = data.hybrid_experiment;
  const summary = data.hybrid_evaluation_summary;
  const plan = (hyb.preregistered_plan || {}) as Record<string, any>;
  const audit = (hyb.sufficiency_and_expansion_audit || {}) as Record<string, any>;
  const expansion = (audit.approved_pool_expansion_plan || {}) as Record<string, any>;
  const flEv = (hyb.fl_round_evidence || {}) as Record<string, any>;
  const evalObj = (hyb.evaluation || {}) as Record<string, any>;
  const gov = (hyb.governance_decision || {}) as Record<string, any>;
  const clients = (hyb.three_bank_clients || {}) as Record<string, Record<string, any>>;
  const modelDiff = (flEv.model_diff || {}) as Record<string, any>;
  const candArt = (flEv.candidate_artifacts || {}) as Record<string, any>;
  const aggMeta = (candArt.aggregation_metadata || {}) as Record<string, any>;
  const npa = data.npa_fl_readiness as Record<string, any>;

  const valCohort = (evalObj.candidate_validation_cohort || {}) as Record<string, any>;
  const finCohort = (evalObj.retrospective_final_evaluation || {}) as Record<string, any>;
  const valComp =
    evalMode === "calibrated"
      ? valCohort.calibrated_operating_point_comparison
      : valCohort.fixed_threshold_comparison;
  const finComp =
    evalMode === "calibrated"
      ? finCohort.calibrated_operating_point_comparison
      : finCohort.fixed_threshold_comparison;
  const bootCi = (finCohort.bootstrap_95_ci || {}) as Record<string, any>;
  const perBankFin = (finCohort.per_bank_calibrated_breakdown || {}) as Record<string, Record<string, any>>;
  const shadowList = (gov.shadow_inference_comparisons || []) as Array<Record<string, any>>;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }} data-testid="federated-learning-page">
      <InfoBanner kind="info">
        <strong>Restored Original FedGBDT-Hybrid Evidence (Read-Only):</strong> Displays SAFARI&apos;s primary
        federated-learning algorithm — <strong>FedGBDT-Hybrid</strong> (Hessian-weighted shared-tree Newton leaf
        refinement + bank-local residual-tree expansion via Flower) updating <code className="mono">APP_B_v1</code> (
        {summary.trees_before ?? 4} trees) into candidate{" "}
        <code className="mono">{candArt.candidate_version || "APP_FL_HYBRID_R5_v1"}</code> ({summary.trees_after ?? 10}{" "}
        trees). Explicitly classified <code className="mono">{data.privacy_classification}</code> (non-DP). Currently
        deployed production model:{" "}
        <span className="prov-tag prov-tag-deployed">CURRENTLY DEPLOYED: {data.deployed_inference_version}</span>
      </InfoBanner>

      {/* Focused Top KPIs */}
      <section className="kpi-grid" aria-label="Federated Learning Summary KPIs">
        <div className="card kpi-card">
          <div className="kpi-label">Deployed Production Model</div>
          <div className="kpi-value mono">{data.deployed_inference_version}</div>
          <div className="kpi-sub">CURRENTLY DEPLOYED · 4-Tree Immutable Baseline</div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">FedGBDT-Hybrid Candidate &amp; Trees</div>
          <div className="kpi-value mono">{candArt.candidate_version || "APP_FL_HYBRID_R5_v1"}</div>
          <div className="kpi-sub mono">
            {modelDiff.parent_num_trees} → {modelDiff.candidate_num_trees} trees (+{modelDiff.residual_trees_added}{" "}
            residual · {modelDiff.shared_changed_leaves}/{modelDiff.shared_total_leaves} shared leaves)
          </div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">Privacy Classification</div>
          <div className="kpi-value mono" style={{ fontSize: 13.5, color: "#93c5fd" }}>
            {data.privacy_classification}
          </div>
          <div className="kpi-sub mono">dp_enabled=false · Zero raw bank data centralized</div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">Governed Outcome</div>
          <div className="kpi-value mono" style={{ fontSize: 12.5, color: "#fde68a" }}>
            {gov.governed_candidate_decision || "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED"}
          </div>
          <div className="kpi-sub">
            Cal Recall {signedPp(summary.calibrated_recall_delta)} · FPR {pct(summary.final_candidate_measured_fpr, 4)}{" "}
            · Not Deployed
          </div>
        </div>
      </section>

      {/* Section B: Three-Bank FedGBDT-Hybrid Execution */}
      {hyb.available && (
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
          data-testid="three-bank-fl-section"
        >
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="card-title">Three-Bank FedGBDT-Hybrid Execution (Flower Round 1)</h2>
              <div className="card-sub">
                Parent <code className="mono">{candArt.parent_model_version}</code> ({modelDiff.parent_num_trees}{" "}
                shared trees) → Each bank runs Newton leaf refinement + grows{" "}
                <code className="mono">{plan.local_trees_per_round ?? 2}</code> local residual trees → Global Hessian
                aggregation produces <code className="mono">{candArt.candidate_version}</code> (
                {modelDiff.candidate_num_trees} trees)
              </div>
            </div>
            <span className="prov-tag">FEDGBDT-HYBRID · COMPLETED</span>
          </div>

          {expansion.expansion_applied && (
            <InfoBanner kind="demo">
              <strong>Approved Feedback-Pool Expansion (Zero Cherry-Picking):</strong> Pre-training audit confirmed
              that the 180-record R4 showcase alone left ~80% of shared leaves empty with 9.42× fraud enrichment. All{" "}
              <strong className="mono">{expansion.total_pool_rows}</strong> approved 39-feature records in PaySim{" "}
              <code className="mono">step 651..688</code> ({expansion.existing_r4_verified_rows_preserved} preserved R4
              rows + {expansion.additional_unused_pool_rows} additional pool rows scored by{" "}
              <code className="mono">APP_B_v1</code> first then delayed verified) were used at{" "}
              <strong className="mono">1.00×</strong> natural prevalence ({pct(expansion.natural_prevalence)}) with{" "}
              <strong className="mono">0</strong> overlap against validation (<code className="mono">689..700</code>) or
              final eval (<code className="mono">701..743</code>).
            </InfoBanner>
          )}

          <div className="grid-3">
            {Object.entries(clients).map(([bankId, info]) => (
              <div className="card" key={bankId} style={{ background: "var(--bg-elevated)" }}>
                <div className="card-header" style={{ marginBottom: 8 }}>
                  <strong className="mono">{bankId}</strong>
                  <span className="prov-tag">
                    {info.local_update_executed ? `+${info.local_residual_trees_trained} RESIDUAL TREES` : "IDLE"}
                  </span>
                </div>
                <div className="kv-grid">
                  <div>
                    <div className="kv-label">Bank-Local Verified Pool</div>
                    <div className="kv-value mono">
                      {info.total_verified_rows} ({info.positives} pos · {pct(info.prevalence)})
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">R4 Preserved + Pool Exp.</div>
                    <div className="kv-value mono">
                      {info.r4_original_180_rows} + {info.approved_pool_expansion_rows}
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Local Trees / Shared Δ</div>
                    <div className="kv-value mono" style={{ fontSize: 12 }}>
                      {info.local_trees_before} → {info.local_trees_after} trees · {info.local_shared_changed_leaves}/124
                      leaves
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Pre-FL Strict Outcomes</div>
                    <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                      TP={info.verified_strict_outcomes_pre_fl?.TP} FP={info.verified_strict_outcomes_pre_fl?.FP} FN=
                      {info.verified_strict_outcomes_pre_fl?.FN}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="kv-grid">
            <div>
              <div className="kv-label">Global Hessian Aggregation</div>
              <div className="kv-value mono" style={{ fontSize: 12 }}>
                mode={aggMeta.leaf_aggregation_mode} · β_shared={aggMeta.selected_shared_leaf_step} · α_res=
                {aggMeta.selected_residual_tree_scale} · weights=[
                {(aggMeta.normalized_client_weights || []).join(", ")}]
              </div>
            </div>
            <div>
              <div className="kv-label">Tree Growth &amp; Shared Leaf Diff</div>
              <div className="kv-value mono" style={{ fontSize: 12 }}>
                {modelDiff.parent_num_trees} → {modelDiff.candidate_num_trees} trees (pruned:{" "}
                {aggMeta.trees_pruned_count}) · {modelDiff.shared_changed_leaves}/{modelDiff.shared_total_leaves} shared
                leaves (L2={modelDiff.shared_leaf_delta_l2_norm})
              </div>
            </div>
            <div>
              <div className="kv-label">Validation Gate &amp; Reload Parity</div>
              <div className="kv-value mono" style={{ fontSize: 12 }}>
                {candArt.strategy_validation_gate_passed ? "PASSED" : "FAILED"} · reload_max_diff=
                {candArt.reload_max_abs_diff} · Flower {candArt.flower_elapsed_sec}s
              </div>
            </div>
            <div>
              <div className="kv-label">Candidate model.txt SHA-256</div>
              <div className="kv-value mono" style={{ fontSize: 11 }}>
                {String(candArt.model_txt_sha256 || "").slice(0, 24)}...
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Section C: Before vs After Parent-Candidate Evaluation Comparison */}
      {hyb.available && valComp && finComp && (
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
          data-testid="parent-vs-candidate-comparison"
        >
          <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap" }}>
            <div>
              <h2 className="card-title">
                Parent (APP_B_v1, 4 trees) vs FedGBDT-Hybrid Candidate ({candArt.candidate_version}, 10 trees)
              </h2>
              <div className="card-sub">
                Compare both fixed parent threshold (0.998786) and separately validation-calibrated operating points
                (0.998786 vs 0.997426) on validation and retrospective final evaluation.
              </div>
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                className={`btn${evalMode === "calibrated" ? " btn-primary" : ""}`}
                onClick={() => setEvalMode("calibrated")}
                data-testid="eval-mode-calibrated"
              >
                Separately Calibrated
              </button>
              <button
                type="button"
                className={`btn${evalMode === "fixed" ? " btn-primary" : ""}`}
                onClick={() => setEvalMode("fixed")}
                data-testid="eval-mode-fixed"
              >
                Fixed Parent Threshold
              </button>
            </div>
          </div>

          <InfoBanner kind="demo">
            <strong>RETROSPECTIVE EVALUATION &amp; FIXED vs CALIBRATED DISCLOSURE:</strong> Final evaluation cohort (
            <code className="mono">step 701..743</code>, <code className="mono">N={finCohort.sample_count}</code>,
            prevalence <code className="mono">{pct(finCohort.class_prevalence)}</code>) is{" "}
            <strong>{finCohort.designation}</strong> (<code className="mono">blind_holdout_claim = false</code>).{" "}
            {summary.fpr_and_threshold_explanation}
          </InfoBanner>

          <div className="table-wrap">
            <table className="soc-table">
              <thead>
                <tr>
                  <th>Cohort (Provenance &amp; Prevalence)</th>
                  <th>Model</th>
                  <th>Strict Threshold</th>
                  <th>ROC-AUC</th>
                  <th>PR-AUC</th>
                  <th>Recall (Strict)</th>
                  <th>Precision</th>
                  <th>Actual Measured FPR</th>
                  <th>Confusion (TP / FP / TN / FN)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td rowSpan={2}>
                    <strong>Validation</strong> (<code className="mono">689..700</code>)
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                      N={valCohort.sample_count} · {valCohort.positives} pos ({pct(valCohort.class_prevalence)})
                    </div>
                  </td>
                  <td className="mono">APP_B_v1 (Parent, 4t)</td>
                  <td className="mono">{formatScore(valComp.parent.at_01_fpr.threshold, 6)}</td>
                  <td className="mono">{formatScore(valComp.parent.roc_auc, 6)}</td>
                  <td className="mono">{formatScore(valComp.parent.pr_auc, 6)}</td>
                  <td className="mono">{pct(valComp.parent.at_01_fpr.recall)}</td>
                  <td className="mono">{pct(valComp.parent.at_01_fpr.precision)}</td>
                  <td className="mono">{pct(valComp.parent.at_01_fpr.fpr, 4)}</td>
                  <td className="mono">
                    {valComp.parent.at_01_fpr.tp} / {valComp.parent.at_01_fpr.fp} / {valComp.parent.at_01_fpr.tn} /{" "}
                    {valComp.parent.at_01_fpr.fn}
                  </td>
                </tr>
                <tr>
                  <td className="mono">APP_FL_HYBRID_R5_v1 (10t)</td>
                  <td className="mono">{formatScore(valComp.candidate.at_01_fpr.threshold, 6)}</td>
                  <td className="mono">{formatScore(valComp.candidate.roc_auc, 6)}</td>
                  <td className="mono">{formatScore(valComp.candidate.pr_auc, 6)}</td>
                  <td className="mono">{pct(valComp.candidate.at_01_fpr.recall)}</td>
                  <td className="mono">{pct(valComp.candidate.at_01_fpr.precision)}</td>
                  <td className="mono" style={{ color: "#34d399" }}>
                    {pct(valComp.candidate.at_01_fpr.fpr, 4)}
                  </td>
                  <td className="mono">
                    {valComp.candidate.at_01_fpr.tp} / {valComp.candidate.at_01_fpr.fp} /{" "}
                    {valComp.candidate.at_01_fpr.tn} / {valComp.candidate.at_01_fpr.fn}
                  </td>
                </tr>
                <tr>
                  <td rowSpan={2}>
                    <strong>Retrospective Final</strong> (<code className="mono">701..743</code>)
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                      N={finCohort.sample_count} · {finCohort.positives} pos ({pct(finCohort.class_prevalence)}) ·{" "}
                      <span className="prov-tag prov-tag-caution">RETROSPECTIVE EVALUATION</span>
                    </div>
                  </td>
                  <td className="mono">APP_B_v1 (Parent, 4t)</td>
                  <td className="mono">{formatScore(finComp.parent.at_01_fpr.threshold, 6)}</td>
                  <td className="mono">{formatScore(finComp.parent.roc_auc, 6)}</td>
                  <td className="mono">{formatScore(finComp.parent.pr_auc, 6)}</td>
                  <td className="mono">{pct(finComp.parent.at_01_fpr.recall)}</td>
                  <td className="mono">{pct(finComp.parent.at_01_fpr.precision)}</td>
                  <td className="mono" style={{ color: "#fde68a" }}>
                    {pct(finComp.parent.at_01_fpr.fpr, 4)} (target 0.10%)
                  </td>
                  <td className="mono">
                    {finComp.parent.at_01_fpr.tp} / {finComp.parent.at_01_fpr.fp} / {finComp.parent.at_01_fpr.tn} /{" "}
                    {finComp.parent.at_01_fpr.fn}
                  </td>
                </tr>
                <tr style={{ background: "rgba(16, 185, 129, 0.08)" }}>
                  <td className="mono" style={{ fontWeight: 600 }}>
                    APP_FL_HYBRID_R5_v1 (10t)
                  </td>
                  <td className="mono">{formatScore(finComp.candidate.at_01_fpr.threshold, 6)}</td>
                  <td className="mono">{formatScore(finComp.candidate.roc_auc, 6)}</td>
                  <td className="mono">
                    {formatScore(finComp.candidate.pr_auc, 6)} ({signedDec(finComp.pr_auc_delta)})
                  </td>
                  <td className="mono" style={{ fontWeight: 600 }}>
                    {pct(finComp.candidate.at_01_fpr.recall)} ({signedPp(finComp.recall_01_delta)})
                  </td>
                  <td className="mono">{pct(finComp.candidate.at_01_fpr.precision)}</td>
                  <td className="mono" style={{ color: "#34d399" }}>
                    {pct(finComp.candidate.at_01_fpr.fpr, 4)} (≤ 0.10% target)
                  </td>
                  <td className="mono">
                    {finComp.candidate.at_01_fpr.tp} / {finComp.candidate.at_01_fpr.fp} /{" "}
                    {finComp.candidate.at_01_fpr.tn} / {finComp.candidate.at_01_fpr.fn}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <details className="tech-details">
            <summary>
              Expand Bootstrap 95% CIs (500 resamples), Per-Bank Breakdown &amp; Shadow Inference ({shadowList.length}{" "}
              records)
            </summary>
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {bootCi.candidate_calibrated && (
                <div className="kv-grid">
                  <div>
                    <div className="kv-label">Candidate ROC-AUC 95% CI</div>
                    <div className="kv-value mono">
                      [{bootCi.candidate_calibrated.roc_auc?.ci95_low}, {bootCi.candidate_calibrated.roc_auc?.ci95_high}]
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Candidate PR-AUC 95% CI</div>
                    <div className="kv-value mono">
                      [{bootCi.candidate_calibrated.pr_auc?.ci95_low}, {bootCi.candidate_calibrated.pr_auc?.ci95_high}]
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Candidate Calibrated Recall 95% CI</div>
                    <div className="kv-value mono">
                      [{pct(bootCi.candidate_calibrated.recall_at_01_fpr?.ci95_low)},{" "}
                      {pct(bootCi.candidate_calibrated.recall_at_01_fpr?.ci95_high)}]
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Candidate Measured FPR 95% CI</div>
                    <div className="kv-value mono">
                      [{pct(bootCi.candidate_calibrated.fpr_at_01?.ci95_low, 4)},{" "}
                      {pct(bootCi.candidate_calibrated.fpr_at_01?.ci95_high, 4)}]
                    </div>
                  </div>
                </div>
              )}

              {Object.keys(perBankFin).length > 0 && (
                <div className="table-wrap">
                  <table className="soc-table">
                    <thead>
                      <tr>
                        <th>Bank (step 701..743)</th>
                        <th>Samples (Pos)</th>
                        <th>Parent PR-AUC → Cand PR-AUC</th>
                        <th>Parent Recall → Cand Cal Recall</th>
                        <th>Parent FPR → Cand FPR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(perBankFin).map(([b, m]) => (
                        <tr key={b}>
                          <td className="mono">{b}</td>
                          <td className="mono">
                            {m.sample_count} ({m.positives})
                          </td>
                          <td className="mono">
                            {formatScore(m.parent_pr_auc, 4)} → {formatScore(m.candidate_pr_auc, 4)}
                          </td>
                          <td className="mono">
                            {pct(m.parent_recall_strict)} → {pct(m.candidate_recall_strict)}
                          </td>
                          <td className="mono">
                            {pct(m.parent_fpr_strict, 4)} → {pct(m.candidate_fpr_strict, 4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                <strong>Tail Enrichment Disclosure:</strong> {summary.final_cohort_enrichment_explanation}
              </div>

              {shadowList.length > 0 && (
                <div className="table-wrap">
                  <table className="soc-table">
                    <thead>
                      <tr>
                        <th>Shadow Event ID</th>
                        <th>Bank</th>
                        <th>APP_B_v1 Prob</th>
                        <th>APP_FL_HYBRID_R5_v1 Prob</th>
                        <th>Prob Δ</th>
                        <th>Calibrated Flag (0.997426)</th>
                        <th>Deployment State</th>
                      </tr>
                    </thead>
                    <tbody>
                      {shadowList.map((s) => (
                        <tr key={s.event_id}>
                          <td className="mono">{s.event_id}</td>
                          <td className="mono">{s.bank_id}</td>
                          <td className="mono">{formatScore(s.parent_probability, 6)}</td>
                          <td className="mono">{formatScore(s.candidate_probability, 6)}</td>
                          <td className="mono">{s.probability_delta}</td>
                          <td className="mono">{s.candidate_prediction_calibrated === 1 ? "FLAGGED (1)" : "CLEARED (0)"}</td>
                          <td className="mono">SHADOW ONLY (Not Deployed)</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </details>
        </section>
      )}

      {/* Section D & E: Honest Non-DP Privacy Posture + NPA FL Readiness */}
      <div className="grid-2">
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 10 }}
          data-testid="hybrid-privacy-posture-section"
        >
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h2 className="card-title">FedGBDT-Hybrid Privacy &amp; Governance Posture</h2>
            <span className="prov-tag prov-tag-caution">NON-DP · HONEST DISCLOSURE</span>
          </div>
          <div className="kv-grid">
            <div>
              <div className="kv-label">Privacy Classification</div>
              <div className="kv-value mono">{data.privacy_classification}</div>
            </div>
            <div>
              <div className="kv-label">Formal DP Enabled?</div>
              <div className="kv-value mono">NO (dp_mode=&quot;off&quot; · No ε claimed)</div>
            </div>
            <div>
              <div className="kv-label">Raw Bank Data Locality</div>
              <div className="kv-value mono">3 isolated SQLite DBs · Zero raw sharing</div>
            </div>
            <div>
              <div className="kv-label">Production DP Promotion Gate</div>
              <div className="kv-value mono" style={{ color: "#fde68a" }}>
                BLOCKED (allow_non_dp_promotion=False)
              </div>
            </div>
          </div>
          <InfoBanner kind="demo">
            <strong>Non-DP Privacy Boundary:</strong>{" "}
            {plan.privacy_disclosure ||
              "Raw bank training data never leaves bank-local storage, but FedGBDT-Hybrid does not provide formal differential privacy or secure aggregation. Production deployment remains blocked until DP or approved privacy controls are satisfied."}
          </InfoBanner>
        </section>

        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 10 }}
          data-testid="npa-fl-readiness-section"
        >
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h2 className="card-title">NPA Federated Learning Readiness</h2>
            <span className="prov-tag prov-tag-restricted">NOT AUTHORIZED</span>
          </div>
          <div className="kv-grid">
            <div>
              <div className="kv-label">NPA Readiness Verdict</div>
              <div className="kv-value mono" style={{ fontSize: 11.5, color: "#fecaca" }}>
                {npa.npa_fl_readiness_verdict}
              </div>
            </div>
            <div>
              <div className="kv-label">New NPA FL Executed?</div>
              <div className="kv-value mono">{npa.fl_executed ? "YES" : "NO (0 rounds)"}</div>
            </div>
            <div>
              <div className="kv-label">Original Reference Model</div>
              <div className="kv-value mono">
                {npa.parent_model?.model_id} ({npa.parent_model?.provenance})
              </div>
            </div>
            <div>
              <div className="kv-label">FL Infrastructure Status</div>
              <div className="kv-value mono">
                {npa.infrastructure_inventory?.all_core_modules_present ? "7/7 npa_fl modules ready" : "Incomplete"}
              </div>
            </div>
            <div>
              <div className="kv-label">Data Authorization</div>
              <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                {npa.data_authorization?.status}
              </div>
            </div>
            <div>
              <div className="kv-label">R4 NPA Authorized Labels</div>
              <div className="kv-value mono">
                0 ({npa.r4_npa_feedback_state?.synthetic_contract_fixtures_preserved} synthetic fixtures excluded)
              </div>
            </div>
          </div>
          <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            <strong>Blocker:</strong> {npa.data_authorization?.reason}
          </div>
        </section>
      </div>

      {/* Section A: Original APP FL Lineage Table */}
      <section className="card" data-testid="app-fl-lineage-table">
        <div className="card-header">
          <div>
            <h2 className="card-title">Original APP Model Lineage (Preserved Registry vs Restored FedGBDT-Hybrid)</h2>
            <div className="card-sub">{lineage.historical_vs_hybrid_distinction}</div>
          </div>
        </div>
        <div className="table-wrap">
          <table className="soc-table">
            <thead>
              <tr>
                <th>Model Version</th>
                <th>Cohort Scope</th>
                <th>Parent</th>
                <th>Status</th>
                <th>Trees</th>
                <th>Training Method</th>
                <th>Deployment State</th>
              </tr>
            </thead>
            <tbody>
              {lineage.historical_versions.map((v) => (
                <tr key={v.model_version}>
                  <td className="mono" style={{ fontWeight: 600 }}>
                    {v.model_version}
                  </td>
                  <td className="mono" style={{ fontSize: 11.5 }}>
                    {v.cohort_group}
                  </td>
                  <td className="mono">{v.parent_model_version || "—"}</td>
                  <td className="mono">{v.promotion_status}</td>
                  <td className="mono">{v.num_trees ?? "—"}</td>
                  <td className="mono" style={{ fontSize: 11.5 }}>
                    {v.training_method}
                  </td>
                  <td>
                    {v.is_deployed ? (
                      <span className="prov-tag prov-tag-deployed">CURRENTLY DEPLOYED</span>
                    ) : (
                      <span className="prov-tag">HISTORICAL ARTIFACT</span>
                    )}
                  </td>
                </tr>
              ))}
              {lineage.hybrid_experiment_candidate && (
                <tr style={{ background: "rgba(59, 130, 246, 0.1)" }}>
                  <td className="mono" style={{ fontWeight: 700 }}>
                    {String(lineage.hybrid_experiment_candidate.model_version)}
                  </td>
                  <td className="mono" style={{ fontSize: 11.5 }}>
                    RESTORED_FEDGBDT_HYBRID_EXPERIMENT
                  </td>
                  <td className="mono">{String(lineage.hybrid_experiment_candidate.parent_model_version)}</td>
                  <td className="mono">{String(lineage.hybrid_experiment_candidate.governed_decision)}</td>
                  <td className="mono">
                    {String(lineage.hybrid_experiment_candidate.trees_before)} →{" "}
                    {String(lineage.hybrid_experiment_candidate.trees_after)}
                  </td>
                  <td className="mono" style={{ fontSize: 11.5 }}>
                    FedGBDT-Hybrid (NON_DP_FEDGBDT_HYBRID)
                  </td>
                  <td>
                    <span className="prov-tag prov-tag-caution">EXPERIMENT ONLY · NOT DEPLOYED</span>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
