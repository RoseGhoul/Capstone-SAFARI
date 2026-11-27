import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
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
  const [appTrack, setAppTrack] = useState<"restored" | "historical">("restored");
  const [evalMode, setEvalMode] = useState<"calibrated" | "fixed">("calibrated");
  const [npaEvalMode, setNpaEvalMode] = useState<"calibrated" | "fixed">("calibrated");
  const [npaModelKey, setNpaModelKey] = useState<string>("NPA_REF_LGBM_50");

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

  if (loading) return <LoadingState label="Loading APP & NPA Federated Learning evidence..." />;
  if (error || !data) return <ErrorState message={error || "FL showcase payload unavailable."} />;

  const lineage = data.original_app_lineage;
  const hyb = data.hybrid_experiment;
  const summary = data.hybrid_evaluation_summary;
  const appHist = data.app_historical_multi_round;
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
  const clientFitMetrics = (candArt.client_fit_metrics || []) as Array<Record<string, any>>;
  const fitByBank: Record<string, Record<string, any>> = {};
  for (const cm of clientFitMetrics) {
    if (cm.site_id) fitByBank[String(cm.site_id)] = cm;
  }

  const npa = data.npa_fl_readiness as Record<string, any>;
  const npaAuthorized = Boolean(npa?.data_authorization?.authorized_for_real_data_ingestion);
  const npaRounds = data.npa_fl_rounds;
  const npaModels = npaRounds?.models || {};
  const npaModelKeys = Object.keys(npaModels);
  const activeNpaModel =
    npaModels[npaModelKey] || (npaRounds?.default_model ? npaModels[npaRounds.default_model] : undefined);
  const npaPilotA = npaRounds?.pilot_a_synthetic_dp;
  const npaValOverall = activeNpaModel?.validation_overall;
  const npaPerBankVal = activeNpaModel?.per_bank_validation;

  const npaBankChartData =
    npaPerBankVal && npaValOverall
      ? [
          ...Object.entries(npaPerBankVal).map(([bankId, m]) => ({
            scope: bankId,
            parentRecall: Number((m.parent_recall_05_fpr * 100).toFixed(2)),
            candidateRecall: Number((m.candidate_recall_05_fpr_cal * 100).toFixed(2)),
            parentFpr: Number((m.parent_fpr_05 * 100).toFixed(2)),
            candidateFpr: Number((m.candidate_fpr_05_cal * 100).toFixed(2)),
          })),
          {
            scope: "Overall",
            parentRecall: Number((npaValOverall.parent.at_05_fpr.recall * 100).toFixed(2)),
            candidateRecall: Number((npaValOverall.candidate_calibrated.at_05_fpr.recall * 100).toFixed(2)),
            parentFpr: Number((npaValOverall.parent.at_05_fpr.fpr * 100).toFixed(2)),
            candidateFpr: Number((npaValOverall.candidate_calibrated.at_05_fpr.fpr * 100).toFixed(2)),
          },
        ]
      : [];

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
  const finCalComp = finCohort.calibrated_operating_point_comparison;
  const bootCi = (finCohort.bootstrap_95_ci || {}) as Record<string, any>;
  const perBankFin = (finCohort.per_bank_calibrated_breakdown || {}) as Record<string, Record<string, any>>;
  const shadowList = (gov.shadow_inference_comparisons || []) as Array<Record<string, any>>;

  // Build symmetrical Recharts datasets for APP Restored track (Parent APP_B_v1 vs Candidate APP_FL_HYBRID_R5_v1)
  const appBankChartData = [
    ...Object.entries(perBankFin).map(([bankId, m]) => ({
      scope: bankId,
      parentRecall: Number(((m.parent_recall_strict || 0) * 100).toFixed(2)),
      candidateRecall: Number(((m.candidate_recall_strict || 0) * 100).toFixed(2)),
      parentFpr: Number(((m.parent_fpr_strict || 0) * 100).toFixed(4)),
      candidateFpr: Number(((m.candidate_fpr_strict || 0) * 100).toFixed(4)),
    })),
    ...(finCalComp
      ? [
          {
            scope: "Overall",
            parentRecall: Number(((finCalComp.parent.at_01_fpr.recall || 0) * 100).toFixed(2)),
            candidateRecall: Number(((finCalComp.candidate.at_01_fpr.recall || 0) * 100).toFixed(2)),
            parentFpr: Number(((finCalComp.parent.at_01_fpr.fpr || 0) * 100).toFixed(4)),
            candidateFpr: Number(((finCalComp.candidate.at_01_fpr.fpr || 0) * 100).toFixed(4)),
          },
        ]
      : []),
  ];

  // Historical APP multi-round chart data (R0 APP_B_v1 -> R6 APP_FL_v6)
  const appHistChartData = (appHist?.rounds || []).map((pt) => ({
    ...pt,
    val_fpr_pct: Number((pt.val_fpr_01 * 100).toFixed(4)),
  }));
  const appHistFirst = appHist?.rounds?.[0];
  const appHistLast = appHist?.rounds?.[appHist.rounds.length - 1];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }} data-testid="federated-learning-page">
      <InfoBanner kind="info">
        <strong>SAFARI Federated Learning Research Evidence (Read-Only):</strong> Displays both SAFARI&apos;s primary{" "}
        <strong>APP FedGBDT-Hybrid</strong> three-bank rounds (<code className="mono">APP_B_v1</code> →{" "}
        <code className="mono">{candArt.candidate_version || "APP_FL_HYBRID_R5_v1"}</code>, 4 → 10 trees,{" "}
        <code className="mono">{data.privacy_classification}</code>) and completed{" "}
        <strong>NPA Phase C2.3</strong> three-bank Flower rounds (<code className="mono">NPA_REF_LGBM_50</code> &amp;{" "}
        <code className="mono">NPA_REF_LGBM_100</code>, 5 rounds each,{" "}
        <code className="mono">NON-PRIVATE EXPERIMENTAL</code>). Currently deployed production APP model:{" "}
        <span className="prov-tag prov-tag-deployed">CURRENTLY DEPLOYED: {data.deployed_inference_version}</span>
      </InfoBanner>

      {/* Top Executive KPIs */}
      <section className="kpi-grid" aria-label="Federated Learning Summary KPIs">
        <div className="card kpi-card">
          <div className="kpi-label">Deployed Production APP Model</div>
          <div className="kpi-value mono">{data.deployed_inference_version}</div>
          <div className="kpi-sub">CURRENTLY DEPLOYED · 4-Tree Immutable Baseline</div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">APP FedGBDT-Hybrid Candidate</div>
          <div className="kpi-value mono">{candArt.candidate_version || "APP_FL_HYBRID_R5_v1"}</div>
          <div className="kpi-sub mono">
            {modelDiff.parent_num_trees} → {modelDiff.candidate_num_trees} trees (+{modelDiff.residual_trees_added}{" "}
            residual) · {data.privacy_classification}
          </div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">NPA Flower Simulation (C2.3)</div>
          <div className="kpi-value mono">
            {activeNpaModel ? `${activeNpaModel.rounds_accepted} / ${activeNpaModel.rounds_completed} Rounds` : "Ready"}
          </div>
          <div className="kpi-sub mono">
            {activeNpaModel
              ? `50t: ${npaModels.NPA_REF_LGBM_50?.summary_deltas.final_roc_auc.toFixed(4)} · 100t: ${npaModels.NPA_REF_LGBM_100?.summary_deltas.final_roc_auc.toFixed(4)} AUC`
              : "7/7 npa_fl modules"}
          </div>
        </div>
        <div className="card kpi-card">
          <div className="kpi-label">Production Promotion Gate</div>
          <div className="kpi-value mono" style={{ fontSize: 12.5, color: "#fde68a" }}>
            {gov.governed_candidate_decision || "NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED"}
          </div>
          <div className="kpi-sub">
            {npaAuthorized
              ? "NPA data AUTHORIZED · Non-DP auto-deploy disabled (APP & NPA)"
              : "APP Non-DP blocked · NPA Pilot-B blocked · Zero auto-deploy"}
          </div>
        </div>
      </section>

      {/* ===================================================================== */}
      {/* SECTION 1: APP THREE-BANK FEDGBDT-HYBRID ROUNDS (MATCHING NPA FORMAT) */}
      {/* ===================================================================== */}
      {hyb.available && (
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 14 }}
          data-testid="three-bank-fl-section"
        >
          <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap", gap: 10 }}>
            <div>
              <h2 className="card-title">
                {appTrack === "restored"
                  ? `APP Three-Bank FedGBDT-Hybrid Rounds (${candArt.candidate_version} · ${modelDiff.parent_num_trees} → ${modelDiff.candidate_num_trees} Trees)`
                  : `APP Three-Bank FedGBDT-Hybrid Historical Multi-Round Lineage (APP_FL_v1..v${appHist?.rounds_completed || 6})`}
              </h2>
              <div className="card-sub">
                Hessian-weighted shared-tree Newton leaf refinement + 2 bank-local residual trees/round via Flower ·
                mode=<code className="mono">{aggMeta.leaf_aggregation_mode || "hessian"}</code> ·{" "}
                <code className="mono">β_shared={aggMeta.selected_shared_leaf_step}</code> ·{" "}
                <code className="mono">α_res={aggMeta.selected_residual_tree_scale}</code> · Zero raw bank transactions
                centralized
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <button
                type="button"
                className={`btn${appTrack === "restored" ? " btn-primary" : ""}`}
                onClick={() => setAppTrack("restored")}
                data-testid="app-track-btn-restored"
              >
                APP_FL_HYBRID_R5_v1 (4→10t · 1r)
              </button>
              {appHist?.available && (
                <button
                  type="button"
                  className={`btn${appTrack === "historical" ? " btn-primary" : ""}`}
                  onClick={() => setAppTrack("historical")}
                  data-testid="app-track-btn-historical"
                >
                  Historical APP_FL_v1..v{appHist.rounds_completed} (4→{appHistLast?.num_trees}t ·{" "}
                  {appHist.rounds_completed}r)
                </button>
              )}
              <span className="prov-tag prov-tag-caution">NON_DP_FEDGBDT_HYBRID · COMPLETED</span>
            </div>
          </div>

          {appTrack === "restored" ? (
            <>
              {expansion.expansion_applied && (
                <InfoBanner kind="demo">
                  <strong>Approved Feedback-Pool Expansion (Zero Cherry-Picking):</strong> Pre-training audit confirmed
                  that the 180-record R4 showcase alone left ~80% of shared leaves empty with 9.42× fraud enrichment.
                  All <strong className="mono">{expansion.total_pool_rows}</strong> approved 39-feature records in
                  PaySim <code className="mono">step 651..688</code> ({expansion.existing_r4_verified_rows_preserved}{" "}
                  preserved R4 + {expansion.additional_unused_pool_rows} additional pool rows scored by{" "}
                  <code className="mono">APP_B_v1</code> first then delayed verified) ran at{" "}
                  <strong className="mono">1.00×</strong> natural prevalence ({pct(expansion.natural_prevalence)}) with{" "}
                  <strong className="mono">0</strong> overlap against validation (<code className="mono">689..700</code>)
                  or final eval (<code className="mono">701..743</code>).
                </InfoBanner>
              )}

              {/* 4 APP Restored Round KPIs (Symmetrical to NPA) */}
              <div className="grid-4">
                <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                  <div className="kpi-label">Tree Growth &amp; Shared Leaves</div>
                  <div className="kpi-value mono">
                    {modelDiff.parent_num_trees} → {modelDiff.candidate_num_trees} Trees
                  </div>
                  <div className="kpi-sub mono">
                    +{modelDiff.residual_trees_added} residual · {modelDiff.shared_changed_leaves}/
                    {modelDiff.shared_total_leaves} shared (L2={modelDiff.shared_leaf_delta_l2_norm})
                  </div>
                </div>
                <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                  <div className="kpi-label">Retrospective PR-AUC (R0 → R1)</div>
                  <div className="kpi-value mono" style={{ color: "#34d399" }}>
                    {finCalComp ? formatScore(finCalComp.candidate.pr_auc, 6) : "—"}
                  </div>
                  <div className="kpi-sub mono">
                    {finCalComp
                      ? `${formatScore(finCalComp.parent.pr_auc, 4)} → ${formatScore(
                          finCalComp.candidate.pr_auc,
                          4
                        )} (${signedDec(finCalComp.pr_auc_delta, 4)})`
                      : "—"}
                  </div>
                </div>
                <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                  <div className="kpi-label">Calibrated Strict Recall</div>
                  <div className="kpi-value mono" style={{ color: "#34d399" }}>
                    {finCalComp ? pct(finCalComp.candidate.at_01_fpr.recall) : "—"}
                  </div>
                  <div className="kpi-sub mono">
                    {finCalComp
                      ? `${pct(finCalComp.parent.at_01_fpr.recall)} → ${pct(
                          finCalComp.candidate.at_01_fpr.recall
                        )} (${signedPp(finCalComp.recall_01_delta)} · FN 42→10)`
                      : "—"}
                  </div>
                </div>
                <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                  <div className="kpi-label">Measured Out-of-Time FPR</div>
                  <div className="kpi-value mono" style={{ color: "#34d399" }}>
                    {pct(summary.final_candidate_measured_fpr, 4)}
                  </div>
                  <div className="kpi-sub mono">
                    Halved from {pct(summary.final_parent_measured_fpr, 4)} (FP: 6 → 3 ≤ 0.10%)
                  </div>
                </div>
              </div>

              {/* 3 Bank-Local APP Client Cards */}
              <div className="grid-3">
                {Object.entries(clients).map(([bankId, info]) => {
                  const fit = fitByBank[bankId];
                  return (
                    <div className="card" key={bankId} style={{ background: "var(--bg-elevated)" }}>
                      <div className="card-header" style={{ marginBottom: 8 }}>
                        <strong className="mono">{bankId}</strong>
                        <span className="prov-tag">+{info.local_residual_trees_trained} RESIDUAL TREES</span>
                      </div>
                      <div className="kv-grid">
                        <div>
                          <div className="kv-label">Bank-Local Verified Pool</div>
                          <div className="kv-value mono">
                            {Number(info.total_verified_rows || 0).toLocaleString()} ({info.positives} pos ·{" "}
                            {pct(info.prevalence)})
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
                            {info.local_trees_before} → {info.local_trees_after} trees · {info.local_shared_changed_leaves}
                            /124 leaves
                          </div>
                        </div>
                        <div>
                          <div className="kv-label">Flower Payload / Pre-FL FN</div>
                          <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                            {fit?.payload_bytes ? `${(Number(fit.payload_bytes) / 1024).toFixed(1)} KB` : "~20.6 KB"} ·
                            FN={info.verified_strict_outcomes_pre_fl?.FN}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Two Side-by-Side APP Charts (Symmetrical to NPA) */}
              {appBankChartData.length > 0 && (
                <div className="grid-2" data-testid="app-fl-charts">
                  <div className="card" style={{ background: "var(--bg-elevated)" }}>
                    <div className="card-header" style={{ marginBottom: 8 }}>
                      <div>
                        <h3 className="card-title" style={{ fontSize: 13.5 }}>
                          APP Calibrated Strict Recall (%) — Parent vs FedGBDT-Hybrid
                        </h3>
                        <div className="card-sub">
                          Retrospective final cohort (step 701..743, N={finCohort.sample_count}) per bank &amp; overall
                        </div>
                      </div>
                    </div>
                    <div style={{ width: "100%", height: 225 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={appBankChartData} margin={{ top: 18, right: 8, left: 0, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                          <XAxis dataKey="scope" stroke="#9bb0cb" tick={{ fontSize: 11 }} />
                          <YAxis
                            domain={[85, 102]}
                            stroke="#9bb0cb"
                            tick={{ fontSize: 11 }}
                            tickFormatter={(v) => `${v}%`}
                          />
                          <Tooltip
                            contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }}
                            formatter={(val: unknown) => `${Number(val).toFixed(2)}%`}
                          />
                          <Legend />
                          <Bar
                            dataKey="parentRecall"
                            name="APP_B_v1 (4t)"
                            fill="#60a5fa"
                            radius={[3, 3, 0, 0]}
                            isAnimationActive={false}
                          >
                            <LabelList
                              dataKey="parentRecall"
                              position="top"
                              formatter={(v: unknown) => `${Number(v).toFixed(1)}%`}
                              fill="#93c5fd"
                              fontSize={10}
                            />
                          </Bar>
                          <Bar
                            dataKey="candidateRecall"
                            name="APP_FL_HYBRID_R5_v1 (10t)"
                            fill="#34d399"
                            radius={[3, 3, 0, 0]}
                            isAnimationActive={false}
                          >
                            <LabelList
                              dataKey="candidateRecall"
                              position="top"
                              formatter={(v: unknown) => `${Number(v).toFixed(1)}%`}
                              fill="#6ee7b7"
                              fontSize={10}
                            />
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="card" style={{ background: "var(--bg-elevated)" }}>
                    <div className="card-header" style={{ marginBottom: 8 }}>
                      <div>
                        <h3 className="card-title" style={{ fontSize: 13.5 }}>
                          APP Measured FPR (%) Reduction — Parent vs FedGBDT-Hybrid
                        </h3>
                        <div className="card-sub">
                          Lower is better (target ≤ 0.10%) · Overall FP halved (6 → 3) · client_3: 0.00% FPR (0 FP) for
                          both models
                        </div>
                      </div>
                    </div>
                    <div style={{ width: "100%", height: 225 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={appBankChartData} margin={{ top: 18, right: 8, left: 0, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                          <XAxis dataKey="scope" stroke="#9bb0cb" tick={{ fontSize: 11 }} />
                          <YAxis
                            domain={[0, 0.28]}
                            stroke="#9bb0cb"
                            tick={{ fontSize: 11 }}
                            tickFormatter={(v) => `${Number(v).toFixed(2)}%`}
                          />
                          <Tooltip
                            contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }}
                            formatter={(val: unknown) => `${Number(val).toFixed(4)}%`}
                          />
                          <Legend />
                          <Bar
                            dataKey="parentFpr"
                            name="APP_B_v1 FPR (%)"
                            fill="#f59e0b"
                            radius={[3, 3, 0, 0]}
                            minPointSize={4}
                            isAnimationActive={false}
                          >
                            <LabelList
                              dataKey="parentFpr"
                              position="top"
                              formatter={(v: unknown) => `${Number(v).toFixed(2)}%`}
                              fill="#fcd34d"
                              fontSize={10}
                            />
                          </Bar>
                          <Bar
                            dataKey="candidateFpr"
                            name="APP_FL_HYBRID_R5_v1 FPR (%)"
                            fill="#34d399"
                            radius={[3, 3, 0, 0]}
                            minPointSize={4}
                            isAnimationActive={false}
                          >
                            <LabelList
                              dataKey="candidateFpr"
                              position="top"
                              formatter={(v: unknown) => `${Number(v).toFixed(2)}%`}
                              fill="#6ee7b7"
                              fontSize={10}
                            />
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              )}

              {/* Parent vs Candidate Table + Fixed/Calibrated Toggle */}
              {valComp && finComp && (
                <div style={{ display: "flex", flexDirection: "column", gap: 10 }} data-testid="parent-vs-candidate-comparison">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
                    <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                      <strong>Parent (APP_B_v1, 4t) vs Candidate ({candArt.candidate_version}, 10t):</strong> Toggle
                      between separately validation-calibrated thresholds and fixed baseline threshold.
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
                    <strong>RETROSPECTIVE EVALUATION &amp; FIXED vs CALIBRATED DISCLOSURE:</strong> Final evaluation
                    cohort (<code className="mono">step 701..743</code>, <code className="mono">N={finCohort.sample_count}</code>,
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
                            {valComp.parent.at_01_fpr.tp} / {valComp.parent.at_01_fpr.fp} /{" "}
                            {valComp.parent.at_01_fpr.tn} / {valComp.parent.at_01_fpr.fn}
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
                            {finComp.parent.at_01_fpr.tp} / {finComp.parent.at_01_fpr.fp} /{" "}
                            {finComp.parent.at_01_fpr.tn} / {finComp.parent.at_01_fpr.fn}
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
                      Expand Global Aggregation Metadata, Bootstrap 95% CIs (500 resamples), Per-Bank Breakdown &amp;
                      Shadow Inference ({shadowList.length} records)
                    </summary>
                    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                      <div className="kv-grid">
                        <div>
                          <div className="kv-label">Global Hessian Weights</div>
                          <div className="kv-value mono" style={{ fontSize: 12 }}>
                            [{(aggMeta.normalized_client_weights || []).join(", ")}]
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
                            {String(candArt.model_txt_sha256 || "").slice(0, 28)}...
                          </div>
                        </div>
                        <div>
                          <div className="kv-label">Trees Pruned</div>
                          <div className="kv-value mono" style={{ fontSize: 12 }}>
                            {aggMeta.trees_pruned_count ?? 0} (max cap {aggMeta.max_total_trees ?? 30})
                          </div>
                        </div>
                      </div>

                      {bootCi.candidate_calibrated && (
                        <div className="kv-grid">
                          <div>
                            <div className="kv-label">Candidate ROC-AUC 95% CI</div>
                            <div className="kv-value mono">
                              [{bootCi.candidate_calibrated.roc_auc?.ci95_low},{" "}
                              {bootCi.candidate_calibrated.roc_auc?.ci95_high}]
                            </div>
                          </div>
                          <div>
                            <div className="kv-label">Candidate PR-AUC 95% CI</div>
                            <div className="kv-value mono">
                              [{bootCi.candidate_calibrated.pr_auc?.ci95_low},{" "}
                              {bootCi.candidate_calibrated.pr_auc?.ci95_high}]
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
                                  <td className="mono">
                                    {s.candidate_prediction_calibrated === 1 ? "FLAGGED (1)" : "CLEARED (0)"}
                                  </td>
                                  <td className="mono">SHADOW ONLY (Not Deployed)</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  </details>
                </div>
              )}
            </>
          ) : (
            appHist?.available && (
              <>
                <InfoBanner kind="info">
                  <strong>Preserved Original Multi-Round FedGBDT-Hybrid Progression:</strong> Read-only metrics from
                  untouched <code className="mono">models/app/federated/APP_FL_v1..v{appHist.rounds_completed}</code>{" "}
                  demonstrating 6 consecutive FedGBDT-Hybrid Flower rounds across 3 banks (+6 local residual trees per
                  round: <code className="mono">4 → 10 → 16 → 22 → 28 → 34 → 40</code> trees).
                </InfoBanner>

                {/* 4 Historical Multi-Round KPIs */}
                <div className="grid-4">
                  <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                    <div className="kpi-label">Historical Rounds &amp; Trees</div>
                    <div className="kpi-value mono">
                      {appHist.rounds_completed}r · 4 → {appHistLast?.num_trees}t
                    </div>
                    <div className="kpi-sub mono">+6 bank-local residual trees per round</div>
                  </div>
                  <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                    <div className="kpi-label">Validation ROC-AUC (R0 → R{appHist.rounds_completed})</div>
                    <div className="kpi-value mono" style={{ color: "#34d399" }}>
                      {appHistLast ? formatScore(appHistLast.val_roc_auc, 6) : "—"}
                    </div>
                    <div className="kpi-sub mono">
                      {appHistFirst && appHistLast
                        ? `${formatScore(appHistFirst.val_roc_auc, 6)} → ${formatScore(appHistLast.val_roc_auc, 6)}`
                        : "—"}
                    </div>
                  </div>
                  <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                    <div className="kpi-label">Validation Recall @ 0.1% FPR</div>
                    <div className="kpi-value mono" style={{ color: "#34d399" }}>
                      {appHistLast ? pct(appHistLast.val_recall_01_fpr) : "—"}
                    </div>
                    <div className="kpi-sub mono">
                      {appHistFirst && appHistLast
                        ? `${pct(appHistFirst.val_recall_01_fpr)} → ${pct(appHistLast.val_recall_01_fpr)}`
                        : "—"}
                    </div>
                  </div>
                  <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
                    <div className="kpi-label">Validation FPR Reduction</div>
                    <div className="kpi-value mono" style={{ color: "#34d399" }}>
                      {appHistLast ? pct(appHistLast.val_fpr_01, 4) : "—"}
                    </div>
                    <div className="kpi-sub mono">
                      {appHistFirst && appHistLast
                        ? `${pct(appHistFirst.val_fpr_01, 4)} → ${pct(appHistLast.val_fpr_01, 4)}`
                        : "—"}
                    </div>
                  </div>
                </div>

                {/* 3 Bank Cards for Historical Multi-Round */}
                <div className="grid-3">
                  {Object.values(appHist.three_bank_clients).map((bc) => (
                    <div className="card" key={bc.bank_id} style={{ background: "var(--bg-elevated)" }}>
                      <div className="card-header" style={{ marginBottom: 8 }}>
                        <strong className="mono">{bc.bank_id}</strong>
                        <span className="prov-tag">HISTORICAL 6-ROUND CLIENT</span>
                      </div>
                      <div className="kv-grid">
                        <div>
                          <div className="kv-label">Local Train Samples</div>
                          <div className="kv-value mono">
                            {bc.train_samples.toLocaleString()} ({bc.train_positives.toLocaleString()} pos)
                          </div>
                        </div>
                        <div>
                          <div className="kv-label">Confirmed Feedback</div>
                          <div className="kv-value mono">{bc.confirmed_feedback_rows} rows</div>
                        </div>
                        <div>
                          <div className="kv-label">Local Val ROC / PR-AUC</div>
                          <div className="kv-value mono" style={{ fontSize: 12 }}>
                            {formatScore(bc.post_val_roc_auc, 4)} / {formatScore(bc.post_val_pr_auc, 4)}
                          </div>
                        </div>
                        <div>
                          <div className="kv-label">R6 Payload / Trees</div>
                          <div className="kv-value mono" style={{ fontSize: 12 }}>
                            {(bc.payload_bytes / 1024).toFixed(1)} KB · {bc.trees_after}t
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>

                {/* 2 Multi-Round Recharts LineCharts (Exact Match to NPA!) */}
                <div className="grid-2" data-testid="app-historical-charts">
                  <div className="card" style={{ background: "var(--bg-elevated)" }}>
                    <div className="card-header" style={{ marginBottom: 8 }}>
                      <div>
                        <h3 className="card-title" style={{ fontSize: 13.5 }}>
                          APP Validation ROC-AUC &amp; PR-AUC Across Rounds (0 → {appHist.rounds_completed})
                        </h3>
                        <div className="card-sub">Historical FedGBDT-Hybrid registry artifacts (APP_B_v1 → APP_FL_v6)</div>
                      </div>
                    </div>
                    <div style={{ width: "100%", height: 215 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={appHistChartData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                          <XAxis
                            dataKey="round_id"
                            stroke="#9bb0cb"
                            tick={{ fontSize: 11 }}
                            tickFormatter={(v) => `R${v}`}
                          />
                          <YAxis
                            yAxisId="roc"
                            domain={["auto", "auto"]}
                            stroke="#34d399"
                            tick={{ fontSize: 11 }}
                            tickFormatter={(v) => Number(v).toFixed(4)}
                          />
                          <YAxis
                            yAxisId="pr"
                            orientation="right"
                            domain={["auto", "auto"]}
                            stroke="#60a5fa"
                            tick={{ fontSize: 11 }}
                            tickFormatter={(v) => Number(v).toFixed(3)}
                          />
                          <Tooltip contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }} />
                          <Legend />
                          <Line
                            yAxisId="roc"
                            type="monotone"
                            dataKey="val_roc_auc"
                            name="Val ROC-AUC"
                            stroke="#34d399"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                            isAnimationActive={false}
                          />
                          <Line
                            yAxisId="pr"
                            type="monotone"
                            dataKey="val_pr_auc"
                            name="Val PR-AUC"
                            stroke="#60a5fa"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                            isAnimationActive={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="card" style={{ background: "var(--bg-elevated)" }}>
                    <div className="card-header" style={{ marginBottom: 8 }}>
                      <div>
                        <h3 className="card-title" style={{ fontSize: 13.5 }}>
                          APP Tree Growth (4 → {appHistLast?.num_trees}) &amp; Val FPR (%) Descent
                        </h3>
                        <div className="card-sub">Each round appends +6 bank-local residual trees while lowering FPR</div>
                      </div>
                    </div>
                    <div style={{ width: "100%", height: 215 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={appHistChartData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                          <XAxis
                            dataKey="round_id"
                            stroke="#9bb0cb"
                            tick={{ fontSize: 11 }}
                            tickFormatter={(v) => `R${v}`}
                          />
                          <YAxis
                            yAxisId="trees"
                            stroke="#a78bfa"
                            tick={{ fontSize: 11 }}
                            allowDecimals={false}
                          />
                          <YAxis
                            yAxisId="fpr"
                            orientation="right"
                            stroke="#fbbf24"
                            tick={{ fontSize: 11 }}
                            tickFormatter={(v) => `${Number(v).toFixed(3)}%`}
                          />
                          <Tooltip contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }} />
                          <Legend />
                          <Line
                            yAxisId="trees"
                            type="monotone"
                            dataKey="num_trees"
                            name="Total Trees"
                            stroke="#a78bfa"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                            isAnimationActive={false}
                          />
                          <Line
                            yAxisId="fpr"
                            type="monotone"
                            dataKey="val_fpr_pct"
                            name="Val FPR (%)"
                            stroke="#fbbf24"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                            isAnimationActive={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>

                {/* Round-by-Round Table (R0 -> R6) */}
                <div className="table-wrap">
                  <table className="soc-table" data-testid="app-historical-rounds-table">
                    <thead>
                      <tr>
                        <th>Round / Version</th>
                        <th>Status</th>
                        <th>Trees</th>
                        <th>Val ROC-AUC</th>
                        <th>Val PR-AUC</th>
                        <th>Val Recall @ 0.1%</th>
                        <th>Val FPR</th>
                        <th>Test Cal Recall</th>
                        <th>Blending (β / α)</th>
                        <th>Wire / Model Size</th>
                      </tr>
                    </thead>
                    <tbody>
                      {appHist.rounds.map((pt) => (
                        <tr key={pt.model_version}>
                          <td>
                            <strong className="mono">
                              R{pt.round_id} · {pt.model_version}
                            </strong>
                            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{pt.stage_note}</div>
                          </td>
                          <td>
                            <span
                              className={`prov-tag${pt.round_id === 0 ? " prov-tag-deployed" : ""}`}
                            >
                              {pt.status}
                            </span>
                          </td>
                          <td className="mono">{pt.num_trees}</td>
                          <td className="mono">{formatScore(pt.val_roc_auc, 6)}</td>
                          <td className="mono">{formatScore(pt.val_pr_auc, 6)}</td>
                          <td className="mono">{pct(pt.val_recall_01_fpr)}</td>
                          <td className="mono" style={{ color: "#34d399" }}>
                            {pct(pt.val_fpr_01, 4)}
                          </td>
                          <td className="mono">
                            {pt.test_cal_recall_01_fpr != null ? pct(pt.test_cal_recall_01_fpr) : "—"}
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {pt.selected_shared_leaf_step != null
                              ? `${pt.selected_shared_leaf_step} / ${pt.selected_residual_tree_scale}`
                              : "—"}
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {pt.communication_bytes > 0
                              ? `${(pt.communication_bytes / 1024).toFixed(0)} KB / ${(
                                  pt.model_size_bytes / 1024
                                ).toFixed(0)} KB`
                              : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )
          )}
        </section>
      )}

      {/* ===================================================================== */}
      {/* SECTION 2: NPA THREE-BANK FEDERATED LEARNING ROUNDS (SYMMETRICAL APP) */}
      {/* ===================================================================== */}
      {npaRounds?.available && activeNpaModel && (
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 14 }}
          data-testid="npa-fl-rounds-section"
        >
          <div className="card-header" style={{ marginBottom: 0, flexWrap: "wrap", gap: 10 }}>
            <div>
              <h2 className="card-title">
                NPA Three-Bank Federated Learning Rounds ({activeNpaModel.model_name} ·{" "}
                {activeNpaModel.rounds_completed} Flower Rounds)
              </h2>
              <div className="card-sub">
                {npaRounds.algorithm} · {activeNpaModel.num_trees} fixed trees ({activeNpaModel.total_leaves} leaves) ·
                step <code className="mono">η={activeNpaModel.base_eta}/T={activeNpaModel.effective_step_size}</code> ·{" "}
                <code className="mono">λ={activeNpaModel.l2_reg}</code> · Zero raw applicant rows transferred
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              {npaModelKeys.map((mk) => (
                <button
                  key={mk}
                  type="button"
                  className={`btn${activeNpaModel.model_name === mk ? " btn-primary" : ""}`}
                  onClick={() => setNpaModelKey(mk)}
                  data-testid={`npa-model-btn-${mk}`}
                >
                  {mk} ({npaModels[mk].num_trees}t · {npaModels[mk].rounds_completed}r)
                </button>
              ))}
              {npaAuthorized && <span className="prov-tag prov-tag-deployed">DATA AUTHORIZED</span>}
              <span className="prov-tag prov-tag-caution">NON-PRIVATE EXPERIMENTAL · PHASE C2.3</span>
            </div>
          </div>

          <InfoBanner kind="demo">
            <strong>NPA FL Evaluation Scope &amp; Governance Boundary:</strong> {npaRounds.provenance_disclosure}
          </InfoBanner>

          {/* 4 NPA FL Round KPIs (Symmetrical to APP) */}
          <div className="grid-4">
            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">Rounds &amp; Fixed Topology</div>
              <div className="kpi-value mono">
                {activeNpaModel.rounds_accepted}/{activeNpaModel.rounds_completed}r · {activeNpaModel.num_trees} Trees
              </div>
              <div className="kpi-sub mono">
                {activeNpaModel.total_leaves.toLocaleString()} leaves · {activeNpaModel.total_clipped_leaves} clipped ·{" "}
                {activeNpaModel.total_runtime_sec}s
              </div>
            </div>
            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">Validation ROC-AUC / PR-AUC (R0 → R{activeNpaModel.rounds_completed})</div>
              <div className="kpi-value mono" style={{ color: "#34d399" }}>
                {formatScore(activeNpaModel.summary_deltas.final_roc_auc, 6)}
              </div>
              <div className="kpi-sub mono">
                ROC {signedDec(activeNpaModel.summary_deltas.roc_auc_delta, 4)} · PR{" "}
                {formatScore(activeNpaModel.summary_deltas.baseline_pr_auc, 4)} →{" "}
                {formatScore(activeNpaModel.summary_deltas.final_pr_auc, 4)} (
                {signedDec(activeNpaModel.summary_deltas.pr_auc_delta, 4)})
              </div>
            </div>
            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">Calibrated Recall @ 5% FPR</div>
              <div className="kpi-value mono" style={{ color: "#34d399" }}>
                {npaValOverall
                  ? pct(npaValOverall.candidate_calibrated.at_05_fpr.recall)
                  : pct(activeNpaModel.rounds[activeNpaModel.rounds.length - 1]?.recall_at_05_fpr)}
              </div>
              <div className="kpi-sub mono">
                {npaValOverall
                  ? `${pct(npaValOverall.parent.at_05_fpr.recall)} → ${pct(
                      npaValOverall.candidate_calibrated.at_05_fpr.recall
                    )} (${signedPp(
                      npaValOverall.candidate_calibrated.at_05_fpr.recall - npaValOverall.parent.at_05_fpr.recall
                    )} · TP ${npaValOverall.parent.at_05_fpr.tp}→${npaValOverall.candidate_calibrated.at_05_fpr.tp})`
                  : "5% target FPR validation monitor"}
              </div>
            </div>
            <div className="card kpi-card" style={{ background: "var(--bg-elevated)" }}>
              <div className="kpi-label">Measured Validation FPR &amp; Loss</div>
              <div className="kpi-value mono" style={{ color: "#34d399" }}>
                {npaValOverall
                  ? pct(npaValOverall.candidate_calibrated.at_05_fpr.fpr, 2)
                  : formatScore(activeNpaModel.summary_deltas.final_weighted_log_loss, 4)}
              </div>
              <div className="kpi-sub mono">
                {npaValOverall
                  ? `Target ≤5.00% (FP: ${npaValOverall.parent.at_05_fpr.fp} → ${npaValOverall.candidate_calibrated.at_05_fpr.fp}) · Loss ${signedDec(
                      activeNpaModel.summary_deltas.weighted_log_loss_delta,
                      4
                    )}`
                  : `Weighted Log-Loss ${signedDec(activeNpaModel.summary_deltas.weighted_log_loss_delta, 5)}`}
              </div>
            </div>
          </div>

          {/* 3 Bank-Local NPA Client Cards (Symmetrical to APP) */}
          <div className="grid-3" data-testid="npa-three-bank-cards">
            {Object.values(activeNpaModel.three_bank_clients).map((bank) => (
              <div className="card" key={bank.bank_id} style={{ background: "var(--bg-elevated)" }}>
                <div className="card-header" style={{ marginBottom: 8 }}>
                  <strong className="mono">{bank.bank_id}</strong>
                  <span className="prov-tag">LEAF STATS ONLY</span>
                </div>
                <div className="kv-grid">
                  <div>
                    <div className="kv-label">Bank-Local Verified Pool</div>
                    <div className="kv-value mono">
                      {bank.num_samples.toLocaleString()} ({bank.num_positives.toLocaleString()} def ·{" "}
                      {bank.default_rate != null ? pct(bank.default_rate, 2) : "—"})
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Sample / Hessian Share</div>
                    <div className="kv-value mono">
                      {pct(bank.sample_share, 1)} / {pct(bank.hess_curvature_share, 2)}
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Local Model / Rounds</div>
                    <div className="kv-value mono" style={{ fontSize: 12 }}>
                      {activeNpaModel.num_trees} trees ({activeNpaModel.total_leaves} leaves) ·{" "}
                      {activeNpaModel.rounds_completed}r
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Flower Wire (Out / In)</div>
                    <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                      {(bank.outbound_proto_bytes / 1024).toFixed(1)} KB /{" "}
                      {(bank.inbound_proto_bytes / 1024).toFixed(1)} KB
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {/* Two Side-by-Side Per-Bank NPA BarCharts (EXACT MATCH TO APP!) */}
          {npaBankChartData.length > 0 && (
            <div className="grid-2" data-testid="npa-fl-per-bank-charts">
              <div className="card" style={{ background: "var(--bg-elevated)" }}>
                <div className="card-header" style={{ marginBottom: 8 }}>
                  <div>
                    <h3 className="card-title" style={{ fontSize: 13.5 }}>
                      NPA Calibrated Recall @ 5% FPR (%) — Round 0 vs Round {activeNpaModel.rounds_completed}
                    </h3>
                    <div className="card-sub">
                      Server validation monitor (N={activeNpaModel.validation_monitor_samples.toLocaleString()},{" "}
                      {activeNpaModel.validation_monitor_positives.toLocaleString()} defaults · PHASE_B_TEST untouched)
                      per bank &amp; overall
                    </div>
                  </div>
                </div>
                <div style={{ width: "100%", height: 225 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={npaBankChartData} margin={{ top: 18, right: 8, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                      <XAxis dataKey="scope" stroke="#9bb0cb" tick={{ fontSize: 11 }} />
                      <YAxis
                        domain={[0, 36]}
                        stroke="#9bb0cb"
                        tick={{ fontSize: 11 }}
                        tickFormatter={(v) => `${v}%`}
                      />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }}
                        formatter={(val: unknown) => `${Number(val).toFixed(2)}%`}
                      />
                      <Legend />
                      <Bar
                        dataKey="parentRecall"
                        name={`${activeNpaModel.model_name} R0`}
                        fill="#60a5fa"
                        radius={[3, 3, 0, 0]}
                        minPointSize={4}
                        isAnimationActive={false}
                      >
                        <LabelList
                          dataKey="parentRecall"
                          position="top"
                          formatter={(v: unknown) => `${Number(v).toFixed(1)}%`}
                          fill="#93c5fd"
                          fontSize={10}
                        />
                      </Bar>
                      <Bar
                        dataKey="candidateRecall"
                        name={`${activeNpaModel.model_name} R${activeNpaModel.rounds_completed} (FL)`}
                        fill="#34d399"
                        radius={[3, 3, 0, 0]}
                        minPointSize={4}
                        isAnimationActive={false}
                      >
                        <LabelList
                          dataKey="candidateRecall"
                          position="top"
                          formatter={(v: unknown) => `${Number(v).toFixed(1)}%`}
                          fill="#6ee7b7"
                          fontSize={10}
                        />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="card" style={{ background: "var(--bg-elevated)" }}>
                <div className="card-header" style={{ marginBottom: 8 }}>
                  <div>
                    <h3 className="card-title" style={{ fontSize: 13.5 }}>
                      NPA Measured FPR (%) — Round 0 vs Round {activeNpaModel.rounds_completed}
                    </h3>
                    <div className="card-sub">
                      Global 5.00% target FPR budget · client_1 &amp; client_2 drop while overall stays ≤ 5.00%
                    </div>
                  </div>
                </div>
                <div style={{ width: "100%", height: 225 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={npaBankChartData} margin={{ top: 18, right: 8, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                      <XAxis dataKey="scope" stroke="#9bb0cb" tick={{ fontSize: 11 }} />
                      <YAxis
                        domain={[0, 8.5]}
                        stroke="#9bb0cb"
                        tick={{ fontSize: 11 }}
                        tickFormatter={(v) => `${Number(v).toFixed(1)}%`}
                      />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }}
                        formatter={(val: unknown) => `${Number(val).toFixed(2)}%`}
                      />
                      <Legend />
                      <Bar
                        dataKey="parentFpr"
                        name={`${activeNpaModel.model_name} R0 FPR (%)`}
                        fill="#f59e0b"
                        radius={[3, 3, 0, 0]}
                        minPointSize={4}
                        isAnimationActive={false}
                      >
                        <LabelList
                          dataKey="parentFpr"
                          position="top"
                          formatter={(v: unknown) => `${Number(v).toFixed(2)}%`}
                          fill="#fcd34d"
                          fontSize={10}
                        />
                      </Bar>
                      <Bar
                        dataKey="candidateFpr"
                        name={`${activeNpaModel.model_name} R${activeNpaModel.rounds_completed} FPR (%)`}
                        fill="#34d399"
                        radius={[3, 3, 0, 0]}
                        minPointSize={4}
                        isAnimationActive={false}
                      >
                        <LabelList
                          dataKey="candidateFpr"
                          position="top"
                          formatter={(v: unknown) => `${Number(v).toFixed(2)}%`}
                          fill="#6ee7b7"
                          fontSize={10}
                        />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* NPA Parent (R0) vs Candidate (R5) Table + Fixed/Calibrated Toggle (EXACT MATCH TO APP!) */}
          {npaValOverall && (
            <div
              style={{ display: "flex", flexDirection: "column", gap: 10 }}
              data-testid="npa-parent-vs-candidate-comparison"
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
                <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                  <strong>
                    Parent ({activeNpaModel.model_name} R0) vs Candidate (R{activeNpaModel.rounds_completed} FL):
                  </strong>{" "}
                  Toggle between separately validation-calibrated 5% FPR threshold and fixed Round 0 threshold.
                </div>
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    type="button"
                    className={`btn${npaEvalMode === "calibrated" ? " btn-primary" : ""}`}
                    onClick={() => setNpaEvalMode("calibrated")}
                    data-testid="npa-eval-mode-calibrated"
                  >
                    Separately Calibrated
                  </button>
                  <button
                    type="button"
                    className={`btn${npaEvalMode === "fixed" ? " btn-primary" : ""}`}
                    onClick={() => setNpaEvalMode("fixed")}
                    data-testid="npa-eval-mode-fixed"
                  >
                    Fixed Parent Threshold
                  </button>
                </div>
              </div>

              {(() => {
                const npaCand =
                  npaEvalMode === "calibrated" ? npaValOverall.candidate_calibrated : npaValOverall.candidate_fixed;
                const npaPar = npaValOverall.parent;
                return (
                  <div className="table-wrap">
                    <table className="soc-table">
                      <thead>
                        <tr>
                          <th>Cohort (Provenance &amp; Prevalence)</th>
                          <th>Model</th>
                          <th>Operating Threshold</th>
                          <th>ROC-AUC</th>
                          <th>PR-AUC</th>
                          <th>Recall (@ 5% Target FPR)</th>
                          <th>Precision</th>
                          <th>Actual Measured FPR</th>
                          <th>Confusion (TP / FP / TN / FN)</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td rowSpan={2}>
                            <strong>Validation Monitor</strong> (<code className="mono">X_val</code>)
                            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                              N={npaPar.sample_count.toLocaleString()} · {npaPar.positives.toLocaleString()} def (
                              {pct(npaPar.prevalence)}) ·{" "}
                              <span className="prov-tag prov-tag-caution">PHASE_B_TEST UNTOUCHED</span>
                            </div>
                          </td>
                          <td className="mono">{activeNpaModel.model_name} (R0 Parent)</td>
                          <td className="mono">{formatScore(npaPar.at_05_fpr.threshold, 6)}</td>
                          <td className="mono">{formatScore(npaPar.roc_auc, 6)}</td>
                          <td className="mono">{formatScore(npaPar.pr_auc, 6)}</td>
                          <td className="mono">{pct(npaPar.at_05_fpr.recall)}</td>
                          <td className="mono">{pct(npaPar.at_05_fpr.precision)}</td>
                          <td className="mono">{pct(npaPar.at_05_fpr.fpr, 2)} (target 5.00%)</td>
                          <td className="mono">
                            {npaPar.at_05_fpr.tp} / {npaPar.at_05_fpr.fp} / {npaPar.at_05_fpr.tn} /{" "}
                            {npaPar.at_05_fpr.fn}
                          </td>
                        </tr>
                        <tr style={{ background: "rgba(16, 185, 129, 0.08)" }}>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {activeNpaModel.model_name} (R{activeNpaModel.rounds_completed} FL)
                          </td>
                          <td className="mono">{formatScore(npaCand.at_05_fpr.threshold, 6)}</td>
                          <td className="mono">
                            {formatScore(npaCand.roc_auc, 6)} ({signedDec(npaCand.roc_auc - npaPar.roc_auc)})
                          </td>
                          <td className="mono">
                            {formatScore(npaCand.pr_auc, 6)} ({signedDec(npaCand.pr_auc - npaPar.pr_auc)})
                          </td>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {pct(npaCand.at_05_fpr.recall)} (
                            {signedPp(npaCand.at_05_fpr.recall - npaPar.at_05_fpr.recall)})
                          </td>
                          <td className="mono">{pct(npaCand.at_05_fpr.precision)}</td>
                          <td
                            className="mono"
                            style={{ color: npaCand.at_05_fpr.fpr <= 0.0505 ? "#34d399" : "#fde68a" }}
                          >
                            {pct(npaCand.at_05_fpr.fpr, 2)} ({npaEvalMode === "calibrated" ? "≤ 5.00% target" : "uncalibrated shift"})
                          </td>
                          <td className="mono">
                            {npaCand.at_05_fpr.tp} / {npaCand.at_05_fpr.fp} / {npaCand.at_05_fpr.tn} /{" "}
                            {npaCand.at_05_fpr.fn}
                          </td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                );
              })()}

              {npaPerBankVal && (
                <details className="tech-details">
                  <summary>
                    Expand Per-Bank Validation Breakdown (client_1 / client_2 / client_3 · Genuine LightGBM Checkpoints)
                  </summary>
                  <div className="table-wrap">
                    <table className="soc-table">
                      <thead>
                        <tr>
                          <th>Bank (Validation Monitor)</th>
                          <th>Samples (Defaults)</th>
                          <th>R0 ROC-AUC → R5 ROC-AUC</th>
                          <th>R0 PR-AUC → R5 PR-AUC</th>
                          <th>R0 Recall → R5 Cal Recall (@ 5% FPR)</th>
                          <th>R0 FPR → R5 Cal FPR</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(npaPerBankVal).map(([b, m]) => (
                          <tr key={b}>
                            <td className="mono">{b}</td>
                            <td className="mono">
                              {m.sample_count.toLocaleString()} ({m.positives.toLocaleString()})
                            </td>
                            <td className="mono">
                              {formatScore(m.parent_roc_auc, 4)} → {formatScore(m.candidate_roc_auc, 4)}
                            </td>
                            <td className="mono">
                              {formatScore(m.parent_pr_auc, 4)} → {formatScore(m.candidate_pr_auc, 4)}
                            </td>
                            <td className="mono">
                              {pct(m.parent_recall_05_fpr)} → {pct(m.candidate_recall_05_fpr_cal)}
                            </td>
                            <td className="mono">
                              {pct(m.parent_fpr_05, 2)} → {pct(m.candidate_fpr_05_cal, 2)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
            </div>
          )}

          {/* Two Side-by-Side NPA Multi-Round Charts */}
          <div className="grid-2">
            <div className="card" style={{ background: "var(--bg-elevated)" }}>
              <div className="card-header" style={{ marginBottom: 8 }}>
                <div>
                  <h3 className="card-title" style={{ fontSize: 13.5 }}>
                    NPA Validation ROC-AUC &amp; PR-AUC Across Rounds (0 → {activeNpaModel.rounds_completed})
                  </h3>
                  <div className="card-sub">
                    Server validation monitor (N={activeNpaModel.validation_monitor_samples.toLocaleString()},{" "}
                    {activeNpaModel.validation_monitor_positives.toLocaleString()} defaults · PHASE_B_TEST untouched)
                  </div>
                </div>
              </div>
              <div style={{ width: "100%", height: 215 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeNpaModel.rounds}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                    <XAxis
                      dataKey="round_id"
                      stroke="#9bb0cb"
                      tick={{ fontSize: 11 }}
                      tickFormatter={(v) => `R${v}`}
                    />
                    <YAxis
                      yAxisId="roc"
                      domain={["auto", "auto"]}
                      stroke="#34d399"
                      tick={{ fontSize: 11 }}
                      tickFormatter={(v) => Number(v).toFixed(4)}
                    />
                    <YAxis
                      yAxisId="pr"
                      orientation="right"
                      domain={["auto", "auto"]}
                      stroke="#60a5fa"
                      tick={{ fontSize: 11 }}
                      tickFormatter={(v) => Number(v).toFixed(4)}
                    />
                    <Tooltip contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }} />
                    <Legend />
                    <Line
                      yAxisId="roc"
                      type="monotone"
                      dataKey="roc_auc"
                      name="ROC-AUC"
                      stroke="#34d399"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                      isAnimationActive={false}
                    />
                    <Line
                      yAxisId="pr"
                      type="monotone"
                      dataKey="pr_auc"
                      name="PR-AUC"
                      stroke="#60a5fa"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card" style={{ background: "var(--bg-elevated)" }}>
              <div className="card-header" style={{ marginBottom: 8 }}>
                <div>
                  <h3 className="card-title" style={{ fontSize: 13.5 }}>
                    NPA Weighted Log-Loss Descent Across Rounds (0 → {activeNpaModel.rounds_completed})
                  </h3>
                  <div className="card-sub">
                    Monotonic reduction under L2-regularized tree-normalized Newton leaf updates
                  </div>
                </div>
              </div>
              <div style={{ width: "100%", height: 215 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeNpaModel.rounds}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2e47" />
                    <XAxis
                      dataKey="round_id"
                      stroke="#9bb0cb"
                      tick={{ fontSize: 11 }}
                      tickFormatter={(v) => `R${v}`}
                    />
                    <YAxis
                      domain={["auto", "auto"]}
                      stroke="#fbbf24"
                      tick={{ fontSize: 11 }}
                      tickFormatter={(v) => Number(v).toFixed(4)}
                    />
                    <Tooltip contentStyle={{ backgroundColor: "#0f1726", border: "1px solid #2d4263" }} />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="weighted_log_loss"
                      name="Weighted Log-Loss"
                      stroke="#fbbf24"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* NPA Round-by-Round Table */}
          <div className="table-wrap">
            <table className="soc-table" data-testid="npa-rounds-table">
              <thead>
                <tr>
                  <th>Round</th>
                  <th>Status</th>
                  <th>ROC-AUC</th>
                  <th>PR-AUC</th>
                  <th>Weighted Log-Loss (Δ)</th>
                  <th>Max Leaf Δ (Clipped)</th>
                  <th>Recall @ 1% / 5% / 10% FPR</th>
                  <th>Runtime</th>
                  <th>Flower Payload</th>
                </tr>
              </thead>
              <tbody>
                {activeNpaModel.rounds.map((pt) => (
                  <tr
                    key={pt.round_id}
                    style={
                      pt.round_id === activeNpaModel.rounds_completed
                        ? { background: "rgba(16, 185, 129, 0.08)" }
                        : undefined
                    }
                  >
                    <td>
                      <strong className="mono">R{pt.round_id}</strong>
                      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{pt.stage_note}</div>
                    </td>
                    <td>
                      <span className={`prov-tag${pt.status === "ACCEPTED" ? " prov-tag-deployed" : ""}`}>
                        {pt.status}
                      </span>
                    </td>
                    <td className="mono" style={{ fontWeight: pt.round_id === activeNpaModel.rounds_completed ? 600 : 400 }}>
                      {formatScore(pt.roc_auc, 6)}
                    </td>
                    <td className="mono">{formatScore(pt.pr_auc, 6)}</td>
                    <td className="mono">
                      {formatScore(pt.weighted_log_loss, 6)}{" "}
                      {pt.round_id > 0 && (
                        <span style={{ color: "#34d399", fontSize: 11 }}>
                          ({signedDec(pt.weighted_loss_delta, 5)})
                        </span>
                      )}
                    </td>
                    <td className="mono">
                      {pt.round_id === 0 ? "—" : `${formatScore(pt.max_abs_leaf_delta, 5)} (${pt.num_clipped_leaves})`}
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {pct(pt.recall_at_01_fpr, 2)} / {pct(pt.recall_at_05_fpr, 2)} / {pct(pt.recall_at_10_fpr, 2)}
                    </td>
                    <td className="mono">{pt.round_id === 0 ? "—" : `${pt.round_runtime_sec.toFixed(2)}s`}</td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {pt.round_id === 0
                        ? "—"
                        : `${(pt.outbound_proto_bytes / 1024).toFixed(0)} KB out · ${(pt.inbound_proto_bytes / 1024).toFixed(0)} KB in`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Expandable Pilot-A Synthetic Applicant-Level DP-FL Ablation */}
          {npaPilotA?.available && npaPilotA.runs.length > 0 && (
            <details className="tech-details">
              <summary>
                Expand Phase C2.4B-1 Pilot-A Synthetic Applicant-Level DP-FL Verification ({npaPilotA.runs.length}{" "}
                runs · SYNTHETIC_ONLY · Protected Cohort Untouched)
              </summary>
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                  <strong>Scope:</strong> <code className="mono">SYNTHETIC_ONLY</code> (N=2,000 synthetic validation, 3
                  rounds per run, <code className="mono">protected_cohort_data_accessed = false</code>). Verifies
                  Mechanism A Gaussian RDP noise calibration (<code className="mono">σ_grad</code>,{" "}
                  <code className="mono">σ_hess</code>) prior to any authorized protected Pilot-B execution.
                </div>
                <div className="table-wrap">
                  <table className="soc-table" data-testid="npa-pilot-a-dp-table">
                    <thead>
                      <tr>
                        <th>Pilot-A Run (Synthetic)</th>
                        <th>Rounds Accepted</th>
                        <th>Certified ε (Add/Rem · Repl)</th>
                        <th>Noise (σ_g / σ_h)</th>
                        <th>ROC-AUC (R0 → R3)</th>
                        <th>PR-AUC (R0 → R3)</th>
                        <th>Log-Loss (R0 → R3)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {npaPilotA.runs.map((r) => (
                        <tr key={r.run_id}>
                          <td>
                            <strong style={{ fontSize: 12.5 }}>{r.label}</strong>
                          </td>
                          <td className="mono">
                            {r.rounds_accepted} / {r.rounds_completed}
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {r.dp_enabled
                              ? `ε=${r.certified_epsilon_add_remove} · repl=${r.certified_epsilon_replacement}`
                              : "Non-DP control"}
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {r.sigma_grad != null ? `${r.sigma_grad} / ${r.sigma_hess}` : "0 / 0"}
                          </td>
                          <td className="mono">
                            {formatScore(r.baseline_roc_auc, 4)} → {formatScore(r.final_roc_auc, 4)} (
                            {signedDec(r.roc_auc_delta, 4)})
                          </td>
                          <td className="mono">
                            {formatScore(r.baseline_pr_auc, 4)} → {formatScore(r.final_pr_auc, 4)} (
                            {signedDec(r.pr_auc_delta, 4)})
                          </td>
                          <td className="mono">
                            {formatScore(r.baseline_log_loss, 4)} → {formatScore(r.final_log_loss, 4)} (
                            {signedDec(r.log_loss_delta, 4)})
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </details>
          )}
        </section>
      )}

      {/* Honest Non-DP Privacy Posture (APP) + Protected Pilot-B Governance Readiness (NPA) */}
      <div className="grid-2">
        <section
          className="card"
          style={{ display: "flex", flexDirection: "column", gap: 10 }}
          data-testid="hybrid-privacy-posture-section"
        >
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h2 className="card-title">APP FedGBDT-Hybrid Privacy &amp; Governance Posture</h2>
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
            <h2 className="card-title">NPA Privacy &amp; Governance Posture</h2>
            <span className={`prov-tag${npaAuthorized ? " prov-tag-deployed" : " prov-tag-restricted"}`}>
              {npaAuthorized ? "AUTHORIZED · NON-DP GATE" : "NOT AUTHORIZED"}
            </span>
          </div>
          <div className="kv-grid">
            <div>
              <div className="kv-label">Data Authorization</div>
              <div
                className="kv-value mono"
                style={{ fontSize: 11.5, color: npaAuthorized ? "#34d399" : "#fecaca" }}
              >
                {npa.data_authorization?.status}
              </div>
            </div>
            <div>
              <div className="kv-label">NPA Readiness Verdict</div>
              <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                {npa.npa_fl_readiness_verdict}
              </div>
            </div>
            <div>
              <div className="kv-label">Authorized Bank-Local Pool</div>
              <div className="kv-value mono">
                {Number(npa.r4_npa_feedback_state?.eligible_npa_feedback_rows || 0).toLocaleString()} rows (
                {npa.r4_npa_feedback_state?.synthetic_contract_fixtures_preserved} R4 fixtures isolated)
              </div>
            </div>
            <div>
              <div className="kv-label">Production DP Promotion Gate</div>
              <div className="kv-value mono" style={{ color: "#fde68a" }}>
                BLOCKED (allow_non_dp_promotion=False)
              </div>
            </div>
          </div>
          <InfoBanner kind={npaAuthorized ? "info" : "demo"}>
            <strong>{npaAuthorized ? "Authorized Data & Non-DP Boundary:" : "Blocker:"}</strong>{" "}
            {npa.data_authorization?.reason}
          </InfoBanner>
        </section>
      </div>

      {/* Original APP Model Lineage Table */}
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
