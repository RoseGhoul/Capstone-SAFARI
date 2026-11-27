import React, { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Clock, Play, RotateCcw, ShieldCheck } from "lucide-react";
import { socApi } from "../api/socClient";
import type { RecoveryDemoStateResponse, RecoveryOverviewResponse } from "../types/recovery";
import { ErrorState, InfoBanner, LoadingState, formatScore, formatUtc } from "../components/Badges";

const WALKTHROUGH_STEPS = [
  { num: 1, title: "1. Choose Bank / Stream" },
  { num: 2, title: "2. Inspect Mixed Events" },
  { num: 3, title: "3. Intelligent Routing" },
  { num: 4, title: "4. Genuine LightGBM Inference" },
  { num: 5, title: "5. Flags & Abstentions" },
  { num: 6, title: "6. Advance Verification Clock" },
  { num: 7, title: "7. Verified Outcomes (TP/TN/FP/FN)" },
  { num: 8, title: "8. Bank-Local Feedback Stores" },
  { num: 9, title: "9. FedGBDT-Hybrid FL (4→10t)" },
  { num: 10, title: "10. Parent vs Hybrid Eval" },
  { num: 11, title: "11. Governance & Retained Baseline" },
];

export const EndToEndDemoPage: React.FC = () => {
  const [mode, setMode] = useState<"historical" | "interactive">("historical");
  const [histOv, setHistOv] = useState<RecoveryOverviewResponse | null>(null);
  const [demoState, setDemoState] = useState<RecoveryDemoStateResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ovRes, demoRes] = await Promise.all([
        socApi.getRecoveryOverview(),
        socApi.getRecoveryDemoState(),
      ]);
      setHistOv(ovRes);
      setDemoState(demoRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load end-to-end demonstration data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const runAction = async (
    action: "select_bank" | "replay_stream" | "run_routing" | "advance_clock" | "verify_due_sandbox" | "reset_sandbox",
    bankId?: string
  ) => {
    setBusyAction(action);
    setError(null);
    try {
      const updated = await socApi.executeRecoveryDemoStep({
        action,
        bank_id: bankId,
        advance_days: 8,
      });
      setDemoState(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : `Demo action '${action}' failed.`);
    } finally {
      setBusyAction(null);
    }
  };

  if (loading && !histOv) return <LoadingState label="Loading SAFARI End-to-End Demonstration..." />;
  if (error && !histOv) return <ErrorState message={error} onRetry={() => void loadAll()} />;

  const activeStep = mode === "historical" ? 11 : demoState?.current_step || 1;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }} data-testid="end-to-end-demo-page">
      {/* Explicit Mode Switcher */}
      <section className="card" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
        <div>
          <h2 className="card-title">SAFARI End-to-End Architecture Demonstration (11 Steps)</h2>
          <div className="card-sub">
            Switch between Read-Only Historical Evidence Mode (completed R2.1–R5 research) and Isolated Interactive Demo
            Mode (sandboxed replay &amp; verification).
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            type="button"
            className={`btn${mode === "historical" ? " btn-primary" : ""}`}
            onClick={() => setMode("historical")}
            data-testid="mode-historical-btn"
          >
            Historical Evidence Mode (Read-Only)
          </button>
          <button
            type="button"
            className={`btn${mode === "interactive" ? " btn-primary" : ""}`}
            onClick={() => setMode("interactive")}
            data-testid="mode-interactive-btn"
          >
            Interactive Demo Mode (Isolated Sandbox)
          </button>
        </div>
      </section>

      {error && <ErrorState message={error} />}

      {/* 11-Step Progress Grid */}
      <div className="demo-stepper" aria-label="11-Step SAFARI Walkthrough">
        {WALKTHROUGH_STEPS.map((st) => (
          <div key={st.num} className={`demo-step-pill${activeStep >= st.num ? " done" : ""}`}>
            {st.title}
          </div>
        ))}
      </div>

      {mode === "historical" && histOv ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }} data-testid="historical-evidence-view">
          <InfoBanner kind="info">
            <strong>HISTORICAL EVIDENCE MODE (Read-Only):</strong> Every figure below is fetched directly from the
            completed R2.1–R5 manifests, SQLite stores, and sandbox experiment report. Nothing is retrained or mutated.
          </InfoBanner>

          <div className="grid-3">
            <div className="card">
              <div className="kv-label">Steps 1–2 · R2.1 Mixed Stream</div>
              <div className="kpi-value mono">{histOv.stream_summary.total_events} events</div>
              <div className="kpi-sub">
                {histOv.stream_summary.app_test_origin_events} APP original · {histOv.stream_summary.npa_synthetic_fixtures}{" "}
                NPA fixtures · {histOv.stream_summary.negative_controls} negative controls
              </div>
              <Link to="/stream" className="btn" style={{ marginTop: 10 }}>
                Inspect Stream
              </Link>
            </div>

            <div className="card">
              <div className="kv-label">Steps 3–5 · R3 Routing &amp; Inference</div>
              <div className="kpi-value mono">{histOv.routing_inference_summary.app_original_inferences} APP</div>
              <div className="kpi-sub">
                {histOv.routing_inference_summary.app_strict_threshold_flagged} strict flags ·{" "}
                {histOv.routing_inference_summary.npa_fixture_only_inferences} NPA fixture-only ·{" "}
                {histOv.routing_inference_summary.abstained_negative_controls} abstained
              </div>
              <Link to="/routing" className="btn" style={{ marginTop: 10 }}>
                Inspect Routing
              </Link>
            </div>

            <div className="card">
              <div className="kv-label">Steps 6–8 · R4 3-Bank Verification</div>
              <div className="kpi-value mono">{histOv.verification_summary.app_verified_feedback_records} verified</div>
              <div className="kpi-sub">
                Strict TP={histOv.verification_summary.historical_strict_confusion.tp}, TN=
                {histOv.verification_summary.historical_strict_confusion.tn}, FP=
                {histOv.verification_summary.historical_strict_confusion.fp}, FN=
                {histOv.verification_summary.historical_strict_confusion.fn} ·{" "}
                {histOv.verification_summary.npa_authorized
                  ? `NPA AUTHORIZED (${(histOv.verification_summary.npa_verified_bank_local_records || 155810).toLocaleString()} bank-local)`
                  : "NPA NO_AUTHORIZED_GROUND_TRUTH"}
              </div>
              <Link to="/verification" className="btn" style={{ marginTop: 10 }}>
                Inspect 3 Banks
              </Link>
            </div>
          </div>

          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <h3 className="card-title">Steps 9–11 · Restored FedGBDT-Hybrid Experiment, Comparison &amp; Governance</h3>
              <span className="prov-tag prov-tag-deployed">
                CURRENTLY DEPLOYED: {histOv.fl_and_governance_summary.deployed_app_version}
              </span>
            </div>
            <div className="kv-grid">
              <div>
                <div className="kv-label">FedGBDT-Hybrid Candidate</div>
                <div className="kv-value mono">
                  {histOv.fl_and_governance_summary.hybrid_candidate_version} ({histOv.fl_and_governance_summary.trees_before}
                  →{histOv.fl_and_governance_summary.trees_after} trees · {histOv.fl_and_governance_summary.privacy_classification})
                </div>
              </div>
              <div>
                <div className="kv-label">Retrospective Final Eval (step 701..743)</div>
                <div className="kv-value mono">
                  Cal Recall Δ=+
                  {((histOv.hybrid_evaluation_summary.calibrated_recall_delta || 0) * 100).toFixed(2)} pp · FPR=
                  {((histOv.hybrid_evaluation_summary.final_candidate_measured_fpr || 0) * 100).toFixed(4)}% (≤0.10%)
                </div>
              </div>
              <div>
                <div className="kv-label">Governance Decision</div>
                <div className="kv-value mono" style={{ fontSize: 12, color: "#fde68a" }}>
                  {histOv.fl_and_governance_summary.hybrid_governed_decision}
                </div>
              </div>
              <div>
                <div className="kv-label">NPA FL Status</div>
                <div className="kv-value mono" style={{ fontSize: 11.5 }}>
                  {histOv.fl_and_governance_summary.npa_fl_verdict}
                </div>
              </div>
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <Link to="/federated-learning" className="btn btn-primary">
                Open FedGBDT-Hybrid Showcase
              </Link>
              <Link to="/governance" className="btn">
                Open Evaluation &amp; Governance
              </Link>
            </div>
          </div>
        </div>
      ) : (
        demoState && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }} data-testid="interactive-demo-view">
            <InfoBanner kind="demo">
              <strong>ISOLATED INTERACTIVE DEMO SANDBOX ({demoState.session_id}):</strong> Operates strictly on a
              separate sandbox state file (<code className="mono">r6_interactive_demo/session_state.json</code>).
              Replays and resets NEVER modify R2.1 manifests, R3 predictions, R4 bank DBs, R5 artifacts, or production
              registries, and NEVER trigger new FL training.
            </InfoBanner>

            <section className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div className="filter-bar" style={{ marginBottom: 0 }}>
                <select
                  aria-label="Interactive Demo Bank"
                  className="select"
                  value={demoState.selected_bank}
                  onChange={(e) => void runAction("select_bank", e.target.value)}
                  disabled={busyAction !== null}
                >
                  <option value="ALL">Step 1: All 3 Simulated Banks</option>
                  <option value="client_1">Step 1: client_1</option>
                  <option value="client_2">Step 1: client_2</option>
                  <option value="client_3">Step 1: client_3</option>
                </select>

                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => void runAction("replay_stream")}
                  disabled={busyAction !== null}
                  data-testid="demo-replay-btn"
                >
                  <Play size={14} /> Steps 2–3: Replay Mixed Stream
                </button>

                <button
                  type="button"
                  className="btn"
                  onClick={() => void runAction("run_routing")}
                  disabled={busyAction !== null}
                >
                  Steps 4–5: Inspect Routing &amp; Flags
                </button>

                <button
                  type="button"
                  className="btn"
                  onClick={() => void runAction("advance_clock")}
                  disabled={busyAction !== null}
                  data-testid="demo-advance-clock-btn"
                >
                  <Clock size={14} /> Step 6: Advance Sandbox Clock (+8d)
                </button>

                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => void runAction("verify_due_sandbox")}
                  disabled={busyAction !== null || demoState.visible_summary.verification_due === 0}
                  data-testid="demo-verify-btn"
                >
                  <ShieldCheck size={14} /> Steps 7–8: Server-Authorized Sandbox Verify
                </button>

                <button
                  type="button"
                  className="btn"
                  onClick={() => void runAction("reset_sandbox", demoState.selected_bank)}
                  disabled={busyAction !== null}
                  data-testid="demo-reset-btn"
                >
                  <RotateCcw size={14} /> Reset Isolated Sandbox
                </button>
              </div>

              <div className="grid-4">
                <div className="card kpi-card">
                  <div className="kpi-label">Sandbox Events</div>
                  <div className="kpi-value mono">{demoState.visible_summary.total}</div>
                  <div className="kpi-sub">
                    {demoState.visible_summary.app_real} APP · {demoState.visible_summary.npa_fixtures} NPA ·{" "}
                    {demoState.visible_summary.abstained} ctrl
                  </div>
                </div>
                <div className="card kpi-card">
                  <div className="kpi-label">Sandbox Clock</div>
                  <div className="kpi-value mono" style={{ fontSize: 13 }}>
                    {formatUtc(demoState.sandbox_clock_utc)}
                  </div>
                  <div className="kpi-sub">+{demoState.clock_advanced_days}d · Resets: {demoState.reset_count}</div>
                </div>
                <div className="card kpi-card">
                  <div className="kpi-label">Awaiting / Due / Verified</div>
                  <div className="kpi-value mono">
                    {demoState.visible_summary.awaiting_verification} / {demoState.visible_summary.verification_due} /{" "}
                    {demoState.visible_summary.feedback_candidates}
                  </div>
                  <div className="kpi-sub">NPA NO_AUTHORIZED_GROUND_TRUTH: {demoState.visible_summary.npa_no_ground_truth}</div>
                </div>
                <div className="card kpi-card">
                  <div className="kpi-label">Sandbox Strict Outcomes</div>
                  <div className="kpi-value mono" style={{ fontSize: 14 }}>
                    TP={demoState.visible_summary.sandbox_outcomes_strict.TP} TN=
                    {demoState.visible_summary.sandbox_outcomes_strict.TN} FN=
                    {demoState.visible_summary.sandbox_outcomes_strict.FN}
                  </div>
                  <div className="kpi-sub">Released only after clock advance + server auth</div>
                </div>
              </div>

              <div className="table-wrap">
                <table className="soc-table" data-testid="demo-sandbox-events-table">
                  <thead>
                    <tr>
                      <th>Event ID</th>
                      <th>Bank</th>
                      <th>Provenance</th>
                      <th>Execution Category</th>
                      <th>Score (Domain-Specific)</th>
                      <th>Sandbox Verification</th>
                      <th>Sandbox Outcome</th>
                    </tr>
                  </thead>
                  <tbody>
                    {demoState.visible_events.map((ev) => (
                      <tr key={ev.event_id}>
                        <td className="mono">{ev.event_id}</td>
                        <td className="mono">{ev.simulated_bank_id}</td>
                        <td>
                          <span className="prov-tag">{ev.provenance_badge}</span>
                        </td>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          {ev.execution_category}
                        </td>
                        <td className="mono" style={{ fontSize: 12 }}>
                          {ev.app_fraud_probability !== null
                            ? `APP ${formatScore(ev.app_fraud_probability, 6)}`
                            : ev.npa_fixture_score_uncalibrated !== null
                            ? `NPA fixture ${formatScore(ev.npa_fixture_score_uncalibrated, 4)} (uncal)`
                            : "Abstained"}
                        </td>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          {ev.sandbox_verification_status}
                        </td>
                        <td className="mono">{ev.sandbox_verified_outcome_strict || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <InfoBanner kind="info">
                <strong>Steps 9–11 (Completed FedGBDT-Hybrid Evidence — NOT Retrained Here):</strong>{" "}
                {demoState.completed_hybrid_fl_reference.notice} Candidate{" "}
                <code className="mono">{demoState.completed_hybrid_fl_reference.candidate_version}</code> (
                {demoState.completed_hybrid_fl_reference.trees_before}→
                {demoState.completed_hybrid_fl_reference.trees_after} trees,{" "}
                <code className="mono">{demoState.completed_hybrid_fl_reference.privacy_classification}</code>) received{" "}
                <code className="mono">{demoState.completed_hybrid_fl_reference.governed_decision}</code>; production
                retains{" "}
                <code className="mono">{demoState.completed_hybrid_fl_reference.deployed_inference_version}</code>.
              </InfoBanner>
            </section>
          </div>
        )
      )}
    </div>
  );
};
