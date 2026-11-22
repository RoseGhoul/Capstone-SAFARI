import React, { useEffect, useState } from "react";
import { Play } from "lucide-react";
import { socApi } from "../api/socClient";
import type { WorkbenchAPPResponse, WorkbenchNPADemoResponse } from "../types/soc";
import {
  DemoBadge,
  ErrorState,
  InfoBanner,
  LoadingState,
  ModelBadge,
  formatScore,
} from "../components/Badges";

type WorkbenchTab = "APP" | "NPA";

export const WorkbenchPage: React.FC = () => {
  const [tab, setTab] = useState<WorkbenchTab>("APP");
  const [presetsLoading, setPresetsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [appPresets, setAppPresets] = useState<
    Record<string, { label: string; bank_id: string; transaction: Record<string, any> }>
  >({});
  const [npaPresets, setNpaPresets] = useState<
    Record<string, { label: string; bank_id: string; features: Record<string, any> }>
  >({});

  // APP form state
  const [appPresetKey, setAppPresetKey] = useState("app_coached_scam_critical");
  const [appBank, setAppBank] = useState("client_2");
  const [appAmount, setAppAmount] = useState(95000);
  const [appCopResult, setAppCopResult] = useState("FAIL");
  const [appCopOverride, setAppCopOverride] = useState(1);
  const [appCallBefore, setAppCallBefore] = useState(1);
  const [appBalancePct, setAppBalancePct] = useState(0.94);
  const [appRecord, setAppRecord] = useState(true);
  const [appBusy, setAppBusy] = useState(false);
  const [appResult, setAppResult] = useState<WorkbenchAPPResponse | null>(null);

  // NPA synthetic demo form state
  const [npaPresetKey, setNpaPresetKey] = useState("npa_high_leverage_elevated");
  const [npaBank, setNpaBank] = useState("client_3");
  const [npaThreshold, setNpaThreshold] = useState(0.5);
  const [npaExt2, setNpaExt2] = useState(0.19);
  const [npaExt3, setNpaExt3] = useState(0.22);
  const [npaLti, setNpaLti] = useState(6.78);
  const [npaDebtRatio, setNpaDebtRatio] = useState(0.64);
  const [npaRecord, setNpaRecord] = useState(true);
  const [npaBusy, setNpaBusy] = useState(false);
  const [npaResult, setNpaResult] = useState<WorkbenchNPADemoResponse | null>(null);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await socApi.getWorkbenchPresets();
        if (!active) return;
        setAppPresets(res.app_presets);
        setNpaPresets(res.npa_demo_presets);
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Failed to load workbench presets.");
      } finally {
        if (active) setPresetsLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const applyAppPreset = (key: string) => {
    setAppPresetKey(key);
    const p = appPresets[key];
    if (!p) return;
    setAppBank(p.bank_id);
    setAppAmount(Number(p.transaction.amount ?? 10000));
    setAppCopResult(String(p.transaction.cop_result ?? "PASS"));
    setAppCopOverride(Number(p.transaction.cop_override ?? 0));
    setAppCallBefore(Number(p.transaction.call_before_transaction ?? 0));
    setAppBalancePct(Number(p.transaction.transfer_percentage_of_balance ?? 0.1));
  };

  const applyNpaPreset = (key: string) => {
    setNpaPresetKey(key);
    const p = npaPresets[key];
    if (!p) return;
    setNpaBank(p.bank_id);
    setNpaExt2(Number(p.features.EXT_SOURCE_2 ?? 0.5));
    setNpaExt3(Number(p.features.EXT_SOURCE_3 ?? 0.5));
    setNpaLti(Number(p.features.LOAN_TO_INCOME_RATIO ?? 2.5));
    setNpaDebtRatio(Number(p.features.BUREAU_DEBT_TO_CREDIT_RATIO ?? 0.25));
  };

  const handleRunApp = async (e: React.FormEvent) => {
    e.preventDefault();
    setAppBusy(true);
    setError(null);
    try {
      const baseTxn = appPresets[appPresetKey]?.transaction || {};
      const res = await socApi.runAppWorkbench({
        preset_id: appPresetKey,
        bank_id: appBank,
        record_to_soc: appRecord,
        transaction: {
          ...baseTxn,
          amount: appAmount,
          cop_result: appCopResult,
          cop_override: appCopOverride,
          call_before_transaction: appCallBefore,
          transfer_percentage_of_balance: appBalancePct,
          balance_change_ratio: appBalancePct,
        },
      });
      setAppResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "APP workbench request failed.");
    } finally {
      setAppBusy(false);
    }
  };

  const handleRunNpaDemo = async (e: React.FormEvent) => {
    e.preventDefault();
    setNpaBusy(true);
    setError(null);
    try {
      const baseFeat = npaPresets[npaPresetKey]?.features || {};
      const res = await socApi.runNpaDemoWorkbench({
        preset_id: npaPresetKey,
        bank_id: npaBank,
        threshold: npaThreshold,
        record_to_soc: npaRecord,
        features: {
          ...baseFeat,
          EXT_SOURCE_2: npaExt2,
          EXT_SOURCE_3: npaExt3,
          LOAN_TO_INCOME_RATIO: npaLti,
          BUREAU_DEBT_TO_CREDIT_RATIO: npaDebtRatio,
        },
      });
      setNpaResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "NPA synthetic demo request failed.");
    } finally {
      setNpaBusy(false);
    }
  };

  return (
    <>
      <div className="tab-bar" role="tablist" aria-label="APP and NPA Legacy Workbench Tabs">
        {(["APP", "NPA"] as WorkbenchTab[]).map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            aria-selected={tab === t}
            className={`tab-btn${tab === t ? " active" : ""}`}
            onClick={() => setTab(t)}
          >
            {t === "APP"
              ? "APP (Live Local Inference)"
              : "NPA (Synthetic Demo Adapter)"}
          </button>
        ))}
      </div>

      {error && <ErrorState message={error} />}
      {presetsLoading && <LoadingState label="Loading synthetic workbench presets..." />}

      {tab === "APP" && (
        <div className="split-workbench">
          <form className="card" onSubmit={(e) => void handleRunApp(e)}>
            <div className="card-header">
              <div>
                <h2 className="card-title">APP Live Transaction Workbench (Synthetic Inputs)</h2>
                <p className="card-sub">
                  Calls the live local APP serving predictor (<code className="mono">APP_B_v1</code>) on synthetic inputs.
                </p>
              </div>
              <DemoBadge liveApi />
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div>
                <label className="kv-label" htmlFor="app-preset">
                  Synthetic Transaction Preset
                </label>
                <select
                  id="app-preset"
                  className="select"
                  style={{ width: "100%", marginTop: 4 }}
                  value={appPresetKey}
                  onChange={(e) => applyAppPreset(e.target.value)}
                >
                  {Object.entries(appPresets).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="kv-grid">
                <div>
                  <label className="kv-label" htmlFor="app-bank">
                    Simulated Bank
                  </label>
                  <select
                    id="app-bank"
                    className="select"
                    style={{ width: "100%", marginTop: 4 }}
                    value={appBank}
                    onChange={(e) => setAppBank(e.target.value)}
                  >
                    <option value="client_1">client_1</option>
                    <option value="client_2">client_2</option>
                    <option value="client_3">client_3</option>
                  </select>
                </div>
                <div>
                  <label className="kv-label" htmlFor="app-amount">
                    Transfer Amount (INR)
                  </label>
                  <input
                    id="app-amount"
                    type="number"
                    className="input"
                    style={{ width: "100%", marginTop: 4 }}
                    value={appAmount}
                    min={1}
                    onChange={(e) => setAppAmount(Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="kv-label" htmlFor="app-cop">
                    Confirmation of Payee (CoP)
                  </label>
                  <select
                    id="app-cop"
                    className="select"
                    style={{ width: "100%", marginTop: 4 }}
                    value={appCopResult}
                    onChange={(e) => setAppCopResult(e.target.value)}
                  >
                    <option value="PASS">PASS</option>
                    <option value="FAIL">FAIL</option>
                  </select>
                </div>
                <div>
                  <label className="kv-label" htmlFor="app-override">
                    CoP Manual Override
                  </label>
                  <select
                    id="app-override"
                    className="select"
                    style={{ width: "100%", marginTop: 4 }}
                    value={appCopOverride}
                    onChange={(e) => setAppCopOverride(Number(e.target.value))}
                  >
                    <option value={0}>0 (No)</option>
                    <option value={1}>1 (Yes — Bypassed)</option>
                  </select>
                </div>
                <div>
                  <label className="kv-label" htmlFor="app-call">
                    Active Call Before Transfer
                  </label>
                  <select
                    id="app-call"
                    className="select"
                    style={{ width: "100%", marginTop: 4 }}
                    value={appCallBefore}
                    onChange={(e) => setAppCallBefore(Number(e.target.value))}
                  >
                    <option value={0}>0 (No)</option>
                    <option value={1}>1 (Yes — Social Engineering Indicator)</option>
                  </select>
                </div>
                <div>
                  <label className="kv-label" htmlFor="app-bal-pct">
                    Balance Depletion Ratio (0..1)
                  </label>
                  <input
                    id="app-bal-pct"
                    type="number"
                    step="0.01"
                    min={0}
                    max={1}
                    className="input"
                    style={{ width: "100%", marginTop: 4 }}
                    value={appBalancePct}
                    onChange={(e) => setAppBalancePct(Number(e.target.value))}
                  />
                </div>
              </div>

              <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5 }}>
                <input
                  type="checkbox"
                  checked={appRecord}
                  onChange={(e) => setAppRecord(e.target.checked)}
                />
                Persist evaluation event &amp; triggered alert to isolated SOC SQLite store
              </label>

              <button type="submit" className="btn btn-primary" disabled={appBusy}>
                <Play size={14} /> {appBusy ? "Scoring..." : "Run Live APP Scoring"}
              </button>
            </div>
          </form>

          <div className="card">
            <div className="card-header">
              <h2 className="card-title">APP Inference Result &amp; Risk Drivers</h2>
              <ModelBadge modelId="APP" />
            </div>

            {!appResult ? (
              <div className="empty-state">Submit a synthetic transaction to inspect live APP output.</div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                {appResult.error && <ErrorState message={appResult.error} />}
                <div className="kv-grid">
                  <div>
                    <div className="kv-label">Model Version</div>
                    <div className="kv-value mono">{appResult.model_version}</div>
                  </div>
                  <div>
                    <div className="kv-label">Fraud Score</div>
                    <div className="kv-value mono" style={{ fontSize: 18, fontWeight: 700 }}>
                      {formatScore(appResult.fraud_score)}
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Risk Classification &amp; Decision</div>
                    <div className="kv-value mono">
                      {appResult.risk_level || "—"} / {appResult.decision || "—"}
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Thresholds (Strict / Standard)</div>
                    <div className="kv-value mono">
                      {appResult.threshold_strict_01_fpr?.toFixed(6) ?? "—"} /{" "}
                      {appResult.threshold_standard_10_fpr?.toFixed(6) ?? "—"}
                    </div>
                  </div>
                  <div style={{ gridColumn: "1 / -1" }}>
                    <div className="kv-label">Provenance</div>
                    <div className="kv-value mono">{appResult.provenance}</div>
                  </div>
                </div>

                <InfoBanner kind="info">
                  <strong>Explainability Honesty ({appResult.explainability_status}):</strong>{" "}
                  {appResult.explainability_notice}
                </InfoBanner>

                <div>
                  <div className="kv-label">Rule-Based Behavioral Risk Drivers (NOT SHAP)</div>
                  <ul style={{ margin: "6px 0 0 18px", padding: 0, fontSize: 12.5 }}>
                    {appResult.risk_drivers.map((d, idx) => (
                      <li key={idx}>{d}</li>
                    ))}
                  </ul>
                </div>

                {appResult.recorded_event_id && (
                  <div style={{ fontSize: 12, color: "#9bb0cb" }} className="mono">
                    Persisted: event={appResult.recorded_event_id}
                    {appResult.recorded_alert_id ? ` | alert=${appResult.recorded_alert_id}` : " (cleared, no alert)"}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {tab === "NPA" && (
        <div className="split-workbench">
          <form className="card" onSubmit={(e) => void handleRunNpaDemo(e)}>
            <div className="card-header">
              <div>
                <h2 className="card-title">NPA Synthetic Credit-Risk Workbench</h2>
                <p className="card-sub">Follows the verified NPA contract using a strictly synthetic mock adapter.</p>
              </div>
              <DemoBadge demoMode />
            </div>

            <InfoBanner kind="demo">
              <strong>SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE.</strong> Does not access Home Credit
              records or load restricted reference artifacts.
            </InfoBanner>

            <div style={{ display: "flex", flexDirection: "column", gap: 12, marginTop: 12 }}>
              <div>
                <label className="kv-label" htmlFor="npa-preset">
                  Synthetic Applicant Preset
                </label>
                <select
                  id="npa-preset"
                  className="select"
                  style={{ width: "100%", marginTop: 4 }}
                  value={npaPresetKey}
                  onChange={(e) => applyNpaPreset(e.target.value)}
                >
                  {Object.entries(npaPresets).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="kv-grid">
                <div>
                  <label className="kv-label" htmlFor="npa-bank">
                    Simulated Bank
                  </label>
                  <select
                    id="npa-bank"
                    className="select"
                    style={{ width: "100%", marginTop: 4 }}
                    value={npaBank}
                    onChange={(e) => setNpaBank(e.target.value)}
                  >
                    <option value="client_1">client_1</option>
                    <option value="client_2">client_2</option>
                    <option value="client_3">client_3</option>
                  </select>
                </div>
                <div>
                  <label className="kv-label" htmlFor="npa-thr">
                    Operating Threshold
                  </label>
                  <select
                    id="npa-thr"
                    className="select"
                    style={{ width: "100%", marginTop: 4 }}
                    value={npaThreshold}
                    onChange={(e) => setNpaThreshold(Number(e.target.value))}
                  >
                    <option value={0.4}>0.40 (High Recall Band)</option>
                    <option value={0.5}>0.50 (Balanced Band)</option>
                    <option value={0.6}>0.60 (Strict Lower FPR Band)</option>
                  </select>
                </div>
                <div>
                  <label className="kv-label" htmlFor="npa-ext2">
                    Synthetic External Score 2
                  </label>
                  <input
                    id="npa-ext2"
                    type="number"
                    step="0.01"
                    min={0}
                    max={1}
                    className="input"
                    style={{ width: "100%", marginTop: 4 }}
                    value={npaExt2}
                    onChange={(e) => setNpaExt2(Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="kv-label" htmlFor="npa-ext3">
                    Synthetic External Score 3
                  </label>
                  <input
                    id="npa-ext3"
                    type="number"
                    step="0.01"
                    min={0}
                    max={1}
                    className="input"
                    style={{ width: "100%", marginTop: 4 }}
                    value={npaExt3}
                    onChange={(e) => setNpaExt3(Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="kv-label" htmlFor="npa-lti">
                    Loan-to-Income Ratio
                  </label>
                  <input
                    id="npa-lti"
                    type="number"
                    step="0.1"
                    min={0.1}
                    max={15}
                    className="input"
                    style={{ width: "100%", marginTop: 4 }}
                    value={npaLti}
                    onChange={(e) => setNpaLti(Number(e.target.value))}
                  />
                </div>
                <div>
                  <label className="kv-label" htmlFor="npa-debt">
                    Bureau Debt-to-Credit Ratio
                  </label>
                  <input
                    id="npa-debt"
                    type="number"
                    step="0.01"
                    min={0}
                    max={2}
                    className="input"
                    style={{ width: "100%", marginTop: 4 }}
                    value={npaDebtRatio}
                    onChange={(e) => setNpaDebtRatio(Number(e.target.value))}
                  />
                </div>
              </div>

              <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5 }}>
                <input
                  type="checkbox"
                  checked={npaRecord}
                  onChange={(e) => setNpaRecord(e.target.checked)}
                />
                Record synthetic NPA demonstration event in SOC demo SQLite
              </label>

              <button type="submit" className="btn btn-primary" disabled={npaBusy}>
                <Play size={14} /> {npaBusy ? "Running..." : "Run Synthetic NPA Demo"}
              </button>
            </div>
          </form>

          <div className="card">
            <div className="card-header">
              <h2 className="card-title">NPA Synthetic Demo Output</h2>
              <ModelBadge modelId="NPA" />
            </div>

            {!npaResult ? (
              <div className="empty-state">Run the synthetic NPA adapter to preview the NPA contract output.</div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <InfoBanner kind="demo">
                  <strong>{npaResult.banner}</strong>
                </InfoBanner>

                <div className="kv-grid">
                  <div>
                    <div className="kv-label">Synthetic Score</div>
                    <div className="kv-value mono" style={{ fontSize: 18, fontWeight: 700 }}>
                      {formatScore(npaResult.raw_score)}
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Operating Band / Prediction</div>
                    <div className="kv-value mono">
                      {npaResult.operating_band} (pred={npaResult.prediction})
                    </div>
                  </div>
                  <div>
                    <div className="kv-label">Calibrated</div>
                    <div className="kv-value mono">{String(npaResult.calibrated)}</div>
                  </div>
                  <div>
                    <div className="kv-label">Provenance</div>
                    <div className="kv-value mono">{npaResult.provenance}</div>
                  </div>
                </div>

                <div>
                  <div className="kv-label">Synthetic Demo Drivers (NOT SHAP)</div>
                  <ul style={{ margin: "6px 0 0 18px", padding: 0, fontSize: 12.5 }}>
                    {npaResult.synthetic_drivers.map((d, i) => (
                      <li key={i}>{d}</li>
                    ))}
                  </ul>
                </div>

                <div style={{ fontSize: 11.5, color: "#9bb0cb" }}>{npaResult.data_rights_notice}</div>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
};
