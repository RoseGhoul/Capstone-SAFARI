import React, { useCallback, useEffect, useRef, useState } from "react";
import { Play, RotateCcw, Sparkles, Square } from "lucide-react";
import { socApi } from "../api/socClient";
import type { DemoScenario } from "../types/soc";
import { ErrorState, InfoBanner, LoadingState, ModelBadge, formatUtc } from "../components/Badges";

export const DemoControlsPage: React.FC = () => {
  const [scenarios, setScenarios] = useState<DemoScenario[]>([]);
  const [history, setHistory] = useState<Array<Record<string, any>>>([]);
  const [selectedScenario, setSelectedScenario] = useState("suspicious_app_transfer");
  const [selectedBank, setSelectedBank] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [playbackActive, setPlaybackActive] = useState(false);
  const [playbackProgress, setPlaybackProgress] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [lastOutput, setLastOutput] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const stopPlaybackRef = useRef(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [scRes, histRes] = await Promise.all([socApi.listDemoScenarios(), socApi.getDemoHistory()]);
      setScenarios(scRes.scenarios);
      setHistory(histRes.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load demo controls.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
    return () => {
      stopPlaybackRef.current = true;
    };
  }, [loadData]);

  const handleSeed = async () => {
    setBusy(true);
    setError(null);
    setStatusMessage(null);
    try {
      const res = await socApi.seedDemo(true, 42);
      setLastOutput(res);
      setStatusMessage(
        `Seeded ${res.events_created} synthetic events, ${res.alerts_created} alerts, and ${res.cases_created} cases.`
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Seed operation failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleReplay = async (scenarioKey?: string) => {
    const key = scenarioKey || selectedScenario;
    setBusy(true);
    setError(null);
    setStatusMessage(null);
    try {
      const res = await socApi.replayScenario(key, selectedBank || undefined);
      setLastOutput(res);
      setStatusMessage(`Replayed synthetic scenario '${key}' (event ${res.event?.event_id}).`);
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Scenario replay failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleBoundedPlayback = async () => {
    if (playbackActive || scenarios.length === 0) return;
    stopPlaybackRef.current = false;
    setPlaybackActive(true);
    setError(null);
    try {
      for (let i = 0; i < scenarios.length; i++) {
        if (stopPlaybackRef.current) break;
        const sc = scenarios[i];
        setPlaybackProgress(`Simulated playback (${i + 1}/${scenarios.length}): ${sc.title}`);
        const res = await socApi.replayScenario(sc.scenario_key);
        setLastOutput(res);
        if (i < scenarios.length - 1 && !stopPlaybackRef.current) {
          await new Promise((r) => setTimeout(r, 900));
        }
      }
      setStatusMessage(
        stopPlaybackRef.current
          ? "Simulated playback stopped by analyst."
          : `Completed bounded simulated playback of all ${scenarios.length} synthetic scenarios.`
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Simulated playback encountered an error.");
    } finally {
      setPlaybackActive(false);
      setPlaybackProgress(null);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setError(null);
    setStatusMessage(null);
    try {
      const res = await socApi.resetDemo();
      setLastOutput(res);
      setStatusMessage(
        `Isolated SOC demo DB reset complete (${res.events_deleted} events, ${res.alerts_deleted} alerts removed).`
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Demo reset failed.");
    } finally {
      setBusy(false);
    }
  };

  if (loading) return <LoadingState label="Loading synthetic scenario catalog..." />;

  return (
    <>
      <InfoBanner kind="demo">
        <strong>Isolated Synthetic Demo Controls:</strong> Seed, replay, and reset actions operate strictly on{" "}
        <code className="mono">serving/soc_data/safari_soc_demo.db</code>. They never touch protected NPA
        privacy ledgers, Home Credit data, <code className="mono">PHASE_B_TEST</code>, or APP federated client
        feedback databases.
      </InfoBanner>

      {error && <ErrorState message={error} onRetry={() => void loadData()} />}
      {statusMessage && <InfoBanner kind="ok">{statusMessage}</InfoBanner>}
      {playbackProgress && <InfoBanner kind="info">{playbackProgress}</InfoBanner>}

      <div className="grid-2">
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="card-title">Quick Demo Actions</h2>
              <p className="card-sub">Reproducible seeding, bounded simulated playback &amp; isolated reset</p>
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
            <button className="btn btn-primary" disabled={busy || playbackActive} onClick={() => void handleSeed()}>
              <Sparkles size={14} /> Seed Full Synthetic Dataset
            </button>
            {!playbackActive ? (
              <button className="btn" disabled={busy} onClick={() => void handleBoundedPlayback()}>
                <Play size={14} /> Run Bounded Simulated Playback ({scenarios.length} Supported Scenarios)
              </button>
            ) : (
              <button
                className="btn btn-danger"
                onClick={() => {
                  stopPlaybackRef.current = true;
                }}
              >
                <Square size={14} /> Stop Simulated Playback
              </button>
            )}
            <button
              className="btn btn-danger"
              disabled={busy || playbackActive}
              onClick={() => void handleReset()}
            >
              <RotateCcw size={14} /> Reset SOC Demo Database
            </button>
          </div>

          <div className="card" style={{ background: "#0b1220" }}>
            <div className="kv-label" style={{ marginBottom: 8 }}>
              Replay Single Synthetic Scenario
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              <select
                aria-label="Select Demo Scenario"
                className="select"
                style={{ flex: "1 1 240px" }}
                value={selectedScenario}
                onChange={(e) => setSelectedScenario(e.target.value)}
              >
                {scenarios.map((sc) => (
                  <option key={sc.scenario_key} value={sc.scenario_key}>
                    {sc.title} ({sc.model_id})
                  </option>
                ))}
              </select>
              <select
                aria-label="Override Simulated Bank"
                className="select"
                value={selectedBank}
                onChange={(e) => setSelectedBank(e.target.value)}
              >
                <option value="">Default Bank</option>
                <option value="client_1">client_1</option>
                <option value="client_2">client_2</option>
                <option value="client_3">client_3</option>
              </select>
              <button
                className="btn btn-primary"
                disabled={busy || playbackActive}
                onClick={() => void handleReplay()}
              >
                <Play size={14} /> Replay
              </button>
            </div>
          </div>

          {lastOutput && (
            <div>
              <div className="kv-label" style={{ marginBottom: 4 }}>
                Last Action Response
              </div>
              <pre className="code-block" style={{ maxHeight: 240 }}>
                {JSON.stringify(lastOutput, null, 2)}
              </pre>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h2 className="card-title">{scenarios.length} Supported Synthetic Scenarios (ATO &amp; Mule Excluded)</h2>
          </div>
          <div className="table-wrap">
            <table className="soc-table">
              <thead>
                <tr>
                  <th>Scenario</th>
                  <th>Model</th>
                  <th>Severity</th>
                  <th>Run</th>
                </tr>
              </thead>
              <tbody>
                {scenarios.map((sc) => (
                  <tr key={sc.scenario_key}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{sc.title}</div>
                      <div style={{ fontSize: 11.5, color: "#9bb0cb" }}>{sc.description}</div>
                    </td>
                    <td>
                      <ModelBadge modelId={sc.model_id} />
                    </td>
                    <td className="mono">{sc.expected_severity}</td>
                    <td>
                      <button
                        className="btn btn-sm"
                        disabled={busy || playbackActive}
                        onClick={() => void handleReplay(sc.scenario_key)}
                      >
                        Run
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Recent Synthetic Demo Action History</h2>
        </div>
        {history.length === 0 ? (
          <div style={{ fontSize: 12, color: "#6c82a1" }}>No demo actions recorded yet.</div>
        ) : (
          <div className="timeline-list">
            {history.slice(0, 10).map((item) => (
              <div key={item.action_id} className="timeline-item">
                <div className="mono" style={{ fontSize: 11, color: "#9bb0cb" }}>
                  {formatUtc(item.created_at)} · {item.action_type}
                  {item.scenario_key ? ` · ${item.scenario_key}` : ""}
                </div>
                <div className="mono" style={{ fontSize: 11.5 }}>
                  {JSON.stringify(item.details)}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  );
};
