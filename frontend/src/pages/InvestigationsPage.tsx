import React, { useCallback, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Briefcase, MessageSquarePlus } from "lucide-react";
import { socApi } from "../api/socClient";
import type { AlertStatus, CaseDetailResponse, InvestigationCase } from "../types/soc";
import {
  ErrorState,
  InfoBanner,
  LoadingState,
  ModelBadge,
  SeverityBadge,
  StatusBadge,
  formatUtc,
} from "../components/Badges";

export const InvestigationsPage: React.FC = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedCaseId = searchParams.get("case");

  const [cases, setCases] = useState<InvestigationCase[]>([]);
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [detail, setDetail] = useState<CaseDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const [assignee, setAssignee] = useState("analyst_tier1");
  const [nextStatus, setNextStatus] = useState<AlertStatus>("INVESTIGATING");
  const [disposition, setDisposition] = useState("");
  const [reason, setReason] = useState("");
  const [noteText, setNoteText] = useState("");
  const [noteAuthor, setNoteAuthor] = useState("analyst_tier1");
  const [busy, setBusy] = useState(false);
  const [savedBanner, setSavedBanner] = useState<string | null>(null);

  const loadCases = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await socApi.listCases({ status: statusFilter, page: 1, page_size: 50 });
      setCases(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load investigation cases.");
    } finally {
      setLoading(false);
    }
  }, [statusFilter]);

  useEffect(() => {
    void loadCases();
  }, [loadCases]);

  const loadCaseDetail = useCallback(async (caseId: string) => {
    setDetailLoading(true);
    setSavedBanner(null);
    try {
      const res = await socApi.getCaseDetail(caseId);
      setDetail(res);
      setAssignee(res.case.assigned_to || "analyst_tier1");
      setNextStatus(res.case.status);
      setDisposition(res.case.disposition || "");
      setReason("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load case detail.");
    } finally {
      setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    if (selectedCaseId) {
      void loadCaseDetail(selectedCaseId);
    } else if (cases.length > 0 && !selectedCaseId) {
      setSearchParams({ case: cases[0].case_id }, { replace: true });
    }
  }, [selectedCaseId, cases, loadCaseDetail, setSearchParams]);

  const handleUpdateCase = async (overrideStatus?: AlertStatus, overrideDisposition?: string) => {
    if (!detail) return;
    setBusy(true);
    setSavedBanner(null);
    setError(null);
    try {
      const st = overrideStatus || nextStatus;
      const disp = overrideDisposition !== undefined ? overrideDisposition : disposition;
      await socApi.updateCase(detail.case.case_id, {
        status: st,
        assigned_to: assignee,
        disposition: disp || undefined,
        reason: reason || `Case updated to ${st}`,
        changed_by: assignee || "soc_analyst",
      });
      setSavedBanner(`Persisted case ${detail.case.case_id} status=${st} in SQLite.`);
      await Promise.all([loadCases(), loadCaseDetail(detail.case.case_id)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update case.");
    } finally {
      setBusy(false);
    }
  };

  const handleAddNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!detail || !noteText.trim()) return;
    setBusy(true);
    setSavedBanner(null);
    setError(null);
    try {
      await socApi.addCaseNote(detail.case.case_id, {
        author: noteAuthor || "soc_analyst",
        content: noteText.trim(),
      });
      setNoteText("");
      setSavedBanner("Analyst note persisted to SQLite.");
      await loadCaseDetail(detail.case.case_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to add note.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <div className="filter-bar">
        <select
          aria-label="Filter Cases by Status"
          className="select"
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
        >
          <option value="ALL">All Case Statuses</option>
          <option value="INVESTIGATING">INVESTIGATING</option>
          <option value="ESCALATED">ESCALATED</option>
          <option value="RESOLVED">RESOLVED</option>
          <option value="FALSE_POSITIVE">FALSE_POSITIVE</option>
        </select>
        <span style={{ fontSize: 12, color: "#9bb0cb" }}>
          All investigation mutations, analyst notes, and status transitions persist to{" "}
          <code className="mono">safari_soc_demo.db</code>.
        </span>
      </div>

      {error && <ErrorState message={error} onRetry={() => void loadCases()} />}

      <div className="split-workbench">
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Cases ({cases.length})</h2>
          </div>

          {loading ? (
            <LoadingState />
          ) : cases.length === 0 ? (
            <div className="empty-state">
              No investigation cases yet. Open any alert in Alert Center and click &ldquo;Begin Investigation&rdquo;.
            </div>
          ) : (
            <div className="table-wrap">
              <table className="soc-table">
                <thead>
                  <tr>
                    <th>Case ID</th>
                    <th>Incident / Alert</th>
                    <th>Severity</th>
                    <th>Alerts</th>
                    <th>Status</th>
                    <th>Assigned To</th>
                    <th>Notes</th>
                    <th>Updated</th>
                  </tr>
                </thead>
                <tbody>
                  {cases.map((c) => (
                    <tr
                      key={c.case_id}
                      className={selectedCaseId === c.case_id ? "selected-row" : ""}
                      style={{ cursor: "pointer" }}
                      onClick={() => setSearchParams({ case: c.case_id })}
                    >
                      <td className="mono">{c.case_id}</td>
                      <td>
                        <div className="mono" style={{ fontSize: 12 }}>{c.incident_id || c.alert_id}</div>
                        <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>{c.alert_id}</div>
                      </td>
                      <td>{c.severity ? <SeverityBadge severity={c.severity} /> : <span className="mono">—</span>}</td>
                      <td className="mono">{c.related_alert_count ?? 1}</td>
                      <td>
                        <StatusBadge status={c.status} />
                      </td>
                      <td className="mono">{c.assigned_to || "Unassigned"}</td>
                      <td className="mono">{c.notes.length}</td>
                      <td className="mono">{formatUtc(c.updated_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Case Investigation Workbench</h2>
            {detail && <StatusBadge status={detail.case.status} />}
          </div>

          {!selectedCaseId ? (
            <div className="empty-state">
              <Briefcase size={20} style={{ marginBottom: 6 }} />
              <div>Select a case to manage disposition, notes, and audit history.</div>
            </div>
          ) : detailLoading || !detail ? (
            <LoadingState label="Loading case..." />
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              {savedBanner && <InfoBanner kind="ok">{savedBanner}</InfoBanner>}

              <div className="kv-grid">
                <div>
                  <div className="kv-label">Case ID</div>
                  <div className="kv-value mono">{detail.case.case_id}</div>
                </div>
                <div>
                  <div className="kv-label">Linked Alert</div>
                  <div className="kv-value mono">
                    {detail.case.alert_id}{" "}
                    {detail.alert && (
                      <>
                        <ModelBadge modelId={detail.alert.source_model} />{" "}
                        <SeverityBadge severity={detail.alert.severity} />
                      </>
                    )}
                  </div>
                </div>
                <div>
                  <div className="kv-label">Created</div>
                  <div className="kv-value mono">{formatUtc(detail.case.created_at)}</div>
                </div>
                <div>
                  <div className="kv-label">Disposition</div>
                  <div className="kv-value mono">{detail.case.disposition || "Pending"}</div>
                </div>
                {detail.case.incident_id && (
                  <div>
                    <div className="kv-label">Associated Incident</div>
                    <div className="kv-value mono">
                      {detail.case.incident_id} ({detail.case.related_alert_count ?? 1} related alert(s))
                    </div>
                  </div>
                )}
              </div>

              {detail.related_alerts && detail.related_alerts.length > 0 && (
                <details className="advanced-details" open={detail.related_alerts.length > 1}>
                  <summary>
                    Related Alerts &amp; Transactions ({detail.related_alerts.length})
                  </summary>
                  <div className="table-wrap" style={{ marginTop: 8 }}>
                    <table className="soc-table">
                      <thead>
                        <tr>
                          <th>Alert ID</th>
                          <th>Event ID</th>
                          <th>Bank</th>
                          <th>Severity</th>
                          <th>Timestamp</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.related_alerts.map((ra) => (
                          <tr key={ra.alert_id}>
                            <td className="mono">{ra.alert_id}</td>
                            <td className="mono">{ra.event_id}</td>
                            <td className="mono">{ra.bank_id || "GLOBAL"}</td>
                            <td><SeverityBadge severity={ra.severity} /></td>
                            <td className="mono">{formatUtc(ra.timestamp)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}

              <div className="card" style={{ background: "#0b1220" }}>
                <div className="kv-label" style={{ marginBottom: 8 }}>
                  Update Case Assignment &amp; Lifecycle
                </div>
                <div className="kv-grid" style={{ marginBottom: 10 }}>
                  <div>
                    <label className="kv-label" htmlFor="case-assignee">
                      Assigned Analyst ID
                    </label>
                    <input
                      id="case-assignee"
                      className="input"
                      style={{ width: "100%", marginTop: 4 }}
                      value={assignee}
                      onChange={(e) => setAssignee(e.target.value)}
                    />
                  </div>
                  <div>
                    <label className="kv-label" htmlFor="case-status">
                      Case Status
                    </label>
                    <select
                      id="case-status"
                      className="select"
                      style={{ width: "100%", marginTop: 4 }}
                      value={nextStatus}
                      onChange={(e) => setNextStatus(e.target.value as AlertStatus)}
                    >
                      <option value="NEW">NEW</option>
                      <option value="INVESTIGATING">INVESTIGATING</option>
                      <option value="ESCALATED">ESCALATED</option>
                      <option value="RESOLVED">RESOLVED</option>
                      <option value="FALSE_POSITIVE">FALSE_POSITIVE</option>
                    </select>
                  </div>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 8, marginBottom: 10 }}>
                  <input
                    aria-label="Disposition"
                    className="input"
                    placeholder="Disposition (e.g. CONFIRMED_SCAM_BLOCKED, CUSTOMER_VERIFIED_LEGITIMATE)"
                    value={disposition}
                    onChange={(e) => setDisposition(e.target.value)}
                  />
                  <input
                    aria-label="Transition Reason"
                    className="input"
                    placeholder="Reason for status change (recorded in immutable audit history)"
                    value={reason}
                    onChange={(e) => setReason(e.target.value)}
                  />
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                  <button
                    className="btn btn-primary btn-sm"
                    disabled={busy}
                    onClick={() => void handleUpdateCase()}
                  >
                    Save Changes
                  </button>
                  <button
                    className="btn btn-danger btn-sm"
                    disabled={busy}
                    onClick={() => void handleUpdateCase("ESCALATED", "ESCALATED_TIER2_FRAUD_OPS")}
                  >
                    Escalate Case
                  </button>
                  <button
                    className="btn btn-sm"
                    disabled={busy}
                    onClick={() => void handleUpdateCase("RESOLVED", "RESOLVED_ACTION_TAKEN")}
                  >
                    Resolve Case
                  </button>
                  <button
                    className="btn btn-sm"
                    disabled={busy}
                    onClick={() => void handleUpdateCase("FALSE_POSITIVE", "FALSE_POSITIVE_VERIFIED")}
                  >
                    Mark False Positive
                  </button>
                </div>
              </div>

              <form onSubmit={(e) => void handleAddNote(e)} className="card" style={{ background: "#0b1220" }}>
                <div className="kv-label" style={{ marginBottom: 6 }}>
                  <MessageSquarePlus size={13} style={{ verticalAlign: "middle", marginRight: 5 }} />
                  Add Investigation Note (Safely Plain-Text Rendered)
                </div>
                <input
                  aria-label="Note Author"
                  className="input"
                  style={{ width: "100%", marginBottom: 8 }}
                  value={noteAuthor}
                  onChange={(e) => setNoteAuthor(e.target.value)}
                  placeholder="Analyst identifier"
                />
                <textarea
                  aria-label="Investigation Note Content"
                  className="textarea"
                  placeholder="Document synthetic verification findings, customer callback outcome, or escalation notes..."
                  value={noteText}
                  onChange={(e) => setNoteText(e.target.value)}
                />
                <div style={{ marginTop: 8 }}>
                  <button type="submit" className="btn btn-primary btn-sm" disabled={busy || !noteText.trim()}>
                    Persist Note
                  </button>
                </div>
              </form>

              <div>
                <div className="kv-label" style={{ marginBottom: 6 }}>
                  Persisted Analyst Notes ({detail.case.notes.length})
                </div>
                {detail.case.notes.length === 0 ? (
                  <div style={{ fontSize: 12, color: "#6c82a1" }}>No notes recorded yet.</div>
                ) : (
                  <div className="timeline-list">
                    {detail.case.notes.map((n) => (
                      <div key={n.note_id} className="timeline-item">
                        <div className="mono" style={{ fontSize: 11, color: "#9bb0cb" }}>
                          {formatUtc(n.created_at)} · {n.author}
                        </div>
                        <div style={{ whiteSpace: "pre-wrap" }}>{n.content}</div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <div className="kv-label" style={{ marginBottom: 6 }}>
                  Status-Change Audit History ({detail.case.status_history.length})
                </div>
                <div className="timeline-list">
                  {detail.case.status_history.map((h) => (
                    <div key={h.history_id} className="timeline-item">
                      <div className="mono" style={{ fontSize: 11, color: "#9bb0cb" }}>
                        {formatUtc(h.changed_at)} · {h.changed_by}
                      </div>
                      <div>
                        <strong>
                          {h.from_status || "OPENED"} &rarr; {h.to_status}
                        </strong>
                        {h.reason ? ` — ${h.reason}` : ""}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </>
  );
};
