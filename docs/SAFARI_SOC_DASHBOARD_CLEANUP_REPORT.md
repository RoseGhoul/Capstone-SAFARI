# SAFARI — Post-Phase 7: SOC Dashboard Cleanup, Alert Deduplication & UI/UX Refactor Report

**Project:** SAFARI — Statement Analytics Framework for Anomaly-driven Risk and Illicit-activity Detection  
**Date:** 2026-11-21  
**Scope:** Isolated SOC demo database cleanup, ATO/Mule removal from active operations, backend alert idempotency, incident grouping, navigation consolidation, and UI/UX polish (zero model retraining or sealed artifact changes).

---

## A. Before / After Audit

### 1. Original Navigation Structure (14 Pages Across Two Disconnected Groups)
- **Before:** 9 pages under *SAFARI Research Pipeline* (`/`, `/routing`, `/research-inference`, `/bank-simulation`, `/verification`, `/federated-learning`, `/evaluation`, `/governance`, `/research-demo`) + 5 pages under *SOC Operations (Demo)* (`/alerts`, `/investigations`, `/models`, `/workbench`, `/demo`), plus 3 large persistent topbar pills.
- **After:** Concise **9-item primary navigation** (`Overview`, `Alert Center`, `Investigations`, `Intelligent Routing`, `Model Inference`, `Bank Simulation`, `Federated Learning`, `Evaluation & Governance`, `Research Demo`) + collapsible **Advanced Tools** (`Model Monitoring`, `APP / NPA Workbench`, `Demo Controls`) + compact single-indicator header (`SAFARI — Banking Risk Monitoring` + `Backend Healthy`). All legacy URLs (`/verification`, `/evaluation`, `/governance`, `/models`, `/workbench`, `/demo`) remain functional via tab-aware compatibility routes.

### 2. Original Active Model List vs. Cleaned Operational Scope
- **Before:** `ATO` and `MULE` (`OFFLINE_ARTIFACT_ONLY` / `NOT_INTEGRATED`) appeared as active SOC demo scenarios, Alert Center rows, Overview filter options, distribution charts, and Workbench tabs.
- **After:**
  - **Active / Available Models:** `APP_B_v1` (live local), `AGENTDS_TXN_FRAUD_v1.0.0` (isolated research baseline), `AGENTDS_CREDIT_DEFAULT_v1.0.0` (isolated research baseline).
  - **Restricted / Reference Models:** `NPA_REF_LGBM_50` (reference + clearly labeled synthetic demo adapter) and unpromoted research FL candidates (`FL_FRAUD_W18_R05` rejected; `CREDIT_RETRO_R01` temporally non-deployable).
  - **Excluded from Active SOC Operations:** `ATO` and `MULE` removed from active Alert Center, Investigations, Overview KPIs/charts/filters, Workbench tabs, and default seeding/replay menus; documented only under collapsible *Future Work / Unintegrated Models* (Model Monitoring) and *Other unavailable models* (Routing Inspector).

### 3. Root-Cause Diagnosis of Repeated Alerts & Exact Before/After Table
Audit of `serving/soc_data/safari_soc_demo.db`, `serving/soc/database.py`, and `serving/soc/demo_generator.py` identified **four distinct backend causes**:
1. **No database-level deduplication constraint:** `soc_alerts` lacked a unique constraint on `(source_namespace, source_event_id, model_version, policy_id)`. Retried inserts unconditionally created duplicate alerts.
2. **Non-idempotent seeding:** `seed_demo_dataset()` minted random `uuid4()` IDs on every call; repeated `POST /api/v1/soc/demo/seed` with `reset_first=false` accumulated duplicate copies of all 20 events and 14 alerts.
3. **Unaggregated repeated synthetic scenarios:** Default seed scheduled repeated identical APP (`4×`), NPA (`3×`), ATO (`2×`), and Mule (`2×`) scenarios with verbatim reason strings and zero incident grouping (`incident_id`).
4. **Alert-only case uniqueness:** `soc_cases` enforced `UNIQUE(alert_id)` without incident-level linkage, allowing multiple cases to be opened for related alerts in the same incident.

| Metric (`serving/soc_data/safari_soc_demo.db`) | Before Cleanup (Pre-Migration Snapshot) | After Cleanup & Idempotent Seed |
|---|---:|---:|
| Total `soc_events` (active) | 20 | 16 (4 archived on migration; 16 on clean seed) |
| Active `ATO` alerts / events / cases | 2 / 2 / 0 | **0 / 0 / 0** |
| Active `MULE` alerts / events / cases | 2 / 2 / 0 | **0 / 0 / 0** |
| Exact same-`event_id` duplicate alert groups | 0 (last seed had `reset_first=true`) | **0** (enforced by SQLite unique partial index) |
| Active supported alerts (`APP` / `NPA` / `SYSTEM`) | 10 (`6` / `3` / `1`) | **10** (`6` / `3` / `1`) |
| Grouped incidents (`GET /api/v1/soc/incidents`) | Not implemented (14 flat rows) | **9** grouped incidents (all 10 underlying alerts preserved) |
| Active investigation cases (`soc_cases`) | 4 (all APP; 5 analyst notes; 28 status history rows) | **4** (all APP; 5 notes & history preserved) |
| Repeat `seed(reset_first=false, seed=42)` delta | +20 events, +14 alerts, +4 cases | **+0 events, +0 alerts, +0 cases** (`16` deduplicated) |

---

## B. Database Cleanup & Migration

- **Target Database (Strictly Isolated):** `serving/soc_data/safari_soc_demo.db`
- **Pre-Cleanup SHA-256:** `6b895d296b811d5beaa07e3278efb9dafaf85280a716d2d31d24de18f46b5129`
- **Timestamped Backup Created:** `serving/soc_data/backups/safari_soc_demo_backup_20261121T130059Z.db` (SHA-256 `6b895d296b811d5beaa07e3278efb9dafaf85280a716d2d31d24de18f46b5129`)
- **Migration Script:** `scripts/cleanup_soc_demo_data.py` supporting `--dry-run`, `--apply`, and `--verify` with safety path guards blocking execution against `research_data/`, `models/`, `app_fl/`, `npa_fl/`, or privacy ledgers.
- **Dry-Run Results:** Identified `2` active ATO alerts, `2` active Mule alerts, `4` ATO/Mule events, `0` ATO/Mule cases, `0` exact same-event duplicates, and `10` supported alerts (`APP: 6`, `NPA: 3`, `SYSTEM: 1`) with `PRAGMA integrity_check = ok` and `foreign_key_check = []`.
- **Applied Cleanup Results (Transactional):**
  - Added additive columns (`archived`, `archive_reason`, `source_namespace`, `source_event_id`, `replay_run_id`, `model_version`, `dedup_key`, `incident_id`, `incident_key`, `verification_state`) and unique partial index `idx_soc_alerts_dedup_unique`.
  - Archived `2` ATO alerts, `2` Mule alerts, and `4` ATO/Mule events (`archived = 1`) while preserving all audit/history rows and foreign-key integrity.
  - Backfilled `dedup_key`, `incident_id`, `incident_key`, and `verification_state` across all `10` active supported alerts.
- **Post-Cleanup Verification (`--verify`):** `verified: true`, `issues: []`, `PRAGMA integrity_check: ["ok"]`, `foreign_key_errors: []`, `active_ato_alerts: 0`, `active_mule_alerts: 0`, `active_ato_mule_cases: 0`, idempotent on repeat `--apply`.

---

## C. Alert Engineering: Idempotency, Incident Grouping & Case Reuse

### 1. Backend Idempotency & Uniqueness Constraint
- **Logical Identity:** `dedup_key = sha256(f"{source_namespace}|{source_event_id}|{model_version}|{policy_id}")[:32]` (never based on human-readable description).
- **Database Enforcement:**
  ```sql
  CREATE UNIQUE INDEX IF NOT EXISTS idx_soc_alerts_dedup_unique
  ON soc_alerts(dedup_key)
  WHERE archived = 0 AND dedup_key IS NOT NULL;
  ```
- **Atomic Retry & Concurrency Handling:** `SOCDatabase.insert_alert_idempotent()` checks `dedup_key` inside the lock/transaction and catches `sqlite3.IntegrityError` to return the canonical existing `SOCAlert` without creating duplicate alerts or history entries. Verified under 6-worker / 12-request concurrent stress test (`1` unique alert returned).
- **Replay & Seed Provenance:**
  - Deterministic seeding assigns `source_event_id = f"seed_{seed}_slot_{idx:02d}"` under `seed_namespace`. Re-running `POST /api/v1/soc/demo/seed` with `reset_first=false` inserts `0` duplicate events/alerts/cases (`deduplicated_skipped: 16`).
  - Manual replays assign explicit `replay_run_id` so intentional new runs create distinct traceable events while retrying the same `replay_run_id` returns the original alert (`deduplicated: true`).
  - Legacy requests for `ato_session_anomaly` or `mule_network_cluster` fail closed with `HTTP 400`.

### 2. Defensible Incident Grouping & Investigation Reuse
- **Incident Key:** `f"{bank_id or 'GLOBAL'}|{customer_key}|{source_model}|{policy_id}|{utc_day_bucket}"` → `INC-<sha256[:8]>`. Groups related alerts for the same bank, customer/account scope, model, and risk rule within a 24-hour window without ever collapsing unrelated customers or deleting underlying alerts.
- **Endpoints Added:** `GET /api/v1/soc/incidents` (server-side paginated grouped incidents) and `GET /api/v1/soc/incidents/{incident_id}`.
- **Case Reuse:** `SOCDatabase.create_case()` checks both `alert_id` and `incident_id`; opening a case on a second alert in the same incident returns the existing primary `CASE-*` record without creating a duplicate case.

### 3. Real Verified API Response Excerpt (`GET /api/v1/soc/incidents`)
```json
{
  "incident_id": "INC-7ADF14C4",
  "source_model": "APP",
  "bank_id": "client_1",
  "highest_severity": "CRITICAL",
  "occurrence_count": 1,
  "status": "INVESTIGATING",
  "case_id": "CASE-54D68C51",
  "alert_ids": ["ALT-50B35D74"]
}
```

---

## D. UI / UX Changes

- **Consolidated Navigation (`Layout.tsx`, `App.tsx`):** 9 primary sidebar routes + collapsible *Advanced Tools* + compact header (`SAFARI — Banking Risk Monitoring` + single `Backend Healthy` badge). Legacy routes `/verification`, `/evaluation`, `/governance`, `/models`, `/workbench`, `/demo` remain 100% functional.
- **Redesigned Overview (`OverviewPage.tsx`):** 4 data-source-scoped KPI cards (SOC Demo events, SOC Demo open actionable alerts, AgentDS pending verifications, active operational models), Top 5 unique recent alerts (ATO/Mule excluded), 1 single trend chart (*Model-Flagged Events Over Time*), compact Active Model Status table, and compact Research & Governance Summary with links.
- **Redesigned Alert Center (`AlertCenterPage.tsx`):** 4 backend KPIs, clean filter bar (Search, Model [no ATO/Mule], Bank, Severity, Status, Time Range, Reset Filters), Grouped Incidents (default) / Underlying Alerts toggle, server-side pagination, and structured Detail Drawer with `MODEL-FLAGGED` / `AWAITING VERIFICATION` / `VERIFIED NEGATIVE` badges, expandable Related Incident Alerts, and idempotent investigation case button.
- **Updated Investigations (`InvestigationsPage.tsx`):** Shows Incident ID, Severity, Related Alert Count, and expandable Related Alerts & Transactions table while preserving `NEW/INVESTIGATING/ESCALATED/RESOLVED/FALSE_POSITIVE` transitions, analyst notes, and status history.
- **Consolidated Tabs:** `BankSimulationPage.tsx` now hosts 4 tabs (*Bank Overview*, *Simulation Timeline*, *Verification & Feedback*, *Prediction Ledger*). New `EvaluationGovernancePage.tsx` unifies *Performance*, *Calibration*, *Promotion Decisions*, and *Audit History*.
- **Simplified Technical Screens:**
  - `RoutingInspectorPage.tsx`: Default summary + collapsible *Advanced Details* (7 gates, SHAP/Gain, enrichment) + collapsible *Other unavailable models* (ATO/Mule).
  - `ResearchInferencePage.tsx`: Clean `RAW LIGHTGBM SCORE` vs. `CALIBRATED PROBABILITY` cards + collapsible *Technical Details* with truncated SHA-256 chips.
  - `FederatedLearningPage.tsx`: Updated misleading wording to **`Protected test not accessed during FL training`**.
  - `WorkbenchPage.tsx`: Removed ATO and Mule tabs completely; kept APP (Live Local) + NPA (Synthetic Demo Adapter).
  - `ModelMonitoringPage.tsx`: Grouped into *Active & Available Models*, *Restricted / Reference Models*, and collapsible *Future Work / Unintegrated Models*.
- **Visual & Responsive Polish (`soc.css`):** Unified `1320px` content container, sticky table headers, `.hash-chip` truncation, and responsive breakpoints for `1440px`, `1280px`, `768px`, and `375px` (`@media max-width: 980px / 768px / 480px`).

---

## E. Research Artifact & Model Preservation (Verified SHA-256 Checksums)

Zero models were retrained, zero FL rounds were executed, and zero sealed Phase 3/4/5/6 or ATO/Mule artifacts were modified:

| Artifact | Verified SHA-256 |
|---|---|
| `models/research/agentds/AGENTDS_TXN_FRAUD_v1/model.txt` (Active Baseline) | `a1f478e08aa0002f25759822b494cc36fcc3b14db09a2c8897505522518d6f51` |
| `models/research/agentds/AGENTDS_CREDIT_DEFAULT_v1/model.txt` (Active Baseline) | `932a04a0eef3bab816d7ebdc805a0b2dea7dd95b13559faa2f0b959570271e47` |
| `models/research/agentds/fl_runs/FRAUD_W18_R05/candidate_model.txt` (Rejected) | `e085bae4cebe05777941e77dabba2db0534922e6292cd6579870831157b5e147` |
| `models/research/agentds/fl_runs/CREDIT_RETRO_R01/candidate_model.txt` (Non-Deployable) | `156c35da4e453449fe6fcaf9db6a7403428fa357de318117428a179be7bc173e` |
| `models/research/agentds/phase6/phase6_final_test_evaluation.json` (Sealed Lockbox) | `2fa59c8aa4af88d4754fdb4436b7d10085619f9a215d0d6069b7f913c74bcc0f` |
| `models/research/agentds/phase6/phase6_promotion_gate_report.json` | `21e75c55395d2cefe49d0763a4043e27b5349c9de856e7753d3d89e72675bdca` |
| `models/research/synsepa/compatibility_audit.json` | `2d3174d6786b6a6fd48768fcb33badcd9f7f37edaf55f6cd8db13ff2ebca9d95` |
| `serving/research_data/agentds_phase5/banks/client_1/feedback.db` | `d7ec083837ab3cc2c918508b6faaa161e672dd1b682f8830d96d8d82c810952b` |
| `models/research/agentds/research_serving_registry.json` | `8f9ed0e59c8da9f66a3c5c6917a6ac0bb1d6eb44773c6cfbf8e94d13ae9d477b` |
| `models/app/registry_index.json` | `fab6a0712795c4c01302f8b633773bac83fd6a0dfee943f4ffafbe29135ca0c9` |
| `New_ATO_Dataset/New_ATO_Dataset/trained_models_v2/xgboost_improved_fraud_model.json` | `2a74fb2cabd4f1aabf44a5204cfca85e0dc82bf2fff3cd255fcca162b86b01a8` |

---

## F. Testing & Known Remaining Limitations

| Verification Suite | Command / Method | Result |
|---|---|---|
| Production Build (`tsc -b && vite build`) | `npm --prefix frontend run build` | **PASS** (`0` TS errors, built in `6.42s`) |
| Frontend Vitest Suites | `npm --prefix frontend test` | **PASS — 19/19** across 4 suites (`routingInspector`: 2, `socDashboard`: 6, `phase7ResearchDashboard`: 7, `socCleanupRefactor`: 4) |
| Full Backend Regression Suite | `unittest` across all 10 suites (`test_r1_agentds_routing` … `test_phase7_dashboard_api`, `test_d1_soc_mvp`, `test_soc_cleanup_dedup_and_grouping`) | **PASS — 63/63** (`76.31s`) |
| Database Cleanup Script | `scripts/cleanup_soc_demo_data.py --dry-run / --apply / --verify` | **PASS** (`verified: true`, `0` issues, idempotent) |
| Live Browser Visual Inspection & Screenshots (`docs/soc_cleanup_screenshots/`) | Chrome DevTools MCP against `http://127.0.0.1:5173` | **NOT PERFORMED (BLOCKED BY LOCAL CHROME STATE)** — Chrome was not running with remote debugging enabled (`DevToolsActivePort ENOENT` at `C:\Users\Harsh\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`). Backend + Vite servers started cleanly (`8010` + `5173`), and all API/data workflows were verified in-process, but visual browser screenshots under `docs/soc_cleanup_screenshots/` remain pending until Chrome remote debugging is open. |
