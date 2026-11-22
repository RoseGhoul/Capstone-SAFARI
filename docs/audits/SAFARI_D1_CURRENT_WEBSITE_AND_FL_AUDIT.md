# SAFARI — Stage D1-AUDIT: Complete Website State Extraction and Weekly Federated Learning Feasibility Assessment

**Audit Type**: Strictly Read-Only Systems Audit & Architecture Feasibility Assessment  
**Captured At**: `2026-11-20T12:26:00Z`  
**Companion Machine-Readable Snapshot**: `docs/audits/SAFARI_D1_CURRENT_UI_SNAPSHOT.json`  
**Visual Capture Status**: `SCREENSHOT_NOT_CAPTURED` *(no Playwright/Selenium/headless Chromium available in sandbox; all UI facts are code-verified and backed by live in-process ASGI endpoint reads against an isolated read-only copy of the current SQLite DB)*  
**Final Verdict**: **`SAFARI D1 WEBSITE AUDIT COMPLETE — READY FOR FL INTEGRATION DESIGN`**

---

## 1. Executive Findings

1. **What Is Live vs. Synthetic Right Now**:
   - The React + Vite + TypeScript frontend (`frontend/src/`, 17 files, 7 pages) and FastAPI SOC router (`serving/soc/`, 5 files, 22 endpoints) are implemented, wired, and backed by an existing populated SQLite database (`serving/soc_data/safari_soc_demo.db`: **21 events**, **15 alerts**, **4 cases**, **5 notes**, **29 status history entries**, **2 analyst feedback records**).
   - **APP (`APP_B_v1`)** is genuinely live and runs real LightGBM inference on synthetic transactions (13 of 21 stored events came from `LIVE_APP_API`).
   - **NPA** uses a deterministic synthetic formula (`NPA_SYNTHETIC_DEMO_ADAPTER_v1`) in the SOC UI (3 stored events/alerts) because Kaggle *Home Credit Default Risk* data-reuse rights remain unresolved and Protected DP-FL Run 1 has NOT been executed.
   - **ATO** and **Mule** are **unintegrated offline artifacts**, yet the demo generator injects **2 ATO** and **2 Mule** `HIGH` preview alerts into `safari_soc_demo.db`, and Overview KPIs currently count them alongside real APP alerts — making unintegrated models look partially operational in aggregate charts.
2. **Critical APP Registry & Promotion Discovery (Better-Supported Candidates Exist)**:
   - Active deployed inference model is **`APP_B_v1`** (4 trees). `registry_index.json` lists `"active_fl_version": "APP_FL_v1"`.
   - **Live read-only audit finding**: Calling `APPModelRegistry.verify_model_for_promotion("APP_FL_v1")` **FAILS** (`Threshold mismatch: strict_01_fpr (0.998786) != calibrated_strict_01_fpr (0.99731573)`), and `APP_FL_v1`..`APP_FL_v10` are non-DP historical experiments (`dp_metadata=null`).
   - Conversely, **`APP_FL_v11`** (Round 1 Record-Level DP-FL, 4 trees, $\varepsilon=1.6937$, `val_roc_auc=0.997920`, `val_pr_auc=0.959090`) and **`APP_FL_v12`** (Round 2 Record-Level DP-FL, 4 trees, $\varepsilon=2.4843$, `val_roc_auc=0.997917`, `val_pr_auc=0.959090`) **PASS `verify_model_for_promotion()` 100%** (`verified=true`, `promotion_eligible=true`, `prediction_max_abs_diff=0.0`, `threshold_consistency=true`).
3. **Feedback-to-FL Disconnection**:
   - **Zero** feedback entered in the SOC dashboard currently reaches `app_fl/`. `InvestigationsPage.tsx` writes only to `serving/soc_data/safari_soc_demo.db` (and never even calls `socApi.submitFeedback` or legacy `POST /feedback`). Meanwhile, `app_fl/sites_data/client_{1,2,3}/feedback.db` holds historical seeded feedback (`131 / 130 / 130` rows, all confirmed rows already `used_in_fl_round=2`, `0` untrained confirmed rows).
   - **Hidden schema & temporal blockers**: `FeedbackDatabase.export_labelled_dataframe()` requires **all 39 APP features** in `features_json`, and `LocalDatasetBuilder.build_local_datasets()` drops any feedback row with `step > max_train_step` (`550`), whereas SOC events only persist a 4–6 field `payload_preview`.
4. **Weekly FL Readiness**:
   - Core FL math, Flower orchestration, validation gating, atomic registry promotion, and `APPFraudPredictor.check_and_refresh()` hot-reload ALREADY exist and are reusable — but there is **no scheduler**, **no SOC-to-bank feedback bridge**, **no isolated FL sandbox API**, and **no `Federated Learning Lab` UI page**.

---

## 2. Actual Observed Frontend State

**Evidence Basis**: Direct inspection of all 17 files in `frontend/src/` and live in-process ASGI reads of all `/api/v1/soc/*` endpoints against an isolated read-only copy of `serving/soc_data/safari_soc_demo.db` (persistent DB untouched; live browser not visually rendered due to absence of headless browser tooling).

- **Actual File Inventory (`frontend/src/`)**: `App.tsx`, `main.tsx`, `vite-env.d.ts`, `api/socClient.ts`, `types/soc.ts`, `styles/soc.css`, `components/Layout.tsx`, `components/Badges.tsx`, `pages/OverviewPage.tsx`, `pages/AlertCenterPage.tsx`, `pages/InvestigationsPage.tsx`, `pages/ModelMonitoringPage.tsx`, `pages/WorkbenchPage.tsx`, `pages/GovernancePage.tsx`, `pages/DemoControlsPage.tsx`, `test/setup.ts`, `test/socDashboard.test.tsx`.
- **Navigation Shell (`Layout.tsx`)**: Persistent dark left sidebar (`248px`) + sticky topbar (`58px`) with 7 routes (`/`, `/alerts`, `/investigations`, `/models`, `/workbench`, `/governance`, `/demo`).
- **Hardcoded Global Shell Badges (`Layout.tsx:62-75`)**: Sidebar footer and topbar currently **hardcode** `"APP Active: APP_B_v1"`, `"NPA: Synthetic Demo"`, `"ATO / Mule: Pending Integration"`, `"SYNTHETIC DEMO MODE (LOCALHOST ONLY)"`, and `"Admin Actions: Read-Only"` rather than reading the active APP version dynamically from `/api/v1/soc/models`.
- **Update Cadence**: **Manual refresh / user action only**. There is no WebSocket, Server-Sent Events (SSE), or automatic `setInterval` polling anywhere in `frontend/src/`.

---

## 3. Page-by-Page UI Inventory

### 3.1 Overview (`/` — `OverviewPage.tsx`)
- **Title / Layout**: "SOC Overview"; yellow synthetic-telemetry info banner, 5-control filter bar + Refresh & Seed buttons, 7-card KPI strip, 2-column primary charts, 3-column secondary charts, and Recent Alerts table.
- **KPIs (7)**: Total Analyzed Events, Generated Alerts, Open Alerts, High/Critical Alerts, Active Investigations, Resolved Cases, Model Availability — all computed live from `GET /api/v1/soc/overview` (SQLite + live model card status).
- **Charts (5 Recharts components)**: (1) Event & Alert Volume Over Time (`AreaChart`), (2) Severity Distribution (`BarChart`), (3) Events & Alerts by Model (`BarChart`), (4) Investigation Status (`BarChart` horizontal), (5) Simulated Bank Distribution (`BarChart`).
- **Table**: Recent Alerts (`Alert ID`, `Model`, `Timestamp`, `Severity`, `Score`, `Status`, `Origin`, `Action: Investigate`).
- **Interactive Controls**: Window (`all/1h/6h/24h/7d`), Model, Severity, Status, Simulated Bank dropdowns; `Refresh`, `Seed Synthetic Demo` (`POST /api/v1/soc/demo/seed`), `Open Full Alert Center`, `Investigate`.
- **States**: Loading (`LoadingState`), Error (`ErrorState` + Retry), Empty (`empty-state` + Seed button).
- **Persistence**: `Seed` persists into `safari_soc_demo.db`; filters are local React state driving backend queries.

### 3.2 Alert Center (`/alerts` — `AlertCenterPage.tsx`)
- **Title / Layout**: "Alert Center"; filter/search/sort bar above a 2-column split workbench (Alert Queue table left, Alert Investigation Details inspector right).
- **Table Columns**: `Alert ID`, `Model`, `Severity`, `Score`, `Status`, `Bank`, `Timestamp`, `Details (Inspect)`. Server-backed pagination (`page_size=10`).
- **Details Panel**: Alert ID, Source Event ID, Model & Version, Severity/Status badges, Model Score, Provenance, Triggering Policy (`policy_id`, `policy_label`, `reason`, `score_semantics`), Risk Drivers list with `explainability_status`, Event Timeline, and `<pre className="code-block">` raw JSON `payload_preview`.
- **Actions**: `Begin Investigation` (`POST /api/v1/soc/cases`), `Open Case` (navigates to `/investigations`), `Escalate`, `Mark False Positive`, `Resolve` (`PATCH /api/v1/soc/alerts/{alert_id}`). All persist to SQLite.

### 3.3 Investigations (`/investigations` — `InvestigationsPage.tsx`)
- **Title / Layout**: "Investigation Workbench"; status filter bar + 2-column split (Cases table left, Case Workbench right).
- **Table Columns**: `Case ID`, `Alert ID`, `Status`, `Assigned To`, `Notes` count, `Updated`.
- **Workbench Controls**: Editable `Assigned Analyst ID`, `Case Status` dropdown (`NEW`, `INVESTIGATING`, `ESCALATED`, `RESOLVED`, `FALSE_POSITIVE`), `Disposition`, `Transition Reason`; buttons: `Save Changes`, `Escalate Case`, `Resolve Case`, `Mark False Positive` (`PATCH /api/v1/soc/cases/{case_id}`); Note form (`Author`, `Content`, `Persist Note` -> `POST /api/v1/soc/cases/{case_id}/notes`); Persisted Notes list (plain-text React rendering, XSS-safe) and Status-Change Audit History list.
- **Key Gap**: `socApi.submitFeedback()` exists in `socClient.ts:144` but is **never called** by `InvestigationsPage.tsx` (nor is legacy `POST /feedback`).

### 3.4 Model Monitoring (`/models` — `ModelMonitoringPage.tsx`)
- **Title / Layout**: "Model Monitoring"; top info banner + `Refresh` button, 2×2 grid of model cards (`APP`, `NPA`, `ATO`, `MULE`) from `GET /api/v1/soc/models`.
- **Card Fields**: Model badge, name, domain, `integration_status` pill, Deployed Inference Version, Available FL Candidate (+ `DEPLOYED`/`NOT DEPLOYED` pill on APP), Serving Readiness, Last Recorded Inference, Provenance, FL Status, Endpoint, `metrics_scope_notice` banner, `data_rights_notice` (NPA), `availability_error` (ATO/Mule), and raw JSON `<pre className="code-block">` for `verified_historical_metrics`.
- **Interactive Controls**: `Refresh` only (strictly read-only).

### 3.5 Prediction Workbench (`/workbench` — `WorkbenchPage.tsx`)
- **Title / Layout**: "Prediction & Explainability Workbench"; 4 tabs (`APP`, `NPA`, `ATO`, `MULE`).
- **APP Tab**: Preset selector (`app_normal_retail`, `app_challenge_medium`, `app_coached_scam_critical`), 6 editable inputs (`bank_id`, `amount`, `cop_result`, `cop_override`, `call_before_transaction`, `transfer_percentage_of_balance` — remaining 33 features inherited from preset or predictor medians), `record_to_soc` checkbox, `Run Live APP Scoring` (`POST /api/v1/soc/workbench/app`). Output is formatted (NOT raw JSON): Model Version, Fraud Score, Risk Level/Decision, Thresholds, Provenance, explicit `RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP` banner, and bulleted drivers list.
- **NPA Tab**: Prominent `SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE` banner, preset selector (3 presets), 6 editable inputs (`bank_id`, `threshold`, `EXT_SOURCE_2`, `EXT_SOURCE_3`, `LOAN_TO_INCOME_RATIO`, `BUREAU_DEBT_TO_CREDIT_RATIO`), `record_to_soc` checkbox, `Run Synthetic NPA Demo` (`POST /api/v1/soc/workbench/npa-demo`). Output is formatted into key-value cards + synthetic driver bullets.
- **ATO & Mule Tabs**: Unavailable banners (`OFFLINE_ARTIFACT_ONLY / PENDING_INTEGRATION`) + raw JSON schema preview block explicitly flagged `preview_only_not_real_inference: true`.

### 3.6 Federated Learning & Governance (`/governance` — `GovernancePage.tsx`)
- **Title / Layout**: "Federated Learning & Governance"; read-only notice, 2-column APP vs. NPA cards, bottom Read-Only Governance Posture card (`GET /api/v1/soc/governance`).
- **Displayed Content**: APP `APP_B_v1` vs. `APP_FL_v1` (`CANDIDATE NOT DEPLOYED`) + raw JSON historical metrics; NPA 3 simulated banks, C2.3 non-private FL numbers, frozen DP contract (`dp_clip_grad=8.0`, `dp_clip_hess=35701/13004`, `0.85/0.15`), raw JSON projected Run 1 ε (`is_projection_only: true`, `actual_privacy_spent: 0.0`), dataset-rights error banner.
- **Actions**: None (100% read-only; cannot trigger FL or promote models).

### 3.7 Settings / Demo Controls (`/demo` — `DemoControlsPage.tsx`)
- **Title / Layout**: "Settings & Synthetic Demo Controls"; isolation banner, 2-column grid (Quick Demo Actions + Last Action raw JSON response left; 8-scenario catalog table with per-row `Run` buttons right), bottom Recent Demo Action History timeline.
- **Actions**: `Seed Full Synthetic Dataset` (`POST /api/v1/soc/demo/seed`), `Run Bounded Simulated Playback (8 Scenarios)` / `Stop` (sequential client-side loop of 8 `POST /api/v1/soc/demo/replay` calls at 900ms spacing — auto-terminates), `Replay` single scenario with optional bank override, `Reset SOC Demo Database` (`POST /api/v1/soc/demo/reset`).

---

## 4. Current Visible Numbers and Their Sources (Live Snapshot of `safari_soc_demo.db`)

Captured via read-only copy of `serving/soc_data/safari_soc_demo.db` (populated by user's `SEED` at `2026-11-20T12:12:34Z` + 1 `REPLAY` of `suspicious_app_transfer` at `12:12:53Z`):

| Metric / Breakdown | Current Live Value | Exact Origin |
|---|---|---|
| Total Analyzed Events | **21** (`13` `LIVE_APP_API`, `8` synthetic-only) | `soc_events` table |
| Total Generated Alerts | **15** (all `demo_mode=true`) | `soc_alerts` table |
| Open Alerts | **13** (`NEW=11`, `INVESTIGATING=1`, `ESCALATED=1`) | `soc_alerts` table |
| High / Critical Alerts | **12** (`CRITICAL=5`, `HIGH=7`; `MEDIUM=3`, `LOW=0`, `INFO=0`) | `soc_alerts` table |
| Active Investigations | **2** (`CASE-29394062` `INVESTIGATING`, `CASE-4EABCD94` `ESCALATED`) | `soc_cases` table |
| Resolved Cases | **2** (`CASE-7E7F93C3`, `CASE-9AE65309`, both `FALSE_POSITIVE`) | `soc_cases` table |
| Model Availability KPI | **1/4** (`Live=1` APP, `Demo=1` NPA, `Pending=2` ATO/Mule) | Live `APPFraudPredictor` + static NPA/ATO/Mule rules in `router.py` |
| Events / Alerts by Model | `APP`: **13 / 7** (`5 CRIT, 2 MED`); `NPA`: **3 / 3** (`3 HIGH`); `ATO`: **2 / 2** (`2 HIGH`); `MULE`: **2 / 2** (`2 HIGH`); `SYSTEM`: **1 / 1** (`1 MED`) | `soc_events` & `soc_alerts` |
| Time Series (`window=all`) | `2026-11-19`: **6** events; `2026-11-20`: **15** events | `soc_events.timestamp` grouped by `YYYY-MM-DD` |
| Simulated Bank Breakdown | `client_1`: **6 ev / 3 al**, `client_2`: **7 / 5**, `client_3`: **7 / 6**, `UNASSIGNED`: **1 / 1** | `soc_events.bank_id`, `soc_alerts.bank_id` |
| Workbench Live APP Sample (`app_coached_scam_critical`) | `model_version="APP_B_v1"`, `fraud_score=1.0`, `risk_level="CRITICAL_FRAUD"`, `decision="BLOCK_IMMEDIATE"`, 8 rule-based drivers | Live `APPFraudPredictor.predict()` |
| Workbench Synthetic NPA Sample (`npa_high_leverage_elevated`) | `model_version="NPA_SYNTHETIC_DEMO_ADAPTER_v1"`, `raw_score=0.8759`, `prediction=1`, `operating_band="HIGH_RISK_SYNTHETIC_DEMO"` | `score_synthetic_npa_demo()` deterministic logit |

---

## 5. API-to-UI Data Mapping & Correctness Concerns

| Page | Component | UI Field | API Endpoint | Backend Source | Classification | Current Value / Sample | Correctness Concern |
|---|---|---|---|---|---|---|---|
| All Pages | `Layout.tsx` | Topbar `APP Active: APP_B_v1` & Sidebar footer | *(None — hardcoded JSX)* | Static string in `Layout.tsx:62-75` | **Hardcoded** | `"APP Active: APP_B_v1"` | Would become stale if deployed APP version changes! Should bind to `/api/v1/soc/models`. |
| Overview | `OverviewPage.tsx` | Total Events / Alerts / High-Critical KPIs | `GET /api/v1/soc/overview` | `SOCDatabase.compute_overview()` | **Mixed Live-APP + Synthetic** | `21` events / `15` alerts / `12` High-Crit | **CONCERN**: Counts 4 unintegrated ATO/Mule preview events & 4 `HIGH` alerts inside operational KPIs. |
| Overview | `OverviewPage.tsx` | Event & Alert Volume Over Time | `GET /api/v1/soc/overview` | `soc_events` grouped by `YYYY-MM-DD` | **Synthetic** | Only 2 bars (`11-19`: 6, `11-20`: 15) | **CONCERN**: All 20 seeded events span only 19 hours, so `window=all` daily buckets collapse into 2 bars (looks sparse/unrealistic). |
| Overview / Alerts | `OverviewPage` / `AlertCenter` | ATO & Mule alerts (`ALT-3DC23C8E`, etc.) | `GET /api/v1/soc/alerts` | `demo_generator.py` (`ato_session_anomaly`, `mule_network_cluster`) | **Synthetic Hardcoded Preview** | `2` ATO + `2` MULE `HIGH` alerts (`score=null`) | **CONCERN**: Makes unintegrated ATO & Mule appear active in triage tables alongside live APP alerts. |
| Alert Center | `AlertCenterPage.tsx` | `Risk Drivers` | `GET /api/v1/soc/alerts/{id}` | `serving/predictor.py::identify_risk_drivers()` | **Real Rule-Based (NOT SHAP)** | 8 behavioral flags | Honestly labeled `RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP`; no genuine SHAP values yet. |
| Alert Center | `AlertCenterPage.tsx` | `Payload Preview` | `GET /api/v1/soc/alerts/{id}` | `soc_events.payload_preview_json` | **Synthetic (Raw JSON)** | 4–6 truncated fields | Rendered as raw `<pre>` JSON; also drops 33 of 39 APP features needed for FL feedback export! |
| Investigations | `InvestigationsPage.tsx` | Status / Notes / History | `PATCH /cases/{id}`, `POST /cases/{id}/notes` | `soc_cases`, `soc_case_notes`, `soc_status_history` | **Persisted SQLite (Isolated)** | 4 cases, 5 notes | **CONCERN**: Never writes verified ground truth to `app_fl/sites_data/{bank}/feedback.db`; disconnected from FL. |
| Model Monitoring | `ModelMonitoringPage.tsx` | APP deployed vs FL candidate | `GET /api/v1/soc/models` | `serving/predictor.py` + `models/app/registry_index.json` | **Real Runtime + Historical Metadata** | Deployed `APP_B_v1`; Candidate `APP_FL_v1` (`NOT DEPLOYED`) | **CONCERN**: Shows `APP_FL_v1` as candidate without surfacing that `APP_FL_v1` fails `verify_model_for_promotion()`, while `APP_FL_v11`/`v12` pass; renders metrics as raw `<pre>` JSON. |
| Model Monitoring | `ModelMonitoringPage.tsx` | NPA metrics & DP status | `GET /api/v1/soc/models` | Hardcoded verified historical constants in `router.py:249-265` | **Historical Constants** | `AUC 0.738877`, DP-FL `PENDING` | Honestly labeled historical/pending, though hardcoded in `router.py` rather than read from JSON summary. |
| Workbench | `WorkbenchPage.tsx` | APP Fraud Score & Drivers | `POST /api/v1/soc/workbench/app` | Live `APPFraudPredictor.predict()` (`APP_B_v1`) | **Real Model Inference on Synthetic Input** | `score=1.0`, `BLOCK_IMMEDIATE` | Formatted nicely (not raw JSON), but preset scam always saturates at `1.0000` and only exposes 6 of 39 inputs. |
| Workbench | `WorkbenchPage.tsx` | NPA Score & Drivers | `POST /api/v1/soc/workbench/npa-demo` | `score_synthetic_npa_demo()` | **Synthetic Mock Formula** | `raw_score=0.8759` | Properly badged `SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE`. |
| FL & Governance | `GovernancePage.tsx` | APP `APP_FL_v1` & NPA DP projections | `GET /api/v1/soc/governance` | `APP_FL_v1/metadata.json` + frozen NPA constants | **Historical + Projected** | `APP_FL_v1` metrics; NPA `eps=4.0` (`PROJECTION`, `spent=0.0`) | Raw JSON `<pre>` dumps reduce readability; no live FL trigger or `APP_FL_v11`/`v12` visibility. |
| Demo Controls | `DemoControlsPage.tsx` | Seed / Replay / Reset | `POST /api/v1/soc/demo/*` | `demo_generator.py` + `SOCDatabase` | **Synthetic (APP invokes live model)** | 20 seeded events (fixed presets) | Only 20 events, repeating 3 identical APP presets (`1.0000` / `0.0002` scores) -> feels repetitive/synthetic. |

---

## 6. Visual State & Screenshots (Part C)

**Status**: **`SCREENSHOT_NOT_CAPTURED`**

Verification confirmed that neither Playwright, Selenium, Pyppeteer, Chrome, Chromium, nor Edge CLI is installed/accessible inside this execution environment. No synthetic screenshot files or unverified visual claims were fabricated.

---

## 7. APP Deployment Status (Part D)

Verified read-only against `models/app/registry_index.json`, all 14 `models/app/*/metadata.json` files, `serving/predictor.py`, and `serving/main.py`:

1. **Currently Loaded Inference Model**: **`APP_B_v1`** (`models/app/baseline/APP_B_v1/`, 4 trees, 39 features, `promotion_status="deployed"`, `strict_01_fpr=0.998786`, `standard_10_fpr=0.001162`).
2. **Why `APP_B_v1` Remains Deployed**: `models/app/registry_index.json` has `"deployed_inference_version": "APP_B_v1"`. Promotion requires explicit human workflow (`validated -> approved -> deployed`); `AUTO_DEPLOY = False` in `app_fl/common/config.py`.
3. **Reload & Atomicity Mechanics**:
   - `serving/main.py:128` calls `predictor.check_and_refresh()` on **every** prediction request.
   - `serving/predictor.py:394-423` checks both `registry_index.json::deployed_inference_version` AND `metadata.json`'s `(st_mtime_ns, st_size)`.
   - `sync_with_registry()` (`L236-392`) acquires `self._lock`, validates `promotion_status == "deployed"`, calls `registry.verify_model_for_promotion(...)` for any non-baseline model, loads `model.txt` (native LightGBM Booster) or safe-unpickled `model.pkl`, builds an immutable `ModelSnapshot` (`L72-86`), and atomically swaps `self._snapshot`. On error, it calls `_clear_cache_unlocked()` (fail-closed).
   - **Editing `registry_index.json` alone is NOT sufficient**: the target version's `metadata.json` MUST ALSO have `promotion_status == "deployed"` AND pass `verify_model_for_promotion()` (else `sync_with_registry()` rejects it and fails closed).
   - `POST /registry/promote` (`serving/main.py:597`) and `POST /registry/rollback` (`serving/main.py:648`) perform atomic registry transitions and immediately invoke `pred.sync_with_registry(force_reload=True)`.

---

## 8. APP FL Candidate Status (Part D — Critical Audit Discovery)

All 14 registered versions in `models/app/` were audited read-only:

| Version | Round / Method | Trees | Val ROC-AUC | Val PR-AUC | Held-Out Test F1 @0.1% FPR (Calibrated) | DP Status | Live `verify_model_for_promotion()` Result |
|---|---|---:|---:|---:|---:|---|---|
| **`APP_B_v1`** *(Deployed)* | R0 Centralized Baseline | 4 | `0.996663` | `0.856680` | `0.9206` (fixed) | Non-DP Baseline | Protected Immutable Baseline |
| **`APP_FL_v1`** *(`active_fl_version`)* | R1 FedGBDT-Hybrid (Hessian) | 10 | `0.998221` | `0.961052` | `0.964539` | Non-DP (`null`) | **FAIL** — `strict_01_fpr (0.998786) != calibrated_strict_01_fpr (0.997316)` |
| `APP_FL_SAMP_v1` | R1 Sample-weighted ablation | 10 | `0.998222` | `0.961052` | `0.964539` | Non-DP (`null`) | **FAIL** — Same threshold mismatch |
| `APP_FL_v2`..`APP_FL_v10` | R2–R10 FedGBDT-Hybrid | 16–64 | `0.998188–0.998497` | `0.954720–0.956680` | `0.942752–0.964539` | Non-DP (`null`) | **FAIL** — Threshold mismatch (pre-Stage 2A schema) |
| **`APP_FL_v11`** | **R1 Record-Level DP-FL** | **4** | **`0.997920`** | **`0.959090`** | *(Gate-val verified; `pr_auc_delta=+3.0e-5`)* | **`RECORD_LEVEL_DP` ($\varepsilon=1.6937$, $\delta=10^{-5}$)** | **PASS (`verified=true`, `promotion_eligible=true`, `max_abs_diff=0.0`)** |
| **`APP_FL_v12`** | **R2 Record-Level DP-FL** | **4** | **`0.997917`** | **`0.959090`** | *(Gate-val verified)* | **`RECORD_LEVEL_DP` ($\varepsilon=2.4843$, $\delta=10^{-5}$)** | **PASS (`verified=true`, `promotion_eligible=true`, `max_abs_diff=0.0`)** |

**Key Takeaway**: All 14 artifacts share the exact 39-feature schema and have both `model.txt` and `model.pkl`. However, **`APP_FL_v1` cannot be promoted by `/registry/promote` without resolving its legacy Stage 2A threshold mismatch and non-DP status**, whereas **`APP_FL_v11` and `APP_FL_v12` are already verified promotion-eligible** under the current hardened registry & serving code (`serving/predictor.py:293`). No promotion was performed in this audit.

---

## 9. Current Feedback Workflow (Part E1 & E2)

| Intended Stage | Implemented? | Actual Code / File | Persistent State | Production vs. Test / Gap |
|---|---|---|---|---|
| 1. Prediction | **YES (APP)** | `serving/main.py` (`/predict`, `/api/v1/soc/workbench/app`), `serving/predictor.py` | `soc_events` (partial 4–6 field preview only!) | **GAP**: Full 39-feature vector is NOT persisted on `soc_events`. |
| 2. Analyst Investigation | **YES (SOC UI)** | `InvestigationsPage.tsx` -> `serving/soc/router.py` | `serving/soc_data/safari_soc_demo.db` (`soc_cases`, `soc_case_notes`) | Persists dispositions/notes in SOC DB only. |
| 3. Verified Ground Truth | **PARTIAL (Disconnected)** | `app_fl/common/schemas.py::HumanFeedbackSubmission` (`CONFIRMED_FRAUD`/`LEGITIMATE`/`UNCERTAIN` -> derives `TP/TN/FP/FN` & `training_label`) | Separate `soc_analyst_feedback` vs `app_fl` `reviewed_transactions` | **E1 GAP**: SOC `FALSE_POSITIVE` alert status is NOT linked to a verified ground-truth review schema (`GroundTruthLabel`), and `InvestigationsPage` never submits verified labels to FL. |
| 4. Bank-Local Feedback | **YES in `app_fl/`, DISCONNECTED from SOC** | `app_fl/client/feedback_loader.py::FeedbackDatabase` + `serving/main.py::POST /feedback` | `app_fl/sites_data/client_{1,2,3}/feedback.db` (`131/130/130` historical rows; `0` untrained confirmed) | **E2 GAP**: SOC cannot write to bank-local DBs; central SOC writing directly to client-local SQLite files on one host is acceptable **only** in local simulation (in real banking, each bank would ingest its own verified feedback locally via per-bank client endpoint). |
| 5. Weekly Federated Round | **MANUAL CLI ONLY** | `app_fl/orchestrator.py::APPFederatedOrchestrator`, `scripts/run_isolated_two_round_fl.py` | `app_fl/sites_data/client_*/models/round_*/` | **E3 GAP**: Fixed historical PaySim batch experiment (`step <= 550`), no scheduler, no API trigger, `LocalDatasetBuilder` drops rows missing any of 39 features or with `step > 550`. |
| 6. New Global Model & Validation | **YES (Reusable)** | `app_fl/server/strategy.py::LightGBMHybridFedStrategy`, `app_fl/server/validation.py::validate_candidate_global_model` | `models/app/federated/APP_FL_v*/` | Auto-registers validated candidates (`status="validated"`), never auto-deploys (`AUTO_DEPLOY=False`). |
| 7. Approved Deployment & Rollback | **YES (Backend API)** | `app_fl/server/model_registry.py` + `serving/main.py` (`/registry/promote`, `/registry/rollback`) + `serving/predictor.py::check_and_refresh()` | `models/app/registry_index.json` + `metadata.json` | Atomic & rollback-capable, intentionally disabled in SOC MVP UI. |

---

## 10. Current Weekly FL Readiness (Part E3 & E4)

- **Can current `app_fl/` run incremental weekly rounds out-of-the-box?** **NO — 4 concrete gaps block it**:
  1. **Zero Untrained Feedback in Client DBs**: All 121/120/120 confirmed rows in `client_{1,2,3}/feedback.db` already have `used_in_fl_round = 2`; the remaining 10 rows per bank are `UNCERTAIN` (`used_in_fl_round = 0`, permanently excluded).
  2. **Temporal Step Cutoff (`local_trainer.py:531-537`)**: `build_local_datasets()` enforces `df_fb[df_fb["step"] <= max_train_step]` where `max_train_step = df_base_val["step"].min() - 1` (`550`). Any live SOC feedback stamped with a real timestamp or `step > 550` would be silently filtered out unless mapped cleanly to an incremental training window with a disjoint frozen validation split.
  3. **39-Feature Completeness (`feedback_loader.py:244`)**: `export_labelled_dataframe()` skips any feedback row missing even 1 of the 39 `APP_MODEL_B_FEATURES`. Currently `soc_events` stores only 4–6 preview keys.
  4. **No Job Orchestrator / Scheduler**: No `APScheduler`, `Celery`, RQ, or background worker state machine exists (`apscheduler/celery/schedule/rq` are all uninstalled).

---

## 11. Existing Reusable Implementation

- `app_fl/client/feedback_loader.py` (`FeedbackDatabase`, `add_review`, `export_labelled_dataframe`, `mark_used_in_round`, `get_feedback_summary`)
- `app_fl/client/local_trainer.py` (`LocalDatasetBuilder`, `LocalLightGBMTrainer`, `refit_booster_leaves_newton`, record-level DP `refit_booster_leaves_dp_record_level`)
- `app_fl/client/app_fl_client.py` (`APPFlowerClient`) & `app_fl/server/flower_server.py` (`run_flower_federated_rounds`)
- `app_fl/server/strategy.py` (`LightGBMHybridFedStrategy`, `aggregate_boosters_hybrid`, `split_validation_tune_and_gate`)
- `app_fl/server/validation.py` (`calibrate_thresholds_on_val`, `validate_candidate_global_model`)
- `app_fl/server/model_registry.py` (`APPModelRegistry`, `promote_model`, `rollback_deployed_model`, `verify_model_for_promotion`)
- `scripts/run_isolated_two_round_fl.py` (proven blueprint for an isolated sandbox FL run that copies registries/feedback DBs into a temp/sandbox root without mutating production artifacts!)
- `serving/predictor.py` (`APPFraudPredictor`, atomic `ModelSnapshot`, `check_and_refresh()`)
- `serving/soc/database.py` & `serving/soc/router.py` (extensible SQLite + FastAPI SOC backbone)

---

## 12. Missing Components

1. **Full 39-Feature Vector Snapshot on APP SOC Events**: Store canonical sanitized 39-feature dict (zero PII, zero forbidden columns) in `soc_events.feature_vector_json` so verified feedback is immediately trainable.
2. **Verified Ground-Truth Bridge (SOC Investigation -> Bank-Local Sandbox Feedback DB)**: Explicit "Submit Verified Ground Truth" action in `InvestigationsPage` requiring `CONFIRMED_FRAUD` / `LEGITIMATE` / `UNCERTAIN` + bank client assignment (`client_1/2/3`), computing `TP/TN/FP/FN`, and writing to isolated per-bank feedback DBs (`serving/soc_data/fl_sandbox/sites/{bank_id}/feedback.db`).
3. **Operational Overview Separation**: Exclude unintegrated ATO/Mule preview events from primary operational KPIs (or place them behind an explicit "Include Unintegrated Model Previews" toggle defaulting to OFF).
4. **Realistic Time-Distributed Synthetic APP Stream**: Parameterized generator producing diverse risk distributions (`ALLOW`, `CHALLENGE`, `BLOCK`, `LOW/MEDIUM/HIGH/CRITICAL`) across a 7-day rolling window with full 39-feature vectors scored by the live sandbox/active APP model.
5. **Weekly FL Job State Machine & Scheduler**: Persisted `fl_jobs` table (`COLLECTING_FEEDBACK -> TRAINING_READY -> LOCAL_TRAINING -> AGGREGATING -> VALIDATING -> AWAITING_APPROVAL -> DEPLOYED | REJECTED | FAILED`), idempotent `week_id` lock, crash recovery, and Windows Task Scheduler / FastAPI lifespan `APScheduler` job runner.
6. **Isolated FL Sandbox Registry & Predictor**: Separate `serving/soc_data/fl_sandbox/models/` directory + dedicated sandbox `APPModelRegistry` & `APPFraudPredictor` instance so demo promotion, A/B re-scoring, and rollback **never touch** `models/app/registry_index.json`, `APP_B_v1`, or `APP_FL_v1`.
7. **`Federated Learning Lab` Frontend Page (`/fl-lab`)**: Dedicated live interactive page implementing Sections G1–G6.

---

## 13. Proposed Real-Time Inference / Weekly FL Architecture (Part F)

Strictly separates three planes:

1. **Plane 1 — Real-Time Inference & Verified Feedback Collection (Continuous)**:
   - Synthetic APP transactions (complete 39-feature vectors tagged with `bank_id` in `{client_1, client_2, client_3}`) are scored synchronously by the active `APPFraudPredictor` (immutable `ModelSnapshot`).
   - SOC persists `event_id`, `model_version`, `fraud_probability`, `prediction`, and sanitized `feature_vector_json` (no PII).
   - Analyst investigates alert -> explicitly confirms ground truth (`CONFIRMED_FRAUD`, `LEGITIMATE`, or `UNCERTAIN`) -> backend records `HumanFeedbackSubmission` into the corresponding bank's local feedback SQLite (`sites/{bank_id}/feedback.db`) with `used_in_fl_round = 0` (`UNCERTAIN` excluded from training).
2. **Plane 2 — Scheduled Weekly FL Training Job (Batch / Asynchronous Worker)**:
   - **Schedule**: Windows local dev via `scripts/run_weekly_app_fl.py` invoked by Windows Task Scheduler (e.g., Sunday `02:00 UTC`) or optional in-process `APScheduler` (`AsyncIOScheduler` with SQLite job-id lock); server deployment via Kubernetes `CronJob` / systemd timer / dedicated worker container.
   - **Cutoff & Eligibility**: Snapshot cutoff `T_cutoff = week_end_utc`. Only `review_status='REVIEWED'`, `ground_truth IN ('CONFIRMED_FRAUD','LEGITIMATE')`, `used_in_fl_round=0`, complete 39 features, and `reviewed_at <= T_cutoff` are eligible.
   - **Minimum Trigger**: $\ge 2$ of 3 banks (default 3) each having $\ge N_{\min}$ newly verified labels (e.g., $N_{\min}=20$ production / $N_{\min}=5$ accelerated sandbox) with at least 1 positive and 1 negative across local training data.
   - **Idempotency & Recovery**: Keyed by `week_key` (e.g., `2026-W47`). Job table records exact state transitions; if a worker crashes mid-round, `used_in_fl_round` is ONLY stamped **after** candidate registration succeeds; restarting resumes/re-runs cleanly without double-registering.
   - **Bank-Local Training & Federated Aggregation**: Each client runs `LocalLightGBMTrainer` locally on its own `local_train` + eligible local feedback (never pooling raw bank data on the server!). Server runs `LightGBMHybridFedStrategy` (Hessian-weighted leaf refit + optional residual trees, or record-level DP fixed-topology leaf refit) to produce candidate `APP_FL_W{n}`.
   - **Frozen Validation Gate**: Evaluate candidate vs. currently deployed version on frozen, disjoint `df_gate_val` (`ROC-AUC`, `PR-AUC`, `Precision`, `Recall`, `F1`, `FPR@0.1%`, `FPR@1.0%`, tree/leaf delta, participating clients). If gate fails -> status `REJECTED`, active serving untouched. If gate passes -> status `AWAITING_APPROVAL`.
3. **Plane 3 — Explicit Human Approval, Atomic Deployment & Rollback**:
   - Human operator reviews before/after metrics -> explicitly clicks Approve & Deploy (`validated -> approved -> deployed`) via `APPModelRegistry.promote_model()`.
   - `APPFraudPredictor.check_and_refresh()` atomically swaps `ModelSnapshot` under `self._lock` (zero in-flight mutation). One-click rollback restores previous version via `rollback_deployed_model()`.

---

## 14. Accelerated Live FL Demonstration & `Federated Learning Lab` Design (Part G)

### Dedicated Page: `Federated Learning Lab` (`/fl-lab`)
- **G1 — Bank Clients Grid**: 3 cards (`client_1`, `client_2`, `client_3`) showing local feedback count, verified fraud/legitimate counts, pending/untrained count, last completed round, real client training status, and local contribution summary (tree/leaf/sample weights).
- **G2 — Feedback Accumulation Strip**: Derived directly from sandbox SQLite tables — transactions processed, investigated, confirmed fraud, confirmed legitimate, FP, FN, eligible untrained count.
- **G3 — Weekly Training Timeline**: Real job-state stepper bound to `fl_sandbox_jobs.state`: `COLLECTING_FEEDBACK -> TRAINING_READY -> LOCAL_TRAINING -> AGGREGATING -> VALIDATING -> AWAITING_APPROVAL -> DEPLOYED | REJECTED | FAILED`. Zero fake animations.
- **G4 — Model Comparison Panel**: Side-by-side table of Deployed Sandbox Version vs. Newly Trained Candidate (ROC-AUC, PR-AUC, Recall/Precision/F1 @ 0.1% FPR, tree/leaf delta, participating clients, explicit PASS/REJECT reason).
- **G5 — Sandbox Deployment & A/B Re-Scoring Demo**: After approving a sandbox candidate, executes atomic switch strictly inside `serving/soc_data/fl_sandbox/models/` (never mutating `models/app/`), displays old vs. new active sandbox version, re-scores an identical fixed synthetic transaction under both versions showing exact score/decision delta, preserves historical predictions' original `model_version` & `fraud_score`, and provides one-click sandbox rollback.
- **G6 — Accelerated 7-Day Weekly Playback (Fixed Seed, Real Training)**:
  - Plays back 7 simulated days (e.g., 140–210 diverse 39-feature synthetic transactions across 3 banks, seeded with `seed=42`) in seconds/minutes: real `APPFraudPredictor` scoring -> synthetic analyst ground-truth verification (including deliberate FP/FN drift cases!) -> writes to isolated `fl_sandbox/sites/client_{1,2,3}/feedback.db` -> triggers **real** `LocalLightGBMTrainer` + `aggregate_boosters_hybrid` + `validate_candidate_global_model` -> supports BOTH an accepted improvement scenario and a deliberate noisy-label rejection scenario!
  - **Honest Feasibility Note on FedGBDT-Hybrid in Sandbox**: Full `app_fl/sites_data/client_*/local_train.pkl` (156K rows) + `df_global_val` (115K rows) already runs a 1-round FedGBDT-Hybrid cycle in ~7–10 seconds on this CPU! However, to keep the accelerated demo 100% self-contained and sub-3-second without depending on the 3.14 GB PaySim CSV, the sandbox can initialize a deterministic stratified subsample (e.g., 3,000 synthetic/sampled rows per bank + 2,000 frozen validation rows, `seed=42`) using the **exact same** `LocalLightGBMTrainer` + `aggregate_boosters_hybrid` + `validate_candidate_global_model` code — real LightGBM leaf refitting, real residual trees, real validation gate, zero fake animations!

---

## 15. Minimal Ordered Implementation Plan (Part H)

| Priority | Task | Complexity | Reuse / Key Blockers |
|---|---|---|---|
| **1** | **Fix Operational Overview & Realistic Synthetic Generator**: Separate unintegrated ATO/Mule previews from live operational KPIs; expand synthetic APP generator to 7-day multi-band 39-feature distributions (`seed=42`); bind `Layout.tsx` active version pill to `/api/v1/soc/models`. | **SMALL** | Reuses `serving/soc/database.py`, `demo_generator.py`, `OverviewPage.tsx`. |
| **2** | **Upgrade Analyst-Facing Prediction & Monitoring UI**: Replace raw JSON `<pre>` metric dumps in `ModelMonitoringPage` & `GovernancePage` with structured KPI/metric tables; surface all verified APP candidates (including `APP_FL_v11`/`v12`); expose richer APP feature presets & optional TreeSHAP adapter (`pred_contrib=True`) cleanly separated from rule drivers. | **SMALL** | Reuses `serving/predictor.py`, LightGBM native `pred_contrib=True`. |
| **3** | **Link Investigations to Verified Bank-Local Feedback**: Persist full sanitized 39-feature vector on `soc_events`; add explicit Ground Truth Verification panel (`CONFIRMED_FRAUD`/`LEGITIMATE`/`UNCERTAIN`) in `InvestigationsPage` writing to bank-local sandbox `FeedbackDatabase`. | **MEDIUM** | Reuses `app_fl/client/feedback_loader.py` & `HumanFeedbackSubmission`. Blocker resolved: 39-feature capture + step handling. |
| **4** | **Implement Isolated Weekly FL Sandbox & Job State Machine**: Build `serving/soc/fl_sandbox.py` (isolated `fl_sandbox/` registry + predictor + per-bank feedback DBs + persisted `fl_jobs` state machine + real `LocalLightGBMTrainer`/`aggregate_boosters_hybrid`/`validate_candidate_global_model` + accelerated 7-day seed playback + CLI weekly script). | **LARGE** | Heavily reuses `app_fl/` & `scripts/run_isolated_two_round_fl.py` pattern. Must handle `step > 550` incremental feedback cleanly without mutating frozen `app_fl/`. |
| **5** | **Implement `Federated Learning Lab` Page (`/fl-lab`)**: Build G1–G6 UI (3 bank cards, feedback accumulation, real job timeline, before/after comparison, sandbox approve/deploy/rollback + fixed-transaction A/B re-scoring, accelerated 7-day playback). | **MEDIUM** | Reuses existing React/Recharts/CSS design system in `frontend/`. |
| **6** | **Validate APP FL Candidate Serving Compatibility**: Formally benchmark `APP_FL_v11`/`APP_FL_v12` (already promotion-eligible) vs. `APP_FL_v1` (reconcile legacy Stage 2A threshold metadata if desired) on frozen validation/test splits and verify full `APPFraudPredictor` parity. | **SMALL** | Reuses `tests/test_stage4_serving_integration.py` & `APPModelRegistry.verify_model_for_promotion()`. |
| **7** | **Separate Authorized Production Promotion**: Execute explicit human-approved promotion (`validated -> approved -> deployed`) on the selected verified candidate outside the demo sandbox, keeping one-click rollback to `APP_B_v1`. | **SMALL** | Requires explicit human approval; zero code rewrite needed (`POST /registry/promote` already exists). |

---

## 16. Testing and Safety Requirements

- **Strict Isolation**: All FL sandbox training, registries, feedback DBs, and model switches MUST live exclusively under `serving/soc_data/fl_sandbox/` and NEVER touch `models/app/`, `app_fl/sites_data/`, `npa_fl/`, `scratch/npa_phase_c2_1/`, `PHASE_B_TEST`, or `C:\Users\...\AppData\Local\SAFARI_NPA`.
- **Automated Regression Suite**:
  - Verify existing `28/28` Stage 4 APP serving tests, `14/14` NPA S1-R1 serving tests, and `tests/test_d1_soc_mvp.py` remain 100% green.
  - Add new backend tests for: (a) 39-feature capture & verified ground-truth routing to per-bank sandbox `feedback.db`, (b) `UNCERTAIN` exclusion, (c) real sandbox FL round producing a genuine LightGBM booster artifact with SHA-256 & different predictions, (d) validation gate rejecting a degraded candidate without altering serving, (e) sandbox atomic deploy + A/B re-score + rollback, (f) zero mutation of `models/app/registry_index.json` or `app_fl/sites_data/`.
  - Add Vitest UI tests for `/fl-lab` stages, real job-state transitions, and honest sandbox labeling.
- **No Fabricated Claims**: Never display decorative fake training animations, never present sandbox demo runs as real inter-bank production deployments, and never expose Home Credit-derived NPA data or unexecuted NPA DP-FL runs as live.

---

`SAFARI D1 WEBSITE AUDIT COMPLETE — READY FOR FL INTEGRATION DESIGN`

STOP.
