# SAFARI Recovery Phase R6 — Final SOC Dashboard Integration Report (FedGBDT-Hybrid Restored)

- **Date:** 2026-11-22
- **Phase:** R6 Reintegrated with Restored Original **FedGBDT-Hybrid** APP Federated Learning
- **Workspace:** `BOI_Hackathon` (continuing directly from R0, R1, R2.1, R3, R4, and the FedGBDT-Hybrid R5 architectural restoration)
- **Final Verdict:** **`SAFARI FEDGBDT-HYBRID CONDITIONALLY RESTORED — VALID TRAINING WITH DOCUMENTED PERFORMANCE LIMITATIONS`**

---

## 1. Reconciled FedGBDT-Hybrid Evidence Displayed by the SOC Dashboard

The obsolete R5 record-level DP fixed-topology implementation (`serving/fl_r5/`, `serving/simulation_data/r5_fl_sandbox/`, `APP_FL_R5_v1`) has been removed from the active repository (see [`SAFARI_R5_HYBRID_RESTORATION.md`](./SAFARI_R5_HYBRID_RESTORATION.md)). All dashboard metrics are read live and read-only from `serving/simulation_data/r5_hybrid_experiment/hybrid_experiment_report.json` (documented in [`SAFARI_FEDGBDT_HYBRID_EXPERIMENT.md`](./SAFARI_FEDGBDT_HYBRID_EXPERIMENT.md)):

| Verification Dimension | Reconciled Live Evidence |
| :--- | :--- |
| **Algorithm & Parent Lineage** | **FedGBDT-Hybrid** via Flower (`LightGBMHybridFedStrategy`, `dp_mode="off"`, `leaf_aggregation_mode="hessian"`). Parent `APP_B_v1` (`4` trees, `124` leaves) → Candidate `APP_FL_HYBRID_R5_v1` (`10` trees = `4` shared refined + `6` local residual trees, SHA-256 `066807c3...`). |
| **3-Bank Participation & Expansion** | Section 6 audit expanded the approved `step 651..688` pool to all `17,407` rows (`180` preserved R4 + `17,227` additional rows scored by `APP_B_v1` first then delayed verified; `1.00×` natural prevalence; `0` overlap): `client_1: 5,453`, `client_2: 7,077`, `client_3: 4,877` (`+2` local residual trees each). |
| **Shared-Tree Refinement & Hessian Weights** | `50 / 124` shared leaves updated (`L2 = 0.035566`, `L∞ = 0.024618`), normalized client Hessian weights `[0.313265, 0.406561, 0.280175]`, `β_shared = 0.1`, `α_res = 0.5`, `reload_max_abs_diff = 0.0`. |
| **Privacy Classification** | Explicitly **`NON_DP_FEDGBDT_HYBRID`** (`dp_enabled = False`, zero DP epsilon claims). |
| **Retrospective Final Eval (`step 701..743`, `N = 4,485`, `10.84%` prev)** | Explicitly designated **`PREVIOUSLY_EXPOSED_RETROSPECTIVE_FINAL_EVALUATION`** (`blind_holdout_claim = False`). **PR-AUC:** `0.978485 → 0.980972` (`+0.0025`). **Measured FPR:** halved `0.1500% (FP=6) → 0.0750% (FP=3 ≤ 0.10%)`. **Fixed Threshold (`0.998786`):** Recall `91.36% → 89.92%` (`-1.44 pp`). **Validation-Calibrated (`0.997426`):** Recall `91.36% → 97.94%` (`+6.58 pp`, `TP=476, FP=3, TN=3,996, FN=10`, `32` fewer FNs). |
| **Governance & Deployed Model** | Technical verification `8/8` PASSED; production DP promotion policy (`allow_non_dp_promotion=False`) raises `ValueError` → **`NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED`**. Production retains **`APP_B_v1`** (`auto_deployed = False`). |
| **NPA FL Posture** | **`NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK`** (`fl_executed = False`, `0` rounds). |

---

## 2. Backend Integration (`/api/v1/recovery/*`)

[`serving/soc/recovery_api.py`](../serving/soc/recovery_api.py) imports exclusively from `serving.fl_hybrid` (zero imports from retired `serving.fl_r5`) and serves strictly read-only recovery evidence plus the isolated interactive demo sandbox:

| Endpoint | Purpose & Safeguards |
| :--- | :--- |
| `GET /api/v1/recovery/overview` | Backend-derived pipeline summary (`232` events, `181/45/6` R3 outcomes, `180` R4 verified / `3` strict FNs, `APP_FL_HYBRID_R5_v1` `4 → 10` trees, `NON_DP_FEDGBDT_HYBRID`, `NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED`, `APP_B_v1` deployed) strictly separated from `safari_soc_demo.db`. |
| `GET /api/v1/recovery/stream/events` | Paginated, filterable R2.1 mixed stream (`labels_stripped = true`, zero ground-truth labels). |
| `GET /api/v1/recovery/routing/records` | Persisted `232`-record R3 routing & inference table segregating APP probabilities from uncalibrated NPA synthetic fixture scores. |
| `GET /api/v1/recovery/verification/public` | Strictly label-free 3-bank summary (`client_1: 81/9`, `client_2: 54/12`, `client_3: 45/24`, plus FedGBDT-Hybrid expanded pool counts `5,453 / 7,077 / 4,877` and `+2` residual trees per bank) and `NO_AUTHORIZED_GROUND_TRUTH` for all 45 NPA fixtures. |
| `GET /api/v1/recovery/verification/privileged-results` & `POST /api/v1/recovery/verification/authorize-historical-audit` | Fail-closed (`HTTP 403` without `X-Safari-Verifier-Token`) privileged R4 audit (`TP=34, TN=143, FP=0, FN=3` + 3 strict FNs); zero verifier secrets in frontend source. |
| `GET /api/v1/recovery/fl/showcase` | Original APP lineage (`APP_B_v1`, `APP_FL_v1..v12`, `APP_FL_SAMP_v1`) separated from `APP_FL_HYBRID_R5_v1` (`4 → 10` trees), Section 6 expansion audit, 3-bank local diffs, Hessian aggregation metadata, Fixed vs Calibrated evaluation tables, 95% CIs, per-bank breakdown, shadow inference, honest `NON_DP_FEDGBDT_HYBRID` disclosure, and NPA FL blockers. |
| `GET /api/v1/recovery/governance` | 4-stage separation (Structural Verification → FedGBDT-Hybrid Completion → Retrospective Evaluation → Production Promotion Policy `NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED`), zero auto-promote or bypass buttons. |
| `GET /api/v1/recovery/alerts/research` | `38` idempotent (`34` CRITICAL, `4` HIGH) model-flagged APP research alerts (`R3_ORIGINAL_APP_STREAM`, strictly label-free, separate from `safari_soc_demo.db`). |
| `GET /api/v1/recovery/demo/state` & `POST /api/v1/recovery/demo/step` | Isolated Interactive Demo Sandbox (`serving/simulation_data/r6_interactive_demo/session_state.json`) referencing `completed_hybrid_fl_reference` (`APP_FL_HYBRID_R5_v1`, `4 → 10` trees); never triggers FL training or alters R2.1–R5 artifacts. |

---

## 3. Clean 9-Section Frontend Integration (`frontend/src/`)

All 9 primary navigation views (`Overview`, `Banking Event Stream`, `Intelligent Routing`, `Alert Center`, `Investigations`, `Three-Bank Verification`, `Federated Learning`, `Evaluation & Governance`, `End-to-End Demo`) plus collapsed `Advanced Tools` operate cleanly with zero AgentDS/SynSEPA routes and zero obsolete `APP_FL_R5_v1` references:

- **`FederatedLearningPage.tsx`:** Showcases **FedGBDT-Hybrid** (`APP_B_v1` `4t` → `APP_FL_HYBRID_R5_v1` `10t`), Section 6 approved `17,407`-row pool expansion disclosure, 3-bank cards (`+2 RESIDUAL TREES` each), Hessian aggregation metadata, interactive **Separately Calibrated** vs **Fixed Parent Threshold** toggle, expandable 95% CIs / per-bank breakdown / shadow inference, honest **Non-DP Privacy & Governance Posture** card, NPA FL blocker card, and preserved Original APP Lineage table.
- **`GovernancePage.tsx`:** Displays the 4 decoupled stages for `APP_FL_HYBRID_R5_v1`, honest `NON_DP_FEDGBDT_HYBRID` & retrospective disclosures, Fixed vs Calibrated confusion summary, preserved historical APP registry artifacts (`APP_FL_v1: 10t`, `APP_FL_v2: 16t`, `APP_FL_v3: 22t`, `APP_FL_v4: 28t`, …), NPA data-rights blockers, and zero bypass Promote button.
- **`OverviewPage.tsx`, `ThreeBankVerificationPage.tsx`, `EndToEndDemoPage.tsx`:** Synchronized across all KPIs, architecture flow strip, bank cards, and Steps 9–11 references.

---

## 4. Live Browser Verification & Revised Screenshots (`docs/r6_screenshots/`)

Live headless Chrome verified the newly built production SPA (`frontend/dist`) against the live FastAPI backend (`serving/main.py` on `127.0.0.1:8765`) **after** `serving/fl_r5/` and `r5_fl_sandbox/` were deleted:

- `docs/r6_screenshots/01_overview_1440.png` (1440×1200 — Restored FedGBDT-Hybrid Overview)
- `docs/r6_screenshots/04_three_bank_verification_1440.png` (1440×1200 — Three-Bank Verification with Hybrid Pool & Residual Tree Counts)
- `docs/r6_screenshots/05_federated_learning_1440.png` (1440×1500 — FedGBDT-Hybrid Showcase, 3-Bank Updates, Fixed vs Calibrated Eval, Honest Non-DP Posture)
- `docs/r6_screenshots/06_evaluation_governance_1440.png` (1440×1300 — 4-Stage Governance Separation, `NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED`, Retained `APP_B_v1`)
- `docs/r6_screenshots/07_end_to_end_demo_1440.png` (1440×1150 — 11-Step End-to-End Demo with Restored FedGBDT-Hybrid Steps 9–11)

---

## 5. Verification, Regression & Preservation Evidence

| Verification Suite | Result | Details |
| :--- | :---: | :--- |
| **Restored FedGBDT-Hybrid Suite (`tests.test_r5_fedgbdt_hybrid`)** | **PASS (`7/7`)** | Obsolete R5 DP removal, `NON_DP_FEDGBDT_HYBRID` plan, Section 6 audit & `0`-overlap disjointness, 3 isolated bank DBs & local `4→6` models, Hessian aggregation `4→10` trees & reload parity, Fixed/Calibrated eval, real `allow_non_dp_promotion=False` block, NPA block |
| **R6 SOC Dashboard Integration (`tests.test_r6_soc_integration`)** | **PASS (`5/5`)** | Verified with `serving/fl_r5/` & `r5_fl_sandbox/` absent; zero `APP_FL_R5_v1` in payloads; label isolation; `403` fail-closed privileged boundary; zero frontend secrets; demo sandbox isolation/reset; bit-for-bit preservation |
| **Full Backend Regression Suite (`22` modules)** | **PASS (`346/347`; `1` expected user-session DB delta)** | `274/274` APP FL/DP/Registry/Pruning/NPA tests passed + `72/73` R1–R6/SOC/Routing tests passed (the sole delta is `test_r1_agentds_retirement.test_05` noting `safari_soc_demo.db` was interactively updated during the prior live web session at `01:47`, prior to this restoration; `cleanup_soc_demo_data.py --verify` reports `verified: true`) |
| **Frontend Build (`npm --prefix frontend run build`)** | **PASS (`tsc -b && vite build`)** | Clean production bundle (`2,012` modules) |
| **Frontend Vitest Suite (`npm --prefix frontend test -- --run`)** | **PASS (`15/15` across `4` files)** | Updated `r6RecoveryDashboard.test.tsx` + all existing SOC & routing suites |
| **R0 Original Artifact Preservation (`count_r0_hashes.py`)** | **PASS (`62/62` exact SHA-256)** | `models/app/**`, `serving/npa_model/**`, historical `feedback.db` (`3/3`), `safari_soc_demo.db` untouched |
| **SOC Demo DB Integrity (`cleanup_soc_demo_data.py --verify`)** | **PASS (`verified: true`)** | `0` issues, `0` ATO/Mule, `0` duplicates |
