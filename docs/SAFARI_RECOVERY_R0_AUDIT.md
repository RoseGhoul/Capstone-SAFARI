# SAFARI — Recovery Phase R0: Full Repository Audit, Dependency Classification, Original-Model Inventory, Dataset-Use Audit & Rollback Baseline

**Document ID**: `SAFARI_RECOVERY_R0_AUDIT`  
**Date**: `2026-11-21`  
**Workspace**: `c:\Users\Harsh\OneDrive\Desktop\BOI_Hackathon`  
**Git Baseline**: Branch `main` @ commit `c51508e` (`Add ATO model artifacts and update SAFARI project`) with uncommitted Phase 2–7, Post-Phase 7 SOC Cleanup, NPA, and SynSEPA working-tree files preserved intact.  
**Companion Manifest**: [`docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json) (`65` critical model/registry/manifest SHA-256 hashes + `17` SQLite `.db` SHA-256 hashes + untracked/gitignored asset inventory).

---

## 1. Executive Summary & Strict R0 Boundary Verification

This audit establishes the verified technical, cryptographic, and scientific-integrity baseline for recovering SAFARI's original architecture (**PaySim-derived APP** + **Home Credit NPA** multi-model intelligent routing, independent inference, delayed label verification, bank-local verified feedback, federated learning, governance, and cleaned SOC dashboard) while retiring the AgentDS-specific model divergence.

### R0 Boundary Compliance Checklist
- **Zero files deleted or moved** (all AgentDS, SynSEPA, APP, NPA, ATO, Mule, and SOC artifacts remain untouched on disk).
- **Zero models trained, zero FL rounds executed, zero registries mutated** (`models/app/registry_index.json`, `models/app/dp_accountant_state.json`, `serving/npa_model/npa_model_manifest.json`, and all `17` SQLite `.db` files remain bit-identical).
- **Zero protected Home Credit applicant rows read for training or evaluation** (only read-only metadata, manifests, and pre-existing reports were inspected).
- **Zero application source code edited** (only the two R0 deliverables `docs/SAFARI_RECOVERY_R0_AUDIT.md` and `docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json` were created).

### Headline Audit Findings
1. **Original APP & NPA Foundations Are Intact and Passing Tests**: Both original serving stacks (`APP_B_v1` 39-feature ablated LightGBM and `NPA_REF_LGBM_50` 35-feature reference LightGBM) plus the Post-Phase 7 deduplicated SOC dashboard and Policy V2 routing core pass **`138 / 138`** backend tests and **`19 / 19`** frontend Vitest tests.
2. **APP Registry Preflight Verified Live (No Assumptions)**:
   - Active deployed model: `APP_B_v1` (`4` trees, centralized baseline).
   - `APP_FL_v1`..`APP_FL_v10` and `APP_FL_SAMP_v1` (`11` legacy non-DP FedGBDT-Hybrid candidates) **ALL FAIL** `APPModelRegistry.verify_model_for_promotion(..., APPROVED)` due to a threshold metadata mismatch (`strict_01_fpr: 0.998786 != calibrated_strict_01_fpr`) and non-DP status.
   - `APP_FL_v11` ($\varepsilon=1.6937$) and `APP_FL_v12` ($\varepsilon=2.4843$) (`2` fixed-topology record-level DP leaf-refit candidates, `4` trees, $\sigma=2.5, \delta=10^{-5}$) **BOTH PASS** promotion preflight (`dp_classification = RECORD_LEVEL_DP`), though their DP guarantee is conditional on fixed non-private `APP_B_v1`.
3. **Critical APP Training-Cutoff Documentation Discrepancy Found**: `models/app/dp_accountant_state.json` states `APP_B_v1` was trained on `steps <= 500`, whereas [`dataset_paysim/train_model.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/dataset_paysim/train_model.py#L44-L47) actually trained `APP_B_v1` on **`step <= 550`**, validated on `550 < step <= 650`, and evaluated on `step > 650`. Furthermore, `step > 650` (`global_test.pkl`, `80,826` rows) was **already inspected and reported** for `APP_B_v1` and `APP_FL_v1`..`APP_FL_v10` — it must **never** be called a pristine/blind holdout.
4. **Critical NPA Data-Rights & Governance Blocker Confirmed**: `New_NPA_Dataset/NPA/application_train.csv` (`166,133,370 B`) and `bureau.csv` (`170,016,717 B`) match Kaggle *Home Credit Default Risk*, which is a competition-specific proprietary click-wrap agreement (not an open license). As documented in [`scratch/npa_phase_c2_4b2/reports/npa_c2_4b4a_research_execution_decision.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/scratch/npa_phase_c2_4b2/reports/npa_c2_4b4a_research_execution_decision.md), owner verification of verbatim Kaggle rules and execution-route sign-off remain **UNCONFIRMED**. Consequently, real-data NPA DP-FL (`Pilot-B Run 1` / `NPA_PUBLIC_RESEARCH_FL_V1`) has **NOT** been executed, `serving/npa_model/` serves only `NPA_REF_LGBM_50` (`NON_PRIVATE_REFERENCE`), and `serving/routing/api.py:71` currently hardcodes `npa_inference_authorized=False`.
5. **Critical Git Safety Risk Found**: `New_NPA_Dataset/` (~`598 MB`, restricted Kaggle Home Credit data) and `New_ATO_Dataset/` (~`1.17 GB`) are currently **untracked and NOT listed in `.gitignore`**. They MUST be added to `.gitignore` before any Git commit is created.
6. **Undocumented Secondary Divergence Found (`SynSEPA`)**: Alongside `AgentDS`, `datasets/external/synsepa/` and `models/research/synsepa/SYNSEPA_APP_v1/` (a CC BY 4.0 SEPA synthetic APP model) exist and are referenced in `serving/routing/research_eval/dashboard_api.py`. It must be explicitly classified and quarantined alongside AgentDS during R1 so the recovered platform stays cleanly focused on original PaySim-APP and Home Credit-NPA.

---

## 2. Repository Dependency Map (7-Category Classification)

Every major directory and module is classified into exactly one of the seven required categories:
- `ORIGINAL_APP`
- `ORIGINAL_NPA`
- `SHARED_REUSABLE_INFRASTRUCTURE`
- `AGENTDS_ONLY`
- `LEGACY_SOC_DEMO`
- `OFFLINE_FUTURE_WORK`
- `UNCERTAIN_REQUIRES_INSPECTION`

| Path / Module | Classification | Evidence & Functional Role |
|---|---|---|
| `models/app/` (`registry_index.json`, `dp_accountant_state.json`, `baseline/APP_B_v1/`, `federated/APP_FL_*`) | `ORIGINAL_APP` | Authoritative APP model registry, DP accountant state, baseline `APP_B_v1`, and 13 historical federated candidates (`APP_FL_v1`..`v12`, `APP_FL_SAMP_v1`). |
| `serving/model/` (`model_ablated.{txt,pkl}`, `feature_schema.json`) | `ORIGINAL_APP` | Serving copy of `APP_B_v1` (SHA-256 verified identical to `models/app/baseline/APP_B_v1/model.{txt,pkl}`) + 39-feature contract. |
| `serving/predictor.py`, `serving/schema.py` | `ORIGINAL_APP` | Live APP LightGBM inference engine, 39-feature validation/alignment, registry hot-reload (`APP_B_v1` / promoted `APP_FL_*`), and feedback/registry request schemas. |
| `app_fl/` (`client/`, `common/`, `server/`, `simulation/`, `simulations/`, `orchestrator.py`, `sites_data/`, `logs/`) | `ORIGINAL_APP` | Complete original APP federated learning stack: Flower coordination, FedGBDT-Hybrid & fixed-topology DP leaf-refit, RDP accountant, transactional `APPModelRegistry`, 3-bank partitioner, and `client_{1,2,3}/feedback.db`. |
| `dataset_paysim/` (`original/`, `processed/`, `feature_engineering.py`, `labeling.py`, `preprocessing.py`, `synthetic_app_features.py`, `train_model.py`, `run_pipeline.py`, `reports/`) | `ORIGINAL_APP` | Original PaySim-derived APP pipeline (`6,362,604` rows, 39 ablated features) and historical `APP_B_v1` training/validation/evaluation pipeline. |
| `tests/test_stage1_session_lineage_rdp.py`, `test_stage2a_model_threshold_consistency.py`, `test_stage2b_promotion_policy.py`, `test_stage3_registry_transactions.py`, `test_stage4_serving_integration.py`, `test_differential_privacy.py`, `test_model_registry_lifecycle.py`, `test_tree_pruning.py`, `test_app_fl_e2e.py`, `scripts/run_isolated_two_round_fl.py` | `ORIGINAL_APP` | Comprehensive verification suite for APP FL, DP accounting, threshold consistency, promotion governance, transactional registry, and serving integration. |
| `serving/npa_model/` (`npa_model_manifest.json`, `NPA_REF_LGBM_50.{txt,joblib}`, `reference_preprocessor.{json,joblib}`) | `ORIGINAL_NPA` | Authoritative code-anchored SHA-256 verified NPA reference model (`NPA_REF_LGBM_50_v1`, 35 features, `NON_PRIVATE_REFERENCE`). |
| `serving/npa_adapter.py`, `serving/npa_router.py`, `serving/npa_schema.py` | `ORIGINAL_NPA` | Fail-closed NPA serving adapter (`raw` / `engineered` / `encoded` contracts, leakage rejection, SHA-256 verification) and `/api/v1/npa/*` endpoints. |
| `npa_fl/` (`client/`, `common/`, `server/`, `simulation/`) | `ORIGINAL_NPA` | Complete original NPA fixed-topology DP-FL framework (Flower 1.39, Mechanism A split-Gaussian DP, Layer A/B durable ledgers, governance, 3-bank `BankPartitioner`, Pilot-B harness). |
| `New_NPA_Dataset/NPA/` (`application_train.csv`, `bureau.csv`, notebooks, historical `X_*_35.pkl`, XGBoost pkls) & root `NPA COMPILED.zip` | `ORIGINAL_NPA` | Original Home Credit Default Risk source data and historical notebooks. **Subject to unresolved Kaggle data-use/redistribution restrictions.** |
| `scratch/npa_phase_b/`, `scratch/npa_phase_c2_1/`, `scratch/npa_phase_c2_2/`, `scratch/npa_phase_c2_3/`, `scratch/npa_phase_c2_4a/`, `scratch/npa_phase_c2_4b1/`, `scratch/npa_phase_c2_4b2/` | `ORIGINAL_NPA` | Gitignored NPA split manifests, preprocessed `X_ref`/`X_val`/`X_client_*`, `NPA_REF_LGBM_50` origin, C2.3 non-private FL checkpoints, C2.4B-1 synthetic DP evidence, and C2.4B-4A governance decision reports. |
| `tests/npa/*` (`test_c2_1_foundation.py` .. `test_s1_npa_serving_integration.py`, 8 test files) | `ORIGINAL_NPA` | Full NPA foundation, leaf trainer, Flower integration, DP implementation, launch readiness, and serving integration test suite. |
| `serving/main.py` | `SHARED_REUSABLE_INFRASTRUCTURE` | Unified FastAPI entrypoint hosting APP (`/predict`, `/feedback`, `/registry/*`), NPA (`/api/v1/npa/*`), Routing (`/api/v1/soc/route/*`), SOC (`/api/v1/soc/*`), and (currently) AgentDS research routers. Must be cleaned in R1 to remove AgentDS router mounts while keeping APP/NPA/Routing/SOC intact. |
| `serving/routing/router_engine.py`, `concept_catalog.py`, `feature_catalog.py`, `schemas.py`, `api.py` | `SHARED_REUSABLE_INFRASTRUCTURE` | Policy V2 (`SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0`) bidirectional matching ($R_m$, $S_m$), canonical banking concepts, APP-39/NPA-35 feature compatibility catalogs, and 7 eligibility gates (A–G). Currently has coupling to `research_models.py` (`AGENTDS_*`) and hardcodes `npa_inference_authorized=False` — requires targeted adaptation in R1/R2. |
| `serving/routing/simulation/state_machine.py`, `causality.py`, `verifier.py`, `storage.py`, `api.py` | `SHARED_REUSABLE_INFRASTRUCTURE` | Deterministic simulation clock, causal delay rules, per-bank isolated SQLite storage schema (`incoming_events`, `predictions`, `pending_verifications`, `verification_outcomes`, `fl_eligibility_pool`, `training_consumption_history`, `state_transitions`), and verification lifecycle. Reusable for APP/NPA after decoupling AgentDS-specific event/model bindings in R1/R3. |
| `serving/routing/research_fl/leaf_math.py`, `serving/routing/research_eval/calibration.py`, `diagnostics.py`, `policy.py` | `SHARED_REUSABLE_INFRASTRUCTURE` | Mathematical utilities for LightGBM leaf gradient/Hessian sufficient statistics, Platt/isotonic calibration, and operating-point diagnostics. Reusable or cross-checkable alongside `app_fl/` & `npa_fl/` (note: APP/NPA already have native FL engines in `app_fl/` and `npa_fl/`). |
| `serving/soc/` (`database.py`, `router.py`, `schemas.py`) + `scripts/cleanup_soc_demo_data.py` + `tests/test_d1_soc_mvp.py`, `tests/test_soc_cleanup_dedup_and_grouping.py` | `SHARED_REUSABLE_INFRASTRUCTURE` | Post-Phase 7 cleaned SOC backend: idempotent alert deduplication (`idx_soc_alerts_dedup_unique`), incident grouping (`/api/v1/soc/incidents`), investigation cases, audit trail, and active ATO/Mule exclusion. Preserve completely and rebind to real APP/NPA events in R5/R6. |
| `frontend/src/App.tsx`, `components/Layout.tsx`, `components/Badges.tsx`, `styles/soc.css`, `api/socClient.ts`, `types/soc.ts`, `pages/AlertCenterPage.tsx`, `InvestigationsPage.tsx`, `RoutingInspectorPage.tsx`, `ModelMonitoringPage.tsx`, `WorkbenchPage.tsx` | `SHARED_REUSABLE_INFRASTRUCTURE` | Cleaned 9-item SOC UI shell, Alert Center (deduplicated + grouped incidents), Investigations, Routing Inspector, Model Monitoring, and APP/NPA Workbench. Preserve and re-center on original APP & NPA in R6. |
| `datasets/external/agentds_retail_banking/` | `AGENTDS_ONLY` | AgentDS-RetailBanking CSVs & JSON (`CC BY-NC-SA 4.0`). Divergent dataset to quarantine/archive in R1. |
| `models/research/agentds/` (`AGENTDS_TXN_FRAUD_v1/`, `AGENTDS_CREDIT_DEFAULT_v1/`, `fl_runs/`, `phase6/`, `registry.json`, `research_serving_registry.json`, manifests) | `AGENTDS_ONLY` | AgentDS-trained models, 7 AgentDS FL candidates, Phase 6 AgentDS calibrators/lockbox reports. Must be archived/retired from active serving in R1. |
| `serving/research_data/` (`agentds/`, `agentds_phase5/`, `agentds_phase7_demo/` — 12 SQLite `.db` files) | `AGENTDS_ONLY` | AgentDS Phase 4, Phase 5, and Phase 7 simulation databases. Retire from active serving in R1. |
| `serving/routing/agentds_adapter.py`, `bank_partitioner.py`, `research_features.py`, `research_models.py`, `simulation/engine.py`, `research_fl/{api,client,coordinator,evaluation}.py`, `research_eval/{api,dashboard_api,lockbox,registry}.py` | `AGENTDS_ONLY` | AgentDS dataset adapter, AgentDS feature builders, AgentDS LightGBM model loader, AgentDS simulation orchestrator, AgentDS FL runner, and AgentDS dashboard endpoints (`/api/v1/soc/research/*`). Decouple/archive in R1. |
| `frontend/src/api/researchClient.ts`, `types/research.ts`, `pages/ResearchInferencePage.tsx`, `BankSimulationPage.tsx`, `VerificationFeedbackPage.tsx`, `FederatedLearningPage.tsx`, `ModelEvaluationPage.tsx`, `GovernancePage.tsx`, `EvaluationGovernancePage.tsx`, `ResearchDemoPage.tsx`, `OverviewPage.tsx` (AgentDS bindings) | `AGENTDS_ONLY` *(UI shells reusable; data contracts AgentDS-bound)* | Frontend pages currently bound to `/api/v1/soc/research/*` AgentDS endpoints. Keep layout/UX patterns, decouple AgentDS API bindings in R1, and rebind to original APP/NPA APIs in R6. |
| `scripts/r1_*.py`, `phase2_evaluate_policies.py`, `phase3_train_agentds_models.py`, `phase4_run_bank_simulation.py`, `phase5_run_weekly_fl.py`, `phase6_cli.py`, `docs/r1/*`, `docs/r2_1/*`, `docs/r2_2/*`, `docs/SAFARI_PHASE_{2..7}_*.md`, `docs/SAFARI_STAGE_R1_*.md` | `AGENTDS_ONLY` | AgentDS ingestion, training, simulation, FL, evaluation scripts, and Phase 2–7 research reports. Archive cleanly as historical research documentation. |
| `tests/test_r1_agentds_routing.py`, `test_phase3_agentds_inference.py`, `test_phase4_bank_simulation.py`, `test_phase5_weekly_fl.py`, `test_phase6_validation_and_promotion.py`, `test_phase7_dashboard_api.py`, `frontend/src/test/phase7ResearchDashboard.test.tsx` | `AGENTDS_ONLY` | AgentDS-specific regression tests. Quarantine/archive with AgentDS modules in R1; replace with original APP/NPA tests in R2–R6. |
| `datasets/external/synsepa/`, `models/research/synsepa/` (`SYNSEPA_APP_v1/`), `scripts/synsepa_*.py`, `tests/test_synsepa_compatibility_gate.py`, `docs/SAFARI_SYNSEPA_EXISTING_MODEL_FL_ADAPTATION_REPORT.md` | `AGENTDS_ONLY` *(Secondary Research Divergence)* | Secondary external dataset/model branch (`SynSEPA`, CC BY 4.0) wired into `research_eval/dashboard_api.py`. Not part of original PaySim-APP / Home Credit-NPA recovery; quarantine with AgentDS research archive in R1. |
| `serving/soc/demo_generator.py`, `serving/soc_data/safari_soc_demo.db` (+ backup), `frontend/src/pages/DemoControlsPage.tsx` | `LEGACY_SOC_DEMO` | Isolated synthetic SOC demo database & scenario generator (already cleaned of active ATO/Mule records and deduplicated in Post-Phase 7). Retain as isolated demo/sandbox support until replaced/upgraded by real APP/NPA stream events in R3/R6. |
| `New_ATO_Dataset/`, root `New_ATO_Dataset-20261111T183117Z-1-001.zip`, `scratch/ato_phase_b/` | `OFFLINE_FUTURE_WORK` | Offline ATO dataset (`financial_fraud_detection_dataset.csv`, 796 MB) and XGBoost v1/v2 artifacts. Strictly excluded from live operational serving & SOC alerts. |
| `fodder/` (`DataSet.csv`, `graph_ring_detection.py`, `graph_derived_features.csv`, `similarity_graph.gpickle`) | `OFFLINE_FUTURE_WORK` | Offline Mule account graph ring-detection prototype. Strictly excluded from live operational serving & SOC alerts. |
| Root `archive.zip` (`186 MB`), `sampled_dataset.pkl`, `sampled_dataset_details.json`, `scratch/phase5c/live_pre_demo_hashes.json`, `scratch/prompt_sections.txt`, `scratch/scan_repo_pre_git.py`, root legacy markdown files (`report.md`, `presentation_guide.md`, `APP_*.md`, `FL_*.md`, `model_*.md`) | `UNCERTAIN_REQUIRES_INSPECTION` | Unverified root archive (`archive.zip` — likely raw PaySim or early dataset bundle), legacy root copies of docs duplicated in `docs/`, and ad-hoc helper scripts. Do not delete in R1; verify contents before any final cleanup. |

---

## 3. Retire / Retain / Adapt File Matrix (Plan for Phase R1–R6)

| File / Directory | Disposition | Target Phase | Specific Action & Risk Guardrail |
|---|---|---|---|
| `models/app/**`, `serving/model/**`, `serving/predictor.py`, `serving/schema.py`, `app_fl/**`, `dataset_paysim/**` | **RETAIN** | R0–R6 | Keep untouched in R1. Canonical foundation for APP serving, registry, and FL. |
| `serving/npa_model/**`, `serving/npa_adapter.py`, `serving/npa_router.py`, `serving/npa_schema.py`, `npa_fl/**`, `scratch/npa_phase_*` | **RETAIN** | R0–R6 | Keep untouched in R1. Preserve all SHA-256 anchors, `is_protected_data_location()` fail-closed guards, and `PHASE_B_TEST` locks. |
| `serving/soc/database.py`, `router.py`, `schemas.py`, `scripts/cleanup_soc_demo_data.py` | **RETAIN → ADAPT** | R1 (retain) / R6 (adapt) | Preserve Post-Phase 7 deduplication (`idx_soc_alerts_dedup_unique`), incident grouping, and ATO/Mule active exclusion. Rebind to real APP/NPA stream in R3/R6. |
| `serving/main.py` | **ADAPT** | R1 | Unmount AgentDS-only `/api/v1/soc/research/*` routers (or gate behind explicit archived flag off by default) while keeping APP, NPA, Routing, and SOC routers 100% functional. |
| `serving/routing/router_engine.py`, `api.py`, `schemas.py`, `concept_catalog.py`, `feature_catalog.py` | **ADAPT** | R1–R2 | Remove `AGENTDS_TXN_FRAUD_v1` / `AGENTDS_CREDIT_DEFAULT_v1` as primary candidate models; restore original `APP` (39 features) and `NPA` (35 features) as the two active routed families; fix `npa_inference_authorized` gating cleanly in R2 (with honest `NON_PRIVATE_REFERENCE` provenance). |
| `serving/routing/simulation/{state_machine,causality,verifier,storage,api}.py` | **ADAPT** | R1 / R3 | Retain generic state machine, clock, and per-bank SQLite store; replace AgentDS `engine.py` with an original APP/NPA mixed-event replay engine in R3. |
| `serving/routing/agentds_adapter.py`, `bank_partitioner.py`, `research_features.py`, `research_models.py`, `simulation/engine.py`, `research_fl/*` (except reusable `leaf_math.py`), `research_eval/{api,dashboard_api,lockbox,registry}.py` | **RETIRE (ARCHIVE)** | R1 | Move/quarantine out of active runtime path (e.g., `archive/agentds_research/` or unmounted legacy module) — do not hard-delete until R1 verification passes and user approves. |
| `models/research/agentds/`, `models/research/synsepa/`, `serving/research_data/agentds*`, `datasets/external/{agentds_retail_banking,synsepa}/` | **RETIRE (ARCHIVE)** | R1 | Decouple from active registries and UI; retain archived on disk (or move to `archive/`) for academic auditability until user authorizes removal. |
| `frontend/src/pages/*` & `frontend/src/api/researchClient.ts` | **ADAPT** | R1 / R6 | Decouple AgentDS endpoints cleanly; restore original APP/NPA models, real APP/NPA routing, delayed verification, APP FL (`APP_B_v1` vs `APP_FL_*`), and honest NPA reference/FL status in R6 while keeping the Post-Phase 7 clean 9-item navigation. |
| `New_NPA_Dataset/`, `New_ATO_Dataset/`, `fodder/` | **RETAIN (OFFLINE / GITIGNORE)** | Pre-R1 | Add `New_NPA_Dataset/` and `New_ATO_Dataset/` to `.gitignore` immediately; keep ATO and Mule strictly offline (`NOT_INTEGRATED`). |
| `.gitignore` | **ADAPT** | Pre-R1 / R1 | Add `New_NPA_Dataset/`, `New_ATO_Dataset/`, `dataset_paysim/original/`, `archive/` to prevent accidental commit of >1.5 GB raw/restricted datasets. |

---

## 4. Original-Model Inventory (Live Registry & Artifact Verification)

### 4.1 Original APP Model Family (`models/app/` & `serving/model/`)

**Live Registry State** ([`models/app/registry_index.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/registry_index.json)):
- `baseline_version`: **`APP_B_v1`**
- `active_fl_version`: **`APP_FL_v1`** *(pointer recorded from historical Oct 2026 run; NOT deployed)*
- `deployed_inference_version`: **`APP_B_v1`**
- **Artifact Identity Verified**: `serving/model/model_ablated.txt` SHA-256 (`7c822b8abeb4db71...`) and `model_ablated.pkl` SHA-256 (`9a514adacd2584c4...`) are **bit-identical** to `models/app/baseline/APP_B_v1/model.{txt,pkl}`.
- **Feature Contract**: `39` ablated features ([`serving/model/feature_schema.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/model/feature_schema.json)); `4` categoricals (`type`, `cop_result`, `salary_band`, `employment_status`), `5` booleans, `30` numerics. Raw balance columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`) are excluded to avoid PaySim balance-shortcut leakage.

**Complete 14-Version APP Inventory & Live Promotion Preflight Audit** (`APPModelRegistry.verify_model_for_promotion(v, APPROVED)`):

| Version | Parent | Status | Method / Mode | Trees | DP & $\varepsilon$ ($\delta=10^{-5}$) | Val PR-AUC (`gate_val`) | Test Rec@0.1%FPR (Fix / Cal) | Stored `strict_01_fpr` / `cal_strict_01_fpr` | Live Promotion Preflight (`APPROVED`) |
|---|---|---|---|---:|---|---:|---|---|---|
| `APP_B_v1` | `null` | `deployed` | Centralized temporal baseline | 4 | No | `0.8567` *(test)* | `0.9300` / — | `0.998786` / — | N/A (deployed baseline) |
| `APP_FL_v1` | `APP_B_v1` | `validated` | FedGBDT-Hybrid (Hessian + 6 resid) | 10 | No | `0.9611` | `0.9037` / `0.9922` | `0.998786` / `0.997316` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_SAMP_v1` | `APP_B_v1` | `validated` | FedGBDT-Hybrid (Sample + 6 resid) | 10 | No | `0.9611` | `0.9037` / `0.9922` | `0.998786` / `0.997316` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v2` | `APP_FL_v1` | `validated` | FedGBDT-Hybrid (R2) | 16 | No | `0.9567` | `0.9037` / `0.9922` | `0.998786` / `0.997363` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v3` | `APP_FL_v2` | `validated` | FedGBDT-Hybrid (R3) | 22 | No | `0.9555` | `0.9125` / `0.9922` | `0.998786` / `0.997125` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v4` | `APP_FL_v3` | `validated` | FedGBDT-Hybrid (R4) | 28 | No | `0.9552` | `0.9183` / `0.9912` | `0.998786` / `0.996046` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v5` | `APP_FL_v4` | `validated` | FedGBDT-Hybrid (R5) | 34 | No | `0.9552` | `0.9163` / `0.9893` | `0.998786` / `0.995923` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v6` | `APP_FL_v5` | `validated` | FedGBDT-Hybrid (R6) | 40 | No | `0.9547` | `0.9154` / `0.9893` | `0.998786` / `0.995801` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v7` | `APP_FL_v6` | `validated` | FedGBDT-Hybrid (R7) | 46 | No | `0.9549` | `0.9154` / `0.9912` | `0.998786` / `0.994399` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v8` | `APP_FL_v7` | `validated` | FedGBDT-Hybrid (R8) | 52 | No | `0.9547` | `0.8998` / `0.9932` | `0.998786` / `0.839564` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v9` | `APP_FL_v8` | `validated` | FedGBDT-Hybrid (R9) | 58 | No | `0.9558` | `0.8940` / `0.9922` | `0.998786` / `0.859083` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v10` | `APP_FL_v9` | `validated` | FedGBDT-Hybrid (R10) | 64 | No | `0.9555` | `0.8959` / `0.9922` | `0.998786` / `0.915098` | **FAIL** — Threshold mismatch + non-DP |
| `APP_FL_v11` | `APP_B_v1` | `validated` | Fixed-Topology Record-Level DP ($\sigma=2.5$) | 4 | **Yes** (`ε=1.6937`) | `0.9591` | *not evaluated* | `0.998776` / `0.998776` | **PASS** (`RECORD_LEVEL_DP`) |
| `APP_FL_v12` | `APP_FL_v11` | `validated` | Fixed-Topology Record-Level DP ($\sigma=2.5$) | 4 | **Yes** (`ε=2.4843`) | `0.9591` | *not evaluated* | `0.998767` / `0.998767` | **PASS** (`RECORD_LEVEL_DP`) |

**Key APP Governance Observations**:
- **Why `APP_FL_v1`..`v10` & `APP_FL_SAMP_v1` fail**: All 11 were registered under the pre-Stage-2A schema where `thresholds.strict_01_fpr` stored the baseline value (`0.998786`) while `calibrated_strict_01_fpr` held the model's calibrated threshold. Stage-2A (`_verify_model_artifact_and_threshold_consistency`) deliberately rejects this mismatch to prevent silent baseline-threshold serving regressions.
- **Why `APP_FL_v11` & `APP_FL_v12` pass**: Both align `strict_01_fpr == calibrated_strict_01_fpr`, pass `validation_gate` (`pr_auc_delta = +3.04e-5` / `-1.37e-7`, `recall_01_delta = 0.0` on `gate_val` `22,739` rows), and reconcile with [`models/app/dp_accountant_state.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/dp_accountant_state.json) (`remaining_epsilon_budget = 5.5157` of `8.0`). Note that `APP_FL_v11`/`v12` have minimal delta over `APP_B_v1` (`val_recall_at_01_fpr = 0.9326`, identical to `APP_B_v1`'s `0.9326` on `gate_val`) because DP noise ($\sigma_g=\sigma_h=3.5355$) on a 4-tree fixed topology produces conservative updates.

### 4.2 Original NPA Model Family (`serving/npa_model/`, `npa_fl/`, `scratch/npa_phase_*`)

| Model / Artifact | Location | Provenance & Status | Architecture & Calibration | Validation Metrics (`PHASE_B_VAL`, `n=41,735`) | Serving / Promotion Readiness |
|---|---|---|---|---|---|
| **`NPA_REF_LGBM_50`** (`NPA_REF_LGBM_50_v1`) | `serving/npa_model/NPA_REF_LGBM_50.txt` (SHA-256 `62980170...`) + `reference_preprocessor.json` (`c05396da...`) | `NON_PRIVATE_REFERENCE`, `is_federated=false`, `is_differentially_private=false`, `validation_approved=true` | 50 trees, 1,248 leaves, 35 features (`npa_35_v1`), `scale_pos_weight=10.981544`. **Uncalibrated weighted scores** (operating points `0.40 / 0.50 / 0.60`). | ROC-AUC `0.738877`, PR-AUC `0.224853`, raw Brier `0.174630`, Recall@0.50 `0.5814`, Prec@0.50 `0.1831`. | **LIVE SERVING READY** via `/api/v1/npa/*` (`serving/npa_adapter.py`). Blocked in `/api/v1/soc/route/analyze` only because `serving/routing/api.py:71` hardcodes `npa_inference_authorized=False`. |
| `NPA_REF_LGBM_100` | `scratch/npa_phase_c2_1/models/NPA_REF_LGBM_100.{txt,joblib}` | Secondary reference (`NON_PRIVATE_REFERENCE`) | 100 trees, 35 features | Archived C2.1 reference | Not served (50-tree selected for DP sensitivity budget). |
| `C2.3 Stage B` (`round_03_accepted/model.txt`) | `scratch/npa_phase_c2_3/checkpoints/stage_b_primary_lgbm50_r3/round_03_accepted/` | `NON-PRIVATE EXPERIMENTAL` (3 simulated banks, 3 rounds, Flower) | 50 trees fixed-topology leaf-refit, $\varepsilon=\infty$ | ROC-AUC `0.740559` (+`0.0017`), PR-AUC `0.226510` (+`0.0017`), W-LogLoss `0.6010` vs `0.6089`. | **ARCHIVED EXPERIMENTAL ONLY** — NOT differentially private; NOT registered in `npa_model_manifest.json`; NOT eligible for production promotion (`NPA_DP_FL_PROMOTION_DISABLED` in Phase S1). |
| `C2.4B-1 Pilot A` (`pilot_a_dp_add_eps_{2,4,8}`) | `scratch/npa_phase_c2_4b1/checkpoints/` | `SYNTHETIC_DEV_ONLY` (`safari_npa_synthetic_dev_v1`) | Synthetic data verification of Mechanism A DP | Synthetic data only | **VERIFICATION ONLY** — NOT trained on real Home Credit data. |
| `Pilot-B Run 1` / `NPA_PUBLIC_RESEARCH_FL_V1` | *Not yet created* | **BLOCKED / NOT EXECUTED** | Planned 3-round DP-FL ($\varepsilon_{\text{add}} \le 4.0$, $\varepsilon_{\text{rep}} \le 8.573$, $\delta=10^{-5}$) | *TBD — DO NOT FABRICATE* | **BLOCKED** pending owner verification of Home Credit Kaggle rules + execution route selection (`npa_c2_4b4a`). |
| Historical Phase B baselines (`NPA_XGB_CLEAN_B_v1`, `NPA_LGBM_B_v1`) | `scratch/npa_phase_b/models/` | Centralized full-train (`194,762` rows) upper-bound reference | Centralized (not FL, not DP) | XGB Val ROC-AUC `0.7548`, Test ROC-AUC `0.7542` | Offline benchmark reference only. |

### 4.3 Quarantined Research Models & Offline Future Work
- **AgentDS Models (Quarantine in R1)**: `AGENTDS_TXN_FRAUD_v1` (26 features, 68 trees), `AGENTDS_CREDIT_DEFAULT_v1` (22 features, 250 trees), and 7 AgentDS FL candidates (`FRAUD_W14_R01`..`FRAUD_W19_R06`, `CREDIT_RETRO_R01`) in `models/research/agentds/`.
- **SynSEPA Model (Quarantine in R1)**: `SYNSEPA_APP_v1` (25 features, 205 trees) in `models/research/synsepa/`.
- **ATO & Mule (Offline Future Work — Permanently Excluded from Operational Serving)**: `New_ATO_Dataset/New_ATO_Dataset/trained_models_v2/xgboost_improved_fraud_model.json` and `fodder/graph_ring_detection.py`.

---

## 5. Deep Dataset-Use Audit & Data-Partition Availability

### 5.1 Original APP Dataset (`dataset_paysim/` & `app_fl/sites_data/`)

- **Files**:
  - Raw PaySim: `dataset_paysim/original/dataset_paysim.csv` (`493,534,783 B`, 11 columns, `6,362,604` rows, `step=1..743`, ~31 simulated days at 1 hour/step).
  - Processed APP dataset: `dataset_paysim/processed/app_fraud_dataset.csv` (`1,884,405,712 B`, 52 columns, `6,362,604` rows).
  - Cached FL splits: `app_fl/sites_data/cached_splits/{global_val,global_test}.pkl`, `client_{1,2,3}/local_{train,val}.pkl`, `client_{1,2,3}/feedback.db`.
- **License & Rights**: PaySim is an academic synthetic mobile-money simulator dataset (Lopez-Rojas et al., CC BY-SA 4.0 on Kaggle), extended locally with synthetic APP behavioral/telephony/CoP features (`dataset_paysim/synthetic_app_features.py`). **Cleared for academic capstone experimentation** (with mandatory attribution and explicit disclosure that APP scenario signals are synthetically augmented, not real bank logs).
- **Feature Schema & Target**:
  - **39 ablated features** (`serving/model/feature_schema.json`).
  - **Target**: `app_fraud_label` (`8,845` positives overall = `0.1390%`, comprising `8,197` original PaySim `isFraud` + `648` additional synthetic APP rule-labeled positives).
- **Exact Chronological Breakdown & Prior Exposure Ledger**:

| Step Band | Approx. Days | Total Rows | `app_fraud_label=1` | `isFraud=1` | Historical Exposure & Status |
|---|---|---:|---:|---:|---|
| `step 1..500` | Days 1–20.8 | `6,061,801` | `6,169` | `5,555` | **EXPOSED**: Trained `APP_B_v1` centrally (`train_model.py`). Subsampled into `client_{1,2,3}/local_train.pkl` (`step 1..550`) + `feedback.db` (`361` consumed rows, `used_in_fl_round=2`). |
| `step 501..550` | Days 20.9–22.9 | `104,212` | `510` | `504` | **EXPOSED** *(Discrepancy Alert)*: `dp_accountant_state.json` claims `APP_B_v1` used `steps <= 500`, **but `dataset_paysim/train_model.py:45` actually used `step <= 550`**, and `bank_partitioner.py:86` also placed `step <= 550` in `local_train.pkl`! |
| `step 551..600` | Days 23.0–25.0 | `93,026` | `559` | `546` | **EXPOSED (`tune_val`)**: Used in `train_model.py` (`val_mask`) and in `APP_FL_v1`..`v12` as `tune_val` (`93,026` rows) for leaf-step & residual-scale selection. |
| `step 601..650` | Days 25.1–27.1 | `22,739` | `579` | `575` | **EXPOSED (`gate_val`)**: Used in `train_model.py` (`val_mask`) and in `APP_FL_v1`..`v12` as `gate_val` (`22,739` rows) for promotion gating & threshold calibration. |
| `step 651..700` | Days 27.1–29.2 | `69,409` | `542` | `531` | **EXPOSED (`global_test` part 1)**: Already evaluated and logged in `train_model.py` and in `metadata.json` (`untouched_test_*`) for `APP_FL_v1`..`v10` & `APP_FL_SAMP_v1`. |
| `step 701..743` | Days 29.2–31.0 | `11,417` | `486` | `486` | **EXPOSED (`global_test` part 2)**: Already evaluated alongside `step 651..700` (`80,826` rows total, `1,028` positives). |

- **Three-Bank Partitioning & Chronology Assessment**:
  - `nameOrig` has `6,353,291` unique IDs across `6,362,604` rows (~1.001 txns/customer — essentially no multi-transaction customer histories). Therefore, 3-bank partitioning uses `app_fl/simulation/bank_partitioner.py` non-IID demographic/institutional rules (`client_1` Retail/Young, `client_2` Senior/Affluent, `client_3` Commercial/Self-Employed).
  - Real hourly chronology (`step 1..743`) natively supports simulated 7-day (`168`-step) delayed label verification.
- **Data-Partition Availability & Scientific Honesty Blocker for APP (R3–R5)**:
  - **Finding**: Every step band in `app_fraud_dataset.csv` (`1..743`) has already been touched by either `APP_B_v1` training (`<=550`), historical validation/calibration (`551..650`), or previously reported test evaluations (`651..743`).
  - **What IS legitimately usable**:
    - `app_fl/sites_data/client_{1,2,3}/feedback.db` currently has only `391` rows (`361` already consumed, `30` `UNCERTAIN`).
    - For R3–R5 delayed-verification simulation and APP FL demonstration, `step 551..600` (`93,026` rows, `559` pos) — which was NOT used to train `APP_B_v1` (`<=550`) — can cleanly serve as a **post-baseline simulated bank-stream / delayed-feedback window** (partitioned across `client_1/2/3`), with `step 601..650` (`22,739` rows, `579` pos) as validation/calibration, and `step 651..743` (`80,826` rows, `1,028` pos) reported honestly as a **`PREVIOUSLY_INSPECTED_RETROSPECTIVE_BENCHMARK`** (never labeled a pristine/blind holdout!).
    - Additionally, `dp_accountant_state.json`'s `prior_privacy_scope` text must be corrected to state `historical steps <= 550` (not `<= 500`) whenever DP scope is displayed.

### 5.2 Original NPA Dataset (`New_NPA_Dataset/NPA/` & `scratch/npa_phase_*`)

- **Files**:
  - Raw: `New_NPA_Dataset/NPA/application_train.csv` (`166,133,370 B`, `307,511 x 122`), `bureau.csv` (`170,016,717 B`, `1,716,428` rows), plus root `NPA COMPILED.zip` (`120,415,618 B`).
  - Preprocessed C2.1 artifacts: `scratch/npa_phase_c2_1/results/{X_ref,X_val,X_client_1,X_client_2,X_client_3}.joblib` + `y_*.npy` + `split_manifests/c2_1_split_manifest.json`.
- **Feature Schema & Target**:
  - **35 features** (`NPA_35_FEATURES` in `npa_fl/common/config.py`: 29 numerical + 6 categoricals), preprocessed strictly via reference-fitted `ReferencePreprocessor` (`serving/npa_model/reference_preprocessor.json`).
  - **Target**: `TARGET` = binary loan repayment difficulty indicator (`8.346%` prevalence among `278,232` filtered Cash loans).
- **Exact Partition & Prior Exposure Ledger**:

| Partition | Rows | Positives (`TARGET=1`) | Default Rate | Historical Exposure & Governance Status |
|---|---:|---:|---:|---|
| `Reference` (`C2.1`) | `38,952` | `3,251` | `8.35%` | **EXPOSED**: Trained `NPA_REF_LGBM_50` and fitted `ReferencePreprocessor`. |
| `Private Pool — client_1` (Commercial Prime) | `33,270` | `2,440` | `7.33%` | **LOCKED (`safari_npa_c2_private_pool_v1`)**: Used in archived non-private C2.2/C2.3 experiments; fail-closed protected against unauthorized DP-FL (`is_protected_data_location()`). |
| `Private Pool — client_2` (NBFC Mid-Tier) | `38,847` | `2,927` | `7.53%` | **LOCKED (`safari_npa_c2_private_pool_v1`)**: Same as `client_1`. |
| `Private Pool — client_3` (Regional High-Risk) | `83,693` | `7,637` | `9.13%` | **LOCKED (`safari_npa_c2_private_pool_v1`)**: Same as `client_1`. |
| `PHASE_B_VAL` | `41,735` | `3,483` | `8.35%` | **EXPOSED**: Server validation set across Phase B, C2.1, C2.2, and C2.3. |
| `PHASE_B_TEST` | `41,735` | `3,483` | `8.35%` | **LOCKED FOR ALL C2.x FL (0 FL reads)**, **BUT EXPOSED IN PHASE B** by centralized baselines `NPA_XGB_CLEAN_B_v1` & `NPA_LGBM_B_v1` (`scratch/npa_phase_b/results/benchmark_summary.json`). Must NOT be called globally zero-touch; accurately described as *"untouched by all C2.x FL phases (previously benchmarked by centralized Phase B baselines)"*. |

- **Chronology & Delayed Verification Honesty**:
  - Home Credit `application_train.csv` is a **static origination snapshot** without real loan application dates or default timestamps. Therefore, any delayed 90-day credit verification in R3 MUST be explicitly labeled **`ASSUMED_SIMULATED_90D_MATURITY_SCHEDULE`** (simulated event arrival order over `SK_ID_CURR` — never represented as observed calendar timestamps).
- **CRITICAL NPA DATA-RIGHTS & EXECUTION BLOCKER**:
  - Kaggle *Home Credit Default Risk* is governed by a competition-specific proprietary agreement (not CC0/MIT). Historical Kaggle host statements noted restrictions on external academic publication outside the competition, and raw CSV redistribution is prohibited.
  - Per `npa_c2_4b4a_research_execution_decision.md`, **no new real-data NPA FL training may run** until the project owner confirms: (1) verbatim Kaggle Section 7 data-use terms permitting non-commercial academic capstone use, (2) download provenance attestation, and (3) explicit approval of Route A (`NPA_PUBLIC_RESEARCH_FL_V1`) or Route B (host-provisioned `Pilot-B Run 1`).
  - Until resolved, SAFARI can honestly serve `NPA_REF_LGBM_50` (`NON_PRIVATE_REFERENCE`), route NPA events through Policy V2, simulate delayed verification/feedback readiness cleanly (or run synthetic-only DP verification), and display NPA FL status honestly as **`REFERENCE_ONLY — DP-FL AWAITING OWNER DATA-USE & GOVERNANCE SIGN-OFF`** (zero fabricated NPA FL candidates).

### 5.3 External / Divergent Datasets (Quarantine Reference)
- **AgentDS-RetailBanking** (`datasets/external/agentds_retail_banking/`): License `CC BY-NC-SA 4.0` (non-commercial research). To be retired from active serving in R1.
- **SynSEPA** (`datasets/external/synsepa/`): License `CC BY 4.0` (HF commit `bf149669...`). To be retired from active serving in R1.

---

## 6. Complete SQLite Database Inventory (All 17 `.db` Files)

All `17` SQLite databases were inspected read-only (`mode=ro`) and SHA-256 hashed in `docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json`:

| Database Path | Category | Size (B) | Key Tables & Row Counts | R1 Disposition |
|---|---|---:|---|---|
| `app_fl/sites_data/client_1/feedback.db` | `ORIGINAL_APP` | `286,720` | `reviewed_transactions`: `131` (`121` consumed in round 2, `10` UNCERTAIN) | **RETAIN** |
| `app_fl/sites_data/client_2/feedback.db` | `ORIGINAL_APP` | `286,720` | `reviewed_transactions`: `130` (`120` consumed in round 2, `10` UNCERTAIN) | **RETAIN** |
| `app_fl/sites_data/client_3/feedback.db` | `ORIGINAL_APP` | `286,720` | `reviewed_transactions`: `130` (`120` consumed in round 2, `10` UNCERTAIN) | **RETAIN** |
| `serving/soc_data/safari_soc_demo.db` | `LEGACY_SOC_DEMO` | `192,512` | Cleaned Post-Phase 7 SOC DB (0 active ATO/Mule, dedup index active) | **RETAIN** (isolated demo store) |
| `serving/soc_data/backups/safari_soc_demo_backup_20261121T130059Z.db` | `LEGACY_SOC_DEMO` | `180,224` | Pre-cleanup SOC backup | **RETAIN** (backup) |
| `serving/research_data/agentds/orchestrator_state.db` + `banks/client_{1,2,3}/feedback.db` (4 DBs) | `AGENTDS_ONLY` | `7.6 MB` total | Phase 4 AgentDS simulation (`1,098` events, `1,116` predictions) | **RETIRE (ARCHIVE)** |
| `serving/research_data/agentds_phase5/orchestrator_state.db` + `banks/client_{1,2,3}/feedback.db` (4 DBs) | `AGENTDS_ONLY` | `201.9 MB` total | Phase 5 AgentDS weekly FL (`38,146` predictions consumed) | **RETIRE (ARCHIVE)** |
| `serving/research_data/agentds_phase7_demo/orchestrator_state.db` + `banks/client_{1,2,3}/feedback.db` (4 DBs) | `AGENTDS_ONLY` | `1.1 MB` total | Phase 7 interactive AgentDS demo sandbox | **RETIRE (ARCHIVE)** |

---

## 7. Backup and Rollback Plan

### 7.1 Current Preservation State
1. **Cryptographic Baseline Manifest Created**: [`docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json) records:
   - Exact Git branch (`main`), `HEAD` (`c51508e`), and full `git status --short` (`79` modified/deleted/untracked entries).
   - Full SHA-256 checksums for all **`65` critical model/registry/manifest files** (`models/app/**`, `serving/model/**`, `serving/npa_model/**`, `scratch/npa_phase_c2_1/models/**`, `scratch/npa_phase_c2_3/.../round_03_accepted/**`, `models/research/*/registry*.json`).
   - Full SHA-256 checksums for all **`17` SQLite `.db` files**.
   - Complete file-size and timestamp inventory for all untracked/gitignored directories (`dataset_paysim/`, `app_fl/sites_data/`, `New_NPA_Dataset/`, `New_ATO_Dataset/`, `fodder/`, `datasets/external/`, `serving/soc_data/`, `serving/research_data/`, `scratch/`, and root `.zip` archives).
2. **Why No Git Branch/Commit Was Written Inside R0**:
   - The read-only R0 sandbox properly blocks `.git/refs/` writes, AND `New_NPA_Dataset/` + `New_ATO_Dataset/` are not yet in `.gitignore`. Committing before hardening `.gitignore` would inject >1.5 GB of restricted Kaggle/ATO data into Git history.

### 7.2 Mandatory Pre-R1 Operator Snapshot Procedure (Before First R1 Code Edit)
1. **Harden `.gitignore`** by appending `New_NPA_Dataset/` and `New_ATO_Dataset/` (preserving local copies on disk, preventing Git tracking).
2. **Create a clean Git recovery snapshot branch** (code, configs, docs, and metadata only — zero raw datasets):
   ```powershell
   git checkout -b recovery/pre-r1-snapshot
   git add .gitignore serving/ frontend/ app_fl/ npa_fl/ scripts/ tests/ docs/ models/app/
   git commit -m "chore(recovery): pre-R1 code & APP/NPA baseline snapshot"
   git checkout -b recovery/safari-app-npa-restoration
   ```
3. **Create an external filesystem backup** outside OneDrive/Git (e.g., `C:\Backups\SAFARI_R0_20261121\`) containing:
   - `models/app/`, `serving/model/`, `serving/npa_model/`
   - `app_fl/sites_data/`, `serving/soc_data/`
   - `scratch/npa_phase_b/`, `scratch/npa_phase_c2_1/`, `scratch/npa_phase_c2_3/`, `scratch/npa_phase_c2_4b1/`, `scratch/npa_phase_c2_4b2/`
   - `docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json`

### 7.3 Rollback Procedure
- **Code Rollback**: `git checkout recovery/pre-r1-snapshot` (or revert individual files with `git checkout recovery/pre-r1-snapshot -- <path>`).
- **Model / Registry / DB Rollback**: Restore target folder from `C:\Backups\SAFARI_R0_20261121\` and verify SHA-256 parity against `docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json`.
- **Zero-Data-Loss Guarantee in R1**: R1 will archive/quarantine AgentDS & SynSEPA files rather than permanently deleting them, enabling instant restoration if any historical research comparison is needed later.

---

## 8. R0 Baseline Verification Test Evidence

All tests below were executed read-only against the unmodified workspace (no model or registry mutations):

| Verification Suite | Command | Result |
|---|---|---|
| **Backend Core Suite** (9 modules: `test_stage2a_model_threshold_consistency`, `test_stage2b_promotion_policy`, `test_stage4_serving_integration`, `test_differential_privacy`, `tests.npa.test_c2_1_foundation`, `tests.npa.test_s1_npa_serving_integration`, `test_d1_soc_mvp`, `test_soc_cleanup_dedup_and_grouping`, `test_phase2_bidirectional_routing`) | `.\venv\Scripts\python.exe -m unittest ...` | **`138 / 138` PASSED** (`26.869s`) |
| **Frontend Vitest Suite** (4 files: `routingInspector`, `socCleanupRefactor`, `socDashboard`, `phase7ResearchDashboard`) | `npm --prefix frontend test -- --run` | **`19 / 19` PASSED** (`9.14s`) |
| **Live APP Promotion Preflight Audit** (`APPModelRegistry.verify_model_for_promotion(..., APPROVED)`) | Read-only Python verification over all 13 `APP_FL_*` versions | **`11` FAIL** (`APP_FL_v1`..`v10`, `APP_FL_SAMP_v1`: threshold mismatch + non-DP); **`2` PASS** (`APP_FL_v11`, `APP_FL_v12`: `RECORD_LEVEL_DP`) |

*(Note: `tests/test_app_fl_e2e.py` was not invoked directly in R0 because its `test_09` uses Starlette's `TestClient` which hangs on Windows sandboxed sockets; APP serving endpoints are covered via ASGI in `test_stage4_serving_integration.py`.)*

---

## 9. Phase R1 Readiness Decision

### Decision: **SAFE TO PROCEED TO PHASE R1 (CONDITIONAL GO)**

**Why R1 is safe**:
- Both original model families (`APP_B_v1` + `app_fl/`, `NPA_REF_LGBM_50` + `npa_fl/`) and the Post-Phase 7 cleaned SOC dashboard are verified healthy (`138` backend + `19` frontend passing tests).
- The dependency boundary between `SHARED_REUSABLE_INFRASTRUCTURE` (Policy V2 router core, simulation clock/storage, Post-Phase 7 SOC deduplication/grouping) and `AGENTDS_ONLY` (AgentDS/SynSEPA models, adapters, weekly FL runner, `/api/v1/soc/research/*` endpoints) is cleanly mapped file-by-file.
- Full SHA-256 cryptographic baselines for all `65` critical model/registry artifacts and `17` SQLite DBs are recorded in [`docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json).

**Mandatory Guardrails & Blockers Carried Forward**:
1. **Pre-R1 Git Hygiene**: Add `New_NPA_Dataset/` and `New_ATO_Dataset/` to `.gitignore` and create the `recovery/pre-r1-snapshot` Git branch + external backup copy of gitignored `scratch/npa_phase_*` and `app_fl/sites_data/` before modifying code.
2. **NPA Data-Rights Blocker (Affects R4/R5, NOT R1–R2)**: Real-data NPA DP-FL remains blocked pending owner confirmation of Kaggle Home Credit Section 7 rules and execution-route selection. R1 (quarantine AgentDS/SynSEPA) and R2 (restore original APP/NPA routing & serving) are **NOT** blocked by this.
3. **APP Holdout Honesty (Affects R4/R5, NOT R1)**: PaySim `step > 650` (`global_test.pkl`) is a previously inspected retrospective benchmark, not a blind holdout; R4/R5 evaluation reporting must state this explicitly and fix the `steps <= 500` vs `<= 550` documentation mismatch.

**Recommended Scope for Phase R1 (Next Phase — Awaiting Authorization)**:
1. Harden `.gitignore` (`New_NPA_Dataset/`, `New_ATO_Dataset/`) and confirm backup snapshot.
2. Decouple and archive AgentDS & SynSEPA runtime modules, routers (`/api/v1/soc/research/*`), model registries (`models/research/*`), and simulation DBs (`serving/research_data/agentds*`) without deleting `SHARED_REUSABLE_INFRASTRUCTURE`.
3. Clean `serving/main.py` and `serving/routing/` so AgentDS models are no longer registered as default routed models, while preserving Policy V2 (`APP` + `NPA`), APP/NPA serving endpoints, and Post-Phase 7 SOC deduplication/incident grouping.
4. Re-run all original APP, NPA, Policy V2 routing, and SOC tests to prove zero regression after quarantine.
