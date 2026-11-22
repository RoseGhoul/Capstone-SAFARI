# SAFARI — Recovery Phase R1: AgentDS & SynSEPA Retirement Report

**Document ID**: `SAFARI_RECOVERY_R1_AGENTDS_RETIREMENT`  
**Date**: `2026-11-21`  
**Workspace**: `c:\Users\Harsh\OneDrive\Desktop\BOI_Hackathon`  
**Git Baseline**: Branch `main` @ commit `c51508e` (`Add ATO model artifacts and update SAFARI project`), `.gitignore` hardened prior to all R1 code edits.  
**Pre-R1 Rollback Snapshot**: `archive/recovery_snapshots/pre_r1_20261121/` (`610` files, `33,503,090` bytes, SHA-256 verified against `docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json`, dry-run restore verified).  
**Non-Destructive Archive**: `archive/retired_agentds_synsepa/` (`43` retired directories/files archived with `0` destructive deletions; `ARCHIVE_MANIFEST.json` verified `15 / 15` archived registry and SQLite DB hashes with `0` mismatches).

---

## 1. Executive Summary & Strict R1 Boundary Verification

Recovery Phase R1 has cleanly retired **AgentDS** (`AGENTDS_TXN_FRAUD_v1`, `AGENTDS_CREDIT_DEFAULT_v1`, Phase 4/5/6/7 AgentDS simulation/FL/lockbox/dashboard stack) and **SynSEPA** (`SYNSEPA_APP_v1` and compatibility audit endpoints) from SAFARI's active backend serving, Policy V2 intelligent router, reusable simulation infrastructure, and React SOC dashboard—**without destructive deletion** and **without mutating any original APP or NPA models, registries, privacy ledgers, or SOC deduplication/incident-grouping behavior**.

### R1 Boundary Compliance Checklist
- **No R2 mixed stream implemented**: R2 (`PaySim APP` + `Home Credit NPA` interleaved event stream) has **not** been started.
- **Zero models retrained & zero standalone classifiers trained**.
- **Zero FL rounds executed**.
- **Zero APP candidates promoted**: `models/app/registry_index.json` remains bit-identical (`deployed_inference_version = APP_B_v1`).
- **Zero restricted NPA training records accessed or modified**: `New_NPA_Dataset/` and `scratch/npa_phase_c2_1/results/X_client_*.joblib` were never opened, read, or altered.
- **Zero destructive deletions**: Every retired AgentDS and SynSEPA artifact was archived intact under `archive/retired_agentds_synsepa/`.

---

## 2. Pre-R1 Git Hygiene, Rollback Snapshot & Backup Verification

### 2.1 `.gitignore` Hardening (Completed Before First Code Edit)
Updated [`.gitignore`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/.gitignore) to explicitly exclude restricted/large untracked directories from Git tracking while preserving all local copies on disk:
- `New_NPA_Dataset/` (restricted Kaggle Home Credit Default Risk source data, ~`598 MB`)
- `New_ATO_Dataset/` (offline ATO research dataset & XGBoost artifacts, ~`1.17 GB`)
- `serving/research_data/` (retired AgentDS SQLite simulation databases, ~`210 MB`)
- Confirmed `archive/` was already ignored on line 17.
- Verified via `git status -sb` that none of these directories appear as untracked.

### 2.2 Git Branch & Working-Tree Status
- Existing Git state verified prior to edits: branch `main` @ `c51508e` with uncommitted Phase 2–7 / SOC Cleanup / NPA working-tree files (no pre-existing recovery branch was created in read-only R0).
- Attempting `git checkout -b recovery/pre-r1-snapshot` inside the restricted workspace sandbox returned `fatal: cannot lock ref 'refs/heads/recovery/pre-r1-snapshot'` (sandbox blocks `.git/refs/` writes).
- To guarantee reliable rollback covering **both modified tracked files, all uncommitted files, and essential gitignored artifacts** (which a branch pointer alone does not protect), a complete verified filesystem rollback snapshot was created under gitignored `archive/recovery_snapshots/pre_r1_20261121/`.

### 2.3 Verified Pre-R1 Rollback Snapshot (`archive/recovery_snapshots/pre_r1_20261121/`)
Contains:
- `files/`: Complete pre-R1 copies (`610` files, `33,503,090` bytes) of `.gitignore`, `docker-compose.yml`, `serving/` (including `serving/model/`, `serving/npa_model/`, `serving/soc_data/`), `frontend/` source & configs, `models/app/` (all 14 versions + `registry_index.json` + `dp_accountant_state.json`), `models/research/`, `app_fl/sites_data/` (`client_{1,2,3}/feedback.db`, round models, `partition_summary.json`), `npa_fl/`, `scripts/`, `tests/`, `docs/`, and non-raw `scratch/npa_phase_*` manifests/models/checkpoints (strictly excluding raw/protected `New_NPA_Dataset/` and `X_client_*.joblib`).
- `tracked_modifications_pre_r1.patch`: Full `git diff HEAD` patch of tracked modified files.
- `git_status_pre_r1.txt`: Exact pre-R1 working-tree status list.
- `snapshot_manifest.json`: Full SHA-256 inventory of all `610` backed-up files.
- `restore_pre_r1_snapshot.py`: Deterministic `--dry-run` / `--apply` rollback utility.

**Backup Verification Evidence**:
- Critical model/registry/manifest SHA-256 parity vs. R0 manifest: **`65 / 65` MATCHED (`0` mismatches)**.
- Essential APP client & SOC SQLite DB SHA-256 parity vs. R0 manifest: **`5 / 5` MATCHED (`0` mismatches)**.
- Temporary-directory restore dry-run (`6` critical files including `registry_index.json`, `dp_accountant_state.json`, `NPA_REF_LGBM_50.txt`, `serving/main.py`, `safari_soc_demo.db`, `client_1/feedback.db`): **`6 / 6` PASSED (`0` mismatches)**.
- Snapshot verifier command (`.\venv\Scripts\python.exe archive\recovery_snapshots\pre_r1_20261121\restore_pre_r1_snapshot.py --dry-run`): **`verified=610 restored=0 mode=dry-run`**.

---

## 3. All Files Changed, Created & Archived

### 3.1 Modified Files
| File | Summary of R1 Changes |
|---|---|
| [`.gitignore`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/.gitignore) | Added `New_NPA_Dataset/`, `New_ATO_Dataset/`, and `serving/research_data/` to prevent accidental staging/commits. |
| [`serving/main.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py) | Removed imports and `app.include_router(...)` mounts for all 5 AgentDS/SynSEPA research routers (`research_api_router`, `simulation_api_router`, `research_fl_api_router`, `research_eval_api_router`, `research_dashboard_api_router`). Preserved APP, NPA, SOC, and Policy V2 Routing routers intact. |
| [`serving/routing/schemas.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/schemas.py) | Removed `AGENTDS_TXN_FRAUD_v1` & `AGENTDS_CREDIT_DEFAULT_v1` from `ModelId`; removed AgentDS research request/response schemas and `RoutingDecisionResponse` research fields; added shared `BANK_IDS`; updated `CANDIDATE_CATALOG_VERSION` to `SAFARI_APP_NPA_CATALOG_v1.0` and default `source_dataset` to `safari_banking_stream`. |
| [`serving/routing/concept_catalog.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/concept_catalog.py) | Removed `agentds_txn_model_features`, `agentds_credit_model_features`, AgentDS evaluation branches, and stale AgentDS descriptions while preserving all canonical banking concepts for APP and NPA. |
| [`serving/routing/feature_catalog.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/feature_catalog.py) | Removed `mandatory_missing_or_incompatible_in_agentds` keys from `summarize_schema_compatibility()` while preserving APP-39 and NPA-35 feature compatibility records. |
| [`serving/routing/router_engine.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/router_engine.py) | Decoupled completely from `research_models.py`; removed `_get_research_adapter()`, `_evaluate_research_model()`, `analyze_research()`, and AgentDS routing/feedback branches; preserved full Policy V2 bidirectional routing (`R_m`, `S_m`, 7 gates A–G, 4 shortlisting modes, composite independence, silent-default protection) strictly for APP & NPA (ATO/Mule `NOT_INTEGRATED`). Kept `npa_inference_authorized=False` unchanged for R3 refactoring. |
| [`serving/routing/api.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/api.py) | Removed `research_router` (`/api/v1/soc/research/*`), AgentDS registry loading in `/policy`, and AgentDS sample loading in `/samples`; bound `/api/v1/soc/route/samples` to sanitized label-free `serving/routing/native_samples.json`. |
| [`serving/routing/__init__.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/__init__.py) | Removed retired AgentDS exports (`agentds_adapter`, `bank_partitioner`, `research_models`). |
| [`serving/routing/simulation/causality.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/simulation/causality.py) | Decoupled from AgentDS model IDs and Weeks 1–18 dates; configured domain verification delays for original `APP` (`7` days) and `NPA` (`90` days assumed maturity schedule). |
| [`serving/routing/simulation/storage.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/simulation/storage.py) | Decoupled from `..bank_partitioner` (imports `BANK_IDS` from `..schemas`), changed default root to `serving/simulation_data/app_npa`, and updated `get_feedback_summary()` to report original `APP` and `NPA` (plus any recorded model IDs) instead of hardcoded AgentDS IDs. |
| [`serving/routing/simulation/__init__.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/simulation/__init__.py) | Exported only reusable `BankLocalFeedbackStore`, `OrchestratorStateStore`, state machine, and causality utilities; removed AgentDS `engine`, `verifier`, and `api` imports. |
| [`frontend/src/App.tsx`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/App.tsx) | Retired routes/imports for AgentDS pages (`/research-inference`, `/bank-simulation`, `/federated-learning`, `/evaluation-governance`, `/research-demo`); mapped core APP/NPA SOC routes (`/`, `/alerts`, `/investigations`, `/routing`, `/models`, `/workbench`, `/governance`, `/demo`) with catch-all redirect to `/`. |
| [`frontend/src/components/Layout.tsx`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/components/Layout.tsx) | Retired AgentDS navigation entries; consolidated clean 7-item APP/NPA SOC primary sidebar (`Overview`, `Alert Center`, `Investigations`, `Intelligent Routing`, `Model Monitoring`, `APP / NPA Workbench`, `FL & Governance`) + collapsible `Advanced Tools` (`Demo Controls`). |
| [`frontend/src/pages/OverviewPage.tsx`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/pages/OverviewPage.tsx) | Removed `researchApi` calls, AgentDS `Pending Verifications` KPI, `AGENTDS_TXN_FRAUD`/`AGENTDS_CREDIT_DEFAULT` rows, Phase 5/6 FL verdict, and SynSEPA references; replaced with real APP/NPA operational model status and governance links. |
| [`frontend/src/pages/ModelMonitoringPage.tsx`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/pages/ModelMonitoringPage.tsx) | Removed hardcoded `AgentDS Research Baselines` and `Unpromoted Research FL Candidates` cards; kept live `APP`, restricted/reference `NPA`, and collapsible offline `ATO`/`MULE`. |
| [`frontend/src/pages/GovernancePage.tsx`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/pages/GovernancePage.tsx) | Removed `researchApi` calls, AgentDS Research Model Governance Console, and SynSEPA card; preserved original read-only APP & NPA FL/DP governance cards from `GET /api/v1/soc/governance`. |
| [`frontend/src/pages/RoutingInspectorPage.tsx`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/pages/RoutingInspectorPage.tsx) | Removed Section 2B AgentDS research cards and AgentDS copy; preserved Policy V2 bidirectional `R_m`/`S_m` bars, 7 eligibility gates, Gain/SHAP details, collapsible offline ATO/Mule, live APP prediction output, and honest restricted NPA status. |
| [`frontend/src/types/soc.ts`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/types/soc.ts) | Generalized `RoutingSampleItem.category` away from `AGENTDS_REAL_RECORD`. |
| [`frontend/src/test/socCleanupRefactor.test.tsx`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/test/socCleanupRefactor.test.tsx) | Removed retired `researchClient` mock; added assertions verifying AgentDS nav/status removal and redirect of retired URLs alongside all Post-Phase 7 grouped incident & ATO/Mule exclusion tests. |
| [`frontend/src/test/routingInspector.test.tsx`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/test/routingInspector.test.tsx) | Updated mock fixtures from AgentDS labels to clean APP/NPA native & sparse controls. |
| [`tests/test_soc_cleanup_dedup_and_grouping.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_soc_cleanup_dedup_and_grouping.py) | Pointed archived AgentDS/SynSEPA `FROZEN_PATHS` entries to `archive/retired_agentds_synsepa/...` so immutability continues to be verified alongside `models/app/registry_index.json` and offline ATO artifacts. |

### 3.2 Created Files
| File | Purpose |
|---|---|
| [`serving/routing/native_samples.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/native_samples.json) | 4 sanitized, strictly label-free APP/NPA/composite/sparse control events for `/api/v1/soc/route/samples`. |
| [`models/research/ARCHIVE_NOTICE.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/ARCHIVE_NOTICE.md) | Pointer documenting non-destructive archival of AgentDS and SynSEPA models. |
| [`tests/test_r1_agentds_retirement.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_r1_agentds_retirement.py) | Dedicated R1 automated verification suite (404 checks on retired APIs, router cleanliness, original APP/NPA/SOC serving, decoupled simulation storage, and full R0 SHA-256 preservation checks). |
| [`docs/SAFARI_RECOVERY_R1_AGENTDS_RETIREMENT.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/SAFARI_RECOVERY_R1_AGENTDS_RETIREMENT.md) | This Recovery Phase R1 completion report. |

### 3.3 Non-Destructively Archived Artifacts (`archive/retired_agentds_synsepa/`, 43 Items, 0 Deletions)
- **Models**: `models/research/agentds/`, `models/research/synsepa/`
- **AgentDS Simulation Databases**: `serving/research_data/agentds/`, `agentds_phase5/`, `agentds_phase7_demo/` (`12` SQLite DBs verified SHA-256 identical to R0)
- **External Datasets**: `datasets/external/agentds_retail_banking/`, `datasets/external/synsepa/`
- **Backend AgentDS-Only Modules**: `serving/routing/{agentds_adapter,bank_partitioner,research_features,research_models}.py`, `serving/routing/simulation/{engine,verifier,api}.py`, `serving/routing/research_fl/`, `serving/routing/research_eval/`
- **AgentDS/SynSEPA Scripts**: `scripts/{r1_download_agentds,r1_inspect_agentds,r1_run_routing_verification,phase2_evaluate_policies,phase3_train_agentds_models,phase4_run_bank_simulation,phase5_run_weekly_fl,phase6_cli,synsepa_compatibility_audit,synsepa_download}.py`
- **AgentDS/SynSEPA Backend Tests**: `tests/{test_r1_agentds_routing,test_phase3_agentds_inference,test_phase4_bank_simulation,test_phase5_weekly_fl,test_phase6_validation_and_promotion,test_phase7_dashboard_api,test_synsepa_compatibility_gate}.py`
- **AgentDS-Only Frontend Files**: `frontend/src/api/researchClient.ts`, `frontend/src/types/research.ts`, `frontend/src/pages/{ResearchInferencePage,BankSimulationPage,VerificationFeedbackPage,FederatedLearningPage,ModelEvaluationPage,EvaluationGovernancePage,ResearchDemoPage}.tsx`, `frontend/src/test/phase7ResearchDashboard.test.tsx`

*(Historical audit reports in `docs/` such as `docs/SAFARI_PHASE_*.md` and `docs/r1/` remain in `docs/` for academic auditability, fully decoupled from active runtime.)*

---

## 4. APIs Retired vs. Preserved

### 4.1 Retired API Mounts (All Verified `HTTP 404 Not Found`)
All 5 AgentDS / SynSEPA routers were unmounted from [`serving/main.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py):
- `/api/v1/soc/research/models`, `/samples`, `/analyze` (`research_api_router`)
- `/api/v1/soc/research/simulation/*` (`simulation_api_router`)
- `/api/v1/soc/research/fl/*` (`research_fl_api_router`)
- `/api/v1/soc/research/evaluation/*`, `/api/v1/soc/research/promotion/*` (`research_eval_api_router`)
- `/api/v1/soc/research/dashboard/*`, `/api/v1/soc/research/synsepa/*` (`research_dashboard_api_router`)

### 4.2 Preserved Active APIs (Verified Operational)
- **Original APP Serving & Registry**: `/`, `/health`, `/models`, `/models/app/features`, `/models/app/status`, `/predict`, `/predict/app`, `/predict/batch`, `/analyze`, `/feedback`, `/feedback/summary`, `/registry/models`, `/registry/promote`, `/registry/rollback`
- **Original NPA Reference Serving**: `/api/v1/npa/predict`, `/api/v1/npa/predict/batch`, `/api/v1/npa/model/info`, `/api/v1/npa/health`, `/predict/npa`
- **Policy V2 Intelligent Routing (Cleaned for APP & NPA)**: `/api/v1/soc/route/policy`, `/api/v1/soc/route/samples`, `/api/v1/soc/route/preview`, `/api/v1/soc/route/analyze`
- **Post-Phase 7 Cleaned SOC Operations (Deduplicated + Grouped Incidents)**: `/api/v1/soc/overview`, `/events`, `/incidents`, `/incidents/{id}`, `/alerts`, `/alerts/{id}`, `/cases`, `/cases/{id}`, `/feedback`, `/models`, `/governance`, `/workbench/*`, `/demo/*`

---

## 5. Preservation Verification (Cryptographic Parity vs. R0)

Verified automatically by `tests.test_r1_agentds_retirement.TestR1AgentDSRetirement.test_05_original_artifacts_bit_identical_to_r0_manifest_and_archives_intact`:

| Asset Group | Count Verified | SHA-256 Parity vs. R0 | Status |
|---|---:|---|---|
| Original APP registry (`registry_index.json`), DP accountant (`dp_accountant_state.json`), `APP_B_v1`, `APP_FL_v1`..`v12`, `APP_FL_SAMP_v1`, `serving/model/*` | `47` files | **100% BIT-IDENTICAL** | Preserved in place |
| Original NPA serving model (`serving/npa_model/*`) & `scratch/npa_phase_*` manifests/models/C2.3 checkpoints | `14` files | **100% BIT-IDENTICAL** | Preserved in place |
| APP partition summary & 3 bank client `feedback.db` files (`app_fl/sites_data/`) | `4` files | **100% BIT-IDENTICAL** | Preserved in place |
| Post-Phase 7 SOC demo DB (`safari_soc_demo.db`) & pre-cleanup backup | `2` files | **100% BIT-IDENTICAL** | Preserved in place |
| Archived AgentDS & SynSEPA registries (`models/research/*/registry*.json`) | `3` files | **100% BIT-IDENTICAL** | Archived in `archive/retired_agentds_synsepa/` |
| Archived AgentDS SQLite databases (`agentds`, `agentds_phase5`, `agentds_phase7_demo`) | `12` DBs | **100% BIT-IDENTICAL** | Archived in `archive/retired_agentds_synsepa/` |
| Offline ATO artifact (`New_ATO_Dataset/.../xgboost_improved_fraud_model.json`) & Mule (`fodder/`) | Preserved | **BIT-IDENTICAL** (`2a74fb2c...`) | Excluded from active SOC |

---

## 6. Verification & Test Evidence

| Verification Suite | Command | Result |
|---|---|---|
| **Core Backend & R1 Recovery Suite** (13 modules: `test_r1_agentds_retirement`, `test_stage2a_model_threshold_consistency`, `test_stage2b_promotion_policy`, `test_stage3_registry_transactions`, `test_stage4_serving_integration`, `test_differential_privacy`, `test_model_registry_lifecycle`, `test_tree_pruning`, `tests.npa.test_c2_1_foundation`, `tests.npa.test_s1_npa_serving_integration`, `test_d1_soc_mvp`, `test_soc_cleanup_dedup_and_grouping`, `test_phase2_bidirectional_routing`) | `.\venv\Scripts\python.exe -m unittest ...` | **`224 / 224` PASSED** (`45.41s`) |
| **Additional APP RDP & NPA Leaf-Trainer / DP Suite** (3 modules: `test_stage1_session_lineage_rdp`, `tests.npa.test_c2_2_leaf_trainer`, `tests.npa.test_c2_4b1_dp_implementation`) | `.\venv\Scripts\python.exe -m unittest ...` | **`79 / 79` PASSED** (`27.77s`) |
| **Combined Backend Total** (16 modules) | — | **`303 / 303` PASSED** |
| **Frontend Production Build** (`tsc -b && vite build`) | `npm --prefix frontend run build` | **PASS** (`0` TS errors, built in `6.62s`) |
| **Frontend Vitest Suite** (3 files: `routingInspector`: 2, `socCleanupRefactor`: 4, `socDashboard`: 6) | `npm --prefix frontend test -- --run` | **`12 / 12` PASSED** (`7.39s`) |
| **Post-Phase 7 SOC DB Health & Deduplication Check** | `.\venv\Scripts\python.exe scripts\cleanup_soc_demo_data.py --verify` | **`verified: true`**, `0` issues, `0` ATO/Mule active, `0` duplicates |
| **FastAPI Lifespan Startup & Health Verification** | In-process ASGI lifespan check on `serving.main:app` | **PASS** (`status=healthy`, `APP=APP_B_v1`, `NPA=NPA_REF_LGBM_50`, models=`['APP', 'ATO', 'MULE', 'NPA']`) |
| **Pre-R1 Rollback Snapshot Integrity Dry-Run** | `.\venv\Scripts\python.exe archive\recovery_snapshots\pre_r1_20261121\restore_pre_r1_snapshot.py --dry-run` | **PASS** (`verified=610`, `0` mismatches) |

---

## 7. Rollback Instructions

To restore the workspace to its exact pre-R1 state:

1. **Verify snapshot integrity first (read-only)**:
   ```powershell
   .\venv\Scripts\python.exe archive\recovery_snapshots\pre_r1_20261121\restore_pre_r1_snapshot.py --dry-run
   ```
2. **Restore all 610 pre-R1 code, config, model, registry, and essential DB files**:
   ```powershell
   .\venv\Scripts\python.exe archive\recovery_snapshots\pre_r1_20261121\restore_pre_r1_snapshot.py --apply
   ```
3. **If full AgentDS/SynSEPA large datasets and simulation DBs are also needed in their original paths**, move them back from `archive/retired_agentds_synsepa/` (mapping recorded in `archive/retired_agentds_synsepa/ARCHIVE_MANIFEST.json`):
   - `archive/retired_agentds_synsepa/serving/research_data/*` → `serving/research_data/`
   - `archive/retired_agentds_synsepa/datasets/external/*` → `datasets/external/`
4. **Optional Git branch checkpoint (outside sandbox)**: Once ready to commit checkpoints in Git (now that `.gitignore` excludes `New_NPA_Dataset/`, `New_ATO_Dataset/`, `serving/research_data/`, and `archive/`), you may create a recovery branch locally via `git checkout -b recovery/safari-app-npa-restoration` and stage only reviewed code/docs directories (never `git add -A`).

---

## 8. Remaining Blockers & Items Carried Forward (Not Modified in R1)

1. **Git Branch Creation Inside Restricted Sandbox (Operational Note)**: Creating new Git branches requires `.git/refs/` write access outside the sandbox; filesystem rollback snapshots under `archive/recovery_snapshots/pre_r1_20261121/` provide full pre-R1 rollback protection in the meantime.
2. **NPA Authorization Hardcode in Policy V2 Router (Deferred to R3)**: `serving/routing/api.py` still defaults `npa_inference_authorized=False` (preserving Phase 2 fail-closed behavior until R3 cleanly restores governed original APP & NPA routing/inference).
3. **NPA Dataset-Use Rights & Protected DP-FL Blocker (Deferred to R4/R5)**: Real-data Home Credit NPA DP-FL remains blocked pending owner verification of verbatim Kaggle rules and execution-route approval (`scratch/npa_phase_c2_4b2/reports/npa_c2_4b4a_research_execution_decision.md`).
4. **APP Holdout Disclosure & `step <= 550` Provenance Fix (Deferred to R2/R4/R5)**: PaySim `step <= 550` trained `APP_B_v1` (not `<= 500`), and `step > 650` (`global_test.pkl`) is a previously inspected retrospective benchmark—never to be recycled as new FL feedback or labeled a pristine holdout.
5. **Original APP Non-DP Candidate Preflight Failures (Deferred to R5)**: `APP_FL_v1`..`v10` and `APP_FL_SAMP_v1` remain preserved but unpromoted; `APP_FL_v11`/`v12` passed earlier record-level DP preflight and will be revalidated rather than assumed deployable.

---

**Phase R1 is COMPLETE. Stopping here and awaiting authorization to proceed to Recovery Phase R2 (Mixed PaySim-APP / Home Credit-NPA Event Stream).**
