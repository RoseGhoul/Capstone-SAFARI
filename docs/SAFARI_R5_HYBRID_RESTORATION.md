# SAFARI — Restoration of Original FedGBDT-Hybrid Federated Learning

- **Date:** 2026-11-22
- **Workspace:** `BOI_Hackathon` (architectural correction to Recovery Phases R5 and R6)
- **Primary Restored FL Algorithm:** **FedGBDT-Hybrid** — Hessian-weighted shared-tree Newton leaf refinement + bank-local residual-tree expansion via Flower (`dp_mode="off"`, `leaf_aggregation_mode="hessian"`, `local_trees_per_round=2`).
- **Privacy Classification:** **`NON_DP_FEDGBDT_HYBRID`** (`dp_enabled = False`; raw bank records stay physically bank-local, with zero formal DP epsilon claims).
- **Verdict:** **`SAFARI FEDGBDT-HYBRID CONDITIONALLY RESTORED — VALID TRAINING WITH DOCUMENTED PERFORMANCE LIMITATIONS`** *(Genuine 3-bank FedGBDT-Hybrid training, 4 → 10 tree growth, and strong retrospective evaluation improvements are verified end-to-end; production promotion remains blocked by SAFARI's non-DP policy `allow_non_dp_promotion=False`, retrospective PaySim test-origin exposure, and unresolved Home Credit NPA data-use authorization.)*

---

## 1. Why This Architectural Correction Was Performed

During Recovery Phase R5, a record-level differentially private fixed-topology leaf-refitting pipeline (`serving/fl_r5/`, candidate `APP_FL_R5_v1`) was executed instead of SAFARI's intended primary APP federated-learning algorithm. The project owner confirmed that **FedGBDT-Hybrid** — the original SAFARI algorithm documented in `FL_ALGORITHM_DECISION.md` and implemented across `app_fl/client/local_trainer.py`, `app_fl/client/app_fl_client.py`, and `app_fl/server/strategy.py` (producing historical `APP_FL_v1` `4 → 10` trees, `APP_FL_v2` `10 → 16` trees, `APP_FL_v3` `16 → 22` trees) — is the intended primary federated-learning method.

This correction:
1. Audited and verified the original FedGBDT-Hybrid codebase and historical model lineage.
2. Archived all obsolete R5-specific DP files in a verified rollback snapshot before removal.
3. Implemented and executed a genuine three-bank FedGBDT-Hybrid Flower round from `APP_B_v1` (`4` trees) → `APP_FL_HYBRID_R5_v1` (`10` trees) inside an isolated experiment workspace (`serving/simulation_data/r5_hybrid_experiment/`).
4. Reintegrated the SOC backend (`/api/v1/recovery/*`) and React dashboard (`frontend/src/`) to display **only** the restored FedGBDT-Hybrid experiment with honest non-DP privacy and governance disclosures.
5. Removed all obsolete R5-specific DP code, sandbox artifacts, tests, and reconciliation files from the active workspace while preserving 100% of shared original `app_fl/` modules and historical artifacts.

---

## 2. Original FedGBDT-Hybrid Implementation Audit

Direct codebase inspection confirmed the exact original SAFARI FedGBDT-Hybrid implementation in `app_fl/`:

| Original Module | Verified FedGBDT-Hybrid Mechanism |
| :--- | :--- |
| [`app_fl/client/local_trainer.py`](../app_fl/client/local_trainer.py) | Step 1: `refit_booster_leaves_newton(...)` performs class-balanced Newton-Raphson leaf refinement on shared trees (`newton_step_size=0.0625`, `newton_l2_reg=100.0`, `leaf_refit_decay=0.75`). Step 2: `LocalLightGBMTrainer.train_local_round(..., dp_mode="off")` grows `local_trees_per_round=2` new bank-local residual trees via `lgb.train(..., init_model=refitted_booster)` (`num_leaves=15`, `learning_rate=0.015`). |
| [`app_fl/client/app_fl_client.py`](../app_fl/client/app_fl_client.py) | `APPFlowerClient` loads only its bank-local SQLite `FeedbackDatabase`, runs local hybrid training, computes per-leaf Hessians, and returns serialized LightGBM parameters to Flower without ever transmitting raw bank rows. |
| [`app_fl/server/strategy.py`](../app_fl/server/strategy.py) | `LightGBMHybridFedStrategy` + `aggregate_boosters_hybrid(..., leaf_aggregation_mode="hessian")` performs Hessian-weighted aggregation of shared-tree leaf updates (`β_shared`), collects all bank-local residual trees (`+2` per bank = `+6` total), scales them (`α_res`), runs validation gating, and applies tree-cap pruning only when exceeding `max_total_trees=30`. |
| [`models/app/federated/APP_FL_v1/metadata.json`](../models/app/federated/APP_FL_v1/metadata.json) | Confirms historical Round 1 FedGBDT-Hybrid lineage: `APP_B_v1` (`4` trees) → `APP_FL_v1` (`10` trees: `4` shared refined + `6` residual), followed by `APP_FL_v2` (`16` trees) and `APP_FL_v3` (`22` trees). |

---

## 3. Verified Pre-Removal Rollback Snapshot

Before deleting any obsolete R5 DP files, a complete rollback archive was created and SHA-256 verified by `scratch/create_r5_dp_rollback_snapshot.py`:

- **Snapshot Directory:** `C:\Users\Harsh\.gemini\antigravity\brain\c7cd1bb4-fe1b-493b-a5f4-5ef9a3c20f91\scratch\r5_dp_rollback_snapshot_20261122\`
- **Files Archived:** `48` files (`serving/fl_r5/**`, `serving/simulation_data/r5_fl_sandbox/**`, `tests/test_r5_original_model_fl.py`, `docs/SAFARI_RECOVERY_R5_ORIGINAL_MODEL_FL.md`, `docs/SAFARI_RECOVERY_R6_R5_METRIC_RECONCILIATION.md`, plus pre-migration copies of `recovery_api.py` and frontend files, `git_status.txt`, and `git_diff.patch`).
- **SHA-256 Verification:** `48 / 48` exact matches (`0` mismatches) recorded in `rollback_manifest.json`.

---

## 4. Inventory of Removed Obsolete R5 DP Components vs Preserved Components

### Removed From Active Repository (After Replacement Validation)
| Removed Path | Reason |
| :--- | :--- |
| `serving/fl_r5/` (`__init__.py`, `readiness_audit.py`, `runner.py`) | Obsolete R5-specific record-level DP fixed-topology runner; replaced by `serving/fl_hybrid/`. |
| `serving/simulation_data/r5_fl_sandbox/` | Obsolete R5 DP sandbox artifacts (`APP_FL_R5_v1`, `r5_experiment_report.json`); replaced by `serving/simulation_data/r5_hybrid_experiment/`. |
| `tests/test_r5_original_model_fl.py` | Obsolete R5 DP test suite; replaced by `tests/test_r5_fedgbdt_hybrid.py`. |
| `docs/SAFARI_RECOVERY_R6_R5_METRIC_RECONCILIATION.md` | Obsolete R5 DP metric reconciliation; superseded by `docs/SAFARI_FEDGBDT_HYBRID_EXPERIMENT.md`. |
| `docs/SAFARI_RECOVERY_R5_ORIGINAL_MODEL_FL.md` | Replaced with a concise historical migration notice pointing to this restoration report and the verified rollback snapshot. |

### Explicitly Preserved Untouched
- **Shared Original `app_fl/` & `npa_fl/` Codebases:** All shared modules (`app_fl/client/local_trainer.py`, `app_fl/server/strategy.py`, `app_fl/common/dp_accountant.py`, `npa_fl/**`, and all historical DP/governance unit tests) remain 100% intact.
- **Production Models & Registries (`62/62` R0 SHA-256 Exact Match):** `models/app/registry_index.json` (`deployed_inference_version == "APP_B_v1"`), `models/app/baseline/APP_B_v1/**`, `models/app/federated/APP_FL_v1..v12/**`, `models/app/federated/APP_FL_SAMP_v1/**`, `models/app/dp_accountant_state.json`, and `serving/npa_model/NPA_REF_LGBM_50.txt`.
- **Historical & Operational Databases:** `app_fl/sites_data/client_{1,2,3}/feedback.db`, `serving/soc_data/safari_soc_demo.db` (`verified: true`), and all R2.1 (`r2_1_stream/`), R3 (`r3_routing/`), and R4 (`r4_feedback/`) stores.

---

## 5. New FedGBDT-Hybrid Implementation & Dashboard Migration Summary

- **Backend FL Package:** [`serving/fl_hybrid/`](../serving/fl_hybrid/) (`__init__.py`, `readiness_audit.py`, `runner.py`) implements the Section 6 training-sufficiency audit, approved non-cherry-picked `step 651..688` expansion (inference first, delayed verification second), three-bank Flower FedGBDT-Hybrid execution (`APP_B_v1` → `APP_FL_HYBRID_R5_v1`), fixed & calibrated evaluation with 95% CIs, and honest non-DP governance enforcement.
- **Dashboard API Migration:** [`serving/soc/recovery_api.py`](../serving/soc/recovery_api.py) now imports exclusively from `serving.fl_hybrid`, reads `serving/simulation_data/r5_hybrid_experiment/hybrid_experiment_report.json`, and contains zero references to `serving.fl_r5`, `APP_FL_R5_v1`, or R5 DP accounting.
- **Frontend UI Migration:** Updated `frontend/src/types/recovery.ts`, `FederatedLearningPage.tsx`, `GovernancePage.tsx`, `OverviewPage.tsx`, `ThreeBankVerificationPage.tsx`, `EndToEndDemoPage.tsx`, and `r6RecoveryDashboard.test.tsx`. Zero references to `APP_FL_R5_v1` remain in active UI code or payloads.
- **Verification Confirmation:** All dashboard endpoints (`/api/v1/recovery/*`), `tests.test_r5_fedgbdt_hybrid`, `tests.test_r6_soc_integration`, the full backend regression suite, `tsc -b && vite build`, `vitest run` (`15/15`), and live headless Chrome screenshots passed **after** `serving/fl_r5/` and `serving/simulation_data/r5_fl_sandbox/` were completely deleted.
