# SAFARI APP Federated Learning — Phase 3A: Production Promotion & Serving Architecture Audit

**Audit Date:** 2026-11-04  
**Phase:** Phase 3A (Read-Only Production Promotion & Serving Architecture Audit)  
**Target Modules Inspected:**
- [`app_fl/server/model_registry.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py)
- [`app_fl/client/model_manager.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py)
- [`app_fl/server/strategy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py)
- [`app_fl/server/validation.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/validation.py)
- [`app_fl/client/validation.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/validation.py)
- [`app_fl/orchestrator.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/orchestrator.py)
- [`app_fl/common/config.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/config.py)
- [`app_fl/common/schemas.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/schemas.py)
- [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py)
- [`serving/main.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py)
- [`serving/predictor.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py)
- [`serving/schema.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/schema.py)
- [`serving/model/feature_schema.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/model/feature_schema.json)
- [`models/app/registry_index.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/registry_index.json)
- [`tests/test_model_registry_lifecycle.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_model_registry_lifecycle.py)
- [`tests/test_app_fl_e2e.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_app_fl_e2e.py)

---

## 1. Executive Summary

This read-only architectural audit evaluates how a validated, differentially private federated LightGBM model in SAFARI APP Fraud Detection progresses through the lifecycle:

$$\texttt{CANDIDATE} \longrightarrow \texttt{VALIDATED} \longrightarrow \texttt{APPROVED} \longrightarrow \texttt{DEPLOYED}$$

and how it is served and rolled back in production. No source files, configurations, model artifacts (`APP_B_v1`, `APP_FL_v1`–`v10`), `registry_index.json`, feedback databases, or DP accountant states were modified during this investigation.

### High-Level Audit Findings
1. **Registry Storage, Locking & Pointer Separation (`PASS`):** [`APPModelRegistry`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L32-L547) enforces cross-process file locking (`.registry.lock`), atomic directory staging (`.tmp_{version}_{uuid}`), baseline immutability (`APP_B_v1`), and strict separation between `active_fl_version` (updated only on `APPROVED`) and `deployed_inference_version` (updated only on `DEPLOYED`).
2. **Startup Serving Bypass (`NEEDS CORRECTION`):** At FastAPI startup, [`serving/main.py` (L45–53)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L45-L53) and [`APPFraudPredictor.__init__` (L37–48)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L37-L48) **do not read `models/app/registry_index.json`**. Instead, the serving layer loads a static copy of the baseline model from `serving/model/model_ablated.pkl` and hardcodes `model_version = "APP_B_v1"`. Any model deployed via `POST /registry/promote` is lost upon service restart.
3. **Rollback & Supersede State Machine Dead-End (`NEEDS CORRECTION`):** In [`APPModelRegistry.VALID_PROMOTION_TRANSITIONS` (L52–69)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L52-L69), the only outgoing transition from `DEPLOYED` is `REJECTED` (a terminal state), and promoting a new model to `DEPLOYED` does not step down the previously `DEPLOYED` model to `APPROVED`. Consequently, a superseded federated model either remains marked `"deployed"` in its `metadata.json` or, if rejected, can never be rolled back to again.
4. **Threshold Overwrite Discrepancy (`NEEDS CORRECTION`):** While [`strategy.py` (L1011)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L1011) registers candidates with gate-calibrated thresholds (`strict_01_fpr`, `standard_10_fpr`), [`orchestrator.py` (L325–339)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/orchestrator.py#L325-L339) subsequently overwrites `metadata.json` outside the registry lock—resetting `strict_01_fpr` to the fixed baseline threshold (`0.998786`) and moving the gate-calibrated threshold to `calibrated_strict_01_fpr`. Because [`predictor.switch_deployed_version` (L114–118)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L114-L118) only reads `strict_01_fpr`, deploying an orchestrator-produced model silently drops its gate-calibrated threshold.
5. **Non-Atomic Hot-Swap & Missing Pre-Deployment Health/DP Gate (`NEEDS CORRECTION`):** [`promote_registry_model` (L270–308)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L270-L308) commits `DEPLOYED` to disk *before* [`predictor.switch_deployed_version`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L99-L118) attempts to load the artifact, and mutates `predictor` attributes in-place without a thread lock or canary inference check. Furthermore, `promote_model` does not verify DP accountant evidence or artifact loadability before approving/deploying a DP model.

---

## 2. Part A — Existing Model Lifecycle Audit

### A.1 End-to-End Lifecycle Trace

```mermaid
flowchart LR
    subgraph Training["Flower Round (strategy.py)"]
        A["Client Updates Aggregated"] --> B{"Validation Gate (df_gate_val)"}
    end
    subgraph Registry["APPModelRegistry (model_registry.py)"]
        C["CANDIDATE (Direct API/Test Registration)"]
        D["VALIDATED (Passed Gate)"]
        E["REJECTED (Terminal State)"]
        F["APPROVED (Updates active_fl_version)"]
        G["DEPLOYED (Updates deployed_inference_version)"]
    end
    B -- "Passed" --> D
    B -- "Failed" --> E
    C --> D
    C --> E
    D --> F
    D --> E
    F --> G
    F --> E
    G --> E
```

### A.2 Detailed Inspection of Lifecycle Operations

1. **Candidate Registration ([`app_fl/server/model_registry.py` L289–410](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L289-L410)):**
   - **Mechanism:** `APPModelRegistry.register_federated_model()` acquires an exclusive cross-process/cross-thread file lock (`_registry_lock()` at [`L83–115`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L83-L115) using `os.O_CREAT | os.O_EXCL`), checks that `version != "APP_B_v1"` ([`L312`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L312)) and does not already exist in `registry_index.json` or `models/app/federated/` ([`L345–349`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L345-L349)).
   - **Atomic Staging:** Writes `model.txt` (native LightGBM Booster), `model.pkl` (`BoosterWrapperClassifier` via [`save_booster_artifacts` at `model_manager.py` L190–208](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py#L190-L208)), and `metadata.json` (`ModelVersionMetadata` schema) into `.tmp_{version}_{uuid}`, then executes `os.replace(staging_dir, target_dir)` ([`L389`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L389)) and atomically updates `registry_index.json` ([`L393–394`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L393-L394)). If `_save_index` fails, the newly created `target_dir` is rolled back ([`L401–402`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L401-L402)).
   - **Pointer Safety:** Registration appends `version` to `idx["versions"]` without modifying `active_fl_version` or `deployed_inference_version`.

2. **Validation Status Assignment ([`app_fl/server/strategy.py` L947–1035](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L947-L1035)):**
   - **Mechanism:** `LightGBMHybridFedStrategy.aggregate_fit()` calls `validate_candidate_global_model()` ([`app_fl/server/validation.py` L68–165](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/validation.py#L68-L165)) on `df_gate_val` (`600 < step <= 650`, 22,739 rows).
   - **Gate Criteria:**
     1. `candidate_booster.num_feature() == 39` and `num_trees >= 1` ([`validation.py` L86–95](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/validation.py#L86-L95)).
     2. `cand_val_metrics["roc_auc"] >= 0.980` ([`L126`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/validation.py#L126)).
     3. `cand_val_metrics["pr_auc"] - ref_val_metrics["pr_auc"] >= -0.015` ([`L131–132`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/validation.py#L131-L132)).
     4. `cand_val_metrics["at_01_fpr"]["recall"] - ref_val_metrics["at_01_fpr"]["recall"] >= -0.020` ([`L138–139`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/validation.py#L138-L139)).
   - **Direct Status Registration Nuance:** Note that `strategy.py` does not register the model as `CANDIDATE` first and then call `promote_model(..., VALIDATED)`. Instead, if `passed` is `True`, `strategy.py` calls `register_federated_model(..., promotion_status=ModelPromotionStatus.VALIDATED)` directly ([`L1010`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L1010)); if `passed` is `False`, it registers with `promotion_status=ModelPromotionStatus.REJECTED` ([`L1027`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L1027)).

3. **Approval & `active_fl_version` Update ([`app_fl/server/model_registry.py` L412–493](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L412-L493)):**
   - Calling `promote_model(version, ModelPromotionStatus.APPROVED)` verifies `old_status == "validated"` (or idempotent `"approved"`), sets `meta["promotion_status"] = "approved"`, and sets `idx["active_fl_version"] = version` ([`L469–471`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L469-L471)).
   - Baseline `APP_B_v1` is blocked from becoming `APPROVED` (`PermissionError` at [`L424–425`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L424-L425)).
   - ** distinction between `active_fl_version` and `deployed_inference_version`:**
     - `active_fl_version` is the default parent model loaded by `LightGBMHybridFedStrategy.__init__` when `starting_version=None` ([`strategy.py` L789](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L789) $\rightarrow$ [`model_registry.py` L502](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L502)).
     - Inside a multi-round `run_federated_pipeline(num_rounds=R)` execution, `strategy.active_version` advances in memory from round to round (`strategy.py` L1016), while on-disk `active_fl_version` in `registry_index.json` only changes when `promote_model(..., APPROVED)` is explicitly called.
     - `deployed_inference_version` is exclusively for production inference serving and is **never** modified by `CANDIDATE`, `VALIDATED`, `APPROVED`, or `REJECTED`.

4. **Deployment & `deployed_inference_version` Update ([`app_fl/server/model_registry.py` L466–468](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L466-L468)):**
   - Calling `promote_model(version, ModelPromotionStatus.DEPLOYED)` requires `old_status == "approved"` (or idempotent `"deployed"`), sets `meta["promotion_status"] = "deployed"`, and updates `idx["deployed_inference_version"] = version` while leaving `active_fl_version` untouched.

5. **DP Metadata Survival Across Transitions (`PASS`):**
   - `promote_model()` reads the full JSON dict from `metadata.json` ([`L432–434`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L432-L434)), updates only `meta["promotion_status"]` ([`L463`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L463)), and writes the full dict back ([`L478–479`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L478-L479)). All `dp_metadata` fields survive every transition intact.

6. **Rejection of Invalid Lifecycle Transitions (`PASS`):**
   - `VALID_PROMOTION_TRANSITIONS` ([`L52–69`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L52-L69)) blocks `CANDIDATE -> APPROVED`, `CANDIDATE -> DEPLOYED`, `VALIDATED -> DEPLOYED`, and any transition out of `REJECTED`.
   - Active pointer protection ([`L440–451`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L440-L451)) blocks rejecting any version currently referenced by `active_fl_version` or `deployed_inference_version`.

7. **Can Deployed Models Be Rolled Back Safely Today? (`NEEDS CORRECTION`):**
   - **Gap A-1 (Rollback State Machine Dead-End):** When `APP_FL_v2` is promoted to `DEPLOYED`, the previously deployed model (`APP_B_v1` or an earlier `APP_FL_vX`) still has `"promotion_status": "deployed"` in its `metadata.json`. Rolling back to `APP_B_v1` via `promote_model("APP_B_v1", DEPLOYED)` only works because `"APP_B_v1"` still has `old_status == "deployed"` (triggering the idempotent bypass `if old_status != new_status.value:` at [`L454`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L454)), while leaving `APP_FL_v2` ALSO marked `"promotion_status": "deployed"` in its `metadata.json`! Even worse, `VALID_PROMOTION_TRANSITIONS` does not allow `DEPLOYED -> APPROVED`, so a superseded federated model cannot be cleanly stepped down to `APPROVED`; its only allowed transition is `DEPLOYED -> REJECTED`, which permanently locks it in a terminal state (`REJECTED -> set()`) so it can never be rolled back to again.
   - **Gap A-2 (Unprotected Post-Registration Metadata Mutation in `orchestrator.py`):** In [`app_fl/orchestrator.py` (L325–339)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/orchestrator.py#L325-L339), `run_federated_pipeline()` directly opens and overwrites `metadata.json` without acquiring `_registry_lock()`, and overwrites `thresholds["strict_01_fpr"]` and `thresholds["standard_10_fpr"]` with the fixed baseline thresholds (`0.998786` / `0.001162`), moving the candidate's gate-calibrated thresholds to `calibrated_strict_01_fpr` and `calibrated_standard_10_fpr`.

---

## 3. Part B — Existing Inference Architecture Audit

### B.1 Complete Inference Path Trace

| Question / Dimension | Current Implementation & Exact Code Reference | Audit Status |
| :--- | :--- | :---: |
| **1. How is the currently deployed model selected?** | At startup, [`serving/main.py` (L48–50)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L48-L50) reads `MODEL_DIR` (default `serving/model`) and instantiates `APPFraudPredictor(model_dir=model_dir)`, which hardcodes `model_version="APP_B_v1"` ([`serving/predictor.py` L37](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L37)). | **`NEEDS CORRECTION`** |
| **2. Does inference use the registry deployment pointer or a hardcoded path?** | **Hardcoded path at startup.** `APPFraudPredictor.__init__` loads `serving/model/model_ablated.pkl` and ignores `models/app/registry_index.json` (`deployed_inference_version`). The registry pointer is only used if an external caller invokes `POST /registry/promote` with `target_status="deployed"` while the server is running ([`serving/main.py` L284–290](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L284-L290)). If the server restarts, it reverts to `serving/model/model_ablated.pkl` (`APP_B_v1`). | **`NEEDS CORRECTION`** |
| **3. How is the model loaded?** | Startup (`load_model` at [`predictor.py` L73–97](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L73-L97)) tries `model_ablated.pkl` via `pickle.load` (`is_booster=False`), falling back to `model_ablated.txt` / `model.txt` via `lgb.Booster` (`is_booster=True`). Hot-swap (`switch_deployed_version` at [`predictor.py` L99–118](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L99-L118)) prefers `model.txt` via `lgb.Booster` (`is_booster=True`), falling back to `model.pkl`. | **`PASS WITH LIMITATIONS`** |
| **4. How are feature names and ordering validated?** | `load_schema()` ([`predictor.py` L49–72](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L49-L72)) loads the 39 feature names from `serving/model/feature_schema.json`. `prepare_features()` ([`L152–153`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L152-L153)) builds a 1-row DataFrame strictly ordered by `self.features`. However, `switch_deployed_version()` does not check that the newly loaded `lgb.Booster.feature_name()` matches `self.features`. | **`PASS WITH LIMITATIONS`** |
| **5. How are categorical features handled?** | `prepare_features()` ([`predictor.py` L141–163](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L141-L163)) normalizes `SALARY_ALIASES` and `EMPLOYMENT_ALIASES`, then casts `type`, `cop_result`, `salary_band`, and `employment_status` to `pd.CategoricalDtype(categories=CATEGORICAL_VOCABS[col], ordered=False)`, matching `align_and_validate_features()` in [`app_fl/client/validation.py` (L40–65)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/validation.py#L40-L65). | **`PASS`** |
| **6. How are missing and unexpected features handled?** | In [`serving/schema.py` (`TransactionInput`, L4–55)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/schema.py#L4-L55), `amount` is required (`gt=0`) and the remaining 38 features have defaults or automatic derivations (`round_amount_flag`, `first_time_payee`, `customer_avg_transaction`, `customer_max_transaction`, `amount_vs_average_ratio` at [`predictor.py` L125–140](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L125-L140)). `feature_coverage` tracks the fraction of the 39 features explicitly supplied by the caller ([`L148–149`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L148-L149)). Extra JSON keys are ignored by Pydantic and excluded by `{f: [data.get(f)] for f in self.features}`. | **`PASS`** |
| **7. How are thresholds selected?** | `predict()` ([`predictor.py` L204–205](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L204-L205)) reads `self.thresholds["strict_01_fpr"]` and `self.thresholds["standard_10_fpr"]`. During hot-swap, `switch_deployed_version` ([`L114–118`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L114-L118)) copies `strict_01_fpr` and `standard_10_fpr` from `metadata["thresholds"]`. Because `orchestrator.py` (L332–337) overwrites `strict_01_fpr` with `0.998786` and stores calibrated thresholds under `calibrated_strict_01_fpr`, calibrated thresholds on `APP_FL_v2`–`v10` are ignored during deployment. | **`NEEDS CORRECTION`** |
| **8. How are risk categories assigned?** | In [`predictor.py` (L207–218)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L207-L218): `raw_prob >= th_strict` $\rightarrow$ `CRITICAL_FRAUD` / `BLOCK_IMMEDIATE` (`prediction=1`); `raw_prob >= th_standard` $\rightarrow$ `ELEVATED_RISK` / `STEP_UP_AUTH_REQUIRED` (`prediction=0`); else `LOW_RISK` / `ALLOW` (`prediction=0`). | **`PASS`** |
| **9. Is model version information included in prediction responses?** | Yes. `PredictionResponse` ([`serving/schema.py` L60](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/schema.py#L60)) returns `model_version`, `AnalyzeResponse` ([`serving/main.py` L180](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L180)) embeds `model_version` in `models["APP"]`, and `/health`, `/`, `/models`, and `/models/app/status` expose `model_version` / `active_version`. However, `/models/app/status` ([`L132–141`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L132-L141)) still returns static baseline metrics from `feature_schema.json` and omits DP metadata. | **`PASS WITH LIMITATIONS`** |
| **10. Can model reloads occur safely without interrupting inference?** | **No.** `switch_deployed_version()` ([`predictor.py` L99–118](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L99-L118)) mutates `self.model`, `self.is_booster`, `self.model_version`, and `self.thresholds` sequentially in place without a lock, pre-swap canary check, or atomic state-reference swap. Moreover, `/registry/promote` ([`serving/main.py` L281–290](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L281-L290)) writes `DEPLOYED` to disk *before* calling `switch_deployed_version()`, risking split-brain state if loading fails. | **`NEEDS CORRECTION`** |

---

## 4. Part C — Differential Privacy Metadata at Deployment Audit

### C.1 Current DP Metadata Generation & Validation
1. **At Candidate Registration ([`app_fl/server/model_registry.py` L315–339](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L315-L339)):**
   - If `dp_metadata is None`, defaults to `{"dp_enabled": False, "dp_mode": "off"}`.
   - If `dp_enabled` is `True`, checks only that `dp_mode in ("record_level", "client_level")` and that the 4 keys `("adjacency_model", "noise_multiplier", "delta", "cumulative_epsilon")` exist and are non-`None`.
2. **Legacy Registered Models (`APP_B_v1`, `APP_FL_v1`–`APP_FL_v10`):**
   - Inspection of [`models/app/baseline/APP_B_v1/metadata.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/metadata.json) and [`models/app/federated/APP_FL_v10/metadata.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/federated/APP_FL_v10/metadata.json) shows that models created before Phase 2 have no `"dp_metadata"` field in their on-disk JSON files.
3. **At Promotion & Deployment ([`app_fl/server/model_registry.py` L412–493](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L412-L493) & [`serving/main.py` L270–308](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L270-L308)):**
   - **Critical Gap:** Neither `promote_model()` nor `switch_deployed_version()` inspects or validates `dp_metadata`. A model with `"dp_enabled": true` but missing accountant evidence, `budget_exhausted: true`, negative/NaN $\varepsilon$, or unzeroed `leaf_count` in `model.txt` is currently not distinguished or blocked during `VALIDATED -> APPROVED -> DEPLOYED`.

### C.2 Required Four-Way Classification & Minimum Evidence for DP Approval

Before any model can transition to `APPROVED` or `DEPLOYED`, the registry and serving layer must classify its privacy posture into one of four strict categories:

| Classification | Qualifying Criteria | Promotion / Deployment Policy |
| :--- | :--- | :--- |
| **`NON_DP`** | `dp_metadata` is absent/`None`, or `dp_enabled == False` and `dp_mode == "off"`. | Allowed as a non-private model; API/status must report `dp_enabled: false, privacy_guarantee: "none"`. |
| **`RECORD_LEVEL_DP`** | `dp_enabled == True`, `dp_mode == "record_level"`, and passes **all** Minimum DP Verification Checks below. | Allowed as a Record-Level $(\varepsilon, \delta)$-DP model relative to `prior_model_version`. |
| **`CLIENT_LEVEL_DP`** | `dp_enabled == True`, `dp_mode == "client_level"`, and passes **all** Minimum DP Verification Checks below (with client-level clipping $C_{\text{client}}$). | Allowed as an experimental Client-Level $(\varepsilon, \delta)$-DP model relative to `prior_model_version`. |
| **`INVALID_DP_METADATA`** | Any model where `dp_enabled == True` or `dp_mode != "off"` that fails **any** Minimum DP Verification Check below. | **Hard-blocked (`ValueError`)** from being registered, `APPROVED`, or `DEPLOYED`. |

#### Minimum Metadata & Accountant Evidence Required Before Approving/Deploying a DP Model:
1. **Core Mode & Adjacency Fields:**
   - `dp_enabled is True`, `formal_dp_guarantee is True`, `dp_mode in ("record_level", "client_level")`, and `adjacency_model in ("add_remove", "replacement")`.
2. **Hyperparameter Sanity Bounds:**
   - `noise_multiplier > 0.0` (finite float), `0.0 < delta < 1.0`, `max_epsilon > 0.0`, `clip_norm_g > 0.0`, and for `record_level` DP, `clip_norm_h > 0.0`.
3. **RDP Accountant Mathematical & Budget Evidence:**
   - `0.0 < cumulative_epsilon <= max_epsilon` and `budget_exhausted is False`.
   - `cumulative_epsilon_classical >= cumulative_epsilon - 1e-6` and `optimal_rdp_order > 1.0`.
   - `accounted_rounds >= 1` and `isinstance(round_ledger, list)` with `len(round_ledger) == accounted_rounds`.
4. **Round-Level Lineage & Gate Evidence:**
   - `round_accounting` dict is present with `round_accounting["candidate_version"] == model_version`, `round_accounting["accepted"] is True`, `round_accounting["status"] == "completed"`, and `abs(round_accounting["cumulative_epsilon_after_round"] - cumulative_epsilon) < 1e-9`.
5. **Cross-Verification Against Persistent Accountant State (`dp_accountant_state.json`):**
   - When `dp_accountant_state.json` exists in `models_root` (or when an `RDPPrivacyAccountant` is attached), verify that a ledger entry exists for `candidate_version` with matching `server_round`, `noise_multiplier`, and `cumulative_epsilon_after_round`.
6. **Artifact Sanitization Verification (`model.txt` & `metadata.json`):**
   - In `record_level` DP mode, verify `training_sample_count == 0` and `positive_sample_count == 0` in `metadata.json`, verify `num_trees == round_accounting["num_trees"]`, and parse `model.txt` to confirm `all(leaf_count == 0)` across every tree.
7. **Explicit Centralized Prior Distinction (`APP_B_v1`):**
   - Verify `prior_model_version` is recorded (e.g., `"APP_B_v1"`) along with `prior_is_non_private_centralized` and `privacy_scope_note`, ensuring deployment metadata explicitly states that the $(\varepsilon, \delta)$-DP guarantee applies to federated updates and client communications relative to the fixed centralized `APP_B_v1` prior.

---

## 5. Part D — Proposed Production Promotion, Serving & Rollback Architecture

### D.1 Controlled Promotion & Rollback State Machine

```mermaid
stateDiagram-v2
    [*] --> CANDIDATE: register_federated_model()
    CANDIDATE --> VALIDATED: validate_candidate_global_model() PASS
    CANDIDATE --> REJECTED: Validation Gate FAIL
    VALIDATED --> APPROVED: promote_model(APPROVED)\n[Verifies Artifact + DP Evidence + Canary]\nUpdates active_fl_version
    VALIDATED --> REJECTED: promote_model(REJECTED)
    APPROVED --> DEPLOYED: promote_model(DEPLOYED)\n[Atomic Swap + Supersedes Prior DEPLOYED -> APPROVED]\nUpdates deployed_inference_version
    APPROVED --> REJECTED: promote_model(REJECTED)\n[Only if != active_fl_version]
    DEPLOYED --> APPROVED: Automatic step-down when superseded\nor rolled back to another version
    DEPLOYED --> REJECTED: promote_model(REJECTED)\n[Only after rolling back deployed_inference_version]
```

### D.2 Key Architectural Enhancements Required (Phase 3B–3E)

1. **Supersede & Rollback Support in `APPModelRegistry` (`app_fl/server/model_registry.py`):**
   - **Allow `DEPLOYED -> APPROVED` on Supersede/Rollback:** When a new version $V_{\text{new}}$ is promoted to `DEPLOYED` (and $V_{\text{old}} = \text{idx}[\text{"deployed\_inference\_version"}]$ is a federated model $V_{\text{old}} \neq V_{\text{new}}$ and $V_{\text{old}} \neq \text{"APP\_B\_v1"}$), automatically transition $V_{\text{old}}$'s status in its `metadata.json` from `"deployed"` back to `"approved"` inside the same atomic `_registry_lock()` transaction. This prevents multiple federated models from claiming `"promotion_status": "deployed"` simultaneously and keeps $V_{\text{old}}$ in `"approved"` status so it can be cleanly re-deployed during a rollback!
   - **Track Deployment Lineage in `registry_index.json`:** Maintain `"previous_deployed_inference_version"` and an append-only `"deployment_history"` list (recording `timestamp`, `from_version`, `to_version`, `action` [`"deploy"` | `"rollback"`], `dp_classification`, `reason`) in `registry_index.json` while keeping `"baseline_version"`, `"active_fl_version"`, `"deployed_inference_version"`, and `"versions"` 100% backward-compatible.
   - **Dedicated `rollback_deployed_model(target_version: Optional[str] = None, reason: str = "manual_rollback")` Method:**
     - If `target_version` is omitted, defaults to `idx.get("previous_deployed_inference_version") or "APP_B_v1"`.
     - Verifies that `target_version` is either `"APP_B_v1"` or an existing federated model with status `"approved"` (or `"validated"` if emergency rollback to seed `APP_FL_v1` is requested after approval), verifies its artifact integrity and canary prediction, updates `deployed_inference_version` to `target_version`, steps down the outgoing federated model to `"approved"`, and records the rollback event in `deployment_history`.

2. **Pre-Approval & Pre-Deployment Verification Gate (`verify_model_for_promotion`):**
   - Before `promote_model()` transitions any model to `APPROVED` or `DEPLOYED`:
     1. **Artifact & Schema Integrity Check:** Verify `model.txt` and `metadata.json` exist; load `lgb.Booster(model_file=txt_path)`; verify `booster.num_feature() == 39`, `booster.feature_name() == APP_MODEL_B_FEATURES`, and `booster.num_trees() >= 1`; verify `verify_shared_tree_topology(baseline_booster, booster, num_shared_trees=4)` passes.
     2. **DP Metadata & Accountant Evidence Verification:** Run `classify_and_verify_dp_metadata(meta, booster, models_root)`. If the model claims DP (`dp_enabled=True` or `dp_mode != "off"`) and fails any check in Section C.2, raise `ValueError` and block promotion.
     3. **Canary Inference Health Check:** Execute a deterministic 1-row prediction on a valid 39-feature synthetic dataframe and assert that the output probability $p \in [0.0, 1.0]$ is finite (`np.isfinite(p)`).
     4. **Threshold Integrity Check:** Fix [`app_fl/orchestrator.py` (L332–337)](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/orchestrator.py#L332-L337) so that `thresholds` in `metadata.json` preserves the model's gate-calibrated thresholds under `strict_01_fpr` and `standard_10_fpr` (while also recording `fixed_baseline_strict_01_fpr: 0.998786` and `fixed_baseline_standard_10_fpr: 0.001162` for reference) and acquires `_registry_lock()` when updating `metadata.json`.

3. **Registry-Backed Serving & Copy-on-Write Atomic Reload (`serving/predictor.py` & `serving/main.py`):**
   - **Registry-Aware Startup:** Update `APPFraudPredictor.__init__` and `serving/main.py` `lifespan` so that when `models_root` (`models/app/registry_index.json`) is present (and no explicit `MODEL_DIR` override forcing legacy standalone mode is set), `APPFraudPredictor` resolves `deployed_inference_version` from `APPModelRegistry` at startup and loads that exact version, its thresholds, and its `dp_metadata`. If `models/app/registry_index.json` is not mounted (e.g., standalone container with only `/app/model`), fall back cleanly to `model_dir`.
   - **Immutable Snapshot Atomic Swap (`_ModelSnapshot`):**
     - Store active serving state in an immutable `_ModelSnapshot` object (`model`, `is_booster`, `model_version`, `thresholds`, `metadata`, `dp_classification`, `dp_summary`, `loaded_at`).
     - In `switch_deployed_version()` (and `reload_from_registry()`), load the new booster, validate its 39-feature schema and DP metadata, and run a canary prediction on the new snapshot **before** acquiring `self._swap_lock` (`threading.RLock`) to atomically swap `self._snapshot = new_snapshot`.
     - In `predict()`, capture `snap = self._snapshot` once at the top of the method. Concurrent in-flight requests never see a partially mutated predictor, and failed reloads leave the existing `self._snapshot` 100% untouched.
   - **Two-Phase Commit Between Registry & Predictor in `/registry/promote` and `/registry/rollback`:**
     - When `POST /registry/promote` is called with `target_status == "deployed"`:
       1. Validate and stage-load the candidate snapshot via `predictor.prepare_snapshot(version_dir, version_name, meta)` (which runs artifact, schema, DP, and canary checks).
       2. Call `reg.promote_model(version, ModelPromotionStatus.DEPLOYED)`.
       3. Commit the pre-verified snapshot in memory via `predictor.commit_snapshot(new_snapshot)`.
     - Provide a dedicated `POST /registry/rollback` endpoint in `serving/main.py` to trigger atomic registry + serving rollback with full audit logging.
   - **Enriched Model & DP Telemetry in Serving Responses:**
     - Update `/models/app/status`, `/health`, and `/registry/models` to report `deployed_inference_version`, `active_fl_version`, `promotion_status`, `dp_classification` (`NON_DP` / `RECORD_LEVEL_DP` / `CLIENT_LEVEL_DP`), and sanitized `dp_summary` (including `cumulative_epsilon`, `delta`, `adjacency_model`, `prior_model_version`, and `privacy_scope_note`).

---

## 6. Part E — Comprehensive Testing Strategy (For Phase 3E)

All tests must execute inside isolated `tempfile.TemporaryDirectory` workspaces and never touch production `models/app/registry_index.json`, `APP_B_v1`, `APP_FL_v1`–`v10`, `dp_accountant_state.json`, or `feedback.db`:

| # | Test Category | Specific Test Cases to Implement in `tests/test_production_promotion_serving.py` |
| :---: | :--- | :--- |
| **1** | **Candidate Registration** | Register non-DP and DP candidates in an isolated registry; verify `promotion_status == "candidate"`, staging cleanup, and unchanged `active_fl_version` / `deployed_inference_version`. |
| **2** | **Validation** | Verify transition `CANDIDATE -> VALIDATED` when gate criteria pass and `CANDIDATE -> REJECTED` when gate criteria fail; verify calibrated thresholds are preserved in `metadata.json`. |
| **3** | **Approval** | Verify `VALIDATED -> APPROVED` updates `active_fl_version` while leaving `deployed_inference_version` unchanged; verify pre-approval artifact, 39-feature schema, canary, and DP checks run. |
| **4** | **Deployment** | Verify `APPROVED -> DEPLOYED` updates `deployed_inference_version`, preserves `active_fl_version`, steps down any previously deployed federated model from `DEPLOYED -> APPROVED`, and records `previous_deployed_inference_version` and `deployment_history`. |
| **5** | **Inference Using Deployed Federated Model** | Start `APPFraudPredictor` / FastAPI `TestClient` pointed at an isolated registry where `APP_FL_v2` (DP-trained) is `DEPLOYED`; verify startup automatically loads `APP_FL_v2` from `registry_index.json` (not hardcoded `APP_B_v1`), applies `APP_FL_v2`'s calibrated thresholds, and returns `model_version="APP_FL_v2"` in `/predict`, `/predict/batch`, `/analyze`, `/health`, and `/models/app/status`. |
| **6** | **DP Metadata Validation** | Verify clean classification of `NON_DP`, `RECORD_LEVEL_DP`, and `CLIENT_LEVEL_DP`; verify `prior_model_version="APP_B_v1"` scope note is preserved; verify cross-check against `dp_accountant_state.json`. |
| **7** | **Invalid Candidate Rejection** | Verify that candidates with `CANDIDATE` or `VALIDATED` status cannot jump directly to `DEPLOYED`; verify that models claiming `dp_enabled=True` with missing `round_accounting`, `cumulative_epsilon > max_epsilon`, `budget_exhausted=True`, or non-zero `leaf_count` in `model.txt` are classified as `INVALID_DP_METADATA` and rejected at registration/approval/deployment. |
| **8** | **Rollback** | Deploy `APP_FL_v2`, then deploy `APP_FL_v3`, then roll back to `APP_FL_v2`, and finally roll back to `APP_B_v1` (via both `APPModelRegistry.rollback_deployed_model()` and `POST /registry/rollback`); verify `deployed_inference_version`, `predictor.model_version`, `thresholds`, and `metadata.json` statuses (`APPROVED` vs `DEPLOYED`) remain consistent and `APP_FL_v2` can be re-deployed again after rollback. |
| **9** | **Missing or Corrupted Model Artifacts** | Delete or corrupt `model.txt` / `metadata.json` for an approved model and attempt deployment; verify promotion fails with `FileNotFoundError` / `ValueError`, `registry_index.json` remains on the prior `deployed_inference_version`, and the active predictor continues serving uninterrupted. |
| **10** | **Concurrent Model Reloads** | Run a `ThreadPoolExecutor` firing 100 concurrent `/predict` requests while simultaneously executing multiple `switch_deployed_version` / `/registry/promote` and `/registry/rollback` calls between `APP_B_v1` and `APP_FL_v2`; assert zero exceptions, zero mixed `(model_version, thresholds)` states, and 100% valid `PredictionResponse` payloads. |
| **11** | **Feature Schema Mismatch** | Train a dummy LightGBM booster with 38 features or mismatched feature names and attempt to approve/deploy or load into `APPFraudPredictor`; verify it is rejected before replacing the active model. |
| **12** | **Existing Baseline Inference Regression** | Verify that with `deployed_inference_version = "APP_B_v1"`, predictions, probabilities, thresholds (`0.998786` / `0.001162`), risk levels, and risk drivers on standard legitimate and coached APP fraud test payloads remain bit-for-bit identical to the existing baseline behavior, and all 20 protected production files retain identical SHA-256 hashes. |

---

## 7. Summary of Classified Findings & Code References

| ID | Component | File & Line Reference | Classification | Summary of Finding |
| :---: | :--- | :--- | :---: | :--- |
| **P3-01** | Registry Locking & Atomic Registration | [`app_fl/server/model_registry.py` L83–115, L289–410](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L289-L410) | **`PASS`** | Cross-process file lock, staging directory `.tmp_`, atomic `os.replace`, rollback on index failure, and baseline immutability are properly implemented. |
| **P3-02** | Training vs. Serving Pointer Separation | [`app_fl/server/model_registry.py` L465–472](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L465-L472) | **`PASS`** | `APPROVED` updates only `active_fl_version`; `DEPLOYED` updates only `deployed_inference_version`. |
| **P3-03** | DP Metadata Persistence Across Promotion | [`app_fl/server/model_registry.py` L432–480](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L432-L480) | **`PASS`** | `promote_model` preserves `dp_metadata` across all status transitions. |
| **P3-04** | Feature Alignment & Categorical Vocab Locking | [`serving/predictor.py` L120–165](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L120-L165) & [`app_fl/client/validation.py` L22–74](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/validation.py#L22-L74) | **`PASS`** | Exact 39 features in positional order with locked `CATEGORICAL_VOCABS` and alias normalization. |
| **P3-05** | Startup Model Selection in Serving API | [`serving/main.py` L45–53](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L45-L53) & [`serving/predictor.py` L37–48](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L37-L48) | **`NEEDS CORRECTION`** | Startup ignores `models/app/registry_index.json` (`deployed_inference_version`) and always loads `serving/model/model_ablated.pkl` (`APP_B_v1`). |
| **P3-06** | Supersede & Rollback Lifecycle Transitions | [`app_fl/server/model_registry.py` L52–69, L453–472](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L52-L69) | **`NEEDS CORRECTION`** | `DEPLOYED` can only transition to terminal `REJECTED`; superseding or rolling back a deployed federated model leaves stale `"deployed"` statuses or permanently blocks re-deployment. |
| **P3-07** | Post-Registration Threshold Overwrite | [`app_fl/orchestrator.py` L325–339](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/orchestrator.py#L325-L339) & [`serving/predictor.py` L114–118](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L114-L118) | **`NEEDS CORRECTION`** | `orchestrator.py` overwrites `thresholds["strict_01_fpr"]` with baseline `0.998786` outside `_registry_lock()`, causing `switch_deployed_version` to lose gate-calibrated thresholds. |
| **P3-08** | DP & Artifact Verification Gate on Approval/Deployment | [`app_fl/server/model_registry.py` L315–339, L412–493](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py#L412-L493) | **`NEEDS CORRECTION`** | `promote_model` does not verify artifact loadability, 39-feature schema, canary prediction, or comprehensive DP accountant & `leaf_count==0` invariants before approving/deploying. |
| **P3-09** | Atomic Hot-Swap & Transactional Promotion in Serving | [`serving/predictor.py` L99–118](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py#L99-L118) & [`serving/main.py` L270–308](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L270-L308) | **`NEEDS CORRECTION`** | `switch_deployed_version` mutates `predictor` attributes in place without a lock, and `/registry/promote` writes `DEPLOYED` to disk before verifying `switch_deployed_version` succeeds. |
| **P3-10** | Status & Telemetry Endpoints DP Visibility | [`serving/main.py` L132–141](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py#L132-L141) | **`PASS WITH LIMITATIONS`** | `/models/app/status` returns static baseline metrics from `feature_schema.json` and does not expose the deployed model's `dp_metadata` or `promotion_status`. |

---

## 8. Concluding Five-Question Verdict

1. **Is the existing registry lifecycle suitable for controlled promotion?**  
   **Partially (`PASS WITH LIMITATIONS` / `NEEDS CORRECTION` for Rollback & Pre-Promotion Verification).** The core state machine (`CANDIDATE -> VALIDATED -> APPROVED -> DEPLOYED`), file locking, atomic staging, and separation between `active_fl_version` and `deployed_inference_version` are well-structured, but `promote_model()` needs: (a) a `DEPLOYED -> APPROVED` step-down transition when a deployed federated model is superseded or rolled back, (b) pre-promotion artifact/schema/canary/DP verification, and (c) removal of the unlocked threshold overwrite in `orchestrator.py`.

2. **Can a federated model be served without bypassing the registry?**  
   **Currently only via runtime hot-swap (`POST /registry/promote`), NOT across service restarts (`NEEDS CORRECTION`).** At startup, `serving/main.py` and `APPFraudPredictor` load `serving/model/model_ablated.pkl` (`APP_B_v1`) directly instead of reading `deployed_inference_version` from `models/app/registry_index.json`. Connecting `APPFraudPredictor` startup to `APPModelRegistry` (with fallback to `MODEL_DIR` when running standalone) is required so inference always honors the registry's `deployed_inference_version`.

3. **Is DP metadata preserved and verifiable throughout deployment?**  
   **Preserved on disk (`PASS`), but not yet comprehensively verified at approval/deployment or exposed in serving status (`NEEDS CORRECTION`).** `promote_model()` preserves `dp_metadata` in `metadata.json`, and Phase 2 populates rich accountant evidence. However, `promote_model()` and `switch_deployed_version()` must enforce a strict 4-way verifier (`NON_DP`, `RECORD_LEVEL_DP`, `CLIENT_LEVEL_DP`, `INVALID_DP_METADATA`) that checks `cumulative_epsilon <= max_epsilon`, `round_accounting` lineage, `dp_accountant_state.json` consistency, `leaf_count == 0` in `model.txt`, and `prior_model_version == "APP_B_v1"` scope disclosure before allowing approval or deployment.

4. **Can the system safely roll back?**  
   **Not completely (`NEEDS CORRECTION`).** While rolling back `deployed_inference_version` to `APP_B_v1` works once via an idempotent status bypass, the outgoing federated model remains marked `"deployed"` in its `metadata.json` (or, if transitioned to `"rejected"`, becomes permanently un-deployable), and there is no dedicated `rollback_deployed_model()` method or `POST /registry/rollback` endpoint with atomic snapshot swapping and `previous_deployed_inference_version` tracking.

5. **What exact changes are required in Phase 3B–3E?**  
   - **Phase 3B (Registry Promotion, DP Verification & Rollback Engine in `app_fl/server/model_registry.py` & `app_fl/orchestrator.py`):**
     1. Implement `classify_and_verify_dp_metadata()` to distinguish `NON_DP`, `RECORD_LEVEL_DP`, `CLIENT_LEVEL_DP`, and `INVALID_DP_METADATA` (verifying budget bounds, `round_accounting` lineage, `dp_accountant_state.json` consistency, `leaf_count == 0`, and `APP_B_v1` prior scope).
     2. Implement `verify_model_for_promotion()` (checking `model.txt` existence, 39-feature schema alignment, shared base-tree topology, DP verification, and 1-row canary inference) and enforce it on `APPROVED` and `DEPLOYED` transitions.
     3. Allow `DEPLOYED -> APPROVED` step-down when a deployed federated model is superseded or rolled back; track `previous_deployed_inference_version` and `deployment_history` in `registry_index.json`; and add `rollback_deployed_model()`.
     4. Fix `orchestrator.py` (L325–339) so it acquires `_registry_lock()` and preserves calibrated thresholds in `thresholds["strict_01_fpr"]` / `thresholds["standard_10_fpr"]`.
   - **Phase 3C (Registry-Backed Serving, Atomic Copy-on-Write Reload & Rollback API in `serving/predictor.py`, `serving/main.py`, `serving/schema.py`):**
     1. Update `APPFraudPredictor` to support registry-backed startup (loading `deployed_inference_version` from `APPModelRegistry` when available, while keeping `APP_B_v1` as default).
     2. Refactor `APPFraudPredictor` to use an immutable `_ModelSnapshot` and `threading.RLock()` for atomic, lock-free-read hot-swapping after pre-swap validation and canary inference.
     3. Make `POST /registry/promote` transactional (pre-validating the snapshot before committing `DEPLOYED` to the registry) and add `POST /registry/rollback`.
     4. Expose `dp_classification`, `dp_summary`, `promotion_status`, `active_fl_version`, and `deployed_inference_version` in `/models/app/status` and `/health`.
   - **Phase 3D & 3E (Isolated End-to-End Verification, Concurrency & Regression Testing + Documentation):**
     1. Implement the 12-part isolated test suite in `tests/test_production_promotion_serving.py` using temporary directories without touching any production artifacts.
     2. Verify all existing test suites (`test_app_fl_e2e.py`, `test_model_registry_lifecycle.py`, `test_tree_pruning.py`, `test_differential_privacy.py`) and SHA-256 hashes of all 20 protected artifacts remain 100% intact.
