# SAFARI APP Federated Learning — Phase 3B: Registry Lifecycle & Promotion Safety Implementation Report

**Document Status**: Phase 3B Implementation Complete (Awaiting Review Before Phase 3C)  
**Scope**: Model Registry Lifecycle, DP Classification & Verification, Pre-Promotion Safety Gate, Supersede/Rollback Semantics, and Threshold Preservation  
**Serving Layer Status**: Untouched (`serving/main.py`, `serving/predictor.py`, `serving/schema.py`, and `serving/model/*` were NOT modified in Phase 3B)

---

## 1. Executive Summary & Changes Made

Phase 3B establishes the registry-level promotion and verification safety foundation required before any serving-layer runtime integration in Phase 3C. All modifications were restricted to the registry, orchestrator, schema, and isolated test layers:

| File | Summary of Changes |
| :--- | :--- |
| `app_fl/common/schemas.py` | Added `DPClassification(str, Enum)` with four mutually exclusive states: `NON_DP`, `RECORD_LEVEL_DP`, `CLIENT_LEVEL_DP`, and `INVALID_DP_METADATA`. |
| `app_fl/common/dp_accountant.py` | Standardized DP metadata output in `get_detailed_accounting()` and `precommit_round()` to emit both `"max_epsilon"` and `"max_epsilon_budget"`. |
| `app_fl/server/model_registry.py` | Implemented `classify_and_verify_dp_metadata()`, `APPModelRegistry.classify_and_verify_dp()`, `APPModelRegistry.verify_model_for_promotion()` (12-point pre-promotion gate), superseding `DEPLOYED -> APPROVED` step-down in `promote_model()`, `APPModelRegistry.rollback_deployed_model()`, `APPModelRegistry.record_post_training_evaluation()`, `APPModelRegistry.get_model_metadata()`, and atomic JSON file persistence (`_write_json_atomically()`). |
| `app_fl/orchestrator.py` | Replaced the unlocked post-training `metadata.json` overwrite in `run_federated_pipeline()` with a lock-protected call to `registry.record_post_training_evaluation()`, preserving gate-calibrated thresholds (`strict_01_fpr`, `standard_10_fpr`) while storing fixed baseline thresholds under `baseline_strict_01_fpr` and `baseline_standard_10_fpr`. |
| `tests/test_model_registry_lifecycle.py` | Added `TestPhase3BRegistryPromotionAndDPVerification` (18 comprehensive Phase 3B unit and integration tests in isolated `tempfile.TemporaryDirectory` workspaces), bringing `test_model_registry_lifecycle.py` to **56/56 passing tests** (**81/81** across all FL test suites). |

---

## 2. New Registry Lifecycle Behavior (`Part C`)

### 2.1 Allowed Promotion State Machine
`APPModelRegistry.VALID_PROMOTION_TRANSITIONS` enforces the following state machine:

```text
CANDIDATE ──► VALIDATED ──► APPROVED ──► DEPLOYED
    │             │             │            │
    ▼             ▼             ▼            ▼
 REJECTED      REJECTED      REJECTED     APPROVED (automatic step-down when superseded or rolled back)
```

- **`CANDIDATE`**: Newly trained or unvalidated model artifact. Does not modify `active_fl_version` or `deployed_inference_version`.
- **`VALIDATED`**: Passed the server-side validation gate (`df_gate_val`). Does not modify `active_fl_version` or `deployed_inference_version`.
- **`APPROVED`**: Passed the 12-point pre-promotion verification (`verify_model_for_promotion`). Advances `active_fl_version` (the federated training parent pointer) without altering `deployed_inference_version`.
- **`DEPLOYED`**: Passed the 12-point pre-promotion verification from `APPROVED`. Advances `deployed_inference_version` (the production inference pointer) without altering `active_fl_version`.
- **`REJECTED`**: Terminal state (`VALID_PROMOTION_TRANSITIONS["rejected"] = set()`). A model referenced by `active_fl_version` or `deployed_inference_version` cannot be rejected while active/deployed.

### 2.2 Superseding Deployment Semantics
Previously, `deployed` had no outgoing transition to `approved`, leaving superseded deployed models either stuck in `deployed` status or forced into terminal `rejected` status. In Phase 3B:
- When a newer federated model `v_new` is promoted to `DEPLOYED`, the previously deployed federated model `v_prev` automatically transitions from `DEPLOYED -> APPROVED` in its `metadata.json` (with `"superseded_by": v_new` recorded), and `registry_index.json` records:
  - `deployed_inference_version = v_new`
  - `previous_deployed_inference_version = v_prev`
  - `deployment_history` entry with `timestamp`, `action="deploy"`, `from_version`, `to_version`, and `dp_classification`.
- Direct manual demotion of the currently active `deployed_inference_version` via `promote_model(v_current, APPROVED)` is blocked with a `ValueError` so `deployed_inference_version` can never point to a non-deployed model; stepping down requires either deploying a superseding model or calling `rollback_deployed_model()`.
- `APP_B_v1` is in `PROTECTED_IMMUTABLE_VERSIONS`: its `models/app/baseline/APP_B_v1/metadata.json` is never modified during superseding deployment or rollback.

---

## 3. Differential Privacy Classification & Verification Rules (`Part A`)

`classify_and_verify_dp_metadata()` (and `APPModelRegistry.classify_and_verify_dp()`) classifies any model into one of four states without trusting `dp_enabled=True` alone and without silently repairing invalid metadata:

1. **`NON_DP`**:
   - Assigned when `dp_metadata` is absent/empty (and `training_method` does not claim `FedGBDT-DP-*`) or when `dp_enabled is False` and `dp_mode == "off"`.
   - If `dp_enabled is False` while `dp_mode != "off"`, or if `dp_enabled is False` while `cumulative_epsilon > 0` or `rounds_accounted > 0`, the model is rejected as `INVALID_DP_METADATA`.

2. **`RECORD_LEVEL_DP`**:
   - Requires `dp_enabled is True` and `dp_mode == "record_level"`.
   - Verifies presence and validity of all required fields:
     - `adjacency_type in ("add_remove", "replacement")` and `adjacency_model == f"record_level_{adjacency_type}"`
     - `0 < noise_multiplier < inf`
     - `0 < delta < 1`
     - `0 < max_epsilon < inf` (or `max_epsilon_budget`)
     - `0 < cumulative_epsilon <= max_epsilon`
     - `rounds_accounted >= 1`
     - `budget_exhausted is False`
     - `prior_model_version` non-empty and `prior_privacy_scope` explicitly documenting conditioning on the fixed centralized `APP_B_v1` baseline prior
     - Record-level clipping and noise parameters: `clip_norm_g > 0`, `clip_norm_h > 0`, `sigma_g > 0`, `sigma_h > 0`, `delta_2_g > 0`, `delta_2_h > 0`
     - `round_accounting` dictionary present with `status == "completed"`, `accepted is True`, matching `dp_mode`, `adjacency_type`, `noise_multiplier`, `delta`, and `cumulative_epsilon`
     - Persistent `dp_accountant_state.json` verification: verifies the accountant file exists, is valid JSON, matches `dp_mode == "record_level"` and `adjacency`, has `cumulative_epsilon <= max_epsilon`, and contains a matching `round_ledger` entry for `candidate_version` with `status == "completed"`, `accepted is True`, and matching `noise_multiplier`, `delta`, and `cumulative_epsilon`
     - Artifact & metadata privacy sanitization: verifies `training_sample_count == 0` and `positive_sample_count == 0` in `metadata.json`, and parses every tree in `model.txt` to verify all `leaf_count` arrays exist and are identically zero (`np.all(leaf_count == 0)`).

3. **`CLIENT_LEVEL_DP`**:
   - Requires `dp_enabled is True` and `dp_mode == "client_level"`.
   - Verifies `adjacency_type in ("add_remove", "replacement")` and `adjacency_model == f"client_level_{adjacency_type}"`.
   - Verifies `0 < noise_multiplier`, `0 < delta < 1`, `0 < cumulative_epsilon <= max_epsilon`, `rounds_accounted >= 1`, `budget_exhausted is False`, `prior_model_version`, and `prior_privacy_scope` referencing `APP_B_v1`.
   - Verifies client-level parameters (`clip_norm_g > 0`, `sigma_g > 0`, `delta_2_g > 0`, and `clip_norm_h is None`, `delta_2_h is None` so record-level and client-level schemas are never conflated).
   - Cross-verifies `round_accounting` and persistent `dp_accountant_state.json` (`dp_mode == "client_level"`).

4. **`INVALID_DP_METADATA`**:
   - Returned whenever any required field is missing, non-finite, out of bounds, inconsistent with `round_accounting` or `dp_accountant_state.json`, when the privacy budget is exhausted, or when a `record_level` DP model leaks non-zero `leaf_count` or sample counts.

---

## 4. Pre-Promotion Verification Gate (`Part B`)

`APPModelRegistry.verify_model_for_promotion(version, target_status=...)` is a read-only 12-point verification gate automatically enforced by `promote_model()` before any transition to `APPROVED` or `DEPLOYED`:

1. **Metadata Readability & Schema**: `metadata.json` exists, parses as valid JSON, and `meta["model_version"] == version`.
2. **Artifact Existence & Non-Empty Check**: Both `model.txt` and `model.pkl` exist and have size `> 0` bytes.
3. **Artifact Structural Integrity**: `parse_lgbm_model_string()` parses `model.txt` cleanly with `>= 1` trees, and `pickle.load()` loads `model.pkl` without error.
4. **LightGBM Native Loadability & Tree Count Agreement**: `lgb.Booster(model_file=txt_path)` loads cleanly and `booster.num_trees() == len(parsed_model["trees"]) == meta["num_trees"]`.
5. **Exact 39-Feature Count**: `booster.num_feature() == 39`.
6. **Authoritative Feature Ordering**: `list(booster.feature_name()) == list(APP_MODEL_B_FEATURES)`.
7. **Categorical Feature Vocabulary Lock**: Footer `pandas_categorical:` JSON matches `EXPECTED_CATEGORICAL_VOCABS` (`["type", "salary_band", "employment_status", "cop_result"]`).
8. **Threshold Validity & Calibration Preservation**: `thresholds["strict_01_fpr"]` and `thresholds["standard_10_fpr"]` are finite floats in `(0.0, 1.0]`, satisfy `standard_10_fpr <= strict_01_fpr`, and match `calibrated_strict_01_fpr` / `calibrated_standard_10_fpr` when present.
9. **Lifecycle Transition Validity**: Current `promotion_status` permits transitioning to `target_status` under `VALID_PROMOTION_TRANSITIONS`.
10. **DP Classification & Accountant Evidence**: `classify_and_verify_dp_metadata()` returns `NON_DP`, `RECORD_LEVEL_DP`, or `CLIENT_LEVEL_DP` (never `INVALID_DP_METADATA`).
11. **Non-Rejected Status**: `promotion_status != "rejected"`.
12. **Protected Baseline Guard**: `version not in PROTECTED_IMMUTABLE_VERSIONS` (`APP_B_v1` raises `PermissionError`).

---

## 5. Rollback Semantics (`Part D`)

`APPModelRegistry.rollback_deployed_model(target_version=None, reason="manual_rollback")` provides atomic registry-level rollback of `deployed_inference_version`:
- **Default Target Resolution**: If `target_version` is `None`, resolves to `idx.get("previous_deployed_inference_version") or "APP_B_v1"`.
- **Target Verification**:
  - Rejects missing models (`FileNotFoundError`), `REJECTED` models (`ValueError`), and unapproved `CANDIDATE` / `VALIDATED` models (`ValueError`).
  - If `target_version == "APP_B_v1"`, verifies `APP_B_v1/model.txt` loads cleanly with 39 features and valid `NON_DP` metadata without ever writing to `models/app/baseline/APP_B_v1/metadata.json`.
  - If `target_version` is an `APPROVED` (or already `DEPLOYED`) federated model, runs the full 12-point `verify_model_for_promotion(version=target_version, target_status=ModelPromotionStatus.DEPLOYED)`.
- **Atomic Pointer & Status Update**:
  - Steps down the outgoing federated model from `DEPLOYED -> APPROVED` in its `metadata.json`.
  - Sets the rollback target federated model to `DEPLOYED` in its `metadata.json` (preserving all DP metadata fields).
  - Updates `deployed_inference_version` and `previous_deployed_inference_version`, appends a `"rollback"` entry to `deployment_history`, and leaves `active_fl_version` untouched.
  - Rolls back all file writes if `_save_index()` fails.

---

## 6. Threshold Preservation in Post-Training Evaluation (`Part E`)

Previously, `APPFederatedOrchestrator.run_federated_pipeline()` overwrote `meta["thresholds"]["strict_01_fpr"]` and `meta["thresholds"]["standard_10_fpr"]` with the fixed baseline thresholds (`0.997316` / `0.001386`) outside `_registry_lock()`.

In Phase 3B:
- Added `APPModelRegistry.record_post_training_evaluation()`, which acquires `self._registry_lock()`, updates `evaluation_metrics`, and writes `thresholds` atomically:
  - `strict_01_fpr`: preserved as the model's gate-calibrated threshold (`calibrated_strict_01_fpr`)
  - `standard_10_fpr`: preserved as the model's gate-calibrated threshold (`calibrated_standard_10_fpr`)
  - `calibrated_strict_01_fpr`: candidate's gate-calibrated 0.1% FPR threshold
  - `calibrated_standard_10_fpr`: candidate's gate-calibrated 1.0% FPR threshold
  - `baseline_strict_01_fpr`: fixed baseline reference threshold (`0.997316`)
  - `baseline_standard_10_fpr`: fixed baseline reference threshold (`0.001386`)
- Updated `app_fl/orchestrator.py` (lines 324–344) to delegate post-training test evaluation persistence to `self.registry.record_post_training_evaluation()`.

---

## 7. Test Suite Results (`Part F`)

All tests were executed using `.\venv\Scripts\python.exe` in isolated `tempfile.TemporaryDirectory` workspaces:

| Test Suite | Command | Result |
| :--- | :--- | :--- |
| **Registry Lifecycle & Phase 3B Verification** | `.\venv\Scripts\python.exe -m unittest tests/test_model_registry_lifecycle.py` | **56 / 56 Passed** (`0` failures, `0` errors) |
| **Differential Privacy & Tree Pruning** | `.\venv\Scripts\python.exe -m unittest tests/test_differential_privacy.py tests/test_tree_pruning.py` | **15 / 15 Passed** (`0` failures, `0` errors) |
| **End-to-End FL & FastAPI Suite** | `.\venv\Scripts\python.exe -m unittest tests/test_app_fl_e2e.py` | **10 / 10 Passed** (`0` failures, `0` errors) |
| **Total** | All 4 test suites | **81 / 81 Passed** |

### Phase 3B Test Coverage (`TestPhase3BRegistryPromotionAndDPVerification`)
1. `test_01_valid_non_dp_candidate_classification_and_promotion`
2. `test_02_valid_record_level_dp_candidate_classification_and_promotion`
3. `test_03_valid_client_level_dp_candidate_classification_and_promotion`
4. `test_04_invalid_or_incomplete_dp_metadata`
5. `test_05_accountant_model_metadata_mismatch`
6. `test_06_exhausted_privacy_budget`
7. `test_07_missing_accountant_evidence`
8. `test_08_nonzero_private_leaf_counts_in_record_level_dp`
9. `test_09_incorrect_feature_count_or_ordering`
10. `test_10_incorrect_categorical_vocabulary`
11. `test_11_missing_or_corrupted_model_artifact`
12. `test_12_invalid_threshold_metadata`
13. `test_13_successful_superseding_deployment_lifecycle`
14. `test_14_rollback_to_previous_deployed_model`
15. `test_15_rollback_to_missing_unapproved_or_rejected_model_fails_safely`
16. `test_16_app_b_v1_immutability`
17. `test_17_threshold_preservation_after_post_training_evaluation`
18. `test_18_concurrent_registry_updates`

---

## 8. Protected Artifact Hash Verification (`Part G`)

SHA-256 hashes of all **51 protected files** were recorded before implementation and verified after all code edits and test runs (`Total checked: 51, Mismatches: 0`):

| Protected Artifact Group | File Count | Pre-Implementation vs Post-Implementation SHA-256 |
| :--- | :--- | :--- |
| `models/app/registry_index.json` | 1 | `c921f11f163cebd5d87d9d2660a97706d79874a98f6b65392341dff768c89986` (Identical) |
| `models/app/baseline/APP_B_v1/{metadata.json, model.pkl, model.txt}` | 3 | `45a6055f...`, `9a514ada...`, `7c822b8a...` (All 3 Identical) |
| `models/app/federated/APP_FL_v1` through `APP_FL_v10` & `APP_FL_SAMP_v1` | 33 | All 33 `metadata.json`, `model.pkl`, and `model.txt` files Identical |
| `serving/{main.py, predictor.py, schema.py}` & `serving/model/*` | 6 | `dd62fa5e...`, `4e8702e0...`, `9790e88a...`, `14bfdd8d...`, `9a514ada...`, `7c822b8a...` (All 6 Identical) |
| `dataset_paysim/processed/{model_ablated.pkl, model_ablated.txt}` | 2 | `9a514ada...`, `7c822b8a...` (Both Identical) |
| `app_fl/sites_data/client_{1,2,3}/feedback.db` | 3 | `0d9f8c34...`, `01d04601...`, `a55e7443...` (All 3 Identical) |
| `app_fl/logs/{dp_benchmark.json, tree_pruning_benchmark.json}` & `docs/APP_FL_TREE_OPTIMIZATION_REPORT.md` | 3 | `27ab1ed1...`, `79d3b5a9...`, `fe40382b...` (All 3 Identical) |

---

## 9. Known Limitations & Boundaries Deferred to Phase 3C

1. **Serving Layer Not Yet Connected to Registry**: Per Phase 3B scope restrictions, `serving/main.py`, `serving/predictor.py`, and `serving/schema.py` were not modified. The serving predictor still loads `serving/model/model_ablated.pkl` at startup and does not yet hot-swap when `deployed_inference_version` changes.
2. **Serving Thresholds Still Static in `predictor.py`**: While Phase 3B ensures `APPModelRegistry` preserves gate-calibrated thresholds (`strict_01_fpr`, `standard_10_fpr`) in `metadata.json`, wiring `FraudPredictor.predict()` to consume the deployed model's calibrated thresholds is deferred to Phase 3C.
3. **Historical `APP_FL_v1`–`APP_FL_v10` Metadata**: Existing registered artifacts `APP_FL_v2`–`APP_FL_v10` were preserved byte-for-byte per strict safety rules; their historical `metadata.json` files still reflect the pre-Phase-3B threshold overwrite and remain `NON_DP`. Any future model registered through `APPFederatedOrchestrator` will automatically preserve calibrated thresholds via `record_post_training_evaluation()`.
