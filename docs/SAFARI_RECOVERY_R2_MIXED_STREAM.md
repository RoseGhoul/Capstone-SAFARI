# SAFARI Recovery Phase R2 — Mixed APP/NPA Banking Event Stream Report

- **Date:** 2026-11-21
- **Phase:** R2 — Mixed APP/NPA Banking Event Stream (Data Preparation & Stream-Construction Phase Only)
- **Workspace:** `BOI_Hackathon` (continuing directly from R0 and R1; no restart, no new models trained, no FL rounds executed, no active model registry modifications)
- **Final Verdict:** **`SAFARI R2 CONDITIONAL — STREAM INFRASTRUCTURE COMPLETE WITH DOCUMENTED DATA LIMITATIONS`**

---

## 1. Executive Summary

Recovery Phase R2 delivers a deterministic, reproducible, strictly label-free mixed banking-event stream under `serving/stream/` and mounts a read-only inspection API at `/api/v1/stream/*` in `serving/main.py`.

Key accomplishments:
1. **Original Models & Registries Untouched:** `62/62` original APP, NPA, and privacy-accountant artifacts match the R0 SHA-256 baseline (`docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json`), and all three historical APP FL `feedback.db` databases plus `serving/soc_data/safari_soc_demo.db` remain unmodified.
2. **Independent Model Feature Contracts Preserved:** APP payment records preserve the exact original **39-feature** schema (`app_39_ablated_v1`, `serving/model/feature_schema.json`) and NPA credit records preserve the exact original **35-feature** schema (`npa_35_v1`, `serving/npa_model/reference_preprocessor.json`). The common `UnifiedEventEnvelope` transports routing/provenance metadata without merging feature schemas or fabricating customer links between APP and NPA.
3. **Strict Label Isolation:** All public stream payloads, persisted `mixed_event_stream.json` artifacts, and `/api/v1/stream/*` endpoints contain zero ground-truth labels or label-derived fields (enforced recursively by Pydantic validators on `UnifiedEventEnvelope`). Available APP ground-truth labels (`105` records) are persisted separately in `VerifierLabelStore` (`verifier_ground_truth.db`), which rejects calls without `VERIFIER_PRIVILEGED_TOKEN`.
4. **Honest Partition & Exposure Provenance:** Historical APP FL feedback databases (`391` total rows, `361` consumed in FL Round 2, all at `step <= 550`) were audited read-only. Every PaySim cohort (`step <= 550`, `551..600`, `601..650`, `> 650`) carries explicit prior-exposure provenance, and `step > 650` records retain `PREVIOUSLY_INSPECTED_EVALUATION` with `eligible_for_new_fl_feedback = false`.
5. **Fail-Closed Home Credit NPA Governance:** Home Credit Default Risk dataset-use authorization remains `BLOCKED_PENDING_OWNER_AUTHORIZATION` (`scratch/npa_phase_c2_4b2/reports/npa_c2_4b4a_research_execution_decision.md`). `NPAStreamAdapter` refuses to read or copy restricted raw Home Credit files or C2.1 protected partitions (`NPADatasetAuthorizationError`) and uses clearly labeled, non-sensitive 35-feature synthetic contract fixtures (`SYNTHETIC_CONTRACT_FIXTURE`) with zero invented ground-truth labels.
6. **Negative Controls Included:** All 7 required negative-control scenarios are explicitly classified, label-free, and ready to verify Phase R3 intelligent routing and abstention.
7. **Full Regression Pass:** `315/315` backend tests across 17 modules (including `12/12` new R2 tests), frontend TypeScript/Vite build, `12/12` frontend Vitest tests, `cleanup_soc_demo_data.py --verify`, and in-process FastAPI lifespan startup/shutdown all passed.

---

## 2. Dataset Sources and Authorization Status

| Source Domain | Dataset | Authorization Status | Used in Default R2 Stream? | Governance & Handling |
| :--- | :--- | :--- | :--- | :--- |
| **APP (Authorized Push Payment Fraud)** | Original PaySim-derived 39-feature APP cached splits (`app_fl/sites_data/client_{1,2,3}/local_val.pkl`, `app_fl/sites_data/cached_splits/global_test.pkl`) | `AUTHORIZED_ACADEMIC_SYNTHETIC` | **Yes (`105` genuine records)** | Selected only rows legitimately satisfying the original 39-feature contract with zero null/invented features. Original `step` and `transaction_id` preserved. |
| **NPA (Credit Default / Non-Performing Asset)** | Home Credit Default Risk (`New_NPA_Dataset/NPA/`, `scratch/npa_phase_c2_1/results/X_client_*.joblib`) | **`BLOCKED_PENDING_OWNER_AUTHORIZATION`** | **No (`0` real rows)** | Enforced fail-closed by `require_npa_dataset_authorization()` in `serving/stream/contracts.py`. Raises `NPADatasetAuthorizationError` if `include_npa_real_records=True` without a verified owner attestation at `docs/NPA_OWNER_DATA_USE_AUTHORIZATION.json`. |
| **NPA Contract Fixtures** | Non-sensitive synthetic 35-feature contract fixtures constructed solely from `serving/npa_model/reference_preprocessor.json` vocabulary/bounds | `SYNTHETIC_CONTRACT_FIXTURE_PERMITTED` | **Yes (`15` synthetic fixtures)** | Tagged `partition_role = SYNTHETIC_CONTRACT_FIXTURE`, `is_synthetic_fixture = true`, `verification_status = NOT_APPLICABLE_CONTRACT_FIXTURE`. Zero real applicant rows and zero invented ground-truth labels. |
| **Negative Controls** | Deterministic synthetic routing/validation control fixtures (`NegativeControlBuilder`) | `SYNTHETIC_NEGATIVE_CONTROL_PERMITTED` | **Yes (`7` negative controls)** | Tagged `partition_role = NEGATIVE_CONTROL_FIXTURE`, `is_negative_control = true`, `verification_status = NOT_APPLICABLE_NEGATIVE_CONTROL`. Zero fake predictions or ground-truth labels. |
| **ATO / Mule** | `New_ATO_Dataset/` (offline research only) | Offline research only (excluded from active SOC) | **No (`0` real rows)** | Only 1 synthetic `UNSUPPORTED_DOMAIN` negative control (`ato_offline_unintegrated_v0`) is included to test abstention in R3. |

---

## 3. Independent Feature Schemas & Serving Compatibility Notes

The mixed stream does **not** merge APP and NPA into a combined feature space. Each envelope carries an independent `features` dictionary validated against its own original model contract:

### 3.1 APP Feature Contract (`app_39_ablated_v1` — 39 Features)
- **Source of Truth:** `serving/model/feature_schema.json` + `app_fl/client/validation.py` (`align_and_validate_features`).
- **Categorical Features (`4`):** `type` (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`), `cop_result` (`FAIL`, `PASS`), `salary_band` (`LOW`, `MEDIUM`, `HIGH`, `VERY_HIGH`), `employment_status` (`EMPLOYED`, `SELF_EMPLOYED`, `UNEMPLOYED`, `RETIRED`, `STUDENT`).
- **Boolean/Binary Indicators (`8`):** `isFlaggedFraud`, `is_new_beneficiary`, `is_international`, `is_high_risk_country`, `cop_override`, `is_new_device`, `is_vpn_or_proxy`, `is_night_transaction`, `is_weekend` (9 binary flags including `isFlaggedFraud`), plus `26` numerical transaction, velocity, behavioral, and account-profile features (`amount`, `transaction_hour`, `transaction_day`, `account_age_days`, `historical_avg_amount`, `amount_to_avg_ratio`, `transfer_percentage_of_balance`, `tx_count_last_1h`, `tx_count_last_24h`, `amount_sum_last_24h`, `unique_beneficiaries_last_7d`, `time_since_last_tx_sec`, `velocity_score`, `beneficiary_age_days`, `beneficiary_tx_count_30d`, `beneficiary_total_received_30d`, `device_trust_score`, `ip_risk_score`, `session_duration_sec`, `login_attempts_last_1h`, `failed_login_ratio_7d`, `days_since_first_transaction`, `monthly_tx_avg`, `balance_volatility_30d`, `tx_amount_std_30d`, `avg_time_between_tx_hours`).
- **Mandatory Core Fields (`3`):** `amount`, `type`, `cop_result`.
- **Available vs. Excluded PaySim Rows & R3 Serving Note:**
  - In `global_val.pkl` (`115,765` rows), `69,934` rows exhibit a PaySim simulator artifact where `oldbalanceOrg == 0` causes `transfer_percentage_of_balance = amount / (oldbalanceOrg + 1e-5) > 1.0`. Rather than mutating or clipping raw values, `APPStreamAdapter` filters to legitimate rows where `0 <= transfer_percentage_of_balance <= 1.0` and all 39 features are finite and non-null, leaving **`36,010` valid rows (`547` fraud)** in `step 551..600` (`client_1`: 11,539 / 107 pos; `client_2`: 14,390 / 299 pos; `client_3`: 10,081 / 141 pos) and **`30,904` valid rows (`1,018` fraud)** in `global_test.pkl` (`step > 650`).
  - **Important R3 Schema Finding:** In the original PaySim cached splits (`local_val.pkl` / `global_test.pkl`), `beneficiary_age_days` (`115,763 / 115,765` rows) is `float64` with fractional day values (and `APP_B_v1` LightGBM was trained directly on those floats), whereas `serving/schema.py` (`TransactionInput`) currently types `beneficiary_age_days: Optional[int]`. In R2 we preserved exact unmodified PaySim feature values without rounding and validated every APP event directly against `app_fl.client.validation.align_and_validate_features()`. Phase R3 must reconcile `TransactionInput` (accepting `float` for `beneficiary_age_days` / `days_since_first_transaction` or adapting the serving boundary without mutating PaySim features) before routing R2 events into `/api/v1/predict`.

### 3.2 NPA Feature Contract (`npa_35_v1` — 35 Features)
- **Source of Truth:** `serving/npa_model/npa_model_manifest.json` + `serving/npa_model/reference_preprocessor.json` + `serving/npa_schema.py`.
- **Categorical Features (`5`):** `CODE_GENDER`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `ORGANIZATION_TYPE` (all strictly within the `reference_preprocessor.json` string vocabularies).
- **Numerical Engineered Features (`30`):** `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`, `AGE_YEARS`, `EMPLOYMENT_YEARS`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_INCOME_TOTAL`, `AMT_GOODS_PRICE`, `CREDIT_TO_INCOME_RATIO`, `ANNUITY_TO_INCOME_RATIO`, `CREDIT_TO_GOODS_RATIO`, `DAYS_ID_PUBLISH`, `DAYS_REGISTRATION`, `DAYS_LAST_PHONE_CHANGE`, `REGION_RATING_CLIENT`, `REGION_RATING_CLIENT_W_CITY`, `REG_CITY_NOT_LIVE_CITY`, `REG_CITY_NOT_WORK_CITY`, `OBS_30_CNT_SOCIAL_CIRCLE`, `DEF_30_CNT_SOCIAL_CIRCLE`, `AMT_REQ_CREDIT_BUREAU_YEAR`, `CNT_CHILDREN`, `CNT_FAM_MEMBERS`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `FLAG_EMP_PHONE`, `FLAG_WORK_PHONE`, `FLAG_PHONE`, `DOCUMENT_COUNT`.
- **Mandatory Core Fields (`5`):** `EXT_SOURCE_2`, `AGE_YEARS`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_INCOME_TOTAL`.
- **Unavailable Real Data:** Zero real Home Credit rows are loaded because dataset-use authorization is unconfirmed. All 15 NPA events in the default stream are verified against `validate_npa_features()` (and pass `NPAPredictRequest` contract checks) while carrying explicit synthetic contract-fixture provenance.

---

## 4. Original Partition Boundaries & Historical FL Feedback Audit

Read-only inspection of `dataset_paysim/train_model.py`, `app_fl/sites_data/cached_splits/partition_summary.json`, and `app_fl/sites_data/client_{1,2,3}/feedback.db` established the exact historical exposure of every PaySim APP time window:

| PaySim `step` Window | Split / Role | Total Cached Rows (Positives) | Prior Exposure | Assigned R2 `PartitionRole` | `eligible_for_new_fl_feedback` |
| :--- | :--- | :---: | :--- | :--- | :---: |
| `step <= 550` | `local_train` (`APP_B_v1` training) | Baseline training + `391` rows in `feedback.db` (`361` consumed in FL Round 2, `30` `UNCERTAIN`) | Trained `APP_B_v1` weights **and** consumed in historical APP FL Round 2 | `BASELINE_TRAINING_HISTORY` / `HISTORICALLY_CONSUMED_FL_FEEDBACK` | `false` (Blocked) |
| `551 <= step <= 600` | `tune_val` (`local_val.pkl` slice) | `93,026` (`559` pos); `36,010` (`547` pos) in-contract | Never trained `APP_B_v1` weights and `0` rows in `feedback.db`; previously used for early-stopping / FL hyperparameter tuning | `PREVIOUSLY_USED_TUNING_CALIBRATION` | `false` (Default conservative flag; requires explicit R4/R5 governance sign-off) |
| `601 <= step <= 650` | `gate_val` (`local_val.pkl` slice) | `22,739` (`579` pos) | Used for threshold calibration and promotion gating | `PREVIOUSLY_USED_TUNING_CALIBRATION` | `false` |
| `step > 650` (`651..743`) | `global_test.pkl` | `80,826` (`1,028` pos); `30,904` (`1,018` pos) in-contract | Repeatedly inspected retrospective benchmark | `PREVIOUSLY_INSPECTED_EVALUATION` | `false` (Hard blocked) |

### Read-Only Audit of `app_fl/sites_data/client_{1,2,3}/feedback.db`
- **Total reviewed rows:** `391` (`client_1`: 131, `client_2`: 130, `client_3`: 130).
- **Historically consumed in FL (`used_in_fl_round IS NOT NULL`):** `361` (`client_1`: 121, `client_2`: 120, `client_3`: 120), all within `step` `1..550` (`max_consumed_step = 550`).
- **Excluded `UNCERTAIN` rows:** `30` (`10` per bank, `step 1..6`).
- **Protection guarantee:** `classify_app_record_partition()` and `APPStreamAdapter` cross-check `source_transaction_id` against the audited consumed set and block any `step <= 550` or historically consumed record from being silently reassigned as new FL feedback (`test_11_historically_consumed_fl_records_blocked_from_new_feedback`).
- **Scientific Honesty Disclosure:** No completely zero-touch, never-inspected PaySim evaluation cohort remains in this repository. All downstream R3/R4/R5 demonstrations must preserve these partition disclosures rather than presenting `step 551..600` or `step > 650` as pristine unseen data.

---

## 5. Reproducible Stream Generation & Source-Event Identity Policy

### 5.1 Deterministic Interleaving (`serving/stream/builder.py`)
- **Default Configuration (`StreamConfig`):**
  - `seed = 42`
  - `app_count = 90` (`step 551..600`, stratified across `client_1`, `client_2`, `client_3` with `30` per simulated bank)
  - `include_historical_eval_sample = true`, `historical_eval_count = 15` (`step > 650`, tagged `PREVIOUSLY_INSPECTED_EVALUATION`, `simulated_bank_id = None`)
  - `include_npa_real_records = false` (fail-closed)
  - `npa_contract_fixture_count = 15` (`5` per simulated bank `client_1`, `client_2`, `client_3`)
  - `include_negative_controls = true` (`7` fixtures spaced deterministically across the queue)
  - `app_to_npa_ratio = (3, 1)`
  - `allow_duplicates = false`
  - `arrival_start_iso = "2026-11-01T09:00:00Z"`, `arrival_interval_seconds = 45`
- **Chronology Integrity:** All 39 APP features were precomputed in original PaySim temporal order prior to split creation; R2 **never** shuffles before feature construction. Within each APP partition, records preserve non-decreasing `original_event_time_or_step` while interleaving with NPA fixtures and negative controls to produce `simulated_arrival_time`.
- **No Fabricated Cross-Domain Links:** APP records carry PaySim `TXN_*` identities and NPA fixtures carry `SYN_NPA_FIXTURE_*` identities; no customer IDs or account graphs are joined or fabricated across APP and NPA.

### 5.2 Immutable Source-Event Identity Policy
- **`source_record_reference`:** Immutable upstream identifier preserving origin namespace, site, and record ID (e.g., `paysim_app::client_2::TXN_VAL_0000252`, `npa_contract_fixture::client_1::SYN_NPA_FIXTURE_0001`, `neg_ctrl::NC_MISSING_APP_FEATURE_001`).
- **`event_id`:** Stable deterministic ID `EVT_{sequence:04d}_{sha256(source_record_reference)[:8]}` (e.g., `EVT_0001_ADA5DF40`).
- **Stream Fingerprint:** `stream_id = SAFARI_R2_MIXED_STREAM_D0923B6FB4BE`, `stream_order_sha256 = d0923b6fb4beffb02efb0f573b1c07280369c116de82d24ef062187751305262`. Rebuilding with the same `StreamConfig` produces identical `event_id`s, ordering, and SHA-256 hash; duplicate `source_record_reference` entries are rejected unless `allow_duplicates=True`.

---

## 6. Materialized Default Stream Counts & Negative-Control Results

Persisted to `serving/simulation_data/r2_stream/` (gitignored via `.gitignore`):
- `mixed_event_stream.json` (strictly label-free stream)
- `stream_manifest.json` (provenance, counts, authorization status, disclosures)
- `verifier_ground_truth.db` (physically isolated SQLite ground-truth store)

### 6.1 Default Stream Composition (`127` Total Events)

| Category | Count | Details |
| :--- | :---: | :--- |
| **Total Stream Events** | **`127`** | `110` `PAYMENT_TRANSACTION`, `16` `CREDIT_RISK_APPLICATION`, `1` `UNSUPPORTED_DOMAIN` |
| **Genuine APP Events (`step 551..600`)** | **`90`** | `PREVIOUSLY_USED_TUNING_CALIBRATION`, `VALID_COMPLETE`, `PENDING_VERIFICATION` (`30` per bank: `client_1`, `client_2`, `client_3`) |
| **Genuine APP Historical Eval (`step > 650`)** | **`15`** | `PREVIOUSLY_INSPECTED_EVALUATION`, `VALID_COMPLETE`, `PENDING_VERIFICATION`, `simulated_bank_id = null` |
| **Genuine Real Home Credit NPA Events** | **`0`** | Blocked pending owner dataset-use authorization |
| **Permitted NPA Synthetic Contract Fixtures** | **`15`** | `SYNTHETIC_CONTRACT_FIXTURE`, `VALID_COMPLETE`, `NOT_APPLICABLE_CONTRACT_FIXTURE` (`5` per bank), `0` fake labels |
| **Negative Control Fixtures** | **`7`** | `NEGATIVE_CONTROL_FIXTURE`, `NOT_APPLICABLE_NEGATIVE_CONTROL`, `0` fake predictions/labels |
| **Eligible for New FL Feedback (Default)** | **`0`** | Conservative default pending R4/R5 governance; `step > 650` and `step <= 550` permanently blocked |
| **Isolated Verifier Ground-Truth Rows** | **`105`** | APP-only (`90` `step 551..600` + `15` `step > 650`), stored exclusively in `verifier_ground_truth.db` |

### 6.2 All 7 Negative-Control Fixtures (Verified via API)

| `event_id` | `negative_control_kind` | `event_domain` | `feature_schema_version` | `schema_validation_status` | Features / Extra | `verification_status` |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `EVT_0016_E92A78B5` | `MISSING_MANDATORY_APP_FEATURE` | `PAYMENT_TRANSACTION` | `app_39_ablated_v1` | `INCOMPLETE_MISSING_MANDATORY` | `37 / 0` | `NOT_APPLICABLE_NEGATIVE_CONTROL` |
| `EVT_0033_E5D953D6` | `MISSING_MANDATORY_NPA_FEATURE` | `CREDIT_RISK_APPLICATION` | `npa_35_v1` | `INCOMPLETE_MISSING_MANDATORY` | `33 / 0` | `NOT_APPLICABLE_NEGATIVE_CONTROL` |
| `EVT_0049_0E6816E8` | `INVALID_CATEGORICAL_FEATURE` | `PAYMENT_TRANSACTION` | `app_39_ablated_v1` | `INVALID_CATEGORICAL` | `39 / 0` | `NOT_APPLICABLE_NEGATIVE_CONTROL` |
| `EVT_0064_88704C10` | `UNSUPPORTED_EVENT_DOMAIN` | `UNSUPPORTED_DOMAIN` | `ato_offline_unintegrated_v0` | `UNSUPPORTED_DOMAIN` | `2 / 1` | `NOT_APPLICABLE_NEGATIVE_CONTROL` |
| `EVT_0081_C08664C4` | `UNKNOWN_OR_INCOMPLETE_SCHEMA` | `PAYMENT_TRANSACTION` | `legacy_core_unknown_v0` | `UNKNOWN_SCHEMA` | `3 / 0` | `NOT_APPLICABLE_NEGATIVE_CONTROL` |
| `EVT_0097_B4B735CE` | `MALFORMED_EVENT` | `PAYMENT_TRANSACTION` | `app_39_ablated_v1` | `MALFORMED` | `39 / 0` | `NOT_APPLICABLE_NEGATIVE_CONTROL` |
| `EVT_0112_EBCF5679` | `IRRELEVANT_EXTRA_FIELDS` | `PAYMENT_TRANSACTION` | `app_39_ablated_v1` | `VALID_COMPLETE` | `39 / 8` | `NOT_APPLICABLE_NEGATIVE_CONTROL` |

---

## 7. Label Isolation Verification

1. **Envelope Schema Enforcement (`serving/stream/schemas.py`):** `UnifiedEventEnvelope` recursively inspects all keys in `features` and `extra_fields` against `PROHIBITED_STREAM_LABEL_KEYS` (`isFraud`, `TARGET`, `target`, `ground_truth`, `ground_truth_label`, `label`, `true_label`, `actual_label`, `fraud_label`, `default_label`, `verification_outcome`, `verified_label`, `analyst_label`, `app_fraud_suspected`, `outcome`, `y_true`, `y`). Any attempt to instantiate an envelope containing a label key raises `ValidationError`.
2. **Public API Isolation (`serving/stream/api.py`):** The FastAPI stream router does not import `VerifierLabelStore`, does not expose any label lookup route, and returns strictly label-free JSON across all 6 endpoints. Automated recursive key scans across `/config`, `/summary`, `/preview`, `/events`, `/events/{event_id}`, `/events/{event_id}/provenance`, and persisted `mixed_event_stream.json` confirmed `0` prohibited keys.
3. **Privileged Verifier Boundary (`serving/stream/label_store.py`):** Calling `VerifierLabelStore.get_label(...)` without `verifier_token=VERIFIER_PRIVILEGED_TOKEN` raises `VerifierAccessDeniedError`. Authorized lookups resolve strictly by immutable `source_record_reference` and preserve task-specific semantics (`target_name = "app_fraud_label"`, `original_target_column = "isFraud"`). Synthetic NPA fixtures and negative controls return `None` (`0` invented labels).

---

## 8. Real Stream API Examples (Captured via In-Process ASGI)

All 6 endpoints mounted under `/api/v1/stream` returned HTTP `200` with zero label leakage:

### `GET /api/v1/stream/preview?limit=6` (Excerpt)
```json
{
  "stream_id": "SAFARI_R2_MIXED_STREAM_D0923B6FB4BE",
  "labels_stripped_from_stream": true,
  "items": [
    {
      "sequence_index": 1,
      "event_id": "EVT_0001_ADA5DF40",
      "simulated_arrival_time": "2026-11-01T09:00:00Z",
      "original_event_time_or_step": 551,
      "event_domain": "PAYMENT_TRANSACTION",
      "source_record_reference": "paysim_app::client_2::TXN_VAL_0000252",
      "partition_role": "PREVIOUSLY_USED_TUNING_CALIBRATION",
      "feature_schema_version": "app_39_ablated_v1",
      "feature_count": 39,
      "schema_validation_status": "VALID_COMPLETE",
      "verification_status": "PENDING_VERIFICATION",
      "simulated_bank_id": "client_2"
    },
    {
      "sequence_index": 4,
      "event_id": "EVT_0004_EB94695F",
      "simulated_arrival_time": "2026-11-01T09:02:15Z",
      "original_event_time_or_step": "STATIC_ORIGINATION_SNAPSHOT",
      "event_domain": "CREDIT_RISK_APPLICATION",
      "source_record_reference": "npa_contract_fixture::client_1::SYN_NPA_FIXTURE_0001",
      "partition_role": "SYNTHETIC_CONTRACT_FIXTURE",
      "feature_schema_version": "npa_35_v1",
      "feature_count": 35,
      "schema_validation_status": "VALID_COMPLETE",
      "verification_status": "NOT_APPLICABLE_CONTRACT_FIXTURE",
      "simulated_bank_id": "client_1",
      "is_synthetic_fixture": true
    }
  ]
}
```

### `GET /api/v1/stream/events/EVT_0001_ADA5DF40/provenance` (Excerpt)
```json
{
  "event_id": "EVT_0001_ADA5DF40",
  "source_record_reference": "paysim_app::client_2::TXN_VAL_0000252",
  "partition_role": "PREVIOUSLY_USED_TUNING_CALIBRATION",
  "feature_schema_version": "app_39_ablated_v1",
  "simulated_bank_id": "client_2",
  "data_provenance": {
    "dataset_name": "PaySim-derived Original APP Dataset (39 Ablated Features)",
    "source_file": "app_fl/sites_data/client_2/local_val.pkl",
    "authorization_status": "AUTHORIZED_ACADEMIC_SYNTHETIC",
    "original_split_name": "val_tune_step_551_600",
    "eligible_for_new_fl_feedback": false,
    "is_synthetic_fixture": false,
    "is_negative_control": false
  },
  "labels_exposed": false
}
```

---

## 9. Verification & Regression Test Results

| Verification Check | Command / Scope | Result |
| :--- | :--- | :---: |
| **New R2 Mixed-Stream Test Suite** | `tests.test_r2_mixed_event_stream` (all 15 Section 9 requirements) | **PASS (`12/12`)** |
| **Full 17-Module Backend Regression Suite** | R2 + R1 + APP Stages 1–4 + DP + Registry + Pruning + NPA C2.1/C2.2/C2.4b1/S1 + SOC D1/Cleanup + Phase 2 Policy V2 | **PASS (`315/315` in 70.5s)** |
| **Original Artifact SHA-256 Parity vs. R0** | All `62/62` non-research entries in `SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json` + 3 `feedback.db` + `safari_soc_demo.db` | **PASS (`62/62` exact match)** |
| **AgentDS / SynSEPA Retirement Check** | Retired `/api/v1/soc/research/*` endpoints remain HTTP `404` | **PASS** |
| **SOC Demo Database Integrity** | `scripts/cleanup_soc_demo_data.py --verify` | **PASS (`verified: true`, `0` issues)** |
| **FastAPI Lifespan Startup/Shutdown** | In-process ASGI lifespan (`APP_B_v1`, `NPA_REF_LGBM_50_v1`, `SOC_MVP`, `R1_ROUTING`, `stream_router`) | **PASS** |
| **Frontend Build & Unit Tests** | `npm --prefix frontend run build` (`tsc -b && vite build`) & `npm --prefix frontend test -- --run` | **PASS (build clean, `12/12` tests)** |

---

## 10. Files Added / Updated in R2

- **Created `serving/stream/` package:**
  - `serving/stream/__init__.py`
  - `serving/stream/schemas.py`
  - `serving/stream/contracts.py`
  - `serving/stream/label_store.py`
  - `serving/stream/adapters.py`
  - `serving/stream/builder.py`
  - `serving/stream/api.py`
- **Mounted stream router:** `serving/main.py` (added `app.include_router(stream_router)` only; original APP/NPA/SOC/Routing endpoints untouched; retired research routers remain unmounted).
- **Updated `.gitignore`:** Added `serving/simulation_data/` to prevent accidental staging of generated stream artifacts or verifier SQLite files.
- **Created R2 tests:** `tests/test_r2_mixed_event_stream.py`.
- **Materialized default stream (gitignored):** `serving/simulation_data/r2_stream/{mixed_event_stream.json,stream_manifest.json,verifier_ground_truth.db}`.
- **Report:** `docs/SAFARI_RECOVERY_R2_MIXED_STREAM.md`.

---

## 11. Remaining Blockers & Handoff Notes for Phases R3–R5

1. **Home Credit NPA Dataset-Use Authorization (Active Blocker for Real NPA Data):** Until written dataset-use authorization is recorded in `docs/NPA_OWNER_DATA_USE_AUTHORIZATION.json`, genuine Home Credit applicant rows remain blocked fail-closed. Phase R3 can route and run genuine `NPA_REF_LGBM_50` inference on the permitted synthetic 35-feature contract fixtures (clearly labeled as synthetic contract checks, not clinical/real-world credit metrics), while abstaining or flagging unverified real NPA data appropriately.
2. **PaySim `TransactionInput` Float Compatibility Note (for Phase R3):** Real PaySim APP rows carry `float64` fractional values in `beneficiary_age_days` (matching `APP_B_v1` training data), whereas `serving/schema.py` (`TransactionInput`) currently validates `beneficiary_age_days` as `Optional[int]`. Phase R3 should cleanly align the serving adapter/schema for float day counts without mutating PaySim features.
3. **Policy V2 `npa_inference_authorized=False` Hardcode (for Phase R3):** As noted in R0/R1, the Phase 2 router currently hardcodes `npa_inference_authorized=False`; Phase R3 will carefully refactor original-model routing and genuine inference governance.
4. **PaySim Holdout Exposure Disclosure (for Phases R4–R5):** Because no completely zero-touch PaySim cohort remains, Phase R4 delayed verification and Phase R5 FL integration must enforce explicit partition eligibility rules and never recycle `step <= 550` consumed feedback or `step > 650` retrospective benchmark records as new FL training data.

---

## 12. Final Verdict

**`SAFARI R2 CONDITIONAL — STREAM INFRASTRUCTURE COMPLETE WITH DOCUMENTED DATA LIMITATIONS`**

Recovery Phase R2 is complete and verified. Execution stops here pending user authorization to begin Recovery Phase R3.
