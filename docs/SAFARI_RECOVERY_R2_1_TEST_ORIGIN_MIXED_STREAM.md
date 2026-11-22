# SAFARI Recovery Phase R2.1 — Test-Origin Mixed Event Stream Correction Report

- **Date:** 2026-11-21
- **Phase:** R2.1 — Correction of Mixed APP/NPA Event Stream to Disjoint Test-Origin Cohorts & Three-Bank Non-IID Distribution
- **Workspace:** `BOI_Hackathon` (continuing directly from R0, R1, and R2; no model retraining, no FL execution, no Kafka)
- **R2.1 Execution Gate Verdict:** **`PASS (CONDITIONAL ON NPA AUTHORIZATION) — SAFE TO PROCEED TO PHASE R3`**
  - Valid original PaySim APP test-origin events (`180` selected from `17,407`-row `step 651..688` pool): **VERIFIED**
  - Protected-data violations: **ZERO** (Home Credit NPA raw/C2.1 data strictly blocked fail-closed; `PHASE_B_TEST` untouched)
  - Label leakage: **ZERO** (all public APIs, envelopes, and stream JSON verified recursively label-free)
  - Original model artifact & registry modifications: **ZERO** (`62/62` R0 SHA-256 hashes exact match; `APP_B_v1` remains deployed)
  - Experiment cohort overlap: **ZERO** (`TEST_ORIGIN_FEEDBACK_CANDIDATE`, `RESERVED_CANDIDATE_VALIDATION`, `RESERVED_FINAL_EVALUATION`, and `HISTORICAL_EXPOSURE_ONLY` strictly disjoint)

---

## 1. Why R2 Required Correction (R2 -> R2.1 Delta)

The initial R2 stream drew 90 APP events from PaySim `step 551..600` (previously used for tuning) and only 15 from `step > 650` (unassigned to banks). R2.1 corrects the data-selection strategy to match the finalized multi-bank SAFARI objective:
1. **Test-Origin APP Selection:** Genuine APP stream events are now drawn strictly from PaySim **test-origin** records (`step > 650`, `app_fl/sites_data/cached_splits/global_test.pkl`), outside both `APP_B_v1` baseline training (`step <= 550`) and historical tuning/gating (`551..650`).
2. **Disjoint Experiment Role Partitioning:** The `30,904` valid 39-feature rows in `global_test.pkl` are split chronologically into three mutually exclusive cohorts so future FL feedback can never overlap candidate validation or final evaluation.
3. **Three-Bank Mixed Non-IID Distribution:** All three simulated banks (`client_1`, `client_2`, `client_3`) receive a mixed stream containing BOTH APP test-origin payments AND NPA 35-feature events (contract fixtures while real Home Credit access remains blocked), with non-IID volume, demographic skew, and distinct class prevalence.
4. **Configurable & Reproducible Replay:** `StreamConfig` supports arbitrary `app_count`, `npa_contract_fixture_count`, `app_to_npa_ratio`, `app_bank_weights`, `npa_bank_weights`, and `seed` via pure local Python/FastAPI (zero Kafka).

---

## 2. Exact Source Datasets & Authorization Status

| Model Family | Source Dataset / Location | Authorization Status | R2.1 Usage & Restrictions |
| :--- | :--- | :--- | :--- |
| **APP (39 features)** | `app_fl/sites_data/cached_splits/global_test.pkl` (`80,826` raw rows; `30,904` valid 39-feature rows with finite values & `0 <= transfer_percentage_of_balance <= 1.0`, unmodified `float64` fractional days preserved) | `AUTHORIZED_ACADEMIC_SYNTHETIC` | Partitioned chronologically into 3 strictly disjoint cohorts (`651..688`, `689..700`, `701..743`). `180` test-origin records selected into default stream across `client_1`/`client_2`/`client_3`. |
| **NPA (35 features, real)** | Home Credit Default Risk (`New_NPA_Dataset/NPA/`, `scratch/npa_phase_c2_1/`, protected `PHASE_B_TEST` `41,735` rows) | **`BLOCKED_PENDING_OWNER_AUTHORIZATION`** | **Zero real rows read or copied.** `require_npa_dataset_authorization()` fails closed (`NPADatasetAuthorizationError`) because `docs/NPA_OWNER_DATA_USE_AUTHORIZATION.json` is absent and `npa_c2_4b4a_research_execution_decision.md` remains UNCONFIRMED. |
| **NPA (35 features, contract fixtures)** | Non-sensitive synthetic 35-feature fixtures generated solely from `serving/npa_model/reference_preprocessor.json` vocabularies | `PERMITTED_NON_SENSITIVE_CONTRACT_FIXTURE` | `45` fixtures distributed non-IID across all 3 banks (`client_1: 9`, `client_2: 12`, `client_3: 24`). `feedback_training_eligible = false`, `0` invented ground-truth labels. |
| **Negative Controls** | `NegativeControlBuilder` (`serving/stream/adapters.py`) | `PERMITTED_NON_SENSITIVE_CONTRACT_FIXTURE` | `7` explicitly classified routing/validation control fixtures across all 3 banks (`0` fake predictions/labels). |

---

## 3. Original-Model Training Boundary & Historical Exposure Audit

- **Original `APP_B_v1` Training Boundary:** `step <= 550` (`dataset_paysim/train_model.py`). Verified `0` records with `step <= 550` in the R2.1 stream.
- **Historical APP FL Feedback Consumption (`app_fl/sites_data/client_{1,2,3}/feedback.db`):** `391` total reviewed rows (`361` consumed in FL Round 2 across `client_1: 121`, `client_2: 120`, `client_3: 120`; `30` `UNCERTAIN`), all within `step 1..550` (`max_consumed_step = 550`). Verified `0` overlap with R2.1 cohorts.
- **Historical Tuning / Calibration / Gating (`551..650`):** Classified as `HISTORICAL_EXPOSURE_ONLY` (`0` selected in default R2.1 stream).
- **Honest Historical Exposure Caveat (`step > 650`):** `global_test.pkl` was not used to fit `APP_B_v1` weights, **but** it was repeatedly evaluated during earlier model development. Accordingly:
  - Every APP stream record retains `original_partition_role = PREVIOUSLY_INSPECTED_EVALUATION`, `experiment_partition_role = TEST_ORIGIN_FEEDBACK_CANDIDATE`, `historical_exposure_status = RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST`, and `prior_evaluation_role_retired = true`.
  - We explicitly **do not** claim that splitting `global_test.pkl` creates a pristine blind holdout; the downstream R4/R5 design is an honest **retrospective** test-origin experiment with strict non-overlap between feedback, validation, and final evaluation.

---

## 4. Non-Overlapping Experiment Cohort Allocation (APP `global_test.pkl`)

Stream ID: `SAFARI_R2_1_MIXED_STREAM_D914454D1277` (`seed = 42`, `stream_order_sha256 = d914454d12776c777703c079775d1abb4ee89c0d1cc8c4bc5a92f441d464d08c`).

| Experiment Partition Role | Step Range | Pool Size | Selected in Stream | Pool IDs SHA-256 (prefix) | Privileged Positives / Negatives (Verifier-Only Prep) | FL Feedback Eligible? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `TEST_ORIGIN_FEEDBACK_CANDIDATE` | `651..688` | `17,407` | **`180`** | `1d16147fc97297c2` | Pool: `380` pos / `17,027` neg (`2.18%`); Selected: `37` pos / `143` neg | **Yes** (after R4 verification; retired from final eval) |
| `RESERVED_CANDIDATE_VALIDATION` | `689..700` | `9,012` | `0` | `45be5e4a0e5aba76` | Pool: `152` pos / `8,860` neg (`1.69%`) | **No** (future FL validation/calibration only) |
| `RESERVED_FINAL_EVALUATION` | `701..743` | `4,485` | `0` | `ff41ffc6bad003b5` | Pool: `486` pos / `3,999` neg (`10.84%`) | **No** (retrospective final comparison only) |
| `HISTORICAL_EXPOSURE_ONLY` | `1..650` | Historical | `0` | — | Audited separately (`361` consumed in FL Round 2) | **No** |

- **Overlap Verification:** `overlap_with_baseline_or_tuning_or_consumed_fl = 0`, `overlap_between_feedback_val_eval = 0`, `cross_bank_overlap = 0`.

---

## 5. Three-Bank Non-IID Mixed Event Distribution (`232` Total Events)

All three banks (`client_1`, `client_2`, `client_3`) receive BOTH APP test-origin records AND NPA 35-feature fixtures (plus bank-assigned negative controls), with non-IID institutional volumes, demographic profiles (`assign_non_iid_bank_for_app`), and distinct class prevalence (reported strictly from privileged offline preparation inside `VerifierLabelStore`):

| Simulated Bank | Institutional Archetype | Genuine APP (`TEST_ORIGIN_FEEDBACK_CANDIDATE`) | Privileged APP Class Mix (Verifier-Only) | NPA 35-Feature Contract Fixtures (Synthetic) | Negative Controls | Total Bank Events |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`client_1`** | Retail & Young Digital Bank (APP-heavier) | **`81`** (`step 655..688`) | `11` pos / `70` neg (`13.6%`) | **`9`** (Prime profile) | `3` | **`93`** |
| **`client_2`** | Affluent & Senior Wealth Bank (Balanced) | **`54`** (`step 652..688`) | `12` pos / `42` neg (`22.2%`) | **`12`** (Mid-market profile) | `2` | **`68`** |
| **`client_3`** | Commercial & Lending-Heavy Bank (NPA-heavier) | **`45`** (`step 651..688`) | `14` pos / `31` neg (`31.1%`) | **`24`** (High-LTI commercial profile) | `2` | **`71`** |
| **Total** | **3 Simulated Banks** | **`180`** | **`37` pos / `143` neg** | **`45`** (`0` fake labels) | **`7`** | **`232`** |

> **Honest Limitation:** Because real Home Credit NPA data remains blocked pending authorization, mixed-domain operation at all three banks uses explicitly labeled synthetic NPA 35-feature contract fixtures. Genuine two-model performance evaluation is **not** yet achieved until owner NPA authorization is recorded.

---

## 6. Label Isolation & Artifact Preservation Evidence

1. **Zero Label Leakage in Public Surfaces:** Recursive key scans across all public endpoints (`/api/v1/stream/{config,summary,banks,banks/client_1/events,partitions,preview,events}`) and persisted `serving/simulation_data/r2_1_stream/{mixed_event_stream.json,stream_manifest.json}` confirmed **`0`** prohibited label or class-count keys (`PROHIBITED_STREAM_LABEL_KEYS`).
2. **Privileged Verifier Boundary (`serving/simulation_data/r2_1_stream/verifier_ground_truth.db`):**
   - Stores exactly **`180`** APP-only ground-truth records (`0` invented labels for NPA fixtures or negative controls) plus the `privileged_cohort_audit` table.
   - Any call to `get_label_by_source_ref()` or `get_privileged_cohort_class_summary()` without `VERIFIER_PRIVILEGED_TOKEN` raises `VerifierAccessDeniedError`.
3. **Original Artifact SHA-256 Parity:** All `62/62` non-research original APP, NPA, and privacy-accountant entries in `docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json` match bit-for-bit, including:
   - `models/app/registry_index.json` (`fab6a0712795c4c0...`, `deployed_inference_version = "APP_B_v1"`)
   - `models/app/baseline/APP_B_v1/model.txt` (`7c822b8abeb4db71...`)
   - `serving/npa_model/NPA_REF_LGBM_50.txt` (`629801708f451c67...`)
   - `serving/npa_model/reference_preprocessor.json` (`c05396da8dabe35d...`)
   - `app_fl/sites_data/client_{1,2,3}/feedback.db` (unchanged: `391` total / `361` consumed).

---

## 7. R2.1 Verification Results & Execution Gate Decision

- **`tests.test_r2_1_test_origin_mixed_stream` (all 20 Section 10 checks):** **PASS (`8/8` test methods, `20/20` requirements verified)**
- **`tests.test_r2_mixed_event_stream` (backward compatibility):** **PASS (`12/12` test methods)**
- **Kafka dependency:** None (`kafka_required = false`).
- **AgentDS / SynSEPA status:** Remain retired (`HTTP 404`).

**R2.1 Execution Gate:** **PASSED** — Proceeding automatically to **Recovery Phase R3 (Intelligent Routing & Original-Model Inference)**.
