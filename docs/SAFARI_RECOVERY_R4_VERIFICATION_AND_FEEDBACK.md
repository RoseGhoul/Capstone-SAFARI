# SAFARI Recovery Phase R4 — Three-Bank Delayed Verification & Original-Model Feedback Report

- **Date:** 2026-11-21
- **Phase:** R4 — Three-Bank Delayed Verification and Original-Model Feedback Pipeline (No R5 FL training, no R6 dashboard rebuild, no Kafka)
- **Workspace:** `BOI_Hackathon` (continuing directly from R0, R1, R2, R2.1, and R3)
- **Final Verdict:** **`SAFARI R4 CONDITIONAL — APP FEEDBACK VERIFIED; NPA GROUND TRUTH OR FUTURE FL EVIDENCE RESTRICTED`**

---

## 1. Architecture & Files Changed

Recovery Phase R4 introduces a physically bank-isolated, prediction-first delayed verification and feedback pipeline under `serving/verification/`, connecting persisted R3 original-model predictions (`serving/simulation_data/r3_routing/r3_routing_predictions.db`) to isolated per-bank SQLite databases and a read-only `app_fl/client/feedback_loader.py` export adapter without modifying any historical APP FL databases, model weights, or registries.

### Files Created / Modified
- **Created `serving/verification/` package:**
  - `serving/verification/schemas.py` — 8 required APP lifecycle statuses (`PREDICTION_RECORDED`, `AWAITING_VERIFICATION`, `VERIFICATION_DUE`, `VERIFIED`, `FEEDBACK_CANDIDATE`, `TRAINING_INELIGIBLE`, `RESERVED_FOR_FL`, `CONSUMED_BY_FL`) + `NO_AUTHORIZED_GROUND_TRUTH`, legal state-machine transition guard (`VALID_LIFECYCLE_TRANSITIONS`, `InvalidLifecycleTransitionError`), `BankIsolationViolationError`, and `compute_classification_outcome()`.
  - `serving/verification/clock.py` — Deterministic, monotonically non-decreasing `SimulatedVerificationClock` persisted to `serving/simulation_data/r4_feedback/simulation_clock.json` (7-day illustrative simulated APP delay; rejects backwards time travel).
  - `serving/verification/bank_store.py` — Physically isolated per-bank SQLite `BankVerificationStore` with separate `bank_app_events`, `bank_npa_events`, and label-free `bank_audit_log` tables, DB-level `CHECK` constraints blocking any NPA fixture labels/eligibility, `UNIQUE(event_id, model_version)` idempotency constraints, and atomic rollback transitions.
  - `serving/verification/engine.py` — `R4VerificationPipelineService`, `BankScopedVerificationService` (cross-bank access enforcement), privileged `verify_due_events()`, genuine TP/TN/FP/FN reconstruction for strict & standard APP thresholds, and read-only `export_readonly_app_fl_feedback()` validated against `HumanFeedbackSubmission` and `app_fl/client/validation.py`.
  - `serving/verification/api.py` — Local FastAPI router mounted at `/api/v1/verification/r4/*` (label-free public operational endpoints + `X-Safari-Verifier-Token`-gated privileged verification/results/export-readiness endpoints returning HTTP `403` without authorization).
  - `serving/verification/__init__.py` — Package exports.
- **Updated `serving/main.py`:** Mounted `r4_verification_router` alongside unchanged APP/NPA/SOC/Routing/Stream routers (retired `/api/v1/soc/research/*` endpoints remain HTTP `404`).
- **Created `tests/test_r4_verification_and_feedback.py`:** Comprehensive regression suite covering all 24 Section 15 mandatory checks.
- **Report:** `docs/SAFARI_RECOVERY_R4_VERIFICATION_AND_FEEDBACK.md`.

---

## 2. Three-Bank Isolated Database Topology

All R4 state is isolated under `serving/simulation_data/r4_feedback/` (gitignored via `serving/simulation_data/`), completely separate from historical `app_fl/sites_data/client_{1,2,3}/feedback.db`:

| Simulated Bank | Isolated R4 SQLite Database Path | Size (Bytes) | SHA-256 (after E2E run) | Historical `app_fl` DB Modified? |
| :--- | :--- | :---: | :--- | :---: |
| **`client_1`** | `serving/simulation_data/r4_feedback/client_1/bank_verification_feedback.db` | `528,384` | `66a841ab2b6c33da...` | **No** (`d6c176c17a282fc5...` unchanged) |
| **`client_2`** | `serving/simulation_data/r4_feedback/client_2/bank_verification_feedback.db` | `393,216` | `c4e702db8ec1929f...` | **No** (`4f4eb77aefe71132...` unchanged) |
| **`client_3`** | `serving/simulation_data/r4_feedback/client_3/bank_verification_feedback.db` | `397,312` | `f07e97bc6c381468...` | **No** (`f57633551aaa7610...` unchanged) |
| **Clock State** | `serving/simulation_data/r4_feedback/simulation_clock.json` | JSON | Label-free | N/A |

Each bank SQLite DB contains three distinct tables: `bank_app_events`, `bank_npa_events`, and `bank_audit_log`. No raw training records are shared across banks. *(Note: database separation enforces operational bank isolation, NOT formal differential privacy.)*

---

## 3. Prediction-to-Verification Lifecycle

1. **Prediction-First Ingestion (`POST /api/v1/verification/r4/ingest`):** Reads ONLY persisted R3 `executed_real_inference=True` predictions and unmodified label-free R2.1 feature vectors (`labels_accessed = false`). Never generates new predictions.
   - `180` genuine PaySim APP test-origin records (`TEST_ORIGIN_FEEDBACK_CANDIDATE`): `PREDICTION_RECORDED -> AWAITING_VERIFICATION` (due `simulated_arrival_time + 7 days`, `verified_label = NULL`).
   - `1` APP denominator negative control (`NC_IRRELEVANT_EXTRA_FIELDS_007` in `client_1`): `PREDICTION_RECORDED -> TRAINING_INELIGIBLE`.
   - `45` NPA synthetic contract fixtures (`9` in `client_1`, `12` in `client_2`, `24` in `client_3`): stored in `bank_npa_events` with `NO_AUTHORIZED_GROUND_TRUTH`.
   - `6` abstained negative controls: skipped (no executed prediction).
2. **Pre-Due Label Secrecy Check:** Calling `verify_due_events()` at initial clock `2026-11-01T12:00:00Z` released **`0`** labels (`180` still `AWAITING_VERIFICATION`, all `verified_label IS NULL`).
3. **Simulated Clock Advancement (`POST /api/v1/verification/r4/clock/advance`):** Advancing `+8` days to `2026-11-09T12:00:00Z` transitioned all `180` APP events (`client_1: 81`, `client_2: 54`, `client_3: 45`) from `AWAITING_VERIFICATION -> VERIFICATION_DUE` (`labels_accessed = false`, `npa_fixtures_verified = 0`).
4. **Privileged Delayed Verification (`POST /api/v1/verification/r4/verify`):** Enforces `X-Safari-Verifier-Token == VERIFIER_PRIVILEGED_TOKEN` (HTTP `403` otherwise), retrieves original dataset labels from `VerifierLabelStore` by immutable `source_record_reference`, computes genuine `TP/TN/FP/FN` against persisted `APP_B_v1` thresholds, and atomically commits `VERIFICATION_DUE -> VERIFIED -> FEEDBACK_CANDIDATE` (`180/180` APP events; `fl_consumption_status = NOT_CONSUMED`).

---

## 4. Label-Isolation Safeguards

- **Public Operational APIs Strictly Label-Free:** Recursive key scans of `/api/v1/verification/r4/{clock,summary,pending,banks/client_1/summary}` confirmed **`0`** prohibited label or class-count keys (`PROHIBITED_STREAM_LABEL_KEYS`).
- **Fail-Closed Privileged Boundary:** `/api/v1/verification/r4/verify`, `/results`, and `/banks/{bank_id}/feedback/export-readiness` all return HTTP `403 Forbidden` when `X-Safari-Verifier-Token` is missing or invalid.
- **Label-Free Audit Logs:** `bank_audit_log` records lifecycle transitions without ever writing ground-truth label values.
- **Historical Exposure Disclosure:** R3 already executed a privileged retrospective audit on these 180 `step 651..688` records. R4 demonstrates enforcement of the operational label-release boundary and delayed verification mechanics — it does **not** claim these labels were never inspected during development.

---

## 5. Simulated Verification Clock Semantics

- **APP Simulated Delay (`7` Days):** Explicitly tagged `SIMULATED_ILLUSTRATIVE_7_DAY_APP_VERIFICATION_DELAY` (illustrative APP scam confirmation delay; **not** a true observed PaySim confirmation delay).
- **NPA Simulated 90-Day Maturity Guard:** Advancing the simulated clock an additional `+90` days (to `2027-02-07T12:00:00Z`, and `+180` days in unit tests) produced **`0`** newly due or verified NPA records. Simulated maturity NEVER converts synthetic NPA fixtures into verified default outcomes.
- **Monotonicity:** Backwards clock jumps raise `ValueError`; zero-delta advances and repeated refreshes are safe idempotent no-ops.

---

## 6. Genuine APP TP / TN / FP / FN Results Per Bank (Reconstructed from Persisted `APP_B_v1` Predictions)

All outcomes below were reconstructed strictly from persisted R3 `APP_B_v1` probabilities (`strict_01_fpr = 0.998786`, `standard_10_fpr = 0.001162`) compared against `VerifierLabelStore` (zero hardcoding, zero threshold recomputation):

### 6.1 Primary Operating Policy (`strict_01_fpr = 0.998786`)

| Bank | Verified APP | Pos / Neg (Prevalence) | TP | TN | FP | FN | Correct / Incorrect | Precision | Recall | FPR | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`client_1`** | `81` | `11 / 70` (`13.58%`) | `11` | `70` | `0` | `0` | `81 / 0` | `1.0000` | `1.0000` | `0.0000` | `1.0000` | `1.0000` |
| **`client_2`** | `54` | `12 / 42` (`22.22%`) | `10` | `42` | `0` | **`2`** | `52 / 2` | `1.0000` | `0.8333` | `0.0000` | `1.0000` | `1.0000` |
| **`client_3`** | `45` | `14 / 31` (`31.11%`) | `13` | `31` | `0` | **`1`** | `44 / 1` | `1.0000` | `0.9286` | `0.0000` | `1.0000` | `1.0000` |
| **Overall** | **`180`** | **`37 / 143` (`20.56%`)** | **`34`** | **`143`** | **`0`** | **`3`** | **`177 / 3`** | **`1.0000`** | **`0.9189`** | **`0.0000`** | **`0.9999`** | **`0.9993`** |

### 6.2 Secondary Operating Policy (`standard_10_fpr = 0.001162`)

| Bank | Verified APP | TP | TN | FP | FN | Correct / Incorrect | Precision | Recall | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`client_1`** | `81` | `11` | `69` | **`1`** | `0` | `80 / 1` | `0.9167` | `1.0000` | `0.0143` |
| **`client_2`** | `54` | `12` | `42` | `0` | `0` | `54 / 0` | `1.0000` | `1.0000` | `0.0000` |
| **`client_3`** | `45` | `14` | `31` | `0` | `0` | `45 / 0` | `1.0000` | `1.0000` | `0.0000` |
| **Overall** | **`180`** | **`37`** | **`142`** | **`1`** | **`0`** | **`179 / 1`** | **`0.9737`** | **`1.0000`** | **`0.0070`** |

### 6.3 Genuine Reconstructed Misclassifications (Zero Fabrication)
- **Strict Policy False Negatives (`3`):**
  - `EVT_0002_BABEE011` (`client_2`, `TXN_TEST_0000019`, `step 652`): `p = 0.998653 < 0.998786`, `verified_label = 1` -> `FN` (strict) / `TP` (standard).
  - `EVT_0185_02682537` (`client_2`, `TXN_TEST_0029984`, `step 686`): `p = 0.997431 < 0.998786`, `verified_label = 1` -> `FN` (strict) / `TP` (standard).
  - `EVT_0014_A1B0E4EB` (`client_3`, `TXN_TEST_0001133`, `step 656`): `p = 0.998653 < 0.998786`, `verified_label = 1` -> `FN` (strict) / `TP` (standard).
- **Standard Policy False Positive (`1`):**
  - `EVT_0199_C4D06275` (`client_1`, `TXN_TEST_0038528`, `step 687`): `p = 0.997431 >= 0.001162`, `verified_label = 0` -> `FP` (standard) / `TN` (strict).

---

## 7. NPA Verification Restrictions

- **Home Credit Authorization Status:** Still `BLOCKED_PENDING_OWNER_AUTHORIZATION` (`docs/NPA_OWNER_DATA_USE_AUTHORIZATION.json` absent; `npa_c2_4b4a_research_execution_decision.md` UNCONFIRMED).
- **Bank-Local History Preserved (`45` synthetic fixtures):** `client_1: 9`, `client_2: 12`, `client_3: 24` stored in `bank_npa_events` with `lifecycle_status = NO_AUTHORIZED_GROUND_TRUTH`, `verified_label = NULL`, `classification_outcome = NULL`, `feedback_training_eligible = 0`.
- **Database-Level Guard:** SQLite `CHECK (verified_label IS NULL)`, `CHECK (classification_outcome IS NULL)`, and `CHECK (feedback_training_eligible = 0)` constraints on `bank_npa_events` physically prevent writing synthetic labels or marking fixtures eligible.
- **Metrics:** Zero NPA accuracy computed; zero cross-task combined metrics (`FORBIDDEN_SEPARATE_TASK_SEMANTICS`).

---

## 8. Feedback Row Counts Per Bank & Feature-Contract Validation

| Bank | Verified APP | Eligible `FEEDBACK_CANDIDATE` | Ineligible (`TRAINING_INELIGIBLE`) | Pending / Due | Consumed by FL | Retains Both Correct & Incorrect? | `app_fl` Loader & 39-Feature Validation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`client_1`** | `81` | **`81`** (`11` TP, `70` TN; `1` FP @ std) | `1` (denominator control) | `0 / 0` | `0` | Yes | **PASS** (`39` features, `align_and_validate_features` + `HumanFeedbackSubmission` + `FeedbackDatabase` round-trip) |
| **`client_2`** | `54` | **`54`** (`10` TP, `42` TN, `2` FN) | `0` | `0 / 0` | `0` | Yes | **PASS** |
| **`client_3`** | `45` | **`45`** (`13` TP, `31` TN, `1` FN) | `0` | `0 / 0` | `0` | Yes | **PASS** |
| **Total** | **`180`** | **`180`** | **`1`** | **`0 / 0`** | **`0`** | **Yes (177 correct + 3 FN strict)** | **PASS (`0` NPA rows, `0` reserved val/eval rows)** |

All 180 exported records preserve the exact unmodified 39-feature PaySim vector (including fractional `beneficiary_age_days` and `days_since_first_transaction`), pass `validate_app_features()`, `HumanFeedbackSubmission` schema validation, `align_and_validate_features()`, `validate_labels()`, and round-trip cleanly through an isolated temporary `FeedbackDatabase.export_labelled_dataframe(only_untrained=True)` without ever touching `app_fl/sites_data/client_*/feedback.db`.

---

## 9. Training Eligibility, Sampling Bias & Data-Exposure Limitations

1. **Selection Bias Audit (`37/180 = 20.56%` Fraud Prevalence):** In the underlying valid PaySim `step 651..688` test-origin pool (`17,407` rows), natural fraud prevalence is **`380 / 17,407 = 2.18%`**. During privileged offline R2.1 stream construction (`serving/stream/adapters.py`), each bank was intentionally stratified with elevated positive rates (`client_1: 13.58%`, `client_2: 22.22%`, `client_3: 31.11%`) so a compact 180-event stream would contain enough genuine fraud cases across all three banks to exercise routing, verification, and error discovery. **This 20.56% rate is an experimental stratified sample, NOT representative banking fraud prevalence.**
2. **Retrospective Exposure (Not a Blind Holdout):** All three disjoint R2.1 cohorts (`651..688` feedback candidates, `689..700` reserved candidate validation, `701..743` reserved final evaluation) come from `global_test.pkl` (`step > 650`), which was inspected during earlier development. While strict chronological disjointness guarantees zero row overlap between R5 feedback updates and future validation/evaluation slices, it constitutes a **controlled retrospective experiment**, not prospective blind generalization.

---

## 10. Retry/Idempotency, Crash Consistency & Cross-Bank Isolation Evidence

- **Ingestion Replay:** Re-running `ingest_r3_predictions()` returned `app_newly_recorded_pending = 0`, `app_idempotent_skipped = 181`, `npa_idempotent_skipped = 45`.
- **Verification Replay:** Re-running `verify_due_events()` returned `newly_verified_app_events = 0`, `0` duplicate rows, and `0` label overwrites.
- **Crash-Consistency Rollback (`test_03`):** Injecting a `RuntimeError` immediately before SQLite commit inside `finalize_app_verification_atomic()` rolled back cleanly — the event remained `VERIFICATION_DUE` with `verified_label = NULL` and committed cleanly on retry.
- **Cross-Bank Isolation (`test_04` & E2E probe):** `BankScopedVerificationService("client_1")` raised `BankIsolationViolationError` on all cross-bank read/export probes targeting `client_2` or `client_3`, and `BankVerificationStore("client_1")` rejected cross-bank writes.

---

## 11. Model, Registry & Database Preservation Hashes

- **Original APP, NPA & Privacy Artifacts:** **`62/62`** non-research entries in `docs/SAFARI_RECOVERY_R0_UNTRACKED_BACKUP_MANIFEST.json` match the R0 SHA-256 baseline bit-for-bit:
  - `models/app/registry_index.json`: `fab6a0712795c4c0...` (`deployed_inference_version = "APP_B_v1"`, unchanged)
  - `models/app/baseline/APP_B_v1/model.txt`: `7c822b8abeb4db71...`
  - `serving/npa_model/NPA_REF_LGBM_50.txt`: `629801708f451c67...`
- **Historical APP FL Feedback DBs (Unchanged, `391` total / `361` consumed / `max_step = 550`):**
  - `app_fl/sites_data/client_1/feedback.db`: `d6c176c17a282fc5d6926673fa4633bc51d2a34e5a153d832f8d579f3b5eb5ba`
  - `app_fl/sites_data/client_2/feedback.db`: `4f4eb77aefe71132925a15a007efc42f3b4b22db06dea66027a2284bfd2a43ba`
  - `app_fl/sites_data/client_3/feedback.db`: `f57633551aaa7610663dad584dfe112c8d022b509ca306434d0246fcc5dd84af`
- **SOC Demo DB:** `serving/soc_data/safari_soc_demo.db` (`180e799798ab2f2d...`, `cleanup_soc_demo_data.py --verify` -> `verified: true`).

---

## 12. Regression Test Counts

| Test Suite | Result |
| :--- | :--- |
| **New R4 Verification & Feedback Suite (`tests.test_r4_verification_and_feedback`)** | **PASS (`5/5` test methods covering all 24 Section 15 checks)** |
| **Full 20-Module Backend Regression Suite** (R4 + R3 + R2.1 + R2 + R1 + APP Stages 1–4 + DP + Registry + Pruning + NPA C2.1/C2.2/C2.4b1/S1 + SOC D1/Cleanup + Phase 2 Policy V2) | **PASS (`335/335` tests)** |
| **SOC Demo DB Integrity (`scripts/cleanup_soc_demo_data.py --verify`)** | **PASS (`verified: true`, `0` issues)** |
| **FastAPI ASGI Lifespan Startup/Shutdown** | **PASS** |
| **Frontend Build & Vitest (`tsc -b && vite build` & `vitest run`)** | **PASS (build clean, `12/12` Vitest tests)** |

---

## 13. Honest R5 Readiness Assessment & Blockers

Having verified feedback in R4 does **not** automatically imply unconstrained R5 FL readiness. Specifically:

1. **APP Retrospective FL Feasibility (Conditionally Ready, with Clear Statistical Limits):**
   - **Infrastructure readiness:** Ready. All 3 banks have verified, 39-feature-validated, `app_fl`-loader-compatible feedback (`client_1: 81`, `client_2: 54`, `client_3: 45`; `180` total, `37` pos / `143` neg), and disjoint `RESERVED_CANDIDATE_VALIDATION` (`9,012` rows, `152` pos) and `RESERVED_FINAL_EVALUATION` (`4,485` rows, `486` pos) cohorts exist for retrospective candidate gating and comparison.
   - **Important statistical limitation:** `APP_B_v1` already achieves `ROC-AUC = 0.9999` and `34/37` strict recall (only **`3` False Negatives** across `180` rows: `0` in `client_1`, `2` in `client_2`, `1` in `client_3`) with an enriched `20.56%` sample prevalence. With only `180` feedback rows and `3` strict errors, a DP-FL leaf-refit round in R5 is very likely to exhibit **no statistically meaningful improvement over `APP_B_v1`** (or could even degrade calibration under DP noise), making **governed baseline retention** (`APP_B_v1` retained unless candidate passes all promotion gates) the most scientifically realistic expected outcome! Furthermore, because `step > 650` was previously inspected during earlier development, R5 cannot claim an independently untouched blind holdout — only a controlled retrospective evaluation on the disjoint `689..700` / `701..743` partitions.
2. **NPA FL Readiness (Hard Blocked):**
   - Real Home Credit NPA dataset-use authorization remains `BLOCKED_PENDING_OWNER_AUTHORIZATION`. Zero authorized NPA ground-truth labels exist (`NO_AUTHORIZED_GROUND_TRUTH`), and protected `PHASE_B_TEST` remains untouched. Real-data NPA FL updates **cannot** execute in R5 until written owner authorization and partition approval are provided.

---

## 14. Final Verdict

**`SAFARI R4 CONDITIONAL — APP FEEDBACK VERIFIED; NPA GROUND TRUTH OR FUTURE FL EVIDENCE RESTRICTED`**

Recovery Phase R4 is complete and verified. Execution stops here pending user authorization to begin Recovery Phase R5.
