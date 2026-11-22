# SAFARI Recovery Phase R3 — Intelligent Routing & Original-Model Inference Report

- **Date:** 2026-11-21
- **Phase:** R3 — Policy V2 Intelligent Routing & Genuine Original APP/NPA Inference on the R2.1 Three-Bank Test-Origin Stream
- **Workspace:** `BOI_Hackathon` (continuing directly from R0, R1, R2, and R2.1; no R4 verification, no R5 FL training, no R6 dashboard rebuild, no Kafka)
- **Final Verdict:** **`SAFARI R2.1 + R3 CONDITIONAL — ORIGINAL APP VERIFIED; NPA DATA OR EXECUTION RESTRICTED`**

---

## 1. Executive Summary

Recovery Phase R3 connects the corrected R2.1 three-bank test-origin mixed banking-event stream (`232` events across `client_1`, `client_2`, and `client_3`) to SAFARI's Policy V2 bidirectional router (`SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0`) and executes genuine original-model LightGBM inference with version-aware idempotent persistence:

1. **Genuine Original APP Inference (`APP_B_v1`):** All **`180/180`** genuine PaySim test-origin payment records (`step 651..688`, `TEST_ORIGIN_FEEDBACK_CANDIDATE`) routed cleanly to `APP_B_v1` (read dynamically from `models/app/registry_index.json["deployed_inference_version"]`, strictly distinct from `active_fl_version = APP_FL_v12`). Fixing `serving/schema.py` (`TransactionInput.beneficiary_age_days` and `days_since_first_transaction` -> `Optional[float]`) eliminated train/serve rounding friction; every single executed APP probability matched direct `lgb.Booster("models/app/baseline/APP_B_v1/model.txt")` inference to 6 decimal places (`0` fabricated scores).
2. **Governed Original NPA Reference Inference (`NPA_REF_LGBM_50`):** Kept the three NPA governance states strictly independent (`feature_compatible`, `inference_authorized`, `ground_truth_evaluation_ready`):
   - **Real Home Credit NPA records:** Remain **strictly fail-closed** (`INFERENCE_NOT_AUTHORIZED`, `BLOCKED_PENDING_OWNER_AUTHORIZATION`) even if fixture execution is enabled.
   - **Permitted non-sensitive synthetic 35-feature contract fixtures (`45` fixtures across all 3 banks):** Recognized accurately as NPA-domain candidates (`feature_compatible = true`), executed through the genuine `NPAModelAdapter` (`NPA_REF_LGBM_50_v1` LightGBM Booster, matching direct `predict_one()` with zero synthetic heuristic), and explicitly stamped `execution_scope = GENUINE_MODEL_ON_SYNTHETIC_CONTRACT_FIXTURE_ONLY` and `ground_truth_evaluation_ready = false` (NOT a genuine Home Credit NPA performance evaluation). Under strict abstention mode (`allow_npa_fixture_inference=False`), all NPA fixtures return structured abstention (`ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED`).
3. **Negative Controls & Abstention:** All `6/6` invalid/incomplete/malformed/unsupported negative controls abstained cleanly with explicit reason codes and failed gates (`NEEDS_ENRICHMENT`: 5, `NO_RELEVANT_MODEL`: 1); `NC_IRRELEVANT_EXTRA_FIELDS_007` ignored all 8 irrelevant extra bank columns in Policy V2's banking-entry coverage denominator.
4. **Zero Cross-Routing, Zero Label Leakage, Version-Aware Idempotency:** Zero APP records routed to NPA, zero NPA records routed to APP, zero ground-truth labels read by the router (`serving/routing/stream_runner.py` never imports `VerifierLabelStore`), and full-stream replay returned `232/232` idempotent hits (`newly_processed = 0`).
5. **Full Regression & Preservation Pass:** `330/330` backend tests across 19 modules, `62/62` R0 original model/registry SHA-256 hashes, `3/3` historical `feedback.db` files, `cleanup_soc_demo_data.py --verify`, FastAPI ASGI lifespan, frontend `tsc -b && vite build`, and `12/12` frontend Vitest tests all passed.

---

## 2. R2.1 Input Stream Manifest & Per-Bank Event Counts

- **Stream ID:** `SAFARI_R2_1_MIXED_STREAM_D914454D1277` (`seed = 42`, `stream_order_sha256 = d914454d12776c777703c079775d1abb4ee89c0d1cc8c4bc5a92f441d464d08c`)
- **Total Events:** **`232`** (`180` genuine PaySim APP test-origin records + `45` non-sensitive NPA 35-feature synthetic contract fixtures + `7` negative controls; `0` real Home Credit rows)
- **Disjoint APP Experiment Partitions:** `TEST_ORIGIN_FEEDBACK_CANDIDATE` (`651..688`: `17,407` pool / `180` selected), `RESERVED_CANDIDATE_VALIDATION` (`689..700`: `9,012` reserved / `0` in stream), `RESERVED_FINAL_EVALUATION` (`701..743`: `4,485` reserved / `0` in stream), `HISTORICAL_EXPOSURE_ONLY` (`1..650`: `0` in stream).

| Simulated Bank | Total Queued | Genuine APP Test-Origin (`APP_B_v1`) | APP Denominator Control | NPA Synthetic Contract Fixtures (`NPA_REF_LGBM_50_v1`) | Abstained Negative Controls |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`client_1`** | `93` | `81` | `1` | `9` | `2` |
| **`client_2`** | `68` | `54` | `0` | `12` | `2` |
| **`client_3`** | `71` | `45` | `0` | `24` | `2` |
| **Total** | **`232`** | **`180`** | **`1`** | **`45`** | **`6`** |

---

## 3. Model-Routing Architecture (Policy V2 Integration)

```text
R2.1 Mixed Stream (serving/simulation_data/r2_1_stream/mixed_event_stream.json)  [STRICTLY LABEL-FREE]
        |
        v
convert_stream_envelope_to_banking_event()   [serving/routing/stream_runner.py]
        |
        v
IntelligentModelRouter (SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0)   [7 Gates A-G, Intra-Domain Shortlisting]
        |
        +--> APP eligible + authorized --> APPFraudPredictor (dynamic deployed_inference_version = APP_B_v1)
        |
        +--> NPA eligible + authorized --> NPAModelAdapter (NPA_REF_LGBM_50_v1, synthetic contract fixtures ONLY;
        |                                  real Home Credit fails closed with INFERENCE_NOT_AUTHORIZED)
        |
        +--> Ineligible / Unauthorized --> Structured Abstention (prediction = null, explicit failed_gates)
        |
        v
R3RoutingPredictionStore (serving/simulation_data/r3_routing/r3_routing_predictions.db)  [Version-Aware Idempotent]
```

### Mounted R3 FastAPI Endpoints (`serving/routing/r3_api.py` via `serving/main.py`)
- `POST /api/v1/routing/r3/process/event/{event_id}` — Process one event (idempotent).
- `POST /api/v1/routing/r3/process/bank/{bank_id}` — Process one bank's queue independently (`client_1`, `client_2`, `client_3`).
- `POST /api/v1/routing/r3/process/stream` — Process full mixed stream or single bank.
- `GET /api/v1/routing/r3/decisions`, `/predictions`, `/abstentions`, `/summary` — Strictly label-free persisted query endpoints.

---

## 4. Original APP Inference Verification & Train/Serve Consistency

- **Dynamic Registry Sync:** `IntelligentModelRouter._get_live_app_predictor()` invokes `APPFraudPredictor.check_and_refresh()`, reading `deployed_inference_version = "APP_B_v1"` directly from `models/app/registry_index.json` (never deploying `active_fl_version = "APP_FL_v12"` or unapproved candidates).
- **Train/Serve Float Schema Correction (`serving/schema.py`):** Updated `beneficiary_age_days` and `days_since_first_transaction` from `Optional[int]` to `Optional[float]` (`ge=0`) in `TransactionInput` and `AnalyzeRequest`. Original PaySim fractional `float64` day counts flow unmodified into LightGBM without rounding or clipping.
- **Direct LightGBM Parity Check (`test_04_genuine_app_predictions_match_direct_lightgbm_booster`):** Verified exact probability match (6 decimal places) between R3 routed predictions and direct `lgb.Booster("models/app/baseline/APP_B_v1/model.txt").predict(align_and_validate_features(df))`.

---

## 5. NPA Eligibility & Three-State Authorization Governance

`NPA_REF_LGBM_50` (`NPA_REF_LGBM_50_v1`, `NON_PRIVATE_REFERENCE`, `calibrated = false`, `scale_pos_weight = 10.981544`, `model_sha256 = 629801708f451c67...`, `preprocessor_sha256 = c05396da8dabe35d...`) is validated with three independent state flags on every persisted record:

| Input Scenario | `feature_compatible` | `inference_authorized` | `ground_truth_evaluation_ready` | R3 Runtime Behavior |
| :--- | :---: | :---: | :---: | :--- |
| Permitted synthetic 35-feature contract fixture (`allow_npa_fixture_inference=True`) | `true` | `true` (`SYNTHETIC_CONTRACT_FIXTURE_ONLY`) | **`false`** | Executes genuine `NPA_REF_LGBM_50_v1` LightGBM via `NPAModelAdapter.predict_one()`, labeled explicitly as synthetic contract execution (NOT genuine Home Credit evaluation). |
| Permitted synthetic 35-feature contract fixture (`allow_npa_fixture_inference=False`) | `true` | **`false`** | **`false`** | Structured abstention (`ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED`, `prediction = null`). |
| Real / non-fixture Home Credit NPA record (owner authorization unconfirmed) | `true` (if 35f valid) | **`false`** (fail-closed) | **`false`** | **Always** returns structured abstention (`ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED`, `prediction = null`), even when fixture mode is enabled. |
| Incomplete NPA negative control (`NC_MISSING_MANDATORY_NPA_002`) | **`false`** (Gate C failed) | **`false`** | **`false`** | Abstained (`NEEDS_ENRICHMENT`, `prediction = null`). |

---

## 6. Router Gate Decisions & Negative-Control Outcomes

| `event_id` | Bank | Negative Control Kind | Routing Assessment | Executed? | Failed Gates (Summary) |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `EVT_0029_E92A78B5` | `client_1` | `MISSING_MANDATORY_APP_FEATURE` | `NEEDS_ENRICHMENT` | No | APP `gate_c_mandatory_inputs` (`type, cop_result` missing), `gate_g` |
| `EVT_0059_E5D953D6` | `client_2` | `MISSING_MANDATORY_NPA_FEATURE` | `NEEDS_ENRICHMENT` | No | NPA `gate_c_mandatory_inputs` (`EXT_SOURCE_2, AMT_CREDIT` missing), `gate_f`, `gate_g` |
| `EVT_0088_0E6816E8` | `client_3` | `INVALID_CATEGORICAL_FEATURE` | `NEEDS_ENRICHMENT` | No | APP `gate_b_feature_semantics` (`type, cop_result` out of vocab), `gate_c`, `gate_g` |
| `EVT_0116_88704C10` | `client_1` | `UNSUPPORTED_EVENT_DOMAIN` | `NO_RELEVANT_MODEL` | No | Both APP & NPA `gate_a_domain` (ATO/Mule unintegrated) |
| `EVT_0146_C08664C4` | `client_2` | `UNKNOWN_OR_INCOMPLETE_SCHEMA` | `NEEDS_ENRICHMENT` | No | APP `gate_a`, `gate_c`, `gate_e_missing_value_support` (`10.3% < 80%`), `gate_g` |
| `EVT_0175_B4B735CE` | `client_3` | `MALFORMED_EVENT` | `NEEDS_ENRICHMENT` | No | APP `gate_b` (`amount=-500.0`, `cop_override='NOT_A_BOOL'`), `gate_c`, `gate_g` |
| `EVT_0205_EBCF5679` | `client_1` | `IRRELEVANT_EXTRA_FIELDS` (Denominator control) | `APP_ONLY` | Yes (`DENOMINATOR_CONTROL_APP_INFERENCE`) | None on APP (all 8 irrelevant extra bank columns excluded from `R_APP` denominator) |

---

## 7. Real Executed Examples (Captured Directly from Batch Run — Zero Fabrication)

### 7.1 Genuine Executed Original APP Prediction (`APP_B_v1`)
```json
{
  "record_id": "R3REC_DCFC4CF7608130FA",
  "event_id": "EVT_0001_8D64D978",
  "source_record_reference": "paysim_app_test_origin::client_3::TXN_TEST_0000005",
  "simulated_bank_id": "client_3",
  "event_domain": "PAYMENT_TRANSACTION",
  "feature_schema_version": "app_39_ablated_v1",
  "original_partition_role": "PREVIOUSLY_INSPECTED_EVALUATION",
  "experiment_partition_role": "TEST_ORIGIN_FEEDBACK_CANDIDATE",
  "routing_outcome": "APP_ONLY",
  "executed_model_family": "APP",
  "executed_model_version": "APP_B_v1",
  "execution_scope": "GENUINE_APP_TEST_ORIGIN_INFERENCE",
  "executed_real_inference": true,
  "prediction_probability": 0.999371,
  "predicted_class": 1,
  "operating_threshold": 0.998786,
  "risk_level": "CRITICAL_FRAUD",
  "decision_label": "BLOCK_IMMEDIATE",
  "verification_status": "PENDING_VERIFICATION"
}
```

### 7.2 Genuine Executed Original NPA Reference Example on Synthetic Contract Fixture (`NPA_REF_LGBM_50_v1`)
```json
{
  "record_id": "R3REC_6D8852102CA5C46B",
  "event_id": "EVT_0004_EB94695F",
  "source_record_reference": "npa_contract_fixture::client_1::SYN_NPA_FIXTURE_0001",
  "simulated_bank_id": "client_1",
  "event_domain": "CREDIT_RISK_APPLICATION",
  "feature_schema_version": "npa_35_v1",
  "experiment_partition_role": "SYNTHETIC_CONTRACT_FIXTURE",
  "routing_outcome": "NPA_ONLY",
  "executed_model_family": "NPA",
  "executed_model_version": "NPA_REF_LGBM_50_v1",
  "execution_scope": "GENUINE_MODEL_ON_SYNTHETIC_CONTRACT_FIXTURE_ONLY",
  "executed_real_inference": true,
  "prediction_probability": 0.148424,
  "predicted_class": 0,
  "operating_threshold": 0.5,
  "risk_level": "LOW_SCORE_BAND",
  "npa_three_state": {
    "feature_compatible": true,
    "inference_authorized": true,
    "ground_truth_evaluation_ready": false,
    "authorization_scope": "SYNTHETIC_CONTRACT_FIXTURE_ONLY"
  },
  "verification_status": "NOT_APPLICABLE_CONTRACT_FIXTURE"
}
```

### 7.3 Structured NPA Governance Abstention Example (`allow_npa_fixture_inference=False`)
```json
{
  "record_id": "R3REC_24EDDED16287DC5A",
  "event_id": "EVT_0004_EB94695F",
  "routing_outcome": "NPA_ONLY",
  "routing_assessment": "INFERENCE_NOT_AUTHORIZED",
  "executed_model_family": "NONE",
  "executed_real_inference": false,
  "prediction_probability": null,
  "npa_three_state": {
    "feature_compatible": true,
    "inference_authorized": false,
    "ground_truth_evaluation_ready": false,
    "authorization_scope": "DISABLED_STRICT_ABSTENTION"
  },
  "abstention_status": "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED"
}
```

### 7.4 Negative-Control Feature-Gate Abstention Example
```json
{
  "record_id": "R3REC_598D1A04194467D4",
  "event_id": "EVT_0029_E92A78B5",
  "source_record_reference": "neg_ctrl::NC_MISSING_MANDATORY_APP_001",
  "simulated_bank_id": "client_1",
  "routing_outcome": "NEITHER",
  "routing_assessment": "NEEDS_ENRICHMENT",
  "executed_model_family": "NONE",
  "executed_real_inference": false,
  "prediction_probability": null,
  "abstention_status": "NEEDS_ENRICHMENT",
  "failed_gates": {
    "APP": [
      "gate_c_mandatory_inputs: Mandatory APP features missing or invalid: type, cop_result.",
      "gate_g_validated_reliability: Not reliability-validated for live APP inference under current feature availability / semantics."
    ]
  }
}
```

---

## 8. Separating Routing Correctness from Model Quality (Section 17)

### 8.1 Label-Free Routing Quality Summary (Computed by R3 Router Store — Zero Labels Read)
- **Total Persisted Decisions:** `232` (`unique_events_processed = 232`, `labels_used_during_routing = false`)
- **Domain Eligibility & Selection Accuracy:** `180/180` genuine APP -> `APP_B_v1`, `45/45` NPA synthetic fixtures -> `NPA_REF_LGBM_50_v1`, `1/1` APP denominator control -> `APP_B_v1`, `6/6` invalid/incomplete/unsupported negative controls -> `ABSTAINED`.
- **False Cross-Domain Routing:** `0` (`0` APP -> NPA, `0` NPA -> APP).
- **Per-Bank Executed Counts:**
  - `client_1`: `81` genuine APP (`11` flagged strict), `1` denominator control, `9` NPA synthetic fixtures (`0` flagged @ 0.50), `2` abstained.
  - `client_2`: `54` genuine APP (`10` flagged strict), `12` NPA synthetic fixtures (`1` flagged @ 0.50), `2` abstained.
  - `client_3`: `45` genuine APP (`13` flagged strict), `24` NPA synthetic fixtures (`12` flagged @ 0.50), `2` abstained.

### 8.2 Separate Privileged Verifier Retrospective APP Model Audit (Executed Strictly Outside Live Router)
Executed via `serving/routing/verifier_audit.py::run_verifier_retrospective_app_audit()` using `VERIFIER_PRIVILEGED_TOKEN` (`blind_holdout_claim = false`, retrospective `step 651..688` test-origin cohort):

| APP Cohort (`APP_B_v1`) | Threshold | Count (Pos/Neg) | TP | FP | TN | FN | Precision | Recall | FPR | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall (`strict_01_fpr`)** | `0.998786` | `180` (`37/143`) | `34` | `0` | `143` | **`3`** | `1.0000` | `0.9189` | `0.0000` | `0.9999` | `0.9993` |
| **Overall (`standard_10_fpr`)** | `0.001162` | `180` (`37/143`) | `37` | **`1`** | `142` | `0` | `0.9737` | `1.0000` | `0.0070` | `0.9999` | `0.9993` |
| `client_1` (`strict_01_fpr`) | `0.998786` | `81` (`11/70`) | `11` | `0` | `70` | `0` | `1.0000` | `1.0000` | `0.0000` | `1.0000` | `1.0000` |
| `client_2` (`strict_01_fpr`) | `0.998786` | `54` (`12/42`) | `10` | `0` | `42` | **`2`** | `1.0000` | `0.8333` | `0.0000` | `1.0000` | `1.0000` |
| `client_3` (`strict_01_fpr`) | `0.998786` | `45` (`14/31`) | `13` | `0` | `31` | **`1`** | `1.0000` | `0.9286` | `0.0000` | `1.0000` | `1.0000` |

- **NPA Model Quality:** `UNAVAILABLE_NO_AUTHORIZED_REAL_LABELS` (zero real Home Credit applicant labels authorized; synthetic contract fixtures are never evaluated for credit-risk accuracy).
- **Cross-Task Combined Metrics:** `FORBIDDEN_SEPARATE_TASK_SEMANTICS` (APP fraud probabilities and uncalibrated NPA default scores are never averaged or combined).

---

## 9. Idempotency, Label Isolation, Artifact Preservation & Regression Tests

| Verification Check | Result |
| :--- | :--- |
| **Idempotency Replay (`POST /api/v1/routing/r3/process/stream`)** | **PASS** — `232/232` `idempotent_hits`, `0` newly created rows; simulated future model version bump (`APP_FL_FUTURE_SIM_v99`) creates a new version-keyed row while preserving the original `APP_B_v1` prediction. |
| **Label Isolation** | **PASS** — `serving/routing/stream_runner.py` never imports `VerifierLabelStore`; recursive scans of all `/api/v1/routing/r3/*` endpoints returned `0` prohibited label keys. |
| **Original Artifact SHA-256 Parity vs. R0** | **PASS (`62/62` exact match)** — `models/app/registry_index.json` (`fab6a0712795c4c0...`), `APP_B_v1/model.txt` (`7c822b8abeb4db71...`), `NPA_REF_LGBM_50.txt` (`629801708f451c67...`), `reference_preprocessor.json` (`c05396da8dabe35d...`), and all 3 `feedback.db` files (`391` total / `361` consumed) unchanged. |
| **R3 20-Point Verification Suite (`tests.test_r3_routing_and_inference`)** | **PASS (`7/7` test methods covering all 20 Section 19 checks)** |
| **Full 19-Module Backend Regression Suite** | **PASS (`330/330` tests in 88.4s)** (R3 + R2.1 + R2 + R1 + APP Stages 1–4 + DP + Registry + Pruning + NPA C2.1/C2.2/C2.4b1/S1 + SOC D1/Cleanup + Phase 2 Policy V2) |
| **SOC Demo DB Verification (`scripts/cleanup_soc_demo_data.py --verify`)** | **PASS (`verified: true`, `0` issues)** |
| **FastAPI Lifespan Startup/Shutdown** | **PASS** (`APP deployed=APP_B_v1, NPA=NPA_REF_LGBM_50_v1, SOC_MVP=ENABLED, R1_ROUTING=ENABLED, R3_STREAM_ROUTING=ENABLED`) |
| **Frontend Build & Vitest** | **PASS** (`tsc -b && vite build` clean; `12/12` Vitest tests passed) |
| **AgentDS / SynSEPA / ATO / Mule / Kafka** | AgentDS/SynSEPA `404` retired; ATO/Mule `NOT_INTEGRATED`; `0` Kafka dependencies. |

---

## 10. Actual Limitations & R4 Readiness

### Limitations
1. **Home Credit NPA Real-Data Authorization Remains Unconfirmed:** Only APP has genuine labeled test-origin records (`180` events). NPA execution is proven via genuine `NPA_REF_LGBM_50_v1` LightGBM on `45` non-sensitive synthetic 35-feature contract fixtures (and fail-closed abstention on unauthorized real data), NOT genuine Home Credit performance evaluation.
2. **Retrospective PaySim Test-Origin Cohort:** `step 651..688` is outside `APP_B_v1` training (`<= 550`) and disjoint from `RESERVED_CANDIDATE_VALIDATION` (`689..700`) and `RESERVED_FINAL_EVALUATION` (`701..743`), but `step > 650` was inspected during earlier development and is disclosed honestly as retrospective rather than a blind holdout.

### R4 Readiness (Delayed Verification & Three-Bank Feedback)
Every persisted record in `serving/simulation_data/r3_routing/r3_routing_predictions.db` captures `event_id`, `source_record_reference`, `simulated_bank_id`, `executed_model_family`, `executed_model_version`, `feature_schema_version`, `prediction_probability`, `predicted_class`, `operating_threshold`, `threshold_provenance`, `inference_timestamp_utc`, `data_provenance`, `experiment_partition_role`, and `verification_status = PENDING_VERIFICATION` (for the 180 genuine APP events). Zero events were marked verified and zero rows were written to `app_fl/sites_data/client_*/feedback.db` or NPA FL stores.

---

## 11. Final Verdict

**`SAFARI R2.1 + R3 CONDITIONAL — ORIGINAL APP VERIFIED; NPA DATA OR EXECUTION RESTRICTED`**

Execution stops here pending user authorization to begin Recovery Phase R4.
