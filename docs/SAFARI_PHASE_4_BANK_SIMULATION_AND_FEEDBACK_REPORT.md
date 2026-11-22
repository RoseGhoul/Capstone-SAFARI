# SAFARI — Phase 4: Three-Bank Replay, Delayed Verification and Federated Feedback Preparation Report

**Document Version:** `1.0.0`  
**Phase:** Phase 4 of 7 — Three-Bank Replay, Delayed Verification, Bank-Local Feedback Persistence & Phase 5 FL Readiness  
**Dataset Provenance:** `lainmn/AgentDS-RetailBanking` @ commit `a709a39c77241ded4583dbcb870ebaaa54a331ae` (`CC BY-NC-SA 4.0`, synthetic benchmark)  
**Allowed Replay Partition:** `future_weekly_feedback` (Weeks 13–18 ONLY; Weeks 19–22 validation & Weeks 23–27 sealed protected test untouched)  
**Models Executed:** Frozen Phase 3 `AGENTDS_TXN_FRAUD_v1.0.0` and `AGENTDS_CREDIT_DEFAULT_v1.0.0` (zero retraining, zero weight/leaf updates, zero FL rounds)  
**Frontend Modified:** `false` (`0` files modified under `frontend/`)

---

## 1. Architecture Overview

Phase 4 adds a persistent, strictly bank-isolated replay and delayed-verification subsystem under `serving/routing/simulation/`, reusing Phase 3's single-source-of-truth feature engineering (`research_features.py`), SHA-256-verified research model adapters (`research_models.py`), deterministic 3-bank partitioning (`bank_partitioner.py`, `seed=42`), and Routing Policy V2 (`router_engine.py`, `SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0`).

| Component | Module | Responsibility & Isolation Boundary |
|---|---|---|
| Temporal Causality Policy | `serving/routing/simulation/causality.py` | Computes baseline availability cutoffs (`2025-04-02` fraud, `2025-06-24` credit), tags each prediction `CAUSALLY_PROSPECTIVE` vs `RETROSPECTIVE_RESEARCH_REPLAY`, and enforces 7d/90d due dates. |
| Feedback Lifecycle State Machine | `serving/routing/simulation/state_machine.py` | Enforces valid monotonic transitions (`EVENT_RECEIVED -> ROUTED -> PREDICTED -> AWAITING_VERIFICATION -> SIMULATED_LABEL_RELEASED -> ELIGIBLE_FOR_FUTURE_FL`), blocks duplicate releases and unauthorized Phase 4 `CONSUMED_BY_FL` transitions, and computes TP/TN/FP/FN strictly post-release. |
| Bank-Isolated SQLite Storage | `serving/routing/simulation/storage.py` | Maintains 3 physically separate bank databases (`serving/research_data/agentds/banks/client_{1,2,3}/feedback.db`) with 7 normalized tables + audit trail each, plus a central non-sensitive `orchestrator_state.db` containing **zero labels and zero raw features**. |
| Separate Privileged Verifier | `serving/routing/simulation/verifier.py` | The **only** Phase 4 component allowed to read `FraudLabel`/`DefaultLabel`, strictly scoped to reserved Weeks 13–18 (`future_weekly_feedback`) ONLY. Refuses W1–12, W19–22, and W23–27 lookups; releases labels strictly when `simulation_clock >= verification_due_at`. |
| Replay Engine & Phase 5 Loader | `serving/routing/simulation/engine.py` | Replays strictly label-free Weeks 13–18 events in deterministic `(event_timestamp, source_record_id)` order, runs genuine LightGBM inference via `IntelligentModelRouter.analyze_research()`, persists independent composite predictions, and exposes the read-only `get_eligible_feedback()` Phase 5 contract. |
| Local-Only FastAPI & CLI | `serving/routing/simulation/api.py`, `scripts/phase4_run_bank_simulation.py` | Exposes `/api/v1/soc/research/simulation/{initialize,replay,advance-clock,verify,status,banks/{bank_id}/feedback-summary,banks/{bank_id}/eligible-feedback,predictions/{prediction_id}}` gated to local research mode (HTTP 403 in production/non-loopback) plus reproducible CLI. |

### 1.1 Event Processing & Persistence Lifecycle

1. **Label-Free Construction:** `ThreeBankReplaySimulator._ensure_reserved_feature_tables()` slices AgentDS tables to `week <= 18` ONLY (never reading Weeks 19–27) and invokes Phase 3's `build_agentds_txn_fraud_feature_table(..., include_target=False)` and `build_agentds_credit_default_feature_table(..., include_target=False)`. Weeks 1–12 serve purely as strictly past-only historical context; only Weeks 13–18 (`future_weekly_feedback`) enter replay.
2. **Routing & Genuine Inference:** Each event passes through `IntelligentModelRouter.analyze_research()` without any ground-truth label. Composite events generate two independent predictions with distinct `prediction_id`s, distinct per-domain `source_record_id`s (`TxnID` vs `observation_id`), distinct causality tags, and distinct verification schedules (`+7d` vs `+90d`).
3. **Bank-Local Persistence:** `incoming_events`, `predictions`, `pending_verifications`, and `state_transitions` are committed transactionally into the owning bank's `feedback.db`. Abstained events transition to `INFERENCE_ABSTAINED` (never misclassified, never queued for verification or FL).
4. **Monotonic Simulated Clock:** Persisted in `orchestrator_state.db` (`simulation_clock` + `clock_history`). Independent of computer wall-clock time; rejects backward time travel (`ValueError`/HTTP 400); survives process restarts.
5. **Privileged Delayed Verification:** Invoked explicitly on clock advancement or `/verify`. Releases ONLY pending records with `verification_due_at <= simulation_clock`, writes `verification_outcomes` (`verification_provenance = "SIMULATED_LABEL_RELEASED"`) and `fl_eligibility_pool` (`consumption_status = "UNCONSUMED"`) inside the owning bank's DB, preserving **both correct (`TP`/`TN`) and incorrect (`FP`/`FN`)** predictions.

---

## 2. Temporal Validity & Causality Analysis

Phase 3 trained both baselines on Weeks 1–12 (`baseline_train`). Combining those training cutoffs with the configured verification delays exposes exact causal deployment boundaries:

| Model ID | Baseline Train Weeks | Latest Training Observation | Configured Delay | Latest Baseline Label Available At | Earliest Causally Valid Prospective Deployment | Weeks 13–18 Causal Status |
|---|---|---|---:|---|---|---|
| `AGENTDS_TXN_FRAUD_v1` | W1–W12 | `2025-03-25T23:59:00` | `7 days` | `2025-04-01T23:59:00` | `2025-04-02T00:00:00` (Start of W14) | **W13:** `RETROSPECTIVE_RESEARCH_REPLAY`; **W14–W18:** `CAUSALLY_PROSPECTIVE` |
| `AGENTDS_CREDIT_DEFAULT_v1` | W1–W12 | `2025-03-25T23:59:59` | `90 days` (assumed) | `2025-06-23T23:59:59` (W26) | `2025-06-24T00:00:00` | **All W13–W18 (0 prospective):** `RETROSPECTIVE_RESEARCH_REPLAY` |

### 2.1 Honest Temporal & Credit-Default Disclosures

1. **Retrospective vs. Prospective Tagging:** Every persisted prediction records `causality_mode` and `causality_note` explicitly. We do **not** claim `AGENTDS_TXN_FRAUD_v1` was prospectively available during Week 13, nor that `AGENTDS_CREDIT_DEFAULT_v1` was prospectively available during Weeks 13–18.
2. **Credit-Default Label Semantics:** AgentDS `DefaultLabel` is a synthetic weekly binary indicator (~9.2% stationary prevalence toggling `0 <-> 1`) with no delinquency resolution timestamp. Applying a 90-day delay is an explicit simulation assumption; every released record is labeled `SIMULATED_LABEL_RELEASED` with an explicit caveat distinguishing it from independently adjudicated real-world bank default.
3. **Weekly FL Timing Reality:**
   - **Transaction Fraud (+7d):** Week `W` labels mature during Week `W+1` (`2025-04-02` through `2025-05-13`), enabling realistic weekly FL updates starting at Week 14/15.
   - **Credit Default (+90d):** Week 13 observations (`2025-04-01T23:59:59`) do not mature until `2025-06-30T23:59:59`, and Week 18 observations (`2025-05-06T23:59:59`) do not mature until `2025-08-04T23:59:59`. Thus **zero** Week 13–18 credit labels mature within Weeks 13–18; during that window the Phase 5 loader explicitly returns `INSUFFICIENT_MATURED_CREDIT_FEEDBACK`. Demonstrating 90-day release advances **only the simulated clock** to `2025-08-05T00:00:00` without ever ingesting Weeks 19–27 events.
4. **Requirements for Future Strictly Prospective Replay:** (a) For fraud, train baseline on Weeks 1–11 or begin prospective replay at Week 14 (`2025-04-02`); (b) for 90-day credit default, use a multi-quarter dataset where baseline training ends `>= 90 days` before deployment and real delinquency resolution timestamps exist.

---

## 3. End-to-End Functional Demonstration Evidence

Executed via `scripts/phase4_run_bank_simulation.py` (`serving/research_data/agentds/phase4_demo_evidence.json`) on a deterministic, strictly label-free representative batch from reserved Weeks 13–18 (`900` payment transactions + `180` credit observations + `18` linked composite events = **`1,098` events**, **`1,116` genuine LightGBM predictions**, **`0` abstentions**):

### 3.1 Clock Progression & Zero Early-Release Proof

| Step | Simulated Clock | Action | Fraud Labels Released (`+7d`) | Credit Labels Released (`+90d`) | Verification / Loader Proof |
|---|---|---|---|---|---|
| 1 | `2025-03-26T00:00:00` | Initialize + Replay `1,098` W13–W18 events + Early verify | `0` | `0` | All `1,116` predictions `AWAITING_VERIFICATION`; `verification_outcome=null`; `0` labels exposed. |
| 2 | `2025-03-31T00:00:00` | Advance `+5 days` (early check before `+7d`) | `0` | `0` | Proves zero early label release prior to `verification_due_at`. |
| 3 | `2025-05-14T00:00:00` | Advance past W18 `+7d` fraud horizon | **`918`** | **`0`** | All 918 fraud predictions matured; all 3 banks report `INSUFFICIENT_MATURED_CREDIT_FEEDBACK` for credit default. |
| 4 | `2025-08-05T00:00:00` | Clock-only advance past W18 `+90d` credit horizon (0 W19–27 ingested) | `0` | **`198`** | All 198 delayed credit predictions matured (`client_1`: 67, `client_2`: 68, `client_3`: 63). |
| 5 | `2025-08-05T00:00:00` | Re-run identical replay + repeat verify + restart simulator from disk | `0` | `0` | Duplicate replay skipped all `1,098` events (`0` new); repeat verify released `0`; fresh instance recovered identical SQLite state. |

### 3.2 Concrete Sample Prediction Lifecycle Examples (Real Persisted Records)

- **Pending Transaction Prediction Before Release (`2025-03-26T00:00:00`):**
  - `prediction_id`: `RES_PRED_868694ED20B8` (`client_1`, `SIM_TXN_a7617a20-e962-49fa-b06a-5e0a336405bf`, `AGENTDS_TXN_FRAUD_v1.0.0`, `raw_model_score=0.031943` vs threshold `0.685237`, `predicted_class=0`, `causality_mode=RETROSPECTIVE_RESEARCH_REPLAY`, `verification_due_at=2025-04-02T00:02:00`, `verification_outcome=null`, `fl_eligibility=null`).
  - **After Release (`2025-05-14T00:00:00`):** `observed_label=0`, `verification_provenance=SIMULATED_LABEL_RELEASED`, `classification_outcome=TRUE_NEGATIVE`, `fl_eligibility.eligibility_id=FL_ELIG_4D7DA81B835F` (`consumption_status=UNCONSUMED`).
- **True-Positive Fraud Release (`client_1`):** `RES_PRED_9B8BD7870EFD` (`raw_model_score=0.880513`, `predicted_class=1`, `observed_label=1`, `TRUE_POSITIVE`, due `2025-04-08T15:16:37`, released `2025-05-14T00:00:00`).
- **True-Positive Credit-Default Release (`client_1`):** `RES_PRED_4FF7222E7D74` (`SIM_CR_C000051_W14`, `raw_model_score=0.948835` vs `0.668636`, `predicted_class=1`, `observed_label=1`, `TRUE_POSITIVE`, `causality_mode=RETROSPECTIVE_RESEARCH_REPLAY`, due `2025-07-07T23:59:59`, released `2025-08-05T00:00:00`).
- **Independent Composite Event Pair (`SIM_COMP_0ec713e2-57d1-40ab-a7a2-cd0317e3107c_C000123_W14`, `client_1`):**
  - Fraud leg: `RES_PRED_C2DB6637D6CA` (`0ec713e2...`, `2025-04-02T09:46:00`, `CAUSALLY_PROSPECTIVE`, `delay=7d`, due `2025-04-09T09:46:00`, released `2025-05-14`, `TRUE_NEGATIVE`).
  - Credit leg: `RES_PRED_0509D69AACEF` (`C000123_W14`, `2025-04-08T23:59:59`, `RETROSPECTIVE_RESEARCH_REPLAY`, `delay=90d`, due `2025-07-07T23:59:59`, released `2025-08-05`, `TRUE_NEGATIVE`).

### 3.3 Per-Bank & Per-Model Operational Counts and TP/TN/FP/FN Breakdown (at `2025-08-05T00:00:00`)

| Bank | Events Received | Model ID | Predictions Executed | Matured Labels | TP | TN | FP | FN | Unconsumed FL-Eligible (Pos / Neg) | Consumed by FL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `client_1` | 377 | `AGENTDS_TXN_FRAUD_v1` | 318 | 318 | 1 | 305 | 11 | 1 | **318** (2 / 316) | 0 |
| `client_1` | 377 | `AGENTDS_CREDIT_DEFAULT_v1` | 67 | 67 | 7 | 59 | 1 | 0 | **67** (7 / 60) | 0 |
| `client_2` | 376 | `AGENTDS_TXN_FRAUD_v1` | 314 | 314 | 0 | 304 | 10 | 0 | **314** (0 / 314) | 0 |
| `client_2` | 376 | `AGENTDS_CREDIT_DEFAULT_v1` | 68 | 68 | 6 | 60 | 2 | 0 | **68** (6 / 62) | 0 |
| `client_3` | 345 | `AGENTDS_TXN_FRAUD_v1` | 286 | 286 | 0 | 277 | 7 | 2 | **286** (2 / 284) | 0 |
| `client_3` | 345 | `AGENTDS_CREDIT_DEFAULT_v1` | 63 | 63 | 3 | 60 | 0 | 0 | **63** (3 / 60) | 0 |
| **TOTAL** | **1,098** | **`AGENTDS_TXN_FRAUD_v1`** | **918** | **918** | **1** | **886** | **28** | **3** | **918** (4 / 914) | **0** |
| **TOTAL** | **1,098** | **`AGENTDS_CREDIT_DEFAULT_v1`** | **198** | **198** | **16** | **179** | **3** | **0** | **198** (16 / 182) | **0** |

*Note:* Both correct (`TP`/`TN`) and incorrect (`FP`/`FN`) verified predictions are preserved in `fl_eligibility_pool`. These are operational simulation counts, not proof of model improvement. Notice real non-IID sparsity (`client_2` had `0` fraud positives in this bounded 314-transaction sample), illustrating why Phase 5 requires minimum-positive participation guards.

---

## 4. Integrity & Automated Verification Results (83 / 83 Backend Tests Passing)

| Test Suite | Scope | Result |
|---|---|---|
| `tests/test_phase4_bank_simulation.py` | All 30 Phase 4 checks + negative guards (prohibited partitions/weeks, backward clock, mismatched bank, early release, reserve lock, abstention, production HTTP 403, restart persistence, frozen hashes) | **3 / 3 PASS** |
| `tests/test_phase3_agentds_inference.py` | Phase 3 AgentDS models, SHAP, SHA-256 tamper rejection, dual-model inference | **6 / 6 PASS** |
| `tests/test_phase2_bidirectional_routing.py` | Phase 2 Bidirectional Routing Policy V2 & 7-gate checks | **11 / 11 PASS** |
| `tests/test_r1_agentds_routing.py` | Stage R1 AgentDS dataset & 3-bank partition integrity | **12 / 12 PASS** |
| `tests/test_d1_soc_mvp.py` | Stage D1 SOC backend & SQLite persistence | **9 / 9 PASS** |
| `tests/test_stage4_serving_integration.py` | Unified APP serving, registry promotion/rollback, feedback SQLite | **28 / 28 PASS** |
| `tests/npa/test_s1_npa_serving_integration.py` | S1-R1 NPA fail-closed security & isolation | **14 / 14 PASS** |
| **TOTAL** | **All SAFARI Backend Suites** | **83 / 83 PASS (0 Failures)** |

**Preservation Verified:**
- Original `NPA_REF_LGBM_50.txt` (`62980170...`), `reference_preprocessor.json` (`c05396da...`), `models/app/registry_index.json` (`APP_B_v1`), and Phase 3 research baseline boosters (`a1f478e0...`, `932a04a0...`) are byte-for-byte unchanged.
- `frontend/`, `serving/soc/`, `serving/soc_data/`, `models/app/`, `serving/npa_model/`, `app_fl/`, `npa_fl/`, `datasets/external/`, `docs/r1/`, `docs/r2_1/`, `docs/r2_2/`, and `docs/SAFARI_PHASE_3_AGENTDS_INFERENCE_REPORT.md` are untouched.

---

## 5. Phase 5 Federated Learning Readiness Specification

1. **Bank-Local Eligible Feedback Retrieval:** Each FL client calls `simulator.get_eligible_feedback(bank_id, model_id, cutoff_timestamp, training_round_id=round_id)` reading strictly from its own `banks/{bank_id}/feedback.db` (`consumption_status='UNCONSUMED'`, `lifecycle_state='ELIGIBLE_FOR_FUTURE_FL'`, `source_partition='future_weekly_feedback'`, `eligible_at_sim_ts <= cutoff_timestamp`, deterministic order).
2. **Exact Feature Reconstruction:** Every eligible record stores `feature_payload` (strictly label-free, matching `agentds_txn_fraud_v1` or `agentds_credit_default_v1`) and `feature_reconstruction_ref` (`bank://{bank_id}/incoming_events/{event_id}#schema=...`). Phase 5 passes those dicts directly into Phase 3's frozen pure-JSON `prepare_research_dataframe()`, guaranteeing 100% training-serving parity without reading validation/test tables.
3. **Consumption Tracking & Exclusion:** Once a Phase 5 FL round commits a new candidate model version, each participating bank transitions consumed records `ELIGIBLE_FOR_FUTURE_FL -> CONSUMED_BY_FL` inside a single SQLite transaction recording `(training_round_id, prediction_id)` in `training_consumption_history` (enforced `UNIQUE(prediction_id)` so no feedback row can ever be double-counted).
4. **Insufficient Positive Samples Handling:** Because real weekly slices can contain `0` positives in a bank (observed for `client_2` above), Phase 5 FL clients must check `eligible_count >= min_round_samples` and global/per-bank positive thresholds; if a bank has `0` positives it either contributes negative-class sufficient statistics `(G, H)` with zero positive weight (safe for fixed-topology leaf refit!) or abstains cleanly from that round if `eligible_count == 0`, while credit rounds with 0 matured labels return `INSUFFICIENT_MATURED_CREDIT_FEEDBACK` and skip training.
5. **Asynchronous Fraud vs. Credit Cadences:** Fraud (`+7d`) supports weekly rounds across Weeks 14–18 (consuming matured Week `W-1` labels, with 35,155 reserved transactions yielding ~5,800/week and ~23 fraud positives/week across the 3 banks). Credit default (`+90d`) cannot run weekly on freshly scored Weeks 13–18 records and must either run as a delayed quarterly/post-maturation update (after simulated clock advances past `2025-06-30`/`2025-08-05`) or explicitly skip weekly rounds when `INSUFFICIENT_MATURED_CREDIT_FEEDBACK`.
6. **Crash-Safe Resumption:** Because `fl_eligibility_pool.training_round_id` + `training_consumption_history` support transactional reservation/commit per `training_round_id`, an interrupted Phase 5 round can safely roll back uncommitted reservations or resume idempotently without duplicating gradients or losing unconsumed feedback.
7. **Reusable Existing FL Components:** Fixed-topology LightGBM sufficient-statistics leaf-value refitting (`app_fl/server/strategy.py` `FedGBDTStrategy` & `npa_fl/server/strategy.py` topology fingerprint + `(G, H)` leaf aggregation), pure-text `model.txt` serialization, SHA-256 manifest verification, and explicit `candidate -> validated -> approved -> deployed` gating.
8. **Required Adaptations for Phase 5:** Bind FL clients to `BankLocalFeedbackStore` + `research_features.py` (26-feature native-categorical / 22-feature NaN-preserving schemas), calibrate gradient weighting to AgentDS class priors (`scale_pos_weight ≈ 264.2` fraud / `9.75` credit), enforce minimum-feedback & asynchronous-cadence round gating, and version FL candidates strictly inside `models/research/agentds/` (evaluating progression on Weeks 19–22 validation and keeping Weeks 23–27 sealed until final Phase 6 evaluation).

---

**Final Phase 4 Verdict:**  
`SAFARI PHASE 4 CONDITIONAL — FEEDBACK PIPELINE IMPLEMENTED WITH TEMPORAL LIMITATIONS`
