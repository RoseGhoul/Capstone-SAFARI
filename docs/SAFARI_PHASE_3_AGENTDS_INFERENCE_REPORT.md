# SAFARI — Phase 3: AgentDS-Native Model Training and Genuine Inference Integration Report

**Document Version:** `1.0.0`  
**Phase:** Phase 3 of 7 — AgentDS-Native Model Training, Isolated Research Registry, and Genuine Dual-Model Inference  
**Dataset Provenance:** `lainmn/AgentDS-RetailBanking` @ commit `a709a39c77241ded4583dbcb870ebaaa54a331ae` (`CC BY-NC-SA 4.0`, synthetic benchmark)  
**Routing Policy Version:** `SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0` + `SAFARI_R3_CANDIDATE_CATALOG_v1.0`  
**Protected Final Test Evaluated in Phase 3:** `false` (Weeks 23–27 strictly sealed)  
**Frontend Modified:** `false` (0 files modified under `frontend/`)

---

## 1. Executive Summary & Scientific Scope

Phase 3 resolves the primary inference bottleneck established in Phases R1, R2.1, and 2: while SAFARI's Bidirectional Routing Policy V2 accurately recognized incoming `AgentDS-RetailBanking` records, original frozen `APP_B_v1` (39 PaySim APP scam features) and restricted `NPA_REF_LGBM_50` (35 Home Credit cash-loan origination features) could not validly score AgentDS banking records.

Phase 3 delivers two **strictly isolated, versioned, AgentDS-native LightGBM research baseline models** under `models/research/agentds/`:

1. **`AGENTDS_TXN_FRAUD_v1` (`AGENTDS_TXN_FRAUD_v1.0.0`)**
   - **Domain & Task:** `PAYMENT_FRAUD` — `AGENTDS_GENERAL_TRANSACTION_FRAUD` (`FraudLabel`).
   - **Explicit Distinction:** Models general retail-banking transaction fraud in AgentDS (ATM/branch/online across 6 MCC groups), **NOT** APP social-engineering scam fraud (`APP_B_v1`).
   - **Validation Performance (Weeks 19–22, 6-week embargo):** ROC-AUC = `0.830344`, PR-AUC = `0.181104` (`60.16x` lift over `0.301%` base rate), selected operating threshold `0.685237` (FPR ≤ 5% triage: Precision `2.51%`, Recall `34.29%`, FPR `4.02%`), `calibrated = false`.
   - **Unseen-Customer Generalization Diagnostic (W1–W12 5-Fold GroupKFold):** OOF ROC-AUC = `0.743884`, OOF PR-AUC = `0.008717` (`2.31x` lift over `0.377%` base rate).

2. **`AGENTDS_CREDIT_DEFAULT_v1` (`AGENTDS_CREDIT_DEFAULT_v1.0.0`)**
   - **Domain & Task:** `CREDIT_DEFAULT` — `AGENTDS_REVOLVING_CREDIT_DEFAULT` (`DefaultLabel`).
   - **Explicit Distinction:** Models weekly AgentDS customer-panel credit default, **NOT** Home Credit cash-loan origination NPA (`NPA_REF_LGBM_50`).
   - **Validation Performance (Weeks 19–22, 6-week embargo):** ROC-AUC = `0.983748`, PR-AUC = `0.859557` (`9.29x` lift over `9.26%` base rate), selected operating threshold `0.668636` (best val F1: Precision `78.64%`, Recall `94.02%`, F1 `0.8564`, FPR `2.61%`), `calibrated = false`.
   - **Critical Scientific Disclosure — Repeated-Customer Generalization Gap (W1–W12 5-Fold GroupKFold):** On unseen customers (strict `GroupKFold(groups=CustomerID)` within Weeks 1–12), OOF ROC-AUC is `0.732236` and OOF PR-AUC is `0.452144` (`4.86x` lift over `9.30%` base rate; behavioral-only 15 features: ROC-AUC `0.615335`, PR-AUC `0.156081`). The gap between `0.9837` (temporal within-portfolio validation) and `0.7322` (unseen-customer GroupKFold) reflects persistent customer risk profiles across the 500 repeated AgentDS customers via static customer attributes (`customer_credit_score`, `total_credit_card_limit`, `customer_annual_salary`, `customer_age`, `customer_tenure_years`, `num_accounts` = `81.5%` of validation SHAP). We therefore explicitly scope `0.9837` as **within-portfolio temporal generalization** and `0.7322` as **unseen-customer cold-start generalization**.

Both models are registered in an isolated SHA-256-verified pure-JSON/text registry (`models/research/agentds/registry.json`), integrated non-destructively into **Routing Policy V2** (`SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0`) with **verified validation-set TreeSHAP weighted coverage**, and exposed via three new unified FastAPI endpoints (`/api/v1/soc/research/{models,samples,analyze}`) without altering original frozen `APP_B_v1`, restricted `NPA_REF_LGBM_50`, disabled `ATO`/`MULE`, or any file under `frontend/`.

---

## 2. Four-Way Chronological Splits, 3-Bank Partitioning & Label Maturity

All 500 labeled customers are partitioned deterministically (`seed=42`) across 3 simulated non-IID banks (`client_1`, `client_2`, `client_3`) using `assign_customers_three_banks()`. Both tables are divided chronologically into 4 mutually exclusive windows (`models/research/agentds/chronological_split_manifest.json`):

| Split Role | Weeks | Date Window | Purpose in Roadmap | Used in Phase 3? |
|---|---|---|---|---|
| `baseline_train` | W1–W12 | `2025-01-01` – `2025-03-25` | Baseline research model fitting | **YES (Fit only)** |
| `future_weekly_feedback` | W13–W18 | `2025-03-26` – `2025-05-06` | Reserved for Phases 4–5 delayed feedback & weekly FL | **NO (Strictly excluded)** |
| `validation` | W19–W22 | `2025-05-07` – `2025-06-03` | Early stopping, honest metrics, thresholds, global TreeSHAP | **YES (Validation only)** |
| `protected_final_test` | W23–W27 | `2025-06-04` – `2025-06-30` | Final post-FL benchmark (Phase 6+) | **NO (Sealed, 0 evals)** |

### 2.1 Transaction Fraud Split Counts (`transactions_train.csv`, 152,315 rows)

| Split Role | Total Rows | Positives (`FraudLabel=1`) | Positive Rate | `client_1` (Rows / Pos) | `client_2` (Rows / Pos) | `client_3` (Rows / Pos) | Record IDs SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_train` (W1–12) | 71,065 | 268 | 0.377% | 23,375 / 105 (0.449%) | 24,172 / 71 (0.294%) | 23,518 / 92 (0.391%) | `da7b8dba747d...` |
| `future_weekly_feedback` (W13–18) | 35,155 | 140 | 0.398% | 11,525 / 56 (0.486%) | 12,086 / 38 (0.314%) | 11,544 / 46 (0.399%) | `6adfc390b590...` |
| `validation` (W19–22) | 23,254 | 70 | 0.301% | 7,565 / 28 (0.370%) | 7,994 / 17 (0.213%) | 7,695 / 25 (0.325%) | `aa6af54da228...` |
| `protected_final_test` (W23–26) | 22,841 | 29 | 0.127% | 7,458 / 13 (0.174%) | 7,921 / 2 (0.025%) | 7,462 / 14 (0.188%) | `4fda2ffb831a...` |

### 2.2 Credit Default Split Counts (`customer_panel_train.csv`, 13,301 rows)

| Split Role | Total Rows | Positives (`DefaultLabel=1`) | Positive Rate | `client_1` (Rows / Pos) | `client_2` (Rows / Pos) | `client_3` (Rows / Pos) | Record IDs SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_train` (W1–12) | 5,966 | 555 | 9.303% | 1,933 / 236 (12.209%) | 2,120 / 189 (8.915%) | 1,913 / 130 (6.796%) | `6d1a20682f55...` |
| `future_weekly_feedback` (W13–18) | 2,991 | 275 | 9.194% | 971 / 118 (12.152%) | 1,064 / 92 (8.647%) | 956 / 65 (6.799%) | `33bb031bf6d8...` |
| `validation` (W19–22) | 1,988 | 184 | 9.256% | 643 / 80 (12.442%) | 708 / 65 (9.181%) | 637 / 39 (6.122%) | `98d17670cded...` |
| `protected_final_test` (W23–27) | 2,356 | 214 | 9.083% | 760 / 94 (12.368%) | 843 / 68 (8.066%) | 753 / 52 (6.906%) | `8a6cb164a56e...` |

**Pairwise record-ID overlaps across all 6 split pairs:** `0` for Transactions and `0` for Credit Default.  
**Protected Final Test Seal (`models/research/agentds/protected_test_manifest.json`):** `sealed = true`, `evaluated_in_phase_3 = false`.

### 2.3 Label Maturity & Synthetic Data Caveats

- **6-Week Temporal Embargo:** Reserving Weeks 13–18 for Phase 4/5 weekly feedback introduces a full 6-week embargo between `baseline_train` (end of Week 12, `2025-03-25`) and `validation` (start of Week 19, `2025-05-07`).
- **Transaction Fraud Maturity:** Under a realistic 7-day analyst/chargeback review window, Weeks 1–11 are mature by the Week 12 cutoff and Week 12 matures by Week 13 (6 weeks prior to validation).
- **Credit Default Maturity Caveat:** AgentDS `DefaultLabel` is a synthetic weekly binary indicator (toggling `0 <-> 1` across weeks with ~9.2% stationary prevalence across both cardholders and non-cardholders) with no explicit delinquency-resolution date column. Baseline training on Weeks 1–12 relies on synthetic benchmark label availability; Phase 4's delayed-verification queue explicitly enforces long-horizon (30–90+ day) credit-default label maturation.
- **Repeated Customers:** All 500 labeled customers appear across Weeks 1–27. `CustomerID` is strictly excluded from model features, and both within-portfolio temporal metrics and customer-disjoint 5-fold GroupKFold diagnostics are disclosed.

---

## 3. Single-Source-of-Truth Feature Engineering & Leakage Controls

Implemented in `serving/routing/research_features.py` (shared identically between training and inference):

- **Strict Prohibitions Enforced:**
  - **Zero `accounts_all.Balance` usage** (undated static snapshot).
  - **Zero target leakage** (`FraudLabel`, `DefaultLabel`, `TARGET`, `isFraud`, etc. blocked at both Pydantic validation and feature extraction).
  - **Strict past-only streaming (`t_prev < t_curr`)** for transactions, flushing simultaneous timestamps only after emitting all rows at `t_curr` (verified by future-row mutation invariance tests).
  - **Strict prior-week joins (`week < W`)** for credit panel lags/rollings and prior transaction spend aggregates (verified by future-week mutation invariance tests).
  - **Original `Amount` sign preserved:** `amount_signed`, `amount_abs`, and `is_negative_amount` are explicit features (AgentDS `Amount` carries negative and positive signs).
  - **Pure-JSON preprocessing (`prepare_research_dataframe`)**: Zero pickle/joblib files; unknown categoricals map deterministically to `NaN` rather than silently fabricating valid categories.

### 3.1 `AGENTDS_TXN_FRAUD_v1` Schema (`agentds_txn_fraud_v1`, 26 Features)
- **Mandatory (8):** `amount_signed`, `amount_abs`, `channel`, `mcc_group`, `tx_hour`, `customer_age`, `customer_credit_score`, `customer_annual_salary`.
- **Categoricals (3):** `channel` (`ATM`, `branch`, `online`), `mcc_group` (`Groceries`, `Online Retail`, `Other`, `Restaurants`, `Salary/Benefit`, `Utilities`), `src_account_type` (`checking`, `credit_card`, `savings`).
- **Naturally Nullable (7, LightGBM native NaN routing):** `cust_prior_amt_mean`, `cust_prior_amt_std`, `cust_amt_ratio_to_prior_mean`, `cust_sec_since_prev_tx`, `cust_prior_online_rate`, `ben_prior_rx_count`, `is_first_time_dst` (95.22% of AgentDS rows lack `DstAccount`).

### 3.2 `AGENTDS_CREDIT_DEFAULT_v1` Schema (`agentds_credit_default_v1`, 22 Features)
- **Mandatory (7):** `utilisation`, `payment_ratio`, `hard_inquiries`, `customer_age`, `customer_credit_score`, `customer_annual_salary`, `customer_tenure_years`.
- **Naturally Nullable (8, LightGBM native NaN routing):** `prev_utilisation`, `prev_payment_ratio`, `prev_hard_inquiries`, `rolling_4w_util_mean`, `rolling_4w_pay_ratio_mean`, `rolling_4w_inquiries_sum`, `util_delta_1w`, `prior_4w_online_share`.

---

## 4. Trained Research Artifacts, SHA-256 Hashes, Validation Metrics & Global TreeSHAP

Both models were trained deterministically (`seed=42`, `deterministic=true`, `force_col_wise=true`, `n_jobs=1`) via `scripts/phase3_train_agentds_models.py`, with secondary refit bit-exact reproducibility (`reproducibility_verified_exact = true`).

### 4.1 Artifact Inventory & SHA-256 Checksums

| Model ID | Version | Trees | `model.txt` SHA-256 | `feature_schema.json` SHA-256 | `preprocessor.json` SHA-256 | `global_feature_importance.json` SHA-256 |
|---|---|---:|---|---|---|---|
| `AGENTDS_TXN_FRAUD_v1` | `AGENTDS_TXN_FRAUD_v1.0.0` | 68 | `a1f478e08aa0002f25759822b494cc36fcc3b14db09a2c8897505522518d6f51` | `2d4e7f531f6e8a3be0ce4c3692b9b457f3d283d339efec64c2e9b7219b286836` | `40d06a6282ca211f54db13e1790695e886dbaa674e575aec73ad64b7de27ce04` | `25b47074fb57d07f0a3508456ed1215341c7c4c03d327a63fd13833043eea135` |
| `AGENTDS_CREDIT_DEFAULT_v1` | `AGENTDS_CREDIT_DEFAULT_v1.0.0` | 250 | `932a04a0eef3bab816d7ebdc805a0b2dea7dd95b13559faa2f0b959570271e47` | `cf322b04cbb99306b5c7ebd9ce774c689718373992f7e19c90050955f10d35f1` | `95052765bf6d8d40d320bfec0297b63f0f3f2a62df5263ec9787d798f3023344` | `df92a89d9b81528f75aad1141b8beafcec1d6a2f1d0d52977516ebaba66c24e1` |

### 4.2 Validation Performance & Operating Thresholds (Weeks 19–22, `calibrated=false`)

| Model ID | Val ROC-AUC | Val PR-AUC (Lift) | Raw Brier | Selected Threshold | Precision | Recall | F1 | FPR | Confusion Matrix (TN / FP / FN / TP) | Unseen-Customer W1–12 GroupKFold ROC-AUC / PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `AGENTDS_TXN_FRAUD_v1` | `0.830344` | `0.181104` (`60.16x`) | `0.107974` | `0.685237` (FPR ≤ 5%) | `2.51%` | `34.29%` | `0.0467` | `4.02%` | 22,251 / 933 / 46 / 24 | `0.743884` / `0.008717` (`2.31x`) |
| `AGENTDS_CREDIT_DEFAULT_v1` | `0.983748` | `0.859557` (`9.29x`) | `0.041640` | `0.668636` (Best F1) | `78.64%` | `94.02%` | `0.8564` | `2.61%` | 1,757 / 47 / 11 / 173 | `0.732236` / `0.452144` (`4.86x`) |

*Alternative operating point for `AGENTDS_TXN_FRAUD_v1` (strict 1% FPR):* threshold `0.801506` → Precision `13.56%`, Recall `22.86%`, F1 `0.1702`, FPR `0.44%` (TP=16, FP=102).

**Per-Bank Validation Breakdown (Weeks 19–22):**
- `AGENTDS_TXN_FRAUD_v1`: `client_1` ROC-AUC `0.8270` (PR-AUC `0.4363`), `client_2` ROC-AUC `0.8149` (PR-AUC `0.0057`), `client_3` ROC-AUC `0.8430` (PR-AUC `0.0736`).
- `AGENTDS_CREDIT_DEFAULT_v1`: `client_1` ROC-AUC `0.9759` (PR-AUC `0.8786`), `client_2` ROC-AUC `0.9862` (PR-AUC `0.8599`), `client_3` ROC-AUC `0.9928` (PR-AUC `0.8192`).

### 4.3 Complete Validation-Set Global TreeSHAP vs. LightGBM Split Gain

Computed strictly on Weeks 19–22 validation data via `shap.TreeExplainer` (`normalized_shap_sum == 1.0`, stored separately from LightGBM `split_gain` inside `global_feature_importance.json`):

- **`AGENTDS_TXN_FRAUD_v1` (n=2,000 deterministic validation subsample, seed=42; 4 zero-SHAP features: `has_dst_account`, `has_session`, `is_weekend`, `is_first_time_dst`):**
  1. `mcc_group`: **51.39%** SHAP (24.79% Gain)
  2. `customer_tenure_years`: **16.60%** SHAP (12.35% Gain)
  3. `amount_signed`: **10.79%** SHAP (25.39% Gain)
  4. `cust_prior_online_rate`: **6.49%** SHAP (12.08% Gain)
  5. `customer_annual_salary`: **3.47%** SHAP (6.63% Gain)
- **`AGENTDS_CREDIT_DEFAULT_v1` (full validation split n=1,988; 0 zero-SHAP features):**
  1. `customer_credit_score`: **25.00%** SHAP (35.97% Gain)
  2. `total_credit_card_limit`: **19.36%** SHAP (14.95% Gain)
  3. `customer_annual_salary`: **10.28%** SHAP (13.53% Gain)
  4. `customer_age`: **9.43%** SHAP (10.65% Gain)
  5. `customer_tenure_years`: **9.35%** SHAP (10.60% Gain)
  6. `num_accounts`: **8.06%** SHAP (4.13% Gain)
  7. `hard_inquiries`: **5.72%** SHAP (3.38% Gain)

---

## 5. Isolated Research Registry, Routing Policy V2 Integration & Before-vs-After Comparison

### 5.1 Architecture Additions (Zero Legacy/Frontend Breakage)
- **`serving/routing/research_models.py`:** `ResearchModelRegistry` (fail-closed SHA-256 verification before loading pure-text `model.txt` boosters) and thread-safe `AgentDSResearchModelAdapter` (strictly label-free extraction, verified validation SHAP/Gain weighted coverage, genuine LightGBM inference with full Section 11 provenance).
- **`serving/routing/concept_catalog.py`:** Added `agentds_txn_model_features` and `agentds_credit_model_features` mappings to canonical concepts while preserving all Phase 2 concept denominators bit-for-bit.
- **`serving/routing/router_engine.py` & `schemas.py`:** Extended `IntelligentModelRouter` with `_evaluate_research_model()` and `analyze_research()`. Legacy `per_model_decisions`, `domain_assessments`, `routing_outcome`, and `routing_assessment` stay 100% backward-compatible for Stage R1/Phase 2 consumers, while additive `research_model_decisions`, `research_domain_assessments` (intra-domain competition across `[APP, AGENTDS_TXN_FRAUD_v1]` and `[NPA, AGENTDS_CREDIT_DEFAULT_v1]` with exact `0.80 * max_domain_R` relative shortlisting), `selected_research_models`, and `authorized_research_models` power Phase 3 research inference.
- **`serving/routing/api.py` & `serving/main.py`:** Mounted 3 new unified FastAPI endpoints:
  - `GET /api/v1/soc/research/models`
  - `GET /api/v1/soc/research/samples`
  - `POST /api/v1/soc/research/analyze`

### 5.2 Before vs. After Routing Comparison on Real AgentDS Validation Events

| Sample Event (W19–W22, Label-Free) | Domain & Bank | Before (Phase 2 Legacy Models Only) | After (Phase 3 Policy V2 + Isolated Research Catalog) |
|---|---|---|---|
| `agentds_research_payment` (ATM Groceries) | `PAYMENT_TRANSACTION` (`client_2`) | `APP`: `R=60.0%`, `S=23.1%`, `SHAP=UNAVAILABLE`, `ABSTAINED` (`INSUFFICIENT_FEATURES`) | `AGENTDS_TXN_FRAUD_v1`: `R=100.0%`, `S=100.0%`, `SHAP=100.0% (VERIFIED)`, `CANDIDATE`, **REAL INFERENCE** `score=0.029573` vs `0.685237` (`class=0`, `CLEARED_BELOW_THRESHOLD`); `APP` remains `ABSTAINED` |
| `agentds_research_transfer` (Online Transfer) | `PAYMENT_TRANSACTION` (`client_3`) | `APP`: `R=60.0%`, `S=23.1%`, `SHAP=UNAVAILABLE`, `ABSTAINED` | `AGENTDS_TXN_FRAUD_v1`: `R=100.0%`, `S=100.0%`, `SHAP=100.0% (VERIFIED)`, **REAL INFERENCE** `score=0.083482` vs `0.685237` (`class=0`); `APP` remains `ABSTAINED` |
| `agentds_research_credit` (Weekly Panel W21) | `CREDIT_RISK_OBSERVATION` (`client_2`) | `NPA`: `R=25.0%`, `S=5.7%`, `SHAP=UNAVAILABLE`, `ABSTAINED` (`RESTRICTED`) | `AGENTDS_CREDIT_DEFAULT_v1`: `R=100.0%`, `S=100.0%`, `SHAP=100.0% (VERIFIED)`, **REAL INFERENCE** `score=0.050814` vs `0.668636` (`class=0`, `PERFORMING_EXPECTED`); `NPA` remains `ABSTAINED`/`RESTRICTED` |
| `agentds_research_composite` (Linked Txn + Panel) | `COMPOSITE_CUSTOMER_CONTEXT` (`client_3`) | `APP` & `NPA` both `ABSTAINED`, `0` predictions | **BOTH** `AGENTDS_TXN_FRAUD_v1` (`RES_PRED_73E16C02707E`, `0.083482`, `7d` verification delay) **AND** `AGENTDS_CREDIT_DEFAULT_v1` (`RES_PRED_8AB28A9B24B8`, `0.071830`, `90d` verification delay) execute independently — zero score averaging, zero ground-truth labels |
| `control_native_app` (39-feature PaySim APP) | `PAYMENT_TRANSACTION` (`client_1`) | `APP_B_v1`: `R=100%`, `S=100%`, **LIVE INFERENCE** | **Unchanged:** `APP_B_v1` executes live inference; `AGENTDS_TXN_FRAUD_v1` abstains (`INSUFFICIENT_FEATURES`) |
| `control_native_npa` (35-feature Home Credit) | `CREDIT_RISK_OBSERVATION` (`client_1`) | `NPA_REF_LGBM_50`: `RESTRICTED` (not invoked) | **Unchanged:** `NPA_REF_LGBM_50` remains `RESTRICTED` (never invoked); `AGENTDS_CREDIT_DEFAULT_v1` abstains |

---

## 6. Automated Verification Results (80 / 80 Backend Tests Passing)

| Test Suite | Scope | Result |
|---|---|---|
| `tests/test_phase3_agentds_inference.py` | All 27 Phase 3 criteria (splits, sealed test, past-only mutation invariance, zero Balance/label leakage, SHA-256 tamper rejection, SHAP, dual-model composite inference, mandatory/non-nullable guards, frozen hash preservation) | **6 / 6 PASS** |
| `tests/test_phase2_bidirectional_routing.py` | Phase 2 Routing Policy V2 bidirectional coverage, 7 gates, 4 shortlisting modes | **11 / 11 PASS** |
| `tests/test_r1_agentds_routing.py` | Stage R1 AgentDS dataset integrity, compatibility matrices, 3-bank replay | **12 / 12 PASS** |
| `tests/test_d1_soc_mvp.py` | Stage D1 SOC backend persistence, alert lifecycle, KPI consistency | **9 / 9 PASS** |
| `tests/test_stage4_serving_integration.py` | Unified APP serving, registry promotion/rollback, feedback SQLite | **28 / 28 PASS** |
| `tests/npa/test_s1_npa_serving_integration.py` | S1-R1 NPA fail-closed security, integrity checks, failure isolation | **14 / 14 PASS** |
| **TOTAL** | **All SAFARI Backend Automated Suites** | **80 / 80 PASS (0 Failures)** |

**Frozen Artifact & Boundary Audit:**
- `serving/npa_model/NPA_REF_LGBM_50.txt` SHA-256 unchanged (`629801708f451c677c0d24daf1c33be2d515feb7520772f790777577ec7b82b0`).
- `serving/npa_model/reference_preprocessor.json` SHA-256 unchanged (`c05396da8dabe35de8e53cff41ce826f251b85ac66d4506d6e1d60ac59a6c23f`).
- `models/app/registry_index.json` `deployed_inference_version` unchanged (`APP_B_v1`).
- Zero files modified under `frontend/`, `serving/soc/`, `models/app/`, `serving/npa_model/`, `app_fl/`, `npa_fl/`, `docs/r1/`, `docs/r2_1/`, or `docs/r2_2/`.

---

## 7. Phase 4–6 Readiness & Required Federated Learning Adaptations

### 7.1 Prediction Lineage Contract for Phase 4 Delayed Bank-Local Verification
Every `ResearchPredictionRecord` emitted by `/api/v1/soc/research/analyze` already persists the exact join and governance fields needed by Phase 4's bank-local feedback ledgers:
- Unique `prediction_id` + `prediction_timestamp` + `event_id` + `source_record_id`
- Explicit `bank_id` (`client_1` / `client_2` / `client_3`) routing to `{bank_id}.agentds_txn_fraud_feedback_ledger` (`7`-day delay) or `{bank_id}.agentds_credit_default_feedback_ledger` (`90`-day delay)
- Exact `model_id`, `model_version`, `feature_schema_version`, `raw_model_score`, `decision_threshold`, `predicted_class`, and `verification_status="PENDING_DELAYED_VERIFICATION"`
- Reserved Weeks 13–18 (`future_weekly_feedback`: 35,155 transactions / 140 fraud positives; 2,991 panel observations / 275 default positives) remain 100% untouched for weekly replay.

### 7.2 Reusable Existing FL Infrastructure vs. Required Phase 5 Adaptations
Inspection of `app_fl/server/strategy.py` (`FedGBDTStrategy`) and `npa_fl/server/strategy.py` (Flower sufficient-statistics leaf-value refit) establishes:
- **Directly Reusable Patterns:**
  - Fixed-topology sufficient-statistics LightGBM leaf-value refitting (`verify_shared_tree_topology` / `compute_booster_topology_fingerprint`) using bank-local summed first/second derivatives `(G, H)` without sharing raw customer records.
  - Pure-text booster serialization (`model.txt`), SHA-256 manifest verification, and explicit `candidate -> validated -> approved -> deployed` registry lifecycle separation.
  - Optional future DP accounting discipline (separate-clip split-Gaussian ledger pattern from `npa_fl`) if DP is enabled in Phase 5/6.
- **Required Phase 5 Adaptations (Existing FL Code CANNOT Run Unchanged):**
  1. **Schema & Categorical Binding:** Replace hardcoded 39-feature PaySim APP / 35-feature Home Credit NPA preprocessing in FL clients with `serving/routing/research_features.py` (`26`-feature native-categorical `agentds_txn_fraud_v1` and `22`-feature `agentds_credit_default_v1`, preserving LightGBM native `NaN` routing).
  2. **Imbalance Weighting & Leaf Regularization:** Align client-side gradient/Hessian weighting to AgentDS class priors (`scale_pos_weight ≈ 264.2` for fraud vs `9.75` for credit default) and enforce minimum positive-sample/bank-participation thresholds per weekly round (since `client_2` has as few as ~6 fraud positives/week).
  3. **Asynchronous Feedback Cadences:** Decouple weekly transaction-fraud FL rounds (7-day maturation across Weeks 13–18) from slower credit-default maturation windows, preventing unmatured labels from entering weekly rounds.
  4. **Isolated Research Registry Lifecycle:** Register weekly FL candidates (`AGENTDS_TXN_FRAUD_FL_w13..w18`, `AGENTDS_CREDIT_DEFAULT_FL_w13..w18`) strictly inside `models/research/agentds/` so they NEVER overwrite `APP_B_v1` or `NPA_REF_LGBM_50`, evaluating weekly progression on Weeks 19–22 and unsealing `protected_final_test` (Weeks 23–27) ONLY once in final Phase 6 evaluation.

---

**Final Phase 3 Verdict:**  
`SAFARI PHASE 3 COMPLETE — GENUINE DUAL-MODEL RESEARCH INFERENCE READY`
