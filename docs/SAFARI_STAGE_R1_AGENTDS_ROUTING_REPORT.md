# SAFARI — Stage R1: AgentDS Dataset Integration and Intelligent APP/NPA Model Routing Report

**Verdict:** `SAFARI R1 ROUTING IMPLEMENTED — MODEL ADAPTATION REQUIRED`  
**Policy Version:** `SAFARI_R1_ROUTER_v1.0`  
**Dataset Source:** `lainmn/AgentDS-RetailBanking` (Commit SHA `a709a39c77241ded4583dbcb870ebaaa54a331ae`, License `CC BY-NC-SA 4.0`, synthetic benchmark; citation: Luo et al., 2026, arXiv:2603.19005)  
**Scope:** APP and NPA routing & compatibility analysis only; ATO and Mule remain disabled (`NOT_INTEGRATED`). No model retraining, no APP model promotion, no protected NPA training/inference, and no weekly FL scheduling were executed.

---

## Executive Summary & Direct Answers to the 12 Required Questions

### 1. Was AgentDS downloaded successfully?
**Yes.** All 11 repository files from `https://huggingface.co/datasets/lainmn/AgentDS-RetailBanking` were downloaded using `huggingface_hub` (`snapshot_download`) pinned to exact commit SHA **`a709a39c77241ded4583dbcb870ebaaa54a331ae`** into `datasets/external/agentds_retail_banking/` (excluded from Git via `.gitignore`; original files unmodified). All three Git LFS data files (`device_sessions_all.json`, `transactions_train.csv`, `transactions_test.csv`) matched their upstream Hugging Face LFS SHA-256 digests (`MATCH`). The `cc-by-nc-sa-4.0` license was verified in `README.md` and repository metadata before processing.

### 2. What exact files and labels exist?
Each table was parsed independently (avoiding the Hugging Face dataset viewer schema-casting error caused by heterogeneous tables):

| File | Size (bytes) | Rows | Columns | Target Label / Notes |
| --- | ---: | ---: | ---: | --- |
| `RetailBanking/customers_all.csv` | 89,765 | 1,000 | 6 | Demographics (`CustomerID`, `Age`, `Tenure`, `CreditScore`, `HomeCity`, `AnnualSalary`) |
| `RetailBanking/accounts_all.csv` | 105,202 | 1,643 | 6 | Accounts (`checking`: 633, `savings`: 525, `credit_card`: 485); static undated `Balance` (blocked from lookahead) |
| `RetailBanking/devices_all.csv` | 35,541 | 2,215 | 2 | Customer-device mapping (2,212 unique devices) |
| `RetailBanking/device_sessions_all.json` | 39,256,586 | 108,883 | 7 | Online session logs (`SessionID`, `Timestamp`, `City`, `IP`, `DeviceID`, `Actions`) |
| `RetailBanking/transactions_train.csv` | 19,210,371 | 152,315 | 12 | **`FraudLabel`**: `0` = 151,808, `1` = 507 (**0.333%**); 500 unique customers; 2025-01-01 to 2025-06-30 |
| `RetailBanking/transactions_test.csv` | 18,827,637 | 151,587 | 11 | **No `FraudLabel`**; 500 disjoint customers (0 overlap with train) |
| `RetailBanking/customer_panel_train.csv` | 372,106 | 13,301 | 6 | **`DefaultLabel`**: `0` = 12,073, `1` = 1,228 (**9.232%**, 107 unique customers); Weeks 1–27 (same 500 train customers) |
| `RetailBanking/customer_panel_test.csv` | 452,756 | 13,290 | 5 | **No `DefaultLabel`**; Weeks 1–27 (same 500 test customers) |
| `RetailBanking/description.md`, `README.md`, `.gitattributes` | 9,231 total | — | — | Challenge specification & license metadata |

**Important real-data findings discovered during inspection:**
- `transactions_*.csv` contains **mixed `Timestamp` string formats** (`%Y/%m/%d %H:%M` and ISO8601 `2025-01-01T00:16:35`), handled cleanly via `pd.to_datetime(..., format="mixed")` with `0` unparseable rows.
- `Amount` sign convention varies by `Channel`: `ATM` (66,453 rows, `$5.88..$362.27`) and `branch` (66,405 rows, `$5.22..$389.72`) are strictly positive, while `online` (19,457 rows, `-$355.43..-$7.34`) are strictly negative debits.
- Only **7,278 / 152,315 (4.78%)** training transactions (all `online`) have a non-null `DstAccount`; **95.22%** have `DstAccount = NaN`.
- `customer_panel_*.csv` spans **Weeks 1–27** (not 1–26 as summarized in `description.md`).
- **Critical label semantic distinctions:**
  - `FraudLabel` is general multi-channel retail banking fraud (`ATM` 181, `branch` 144, `online` 182), **NOT** APP social-engineering push-payment fraud.
  - `DefaultLabel` is weekly revolving credit-card default over a 6-month panel (`Utilisation`, `PaymentRatio`, `HardInquiries`), **NOT** Home Credit installment-loan origination NPA default.

### 3. What is the actual APP feature coverage?
Against the frozen 39-feature **`APP_B_v1`** contract (never counting predictor defaults, fabricated values, semantically incompatible features, or static-balance leakage):

| Event Type | Compatible Features / 39 | Actual Feature Coverage | Meets 80% Threshold? |
| --- | :---: | :---: | :---: |
| `PAYMENT_TRANSACTION` (non-transfer, 95.22% of rows) | Up to **15 / 39** | **38.46%** (median 38.46%, min 38.46% in sample; lower on 1st tx) | **No** |
| `PAYMENT_TRANSACTION` (online P2P with `DstAccount`, 4.78% of rows) | **22–23 / 39** | **56.41% – 58.97%** (mean 58.54% in sample) | **No** |
| `CREDIT_RISK_OBSERVATION` | **0 / 39** (`DOMAIN_MISMATCH`) | **0.00%** | **No** |
| `COMPOSITE_CUSTOMER_CONTEXT` (AgentDS linked) | **15 / 39** (non-transfer) / up to **23 / 39** (with `DstAccount`) | **38.46%** (sample mean) | **No** |

APP feature breakdown across 39 required features (`docs/r1/APP_39_FEATURE_COMPATIBILITY.csv`):
- `DIRECT_MATCH`: **2** (`amount` via `abs(Amount)` with USD-scale caveat; `customer_age`)
- `DERIVABLE_FROM_PAST_DATA`: **21** (13 always derivable from strictly past timestamps/history + 8 conditional on `DstAccount` presence)
- `SEMANTICALLY_INCOMPATIBLE`: **5** (`type`, `large_transfer_flag`, `round_amount_flag`, `high_risk_amount_flag`, `salary_band`)
- `MISSING`: **8** (`isFlaggedFraud`, `employment_status`, `beneficiary_risk_score`, `cop_result`, `cop_override`, `call_before_transaction`, `sms_before_transaction`, `victim_risk_score`)
- `LEAKAGE_RISK`: **3** (`balance_change_ratio`, `transfer_percentage_of_balance` from undated static `accounts_all.Balance`; `victim_previous_fraud_count` from unverified `FraudLabel`)

### 4. What is the actual NPA feature coverage?
Against the frozen 35-feature **`NPA_REF_LGBM_50`** contract (`docs/r1/NPA_35_FEATURE_COMPATIBILITY.csv`):

| Event Type | Compatible Features / 35 | Actual Feature Coverage | Meets 80% Threshold? |
| --- | :---: | :---: | :---: |
| `PAYMENT_TRANSACTION` | **0 / 35** (`DOMAIN_MISMATCH`) | **0.00%** | **No** |
| `CREDIT_RISK_OBSERVATION` | **2 / 35** (`AGE_YEARS`, `AMT_INCOME_TOTAL`) | **5.71%** | **No** |
| `COMPOSITE_CUSTOMER_CONTEXT` (AgentDS linked) | **2 / 35** | **5.71%** | **No** |

NPA feature breakdown across 35 required features:
- `DIRECT_MATCH`: **2** (`AGE_YEARS`, `AMT_INCOME_TOTAL` with USD vs Home Credit currency caveat)
- `SEMANTICALLY_INCOMPATIBLE`: **5** (`EXT_SOURCE_2` vs FICO `CreditScore`, `AMT_CREDIT` vs revolving card `Limit`, `BUREAU_DEBT_TO_CREDIT_RATIO` vs single-bank `Utilisation`, `AMT_REQ_CREDIT_BUREAU_YEAR` vs 6-month `HardInquiries`, `BUREAU_CREDIT_CARD_COUNT` vs internal bank card count)
- `MISSING`: **28** (all installment loan origination fields, external credit bureau histories, demographics, occupation/organization/education/housing/gender, social circle, and region ratings)

### 5. Which mandatory features are missing?
- **APP mandatory features (`["amount", "type", "cop_result"]`):**
  - `cop_result` — **`MISSING`** (Confirmation of Payee does not exist in AgentDS and is never fabricated).
  - `type` — **`SEMANTICALLY_INCOMPATIBLE`** (AgentDS `Channel` `{ATM, branch, online}` cannot losslessly map to PaySim `{CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER}`).
  - (`amount` is present via `abs(Amount)`, with USD retail magnitude shift `$5-$390`.)
- **NPA mandatory features (`["EXT_SOURCE_2", "AGE_YEARS", "AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL"]`):**
  - `EXT_SOURCE_2` — **`SEMANTICALLY_INCOMPATIBLE`** (`CreditScore` 300–850 is not Home Credit's proprietary normalized `EXT_SOURCE_2`).
  - `AMT_CREDIT` — **`SEMANTICALLY_INCOMPATIBLE`** (no installment loan applications; `Limit` is a revolving card limit on 485 accounts).
  - `AMT_ANNUITY` — **`MISSING`** (no installment payment schedule).

### 6. Are existing APP model inputs compatible?
**No — not for AgentDS Retail Banking records.** Existing frozen `APP_B_v1` (39 features, `deployed_inference_version = "APP_B_v1"`, verified unchanged alongside candidates `APP_FL_v11`/`APP_FL_v12` and older non-promotable `APP_FL_v1`) remains fully compatible with native 39-feature APP/PaySim payloads, where the router authorizes live inference (`READY`). However, AgentDS lacks mandatory APP scam controls (`cop_result`, `type`), lacks point-in-time account balances (`LEAKAGE_RISK`), uses USD `$5-$390` retail amounts, and defines general transaction fraud rather than APP scam fraud.

### 7. Are existing NPA model inputs compatible?
**No — doubly incompatible (schema + governance).** Only 2/35 Home Credit features (`5.71%`) match AgentDS, 3/5 mandatory NPA features are missing/incompatible, and the frozen reference model `NPA_REF_LGBM_50` (`NON_PRIVATE_REFERENCE`, `calibrated=false`) remains **governance-restricted (`RESTRICTED`)** because Home Credit reuse authorization outside Kaggle competition scope is unresolved. Therefore, NPA operates strictly in eligibility/preview mode (`ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED` on native schemas; `INSUFFICIENT_FEATURES` abstention on AgentDS).

### 8. Can a single linked customer context legitimately route to both models?
**Yes — structurally supported by the unified event model and 5-stage router, conditional on domain-compatible models.** Because all 500 labeled AgentDS customers (and all 500 unlabeled test customers) appear in **both** transactions and weekly customer panels, `AgentDSEventBuilder.build_composite_context()` constructs valid time-aware `COMPOSITE_CUSTOMER_CONTEXT` records keeping payment and credit-risk features and labels strictly separate.
- On **native full-schema composite controls** (`CTRL_NATIVE_BOTH_001`), the router legitimately returns **`BOTH_APP_AND_NPA`** (executing live `APP_B_v1` inference while marking NPA `RESTRICTED` / `ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED`).
- On **actual AgentDS composite records**, both APP (`38.46%`) and NPA (`5.71%`) fail coverage and mandatory checks against the frozen models, so the router honestly returns **`NEITHER`** until AgentDS-adapted fraud and credit-default models are trained.

### 9. How many records pass each routing condition?
Explicit test-scope separation:
- **`ROUTER ELIGIBILITY TEST`:** Executed on **220 un-cherry-picked AgentDS records** (100 uniform-sampled transactions + 100 uniform-sampled credit-risk observations + 20 linked composite customer contexts, seed=42).
- **`ACTUAL MODEL PREDICTION TEST`:** **0 / 220 AgentDS records** invoked APP or NPA inference (honest abstention). Live `APP_B_v1` execution was verified separately on explicit **native-schema control payloads** (`control_native_app`, `control_native_composite`).
- **`WEEKLY FEDERATED LEARNING TEST`:** **NOT EXECUTED** in Stage R1 (prohibited by Stage R1 scope).

#### Bounded Representative AgentDS Routing Results (`docs/r1/agentds_routing_verification_results.json`)

| AgentDS Sample Group | Count | APP Only | NPA Only | Both | Neither | APP Coverage (Mean / Max) | NPA Coverage (Mean / Max) | Mandatory Fail (APP / NPA) | Actual Inference (APP / NPA) | Primary Abstention Pattern |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | --- |
| `PAYMENT_TRANSACTION` (94 non-transfer, 6 w/ `DstAccount`) | 100 | 0 | 0 | 0 | **100** | 39.66% / 58.97% | 0.00% / 0.00% | 100 / 0 (N/A) | 0 / 0 | `APP:INSUFFICIENT_FEATURES \| NPA:DOMAIN_MISMATCH` |
| `CREDIT_RISK_OBSERVATION` | 100 | 0 | 0 | 0 | **100** | 0.00% / 0.00% | 5.71% / 5.71% | 0 (N/A) / 100 | 0 / 0 | `APP:DOMAIN_MISMATCH \| NPA:INSUFFICIENT_FEATURES` |
| `COMPOSITE_CUSTOMER_CONTEXT` | 20 | 0 | 0 | 0 | **20** | 38.46% / 38.46% | 5.71% / 5.71% | 20 / 20 | 0 / 0 | `APP:INSUFFICIENT_FEATURES \| NPA:INSUFFICIENT_FEATURES` |
| **AgentDS Total** | **220** | **0** | **0** | **0** | **220** | **Max 58.97%** | **Max 5.71%** | **120 / 120** | **0 / 0** | **100% Honest Abstention** |

*Additional diagnostics across the 220 AgentDS records:* Semantic target warnings flagged on **120/120** APP-domain records and **120/120** NPA-domain records; incompatible categoricals flagged on **120/120** APP-domain records (`Channel` -> `type` mismatch) and **0/120** NPA-domain records (no NPA categoricals exist in AgentDS).

#### Separate Native-Schema Control Verification (Non-AgentDS Controls)

| Control ID | Event Type | Outcome | APP Coverage / Readiness / Live Inference | NPA Coverage / Readiness / Status Label |
| --- | --- | --- | --- | --- |
| `control_native_app` | `PAYMENT_TRANSACTION` | `APP_ONLY` | 100% / `READY` / **Executed (`APP_B_v1`)** | 0% / `DOMAIN_MISMATCH` / Abstained |
| `control_native_npa` | `CREDIT_RISK_OBSERVATION` | `NPA_ONLY` | 0% / `DOMAIN_MISMATCH` / Abstained | 100% / `RESTRICTED` / `ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED` |
| `control_native_composite` | `COMPOSITE_CUSTOMER_CONTEXT` | `BOTH_APP_AND_NPA` | 100% / `READY` / **Executed (`APP_B_v1`)** | 100% / `RESTRICTED` / `ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED` |

### 10. Is a separately retrained APP or NPA model necessary?
**Yes — separately trained AgentDS-native models are required for BOTH tasks** before running real AgentDS inference or weekly federated learning:
1. **AgentDS Transaction-Fraud Model (`AGENTDS_TXN_FRAUD_v1`):** Must be trained directly on AgentDS's native transaction + customer + account-open-date + device-session + strictly past velocity/beneficiary schema targeting `FraudLabel` (replacing missing CoP/telephony/static-balance features with legitimate AgentDS signals like `Channel`, `MCC_Group`, `DeviceID`/session telemetry, `CreditScore`, `AnnualSalary`, and rolling velocity).
2. **AgentDS Credit-Default Model (`AGENTDS_CREDIT_DEFAULT_v1`):** Must be trained directly on AgentDS's customer-week panel (`Utilisation`, `PaymentRatio`, `HardInquiries`, rolling past transaction summaries, `CreditScore`, `Age`, `Tenure`, `AnnualSalary`, credit-card `Limit`) targeting `DefaultLabel` — which simultaneously resolves the Home Credit dataset-use restriction under AgentDS's `CC BY-NC-SA 4.0` research license.

### 11. What is implemented in the dashboard?
A dedicated **Stage R1 Routing Inspector** (`/routing`, sidebar item **Routing Inspector**) was added cleanly to the existing React + Vite + TypeScript SOC frontend without redesigning the site:
- **Incoming Banking Event panel:** Event ID, Event Type, Simulated Bank (`client_1/2/3`), Timestamp, Available Feature Count, sample selector (real label-free AgentDS records + native controls), and configurable coverage threshold (`0.80` default).
- **Side-by-Side APP & NPA Eligibility Cards:** Visual coverage progress bar (`compatible / required` vs threshold), mandatory feature status (`PASSED`/`FAILED`/`NOT_APPLICABLE`) with per-feature checkmarks, missing/incompatible feature list, incompatible categorical & semantic warnings, routing reason, and actual inference readiness badge (plus explicit notice that ATO & Mule are `NOT_INTEGRATED`).
- **Authorized Prediction Panel:** Calls `POST /api/v1/soc/route/preview` (side-effect-free) or `POST /api/v1/soc/route/analyze`. Shows genuine live `APP_B_v1` predictions ONLY when authorized & `READY`; otherwise renders **`ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED`** or the exact abstention status (`prediction=null`, zero fabricated scores).
- **Read-Only Feedback Destination Panel:** Shows bank-local feedback pipeline destinations (`client_X.app_feedback_ledger` with 7-day verification delay; `client_X.npa_credit_performance_ledger` with 90-day long-horizon delinquency delay) with zero feedback submission or FL training actions.
- **Collapsed Raw JSON `<details>`:** Optional technical detail only.

### 12. What remains before weekly feedback-driven FL can begin?
1. **Train & register AgentDS-native baseline models** (transaction fraud + credit default) on the Weeks 1–18 `train` partition of our three-bank simulation, with calibrated thresholds and verified schemas registered under a new AgentDS model family (leaving frozen `APP_B_v1`, `APP_FL_*`, and Home Credit `NPA_REF_LGBM_50` untouched).
2. **Register AgentDS model contracts in `IntelligentModelRouter`** so AgentDS `PAYMENT_TRANSACTION`, `CREDIT_RISK_OBSERVATION`, and `COMPOSITE_CUSTOMER_CONTEXT` events legitimately pass >= 80% coverage, mandatory features, and target semantic alignment.
3. **Wire delayed bank-local label release & verification queues** using `WeeklyReplayAdapter` + `HiddenGroundTruthReference` — enforcing realistic delays (7-day weekly review for transaction fraud; 30–180-day / 90-day delinquency horizon for credit default, never claiming 1-week NPA default knowledge).
4. **Implement DP-FL client update & promotion gating** connecting bank-local verified feedback ledgers (`client_1`, `client_2`, `client_3`) to Flower FL rounds, validation gating on Weeks 19–22, and shadow/promotion evaluation on Weeks 23–27.

---

## Three-Bank Simulation Summary (Phase 6)

Reproducible customer-consistent partitioning (`seed=42`, controlled mild non-IID stratification by `CreditScore` tertile; full manifest in [agentds_three_bank_partition_manifest.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r1/agentds_three_bank_partition_manifest.json)):

| Simulated Bank | Total Customers | Labeled / External Test Customers | Mean CreditScore | Labeled Txns | Fraud Rate | Cross-Bank Transfers | Labeled Panel Rows | Default Rate |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `client_1` | 325 | 162 / 163 | 722.13 | 49,923 | 0.405% | 1,532 | 4,307 | 12.26% |
| `client_2` | 336 | 172 / 164 | 734.39 | 52,173 | 0.245% | 1,799 | 4,735 | 8.74% |
| `client_3` | 339 | 166 / 173 | 764.42 | 50,219 | 0.353% | 1,520 | 4,259 | 6.72% |
| **Total** | **1,000** | **500 / 500** | **740.59** | **152,315** | **0.333%** | **4,851** | **13,301** | **9.23%** |

- **Zero customer overlap** between banks (`0`) and between labeled train and external unlabeled test (`0`).
- **Chronological split discipline** (labeled customers): `train` = Weeks 1–18, `validation` = Weeks 19–22, `test` = Weeks 23–27 (strictly disjoint timestamps verified per bank).
- **Cross-bank transfers** (`4,851` labeled, tracked explicitly via `cross_bank_transfer=True` and `dst_simulated_bank_id` without duplicating records).

---

## Deliverables Index

- **Dataset Manifest:** [agentds_dataset_manifest.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r1/agentds_dataset_manifest.json)
- **Dataset Schema & Relationships Report:** [agentds_schema_and_relationships.md](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r1/agentds_schema_and_relationships.md)
- **APP 39-Feature Compatibility Matrix:** [APP_39_FEATURE_COMPATIBILITY.csv](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r1/APP_39_FEATURE_COMPATIBILITY.csv)
- **NPA 35-Feature Compatibility Matrix:** [NPA_35_FEATURE_COMPATIBILITY.csv](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r1/NPA_35_FEATURE_COMPATIBILITY.csv)
- **Three-Bank Partition Manifest:** [agentds_three_bank_partition_manifest.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r1/agentds_three_bank_partition_manifest.json)
- **Representative Routing Verification Results:** [agentds_routing_verification_results.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r1/agentds_routing_verification_results.json)
- **Sanitized Inspector Samples (Label-Free):** [routing_inspector_samples.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r1/routing_inspector_samples.json)
- **Routing Implementation Package:** [serving/routing/schemas.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/schemas.py), [serving/routing/feature_catalog.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/feature_catalog.py), [serving/routing/router_engine.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/router_engine.py), [serving/routing/agentds_adapter.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/agentds_adapter.py), [serving/routing/bank_partitioner.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/bank_partitioner.py), [serving/routing/api.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/api.py)
- **Unified FastAPI Integration:** [serving/main.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py) (`GET /api/v1/soc/route/policy`, `GET /api/v1/soc/route/samples`, `POST /api/v1/soc/route/preview`, `POST /api/v1/soc/route/analyze`)
- **Frontend Routing Inspector:** [RoutingInspectorPage.tsx](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/pages/RoutingInspectorPage.tsx), [App.tsx](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/App.tsx), [Layout.tsx](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/components/Layout.tsx), [socClient.ts](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/api/socClient.ts), [soc.ts](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/types/soc.ts)
- **Automated Tests:** [test_r1_agentds_routing.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_r1_agentds_routing.py), [routingInspector.test.tsx](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/frontend/src/test/routingInspector.test.tsx)

---

## Test & Governance Verification Evidence (Phase 10)

| Suite | Result | Details |
| --- | :---: | --- |
| `tests/test_r1_agentds_routing.py` | **PASS (12/12)** | SHA-256 dataset integrity, independent table loading, FK joins, zero future-data leakage, zero label leakage, APP 39 & NPA 35 CSV verification, domain eligibility, mandatory-feature precedence over >= 80% coverage, 80% boundary math, Both/Neither routing, FastAPI preview/analyze, zero fabricated predictions, 3-bank partition & replay order, feedback attribution, frozen hashes & registry unchanged |
| `tests/test_d1_soc_mvp.py` | **PASS (9/9)** | Stage D1 SOC MVP regression intact |
| `tests/test_stage4_serving_integration.py` | **PASS (28/28)** | Existing APP serving regression intact |
| `tests/npa/test_s1_npa_serving_integration.py` | **PASS (14/14)** | Existing NPA S1-R1 serving regression intact |
| `npm --prefix frontend test` (Vitest) | **PASS (8/8)** | 6/6 existing SOC tests + 2/2 new Routing Inspector tests |
| `npm --prefix frontend run build` | **PASS** | Clean `tsc -b && vite build` production bundle |

**Governance & Restriction Compliance Confirmed:**
- All five frozen NPA SHA-256 checksums (`NPA_REF_LGBM_50.joblib`, `NPA_REF_LGBM_50.txt`, `reference_preprocessor.joblib`, `reference_preprocessor.json`, `c2_1_split_manifest.json`) verified identical.
- `models/app/registry_index.json` unchanged (`deployed_inference_version = "APP_B_v1"`, `active_fl_version = "APP_FL_v1"`).
- `%LOCALAPPDATA%\SAFARI_NPA` remains absent; zero protected applicant-data reads, zero `PHASE_B_TEST` access, zero DP budget expenditure, zero model retraining, and zero ATO/Mule integration.

---

**Final Verdict:**

`SAFARI R1 ROUTING IMPLEMENTED — MODEL ADAPTATION REQUIRED`
