# SAFARI — SynSEPA Cross-Dataset Federated Adaptation Audit Report

- **Experiment Type**: Cross-Dataset Federated Adaptation Compatibility Audit (Existing Frozen Model Reuse — Zero Standalone Baseline Training)
- **Mandatory Decision Gate Outcome**: `EXISTING_MODEL_FEATURE_CONTRACT_INCOMPATIBLE`
- **Final Verdict**: `SYNSEPA EXISTING-MODEL FL BLOCKED — EXISTING FEATURE CONTRACT INCOMPATIBLE`
- **Machine-Readable Audit Evidence**: [`models/research/synsepa/compatibility_audit.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/synsepa/compatibility_audit.json)
- **Dataset Download & Checksum Manifest**: [`datasets/external/synsepa/download_manifest.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/datasets/external/synsepa/download_manifest.json)
- **Audit & Gate Verification Scripts**: [`scripts/synsepa_download.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/scripts/synsepa_download.py), [`scripts/synsepa_compatibility_audit.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/scripts/synsepa_compatibility_audit.py), [`tests/test_synsepa_compatibility_gate.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_synsepa_compatibility_gate.py)

---

## Executive Decision Summary

Per the **Section 3 Mandatory Decision Gate**, federated adaptation on `EpiphanyTech/SynSEPA` was **HALTED PRIOR TO INFERENCE, REPLAY, AND FEDERATED TRAINING** with gate code **`EXISTING_MODEL_FEATURE_CONTRACT_INCOMPATIBLE`**.

1. **Primary Selected Parent (`AGENTDS_TXN_FRAUD_v1`, 26 frozen features, 68 trees)** — and identically Phase 5 reference candidates `FRAUD_W18_R05` and `FRAUD_W19_R06` — **cannot safely interpret SynSEPA transactions** under SAFARI's existing 7 inference-eligibility gates without fabricating non-existent features or violating categorical and numerical semantics:
   - **Model-Feature Sufficiency $S_m$**: **`14 / 26` (`53.85%`)** — far below the `80.0%` Gate E threshold (even counting EUR `amount_abs` with severe OOD scale, degenerate constant `has_dst_account = 1`, and `account_id`-scoped histories).
   - **Verified SHAP-Weighted Coverage**: **`6.05%`** (`0.060544`) — **`93.95%` of learned model SHAP signal is missing or semantically incompatible.**
   - **LightGBM Split-Gain-Weighted Coverage**: **`6.91%`** (`0.069059`) — **`93.09%` of booster split gain is missing or semantically incompatible.**
   - **Mandatory Features Missing (`6 / 8` FAIL Gate C)**: `mcc_group` (`51.39%` SHAP — #1 feature; 100% of SynSEPA fraud lies in unmapped `transfer`/`supplier` categories), `amount_signed` (`10.79%` SHAP / `25.39%` gain — #1 gain feature; SynSEPA has `0` negative values), `channel` (absent), `customer_age` (absent), `customer_credit_score` (absent), and `customer_annual_salary` (`3.47%` SHAP; absent).
   - **Non-Nullable Training Features Missing (`11` features with `0.00%` training NaN FAIL Gate E)**: the 6 mandatory features above plus `customer_tenure_years` (`16.60%` SHAP — #2 feature), `src_account_age_days` (`1.48%` SHAP), `src_account_type` (`0.90%` SHAP), `is_negative_amount` (`0.72%` SHAP), and `has_session` (`0.00%`). In addition, `cust_prior_online_rate` (`6.49%` SHAP — #4 feature) has no defensible multi-channel equivalent.
2. **Secondary Comparison (`APP_B_v1`, 39 frozen features, 4 trees)** was audited separately without unsafe inference or silent parent substitution. Although `APP_B_v1` shares the APP social-engineering target concept and achieves higher gain-weighted coverage (`60.35%`, driven by `beneficiary_transaction_count` `50.48%` + `amount` `9.86%`), it **also FAILS SAFARI's 7 gates**: unweighted sufficiency is **`21 / 39` (`53.85%` < `80%`)**, **`2 / 3` mandatory features are missing** (`type`, `cop_result`), and **both Gate E/G critical balance features (`balance_change_ratio` [`39.37%` gain] and `transfer_percentage_of_balance` [`0.26%` gain, 18 splits]) plus all CoP/call/SMS/demographic/risk-score features are completely absent**.
3. **Zero standalone baseline models were trained, zero unsafe inferences were run, zero FL rounds were executed, and zero existing artifacts or frontend files were modified.**

---

## 1. SynSEPA Dataset Integrity & Attribution

- **Dataset Repository**: `EpiphanyTech/SynSEPA` ([https://huggingface.co/datasets/EpiphanyTech/SynSEPA](https://huggingface.co/datasets/EpiphanyTech/SynSEPA))
- **Upstream Source Code**: [https://github.com/epiphanytech/SynSEPA](https://github.com/epiphanytech/SynSEPA)
- **License & Attribution**: `CC BY 4.0` (SEPAGen research project, EpiphanyTech, calibrated against EBA-ECB 2025 & EPC 2025 APP fraud statistics)
- **Pinned HuggingFace Commit Revision SHA**: `bf1496693743159874b53e051c657b3e5dd20393`
- **Isolated Storage Path**: [`datasets/external/synsepa/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/datasets/external/synsepa/)

### Verified File Checksums

| Relative Path | Size (Bytes) | SHA-256 |
|---|---:|---|
| `data/synsep_full_dataset.csv` | 312,511,786 | `ebf1a76e105ec869da276708fef916cc50080c7f956be191ba782dfd93cd5ff5` |
| `data/accounts.csv` | 4,077,207 | `b646082086f2a10f7371e87e8c94215d88bc180318b1999691c6454e1bbbca0d` |
| `README.md` | 17,210 | `d614ad95f49c03c4e8dd737cd689143626b2c76e6cb859cd8312504a8aa5b144` |
| `.gitattributes` | 2,569 | `3b0e109c2fe36d63edbf395825d7fbf3e0dbcce43868618372ab278f237e45db` |

### Audited Dataset Properties

- **Transactions (`data/synsep_full_dataset.csv`)**: `1,839,560` rows × `18` columns (`transaction_id`, `account_id`, `persona`, `timestamp`, `sender_iban`, `beneficiary_iban`, `beneficiary_country`, `country_type`, `amount`, `remittance_category`, `remittance_text`, `hour_of_day`, `day_of_week`, `is_weekend`, `time_since_last_txn`, `is_new_beneficiary`, `is_fraud`, `fraud_type`).
- **Accounts (`data/accounts.csv`)**: `10,000` accounts × `13` columns (`account_id`, `persona`, `description`, `home_country`, `sender_iban`, `txn_per_month_min`, `txn_per_month_max`, `typical_amount`, `foreign_txn_prob`, `weekend_factor`, `fraud_target_types`, `known_beneficiaries`, `known_beneficiary_count`).
- **Temporal Span**: `2024-01-01 08:00:19` through `2024-12-31 23:58:34` (retrospective 2024 timeline; earlier than AgentDS 2025).
- **Targets (strictly excluded from input features)**:
  - `is_fraud = 1`: `7,112` rows (`0.3866%`); `is_fraud = 0`: `1,832,448` rows (`99.6134%`).
  - `fraud_type`: `none` (`1,832,448`), `romance` (`4,232`), `impersonation` (`1,440`), `invoice` (`900`), `ceo` (`540`).
- **Missingness**: `0` nulls in all columns except `time_since_last_txn` (`10,000` nulls = exact 1 cold-start transaction per account).
- **Amount Distribution**: `0` negative or zero amounts; strictly positive EUR `[€9.42, €57,168.94]`, overall median `€347.58`, p99 `€37,737.04`; fraud median `€720.63`, p75 `€12,310.50`, max `€57,168.94`.

---

## 2. Exact Existing Parent Model Selected (and Phase 5 References)

- **Selected Parent Model**: `AGENTDS_TXN_FRAUD_v1` (`AGENTDS_TXN_FRAUD_v1.0.0`)
  - **Artifact**: [`models/research/agentds/AGENTDS_TXN_FRAUD_v1/model.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/AGENTDS_TXN_FRAUD_v1/model.txt)
  - **SHA-256**: `a1f478e08aa0002f25759822b494cc36fcc3b14db09a2c8897505522518d6f51`
  - **Architecture**: LightGBM binary classifier, `68` trees, `806` leaves, `26` frozen input features (`agentds_txn_fraud_v1`), `8` mandatory features, `7` naturally nullable historical features.
  - **Existing FL Method**: `FIXED_TOPOLOGY_SUFFICIENT_STATS_LEAF_REFIT_v1`.
  - **Original Task**: AgentDS general synthetic retail-banking transaction fraud (`FraudLabel`), NOT APP social-engineering scam fraud.
- **Phase 5 FL Reference Candidates Audited (Not Substituted)**:
  - `AGENTDS_TXN_FRAUD_FL_FRAUD_W18_R05` (`SHA-256`: `e085bae4cebe05777941e77dabba2db0534922e6292cd6579870831157b5e147`) and `AGENTDS_TXN_FRAUD_FL_FRAUD_W19_R06` (`SHA-256`: `db395e169d44fe87a9eb99d6fe6c55959deadf85e9f3930bd9ef9a7c1d5ced60`).
  - Both share the **100% identical frozen 26-feature schema** (`feature_schema_sha256 = 2d4e7f531f6e...`) and **identical fixed tree topology** (`topology_fingerprint = 47f06e22463b4e0f0c5bd261611ba4141875ec3ff5fa040ec42624a2c503fdce`), so neither resolves the feature-contract incompatibility.

---

## 3. Feature Compatibility Audit — 26-Feature `AGENTDS_TXN_FRAUD_v1` Contract

### Summary Metrics

| Compatibility Metric | Observed Value | SAFARI Policy Requirement | Gate Status |
|---|---:|---:|---|
| Constructible Features (Honest, incl. OOD & entity-caveated) | `14 / 26` (`53.85%`) | `>= 80.0%` (`>= 21 / 26`) | **FAIL (Gate E)** |
| Verified Validation-SHAP-Weighted Coverage | `6.05%` (`0.060544`) | Dominant model drivers required | **CRITICAL FAILURE (`93.95%` missing)** |
| LightGBM Split-Gain-Weighted Coverage | `6.91%` (`0.069059`) | Dominant split drivers required | **CRITICAL FAILURE (`93.09%` missing)** |
| Mandatory Features Missing / Incompatible | `6 / 8` | `0 / 8` missing | **FAIL (Gate C)** |
| Non-Nullable (`0%` Training NaN) Features Missing | `11 / 19` | `0` missing non-nullable | **FAIL (Gate E)** |
| Live `IntelligentModelRouter.route()` on 5 Real SynSEPA Events | `0 / 5` eligible | All 7 Gates (A–G) PASS | **FAIL (Gates C, E, G; Gate B fails if raw categories forced)** |

### Complete 26-Feature Compatibility Matrix

| # | `AGENTDS_TXN_FRAUD_v1` Feature | Mand? | Train NaN% | SHAP% | Gain% | Splits | Compatibility Class | SynSEPA Mapping / Failure Reason |
|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `mcc_group` | **YES** | 0.00% | **51.39%** | **24.79%** | 55 | **NO DEFENSIBLE EQUIVALENT** | Expects `{Groceries, Online Retail, Other, Restaurants, Salary/Benefit, Utilities}`. **100.0% of SynSEPA fraud (`7,112/7,112`) occurs in `remittance_category` = `transfer` (`6,212`) or `supplier` (`900`)**, neither in vocabulary! |
| 2 | `customer_tenure_years` | No | 0.00% | **16.60%** | **12.35%** | 45 | **NO DEFENSIBLE EQUIVALENT** | Absent from SynSEPA (`0%` NaN in training; #2 SHAP driver). |
| 3 | `amount_signed` | **YES** | 0.00% | **10.79%** | **25.39%** | 118 | **NO DEFENSIBLE EQUIVALENT** | AgentDS sign encodes channel (`-$350..-7` = online; `+$5..+373` = ATM/branch). SynSEPA `amount` is **100% strictly positive EUR** (`0` negative rows, up to `€57,169`). |
| 4 | `cust_prior_online_rate` | No | 0.75% | **6.49%** | **12.08%** | 55 | **NO DEFENSIBLE EQUIVALENT** | Requires multi-channel `{ATM, branch, online}` history; SynSEPA has no `channel` column. |
| 5 | `customer_annual_salary` | **YES** | 0.00% | **3.47%** | **6.63%** | 79 | **NO DEFENSIBLE EQUIVALENT** | Absent (`persona`/`typical_amount` must not be fabricated into salary). |
| 6 | `cust_prior_tx_count` | No | 0.00% | 2.34% | 1.33% | 25 | Historically Derivable *(entity caveat)* | Strictly past count per `account_id` (not multi-account `CustomerID`). |
| 7 | `src_account_age_days` | No | 0.00% | 1.48% | 1.55% | 19 | **NO DEFENSIBLE EQUIVALENT** | No account `OpenDate` in `accounts.csv` (`0%` NaN in training). |
| 8 | `customer_credit_score` | **YES** | 0.00% | 1.15% | **6.34%** | 96 | **NO DEFENSIBLE EQUIVALENT** | Completely absent from SynSEPA (`96` splits, `0%` NaN in training). |
| 9 | `src_account_type` | No | 0.00% | 0.90% | 0.83% | 14 | **NO DEFENSIBLE EQUIVALENT** | Expects `{checking, credit_card, savings}`; SynSEPA `persona` (`employee`/`student`/`retiree`/`business`) is not product type. |
| 10 | `cust_amt_ratio_to_prior_mean` | No | 0.75% | 0.83% | 0.71% | 26 | Historically Derivable *(entity caveat)* | Scale-invariant `amount / prior_mean` per `account_id` (naturally NaN on first tx). |
| 11 | `customer_age` | **YES** | 0.00% | 0.82% | 1.27% | 31 | **NO DEFENSIBLE EQUIVALENT** | Completely absent (`persona` must not be fabricated into age). |
| 12 | `is_negative_amount` | No | 0.00% | 0.72% | 1.43% | 19 | **NO DEFENSIBLE EQUIVALENT** | Encodes AgentDS online-debit sign convention (`0` negative rows in SynSEPA). |
| 13 | `cust_prior_amt_std` | No | 1.46% | 0.67% | 1.59% | 49 | Historically Derivable *(OOD + entity)* | Past std of EUR `amount` per `account_id` (severe EUR/USD scale shift). |
| 14 | `cust_sec_since_prev_tx` | No | 0.75% | 0.65% | 1.05% | 36 | Exact / Historically Derivable | `time_since_last_txn` per `account_id` (naturally NaN on first tx). |
| 15 | `amount_abs` | **YES** | 0.00% | 0.61% | 0.94% | 21 | Valid Transform *(severe OOD)* | `abs(amount)` exists, but `47.53%` of all rows and `61.46%` of fraud rows exceed AgentDS training max `$372.80` (up to `€57,169`). |
| 16 | `cust_prior_amt_mean` | No | 0.75% | 0.49% | 0.82% | 29 | Historically Derivable *(OOD + entity)* | Past mean of EUR `amount` per `account_id` (severe OOD vs AgentDS `[9.92, 214.7]`). |
| 17 | `tx_hour` | **YES** | 0.00% | 0.32% | 0.24% | 12 | Exact Equivalent | `hour_of_day` (`0..23`). |
| 18 | `channel` | **YES** | 0.00% | 0.13% | 0.44% | 2 | **NO DEFENSIBLE EQUIVALENT** | Expects `{ATM, branch, online}`; SynSEPA has no `channel` column. |
| 19 | `cust_velocity_24h` | No | 0.00% | 0.10% | 0.12% | 3 | Historically Derivable *(entity caveat)* | Strictly past 24h count per `account_id`. |
| 20 | `ben_prior_rx_count` | No | 95.24% | 0.02% | 0.08% | 2 | Historically Derivable | Strictly past incoming count to `beneficiary_iban`. |
| 21 | `cust_velocity_1h` | No | 0.00% | 0.01% | 0.02% | 1 | Historically Derivable *(entity caveat)* | Strictly past 1h count per `account_id`. |
| 22 | `tx_dayofweek` | No | 0.00% | 0.002% | 0.003% | 1 | Exact Equivalent | `day_of_week` (`0..6`, Mon=0). |
| 23 | `has_dst_account` | No | 0.00% | 0.00% | 0.00% | 0 | Valid Transform *(degenerate)* | Constant `1` on 100% of SEPA transfers vs `4.78%` in AgentDS (0 splits). |
| 24 | `has_session` | No | 0.00% | 0.00% | 0.00% | 0 | **NO DEFENSIBLE EQUIVALENT** | No login session ID in SynSEPA (non-nullable in schema, 0 splits). |
| 25 | `is_weekend` | No | 0.00% | 0.00% | 0.00% | 0 | Exact Equivalent | `is_weekend` (`0/1`). |
| 26 | `is_first_time_dst` | No | 95.24% | 0.00% | 0.00% | 0 | Historically Derivable | Recomputable strictly past-only from `(account_id, beneficiary_iban)` (`0` splits; built-in `is_new_beneficiary` is static-list leakage — see Section 13). |

### Live SAFARI 7-Gate Verification (`IntelligentModelRouter.route()`)

Evaluated on 5 real representative SynSEPA events (`none`, `romance`, `impersonation`, `invoice`, `ceo`) with strictly honest features (zero fabrication):
- **Honest events (missing columns withheld)**: `Gate A = PASS`, `Gate B = PASS`, **`Gate C = FAIL`** (`6/8` mandatory missing), `Gate D = PASS`, **`Gate E = FAIL`** (`53.85% < 80%` and `11` non-nullable features missing), `Gate F = PASS`, **`Gate G = FAIL`** $\Rightarrow$ `inference_eligible = false`, `inference_authorized = false` on **5 / 5** events.
- **Forced raw categoricals (`mcc_group="transfer"`, `channel="SEPA_INSTANT"`, `src_account_type="business"`)**: **`Gate B = FAIL`** (semantic out-of-vocabulary mismatch), verified in [`tests/test_synsepa_compatibility_gate.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_synsepa_compatibility_gate.py).

---

## 4. Separate 39-Feature `APP_B_v1` Compatibility Comparison

Audited read-only directly against [`models/app/baseline/APP_B_v1/model.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt) (`39` features, `4` trees, SHA-256 `7c822b8abeb4db717cd49698e71c0fdf1f7d48cabd28f3868448cdbd8053aa07`) without executing unsafe inference or substituting the parent model:

| Metric | `AGENTDS_TXN_FRAUD_v1` (26F) | `APP_B_v1` (39F) | Comparison Finding |
|---|---:|---:|---|
| Target Semantic Alignment with SynSEPA | General retail fraud (`FraudLabel`) ≠ APP scam | APP social-engineering scam = APP target | `APP_B_v1` is closer in target concept |
| Constructible Honest Features ($S_m$) | `14 / 26` (`53.85%`) | `21 / 39` (`53.85%`) | **Both fail `< 80.0%` Gate E threshold** |
| Split-Gain-Weighted Coverage | `6.91%` (`0.0691`) | `60.35%` (`0.6035`, led by `beneficiary_transaction_count` `50.48%` + `amount` `9.86%`) | `APP_B_v1` has higher gain coverage, but still loses `39.65%` critical gain |
| Mandatory Features Missing (Gate C) | `6 / 8` (`amount_signed`, `channel`, `mcc_group`, `customer_age`, `customer_credit_score`, `customer_annual_salary`) | `2 / 3` (`type`, `cop_result`) | **Both fail Gate C** |
| Critical Non-Nullable / Balance Blockers (Gate E/G) | `11` non-nullable features (`0%` train NaN) | `balance_change_ratio` (`39.37%` gain!), `transfer_percentage_of_balance` (`0.26%` gain, `18` splits), plus `14` CoP/call/SMS/demographic/risk features | **Both fail Gate E & Gate G** (invoking `serving/predictor.py` would silently fill missing APP inputs with hardcoded defaults) |
| Live SAFARI 7-Gate Verdict | **BLOCKED (Gates C, E, G FAIL)** | **BLOCKED (Gates C, E, G FAIL)** | **Neither existing model is compatible with SynSEPA** |

---

## 5. Can Genuine Inference Execute Without Invalid Feature Substitution?

**No.** Under SAFARI's existing 7 inference-eligibility gates and frozen feature contracts, **neither `AGENTDS_TXN_FRAUD_v1` nor `APP_B_v1` can execute genuine inference on SynSEPA without invalid feature substitution or bypassing mandatory safety gates.**

Forcing `NaN` or guessed constants (`channel="online"`, `mcc_group="Other"`, synthetic age/salary/credit score/tenure) into `AGENTDS_TXN_FRAUD_v1` would leave **`93.95%` of the booster's SHAP importance blind or corrupted**. In a fixed-topology leaf-refit FL algorithm (`FIXED_TOPOLOGY_SUFFICIENT_STATS_LEAF_REFIT_v1`), all tree splits on `mcc_group` (`55` splits), `amount_signed` (`118` splits), `customer_credit_score` (`96` splits), `customer_annual_salary` (`79` splits), `cust_prior_online_rate` (`55` splits), `customer_tenure_years` (`45` splits), and `customer_age` (`31` splits) — representing **`479` of the booster's `681` total tree splits (`70.3%`)** — would route 100% of SynSEPA rows down static default/missing directions rather than learning meaningful APP-fraud partitions.

---

## 6–12. Zero-Shot Evaluation, Three-Bank Replay, FL Rounds, Parameter Updates, Performance, Typologies & FP/FN Changes

Because the **Mandatory Decision Gate (`EXISTING_MODEL_FEATURE_CONTRACT_INCOMPATIBLE`)** triggered in Section 3:
- **6. Zero-shot performance before FL**: **NOT EXECUTED** (halted before unsafe inference; `unsafe_inference_executed = false`).
- **7. Three-bank feedback distribution**: **NOT REPLAYED** (zero SynSEPA feedback databases created; AgentDS databases untouched). For reference only, SynSEPA contains `10,000` accounts (`5,054` employee, `1,972` student, `1,519` retiree, `1,455` business) and `1,839,560` transactions (`7,112` fraud positives).
- **8. Actual FL rounds executed**: **`0` rounds executed** (`federated_training_executed = false`).
- **9. Real parameter-update evidence**: **None / N/A** — zero candidate models created, zero tree leaves modified, zero standalone baselines trained (`new_baseline_trained = false`).
- **10. Parent-versus-adapted performance**: **N/A** (blocked at mandatory decision gate; zero catastrophic-forgetting exposure incurred on AgentDS).
- **11. APP fraud detection by typology**: **N/A (no unsafe inference executed)**. Audited typology inventory in SynSEPA:
  - `romance`: `4,232` transactions (100% in `remittance_category = transfer`)
  - `impersonation`: `1,440` transactions (100% in `remittance_category = transfer`)
  - `invoice`: `900` transactions (100% in `remittance_category = supplier`)
  - `ceo`: `540` transactions (100% in `remittance_category = transfer`)
- **12. False-positive and false-negative changes**: **N/A** (zero inference or model updates executed).

---

## 13. Out-of-Distribution & Synthetic-Data Limitations Discovered in SynSEPA

Even beyond schema incompatibility, our empirical audit of `EpiphanyTech/SynSEPA` and its upstream generator ([`step3_inject_fraud.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/datasets/external/synsepa/source_repo_audit/code/generate/step3_inject_fraud.py)) uncovered **five critical scientific limitations** that must be documented before any future SynSEPA research:

1. **Severe December 2024 Synthetic Injection Artifact (Complete Temporal Disjointness of Typologies)**:
   - Because `step3_inject_fraud.py:get_last_timestamp()` anchors injected single-event scams to each account's final transaction (`account_txns[-1]["timestamp"]`), **100.0% of all `ceo` (`540/540`), `impersonation` (`1,440/1,440`), and `invoice` (`900/900`) fraud rows occur exclusively in December 2024**, while **100.0% of all `romance` (`4,232/4,232`) fraud rows occur in January–November 2024 (`0` in December 2024)**!
   - Consequently, any naive chronological train/validation/test split (e.g., training on Jan–Oct, testing on Dec) has **zero typology overlap** between training (`romance` only) and test (`ceo`, `impersonation`, `invoice` only).
2. **Static-Generator Leakage in Built-In `is_new_beneficiary` Column**:
   - Auditing `300` sampled accounts (`55,162` rows) proved a **100.0% exact match** between SynSEPA's built-in `is_new_beneficiary` flag and membership in the static generator column `accounts.csv:known_beneficiaries` (`44,047` known $\to 0$, `11,115` unknown $\to 1$, `0` discrepancies) rather than strictly causal past-only transaction history. Any legitimate future feature pipeline must ignore SynSEPA's precomputed flag and recompute payee familiarity strictly from `t_prev < t_curr`.
3. **153x Currency & Magnitude OOD Shift vs. AgentDS**:
   - AgentDS `baseline_train` spans `$5.22–$372.80` USD (`p50 = $50.00`), whereas SynSEPA spans `€9.42–€57,168.94` EUR (`p50 = €347.58`, fraud `p50 = €720.63`, `p75 = €12,310.50`). **`47.53%` of all SynSEPA rows and `61.46%` of all SynSEPA fraud rows exceed AgentDS's entire training maximum.**
4. **Entity-Granularity & Chronology Mismatch**:
   - SynSEPA tracks individual SEPA `account_id` / `sender_iban` entities (no multi-account `CustomerID` mapping) and covers calendar year **2024** (predating AgentDS's 2025 timeline, so any transfer experiment would be strictly retrospective).
5. **Deterministic Target-Category Concentration**:
   - `100.0%` of SynSEPA fraud occurs inside just two `remittance_category` values (`transfer`: `6,212`; `supplier`: `900`), and `0` fraud occurs in the other 7 categories (`grocery`, `shopping`, `utility`, `rent`, `other`, `subscription`, `salary`), reflecting synthetic rule-based injection rather than natural EU bank variance.

---

## 14. Model Artifact, Registry & Data Preservation Audit

Verified bit-for-bit via SHA-256 after audit completion — **zero original models, registries, AgentDS FL candidates, feedback stores, privacy ledgers, or protected test partitions were modified**:

| Artifact | Verified SHA-256 | Status |
|---|---|---|
| [`models/research/agentds/AGENTDS_TXN_FRAUD_v1/model.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/AGENTDS_TXN_FRAUD_v1/model.txt) | `a1f478e08aa0002f25759822b494cc36fcc3b14db09a2c8897505522518d6f51` | UNCHANGED |
| [`models/research/agentds/AGENTDS_CREDIT_DEFAULT_v1/model.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/AGENTDS_CREDIT_DEFAULT_v1/model.txt) | `932a04a0eef3bab816d7ebdc805a0b2dea7dd95b13559faa2f0b959570271e47` | UNCHANGED |
| [`models/app/baseline/APP_B_v1/model.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt) | `7c822b8abeb4db717cd49698e71c0fdf1f7d48cabd28f3868448cdbd8053aa07` | UNCHANGED |
| [`models/app/federated/APP_FL_v1/model.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/federated/APP_FL_v1/model.txt) | `67e1c9f7e87b51b42d3283519be43a25d1675a08dc2ea59e52cb1d4ff70459db` | UNCHANGED |
| [`serving/npa_model/NPA_REF_LGBM_50.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/npa_model/NPA_REF_LGBM_50.txt) | `629801708f451c677c0d24daf1c33be2d515feb7520772f790777577ec7b82b0` | UNCHANGED |
| [`models/research/agentds/fl_runs/FRAUD_W18_R05/candidate_model.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/fl_runs/FRAUD_W18_R05/candidate_model.txt) | `e085bae4cebe05777941e77dabba2db0534922e6292cd6579870831157b5e147` | UNCHANGED |
| [`models/research/agentds/fl_runs/FRAUD_W19_R06/candidate_model.txt`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/fl_runs/FRAUD_W19_R06/candidate_model.txt) | `db395e169d44fe87a9eb99d6fe6c55959deadf85e9f3930bd9ef9a7c1d5ced60` | UNCHANGED |

- [`models/research/agentds/registry.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/registry.json), [`serving/research_data/agentds/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/research_data/agentds/), [`serving/research_data/agentds_phase5/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/research_data/agentds_phase5/), privacy ledgers, and protected AgentDS Weeks 23–27 test splits remain 100% untouched.

---

## 15. Regression Test Results (`89 / 89` PASS)

Executed via `.\venv\Scripts\python.exe -m unittest ... -v` (`Ran 89 tests in 86.967s — OK`):

| Test Suite | Tests | Result |
|---|---:|---|
| [`tests/test_synsepa_compatibility_gate.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_synsepa_compatibility_gate.py) *(new)* | 3 | **PASS** |
| [`tests/test_phase5_weekly_fl.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase5_weekly_fl.py) | 3 | **PASS** |
| [`tests/test_phase4_bank_simulation.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase4_bank_simulation.py) | 3 | **PASS** |
| [`tests/test_phase3_agentds_inference.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase3_agentds_inference.py) | 6 | **PASS** |
| [`tests/test_phase2_bidirectional_routing.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase2_bidirectional_routing.py) | 11 | **PASS** |
| [`tests/test_r1_agentds_routing.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_r1_agentds_routing.py) | 12 | **PASS** |
| [`tests/test_d1_soc_mvp.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_d1_soc_mvp.py) | 9 | **PASS** |
| [`tests/test_stage4_serving_integration.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_stage4_serving_integration.py) | 28 | **PASS** |
| [`tests/npa/test_s1_npa_serving_integration.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/npa/test_s1_npa_serving_integration.py) | 14 | **PASS** |
| **Total** | **89** | **89 / 89 PASS (0 Failures)** |

---

## 16. Confirmation of Zero Frontend & Out-of-Scope Changes

- Zero files under `frontend/`, `serving/soc/`, `serving/soc_data/`, `models/app/`, `serving/npa_model/`, `app_fl/`, `npa_fl/`, `models/research/agentds/`, or `serving/research_data/agentds*` were modified.
- No SOC dashboard work, no ATO/Mule work, and no new standalone model training were performed.

---

### Final Verdict

`EXISTING_MODEL_FEATURE_CONTRACT_INCOMPATIBLE`

`SYNSEPA EXISTING-MODEL FL BLOCKED — EXISTING FEATURE CONTRACT INCOMPATIBLE`
