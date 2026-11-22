# SAFARI — Phase R2.1: Feature Dependency Reconstruction & Post-Engineering Model Compatibility Audit

**Verdict:** `SAFARI R2.1 COMPLETE — AGENTDS-NATIVE MODEL ADAPTATION REQUIRED`  
**Audit Mode:** Strictly read-only with respect to all application code, frontend, serving APIs, model artifacts, registries, Stage R1 reports, and source datasets. Zero model training, zero model promotion, zero protected NPA inference, zero Home Credit applicant-data reads, and zero frontend modifications.

---

## 1. Verified Current Model & Artifact State (Read-Only Check)

### APP (`models/app/registry_index.json`, `models/app/baseline/APP_B_v1/model.txt`)
- **Deployed inference version:** `APP_B_v1` (verified unchanged).
- **Registered `active_fl_version`:** `APP_FL_v1` (10 trees, 204 splits, 25/39 features used; previously verified failing promotion threshold check).
- **Later DP-FL candidates:** `APP_FL_v11` and `APP_FL_v12` (verified present; share the **exact 4-tree / 120-split / 24-active-feature topology** of `APP_B_v1`, with 15 features having 0 splits).
- **Input contract:** 39 features (`serving/model/feature_schema.json`, `serving/predictor.py`), trained on PaySim + synthetic APP features with **0 missing values** (`dataset_paysim/preprocessing.py`, `dataset_paysim/reports/preprocessing_report.md`).
- **Target definition (`dataset_paysim/labeling.py:18-49`):** `app_fraud_label = (isFraud == 1) | (composite_synthetic_risk_score >= 0.80)`, where `composite_synthetic_risk_score` is explicitly weighted across `cop_result=="FAIL"` (0.30), `cop_override` (0.25), `call_before_transaction` (0.15), `first_time_payee` (0.15), `transfer_percentage_of_balance > 0.8` (0.10), and `sms_before_transaction` (0.05).

### NPA (`serving/npa_model/NPA_REF_LGBM_50.txt`, `serving/npa_model/reference_preprocessor.json`, `npa_fl/common/data.py`)
- **Reference model:** `NPA_REF_LGBM_50` (`NON_PRIVATE_REFERENCE`, `calibrated=false`, **50 trees, 1,198 splits, all 35/35 features active**).
- **Loan scope verified in source code (`npa_fl/common/data.py:361`, `scratch/npa_phase_b/scripts/build_clean_dataset.py:29`):** Trained **exclusively on Cash installment loans** (`NAME_CONTRACT_TYPE == "Cash loans"`); **all Revolving loans were explicitly dropped before training**.
- **Training missingness (`npa_fl/common/feature_contract.py:59`):** `ReferencePreprocessor` imputes all missing numerics to Home Credit reference medians and categoricals to modes before fitting; `validate_feature_matrix` asserts **0 NaNs** during training.
- **Governance status:** Home Credit dataset reuse authorization remains unresolved; **zero NPA inference was executed** in this audit.

---

## 2. Reconstructed Feature-Engineering Pipelines & Dependency Graphs

Complete machine-readable dependency graphs tracing `Raw field(s) -> Transformation -> Model input` across 100% of features (**0 `UNVERIFIED` features**) are saved in:
- **`APP_FEATURE_DEPENDENCIES`:** [app_feature_dependency_graph.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/app_feature_dependency_graph.json) & [app_post_engineering_compatibility.csv](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/app_post_engineering_compatibility.csv)
- **`NPA_FEATURE_DEPENDENCIES`:** [npa_feature_dependency_graph.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/npa_feature_dependency_graph.json) & [npa_post_engineering_compatibility.csv](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/npa_post_engineering_compatibility.csv)

### 2.1 APP 39-Feature Lineage Findings (Verified Code Behavior)
Tracing `dataset_paysim/preprocessing.py`, `dataset_paysim/feature_engineering.py`, `dataset_paysim/synthetic_app_features.py`, and `serving/predictor.py` reveals four critical architectural facts:
1. **Only 15 features (non-transfer) or 23 features (transfer-like with `DstAccount`) can be legitimately reconstructed from AgentDS**, even after tracing every PaySim expanding-window and rolling-velocity formula (`add_time_features`, `add_customer_behavior_features`, `add_beneficiary_behavior_features`, `add_rolling_velocities`).
2. **Exact source-code nuances uncovered:**
   - `is_new_beneficiary` (`dataset_paysim/feature_engineering.py:117`) is a **global** beneficiary check (`beneficiary_transaction_count == 0`), distinct from customer-specific `beneficiary_known` / `first_time_payee`.
   - `round_amount_flag` exhibits **training-serving skew**: training (`feature_engineering.py:145`) tests multiples of **100** (`amount % 100 < 0.01`), whereas serving (`serving/predictor.py:478`) tests `amount >= 1000 and amount % 1000 == 0`. On AgentDS (`$5.22–$389.72` continuous floats), the serving rule fires **0 / 152,315** times and the training rule fires only **9 / 152,315 (0.006%)** times.
   - `balance_change_ratio = (oldbalanceOrg - newbalanceOrig) / (amount + 1e-5)` and `transfer_percentage_of_balance = amount / (oldbalanceOrg + 1e-5)` require point-in-time pre-/post-transaction balances. AgentDS `accounts_all.Balance` is a single undated static snapshot (`LEAKAGE_RISK`).
   - All 14 synthetic APP scam/behavioral columns (`cop_result`, `cop_override`, `call_before_transaction`, `sms_before_transaction`, `beneficiary_risk_score`, `victim_previous_fraud_count`, `victim_risk_score`, `employment_status`, `salary_band`, etc.) were synthetically generated in `synthetic_app_features.py` conditioned on `isFraud`/`scam_type`/`amount` and have **no valid equivalents** in AgentDS.
3. **15 of the 39 APP features have ZERO splits in `APP_B_v1` (and `APP_FL_v11`/`v12`):** Seven of the 15 reconstructible non-transfer features (`is_weekend`, `customer_transaction_count`, `customer_std_transaction`, `customer_max_transaction`, `customer_amount_zscore`, `transaction_velocity_1h`, `transaction_velocity_24h`) contribute **0 splits / 0% gain** in the frozen 4-tree booster!
4. **Online `DstAccount` vs PaySim `type="TRANSFER"`:** On the 7,278 / 152,315 (4.78%) AgentDS training rows with non-null `DstAccount`, linked `device_sessions_all.json` sessions do include `"transfer"` actions, but those same rows carry merchant `MCC_Group` values (`Groceries`, `Restaurants`, `Utilities`, etc.) and shared multi-transaction sessions also include `"payment"` and `{"benefits_application": "unemployment_benefits"}`. Under strict semantics `type` is `SEMANTICALLY_INCOMPATIBLE` (`23/39 = 58.97%`); even under a generous upper bound mapping `DstAccount != null -> "TRANSFER"`, post-engineering coverage reaches only **`24/39 = 61.54%`**.

### 2.2 NPA 35-Feature Lineage Findings (Verified Code Behavior)
Tracing `npa_fl/common/data.py:349-400`, `scratch/npa_phase_b/scripts/build_clean_dataset.py`, and `serving/npa_adapter.py:594-694` confirms:
1. **Product-domain contradiction verified in code:** `NPA_REF_LGBM_50` explicitly dropped all revolving credit products (`df_app[df_app["NAME_CONTRACT_TYPE"] == "Cash loans"]`) and models installment cash-loan origination using 24 `application_train` fields + 11 `bureau` trade-line aggregates. Conversely, AgentDS `customer_panel_train.csv` models **weekly revolving credit-card behavior** (`Utilisation`, `PaymentRatio`, `HardInquiries`), where only **208 / 500 (41.6%)** training customers even hold a credit card (`Utilisation > 0`) and **0 customers** have installment cash loans.
2. **Post-engineering reconstruction yields zero additional NPA features beyond Stage R1:** Every derived Home Credit feature (`LOAN_TO_INCOME_RATIO`, `EMI_TO_INCOME_RATIO`, `CREDIT_TO_GOODS_RATIO`, `EMPLOYMENT_YEARS`, `REGISTRATION_YEARS`, `PHONE_CHANGE_YEARS`, and all 11 `BUREAU_*` aggregations) depends on raw loan-origination or multi-lender bureau tables that **do not exist** in AgentDS.
3. **Only 2 / 35 features (`AGE_YEARS`, `AMT_INCOME_TOTAL`)** are validly constructible (`5.71%`), with a documented USD vs Home Credit currency-unit shift on `AMT_INCOME_TOTAL`.

---

## 3. Recalculated Post-Engineering AgentDS Compatibility (Section 6)

Bounded empirical derivation checks were run strictly on **AgentDS training-side tables only** (`transactions_train.csv`, `customer_panel_train.csv`; 100 non-transfer transactions, 100 transfer-like transactions with `DstAccount`, 100 credit-risk observations; held-out test tables untouched; scratch trace written to an isolated temporary directory).

| Event Type | Model | Direct Coverage | Post-Engineering Coverage | Mandatory Satisfied | Genuinely Missing | Semantically Incompatible | Requires History | Leakage Risk | Unverified |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Payment Transaction** (non-transfer, 95.22% of txns) | **APP** | **2/39 (5.13%)** | **15/39 (38.46%)** | **1/5 (20.0%)** | 16 (41.0%) | 5 (12.8%) | 9 (23.1%) | 3 (7.7%) | 0 |
| **Transfer-like Transaction** (`DstAccount != null`, 4.78%) | **APP** (strict) | **2/39 (5.13%)** | **23/39 (58.97%)** | **1/5 (20.0%)** | 8 (20.5%) | 5 (12.8%) | 16 (41.0%) | 3 (7.7%) | 0 |
| *Transfer-like upper bound* *(if `DstAccount != null -> TRANSFER`)* | *APP (generous)* | *2/39 (5.13%)* | *24/39 (61.54%)* | *2/5 (40.0%)* | *8 (20.5%)* | *4 (10.3%)* | *16 (41.0%)* | *3 (7.7%)* | *0* |
| **Credit-Risk Observation** (`customer_panel_train`) | **NPA** | **2/35 (5.71%)** | **2/35 (5.71%)** | **2/5 (40.0%)** | 28 (80.0%) | 5 (14.3%) | 0 (0.0%) | 0 (0.0%) | 0 |
| **Composite Customer Context** (linked payment + credit week) | **APP / NPA** | **5.13% / 5.71%** | **38.46% (58.97% xfer) / 5.71%** | **1/5 / 2/5** | 16 (8) / 28 | 5 / 5 | 9 (16) / 0 | 3 / 0 | 0 / 0 |

*(APP mandatory set in this post-engineering audit includes both Stage R1 schema/domain anchors `amount`, `type`, `cop_result` plus top booster-gain/SHAP balance-depletion signals `balance_change_ratio` and `transfer_percentage_of_balance` -> 5 total; even under the narrower Stage R1 3-feature mandatory set `[amount, type, cop_result]`, strict satisfaction is still only `1/3 = 33.3%`.)*

**Empirical bounded training-side confirmation:**
- Non-transfer payments (`n=100`): min/median/max = **`15 / 15.0 / 15`** of 39 (`38.46%`).
- Transfer-like payments (`n=100`): strict past-only min/median/max = **`22 / 23.0 / 23`** of 39 (`56.41%–58.97%`); with PaySim cold-start `fillna(0.0)` on first beneficiary receipt = **`23 / 23.0 / 23`** (`58.97%`).
- Credit-risk observations (`n=100`): min/median/max = **`2 / 2.0 / 2`** of 35 (`5.71%`).

---

## 4. Importance-Weighted Feature Coverage Audit (Section 7)

### Verified SHAP Global Importance: **`UNAVAILABLE`** (Both Models)
- **APP (`dataset_paysim/reports/metrics_report.md`):** Contains global mean `|SHAP|` for Model B (`APP_B_v1`), **but** `dataset_paysim/train_model.py:216` truncates output to **`.head(15)` (only 15 of 39 features)** and computed it on a **1,000-row test sample** rather than validation data. Hence complete normalized SHAP coverage across all 39 features is **`UNAVAILABLE`**. *(Informational observation: `#1 transfer_percentage_of_balance = 137.49`, `#2 round_amount_flag = 77.79`, and `#4 balance_change_ratio = 16.22` alone account for **74.51%** of Top-15 SHAP mass—all three impossible on AgentDS!)*
- **NPA (`scratch/npa_phase_b/results/feature_importance_comparison.csv`):** Zero SHAP artifacts exist for `NPA_REF_LGBM_50`. The existing CSV reports tree importances from **Phase B models** (`NPA_XGB_CLEAN_B_v1`, `NPA_LGBM_B_v1` trained on 194,762 rows), **not** the frozen serving reference `NPA_REF_LGBM_50` (38,952-row C2.1 reference pool), so it fails version alignment. No new SHAP computations were run on restricted NPA data.

### Informational Intrinsic Booster Gain / Split Importance (Exact Frozen Model Files, Normalized Within Each Model)
Reading tree structure directly from the exact frozen boosters (`models/app/baseline/APP_B_v1/model.txt` and `serving/npa_model/NPA_REF_LGBM_50.txt` — zero inference executed, strictly non-negative, 100% feature-name aligned, never compared cross-model):

| Model & Event Type | Unweighted Post-Eng Coverage | Booster Gain-Weighted Coverage (Informational) | Booster Split-Weighted Coverage (Informational) | Dominant Missing / Blocked Features |
| --- | :---: | :---: | :---: | --- |
| **APP (`APP_B_v1`)** — Payment (non-transfer) | 38.46% (15/39) | **9.87%** | **40.83%** (49/120 splits) | `beneficiary_transaction_count` (50.47% gain), `balance_change_ratio` (39.37% gain), `transfer_percentage_of_balance` (18 splits) |
| **APP (`APP_B_v1`)** — Transfer-like (`DstAccount != null`) | 58.97% (23/39) | **60.35%** | **50.83%** (61/120 splits) | `balance_change_ratio` (39.37% gain), `transfer_percentage_of_balance` (18 splits), `cop_override` (4 splits), `call_before_transaction` (6 splits), `victim_risk_score` (7 splits), `beneficiary_risk_score` (6 splits) |
| **NPA (`NPA_REF_LGBM_50`)** — Credit-Risk Obs. | 5.71% (2/35) | **6.55%** | **7.93%** (95/1198 splits) | `EXT_SOURCE_3` (24.89% gain), `EXT_SOURCE_2` (23.77% gain), `BUREAU_AVG_CREDIT` (5.35%), `CREDIT_TO_GOODS_RATIO` (4.68%), `CODE_GENDER` (3.36%), `EMPLOYMENT_YEARS` (3.11%) |

*Note: Intrinsic booster gain confirms that unweighted coverage actually **overstates** APP non-transfer readiness (`38.46%` unweighted vs only **`9.87%`** of actual booster split gain!).*

---

## 5. Analytical Comparison of Routing Policies A, B, and C (Section 8)

Full structured comparison saved in [routing_policy_comparison.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/routing_policy_comparison.json).

| Scenario | Policy A (`cov >= 0.80`) | Policy B (`cov >= 0.80 * max_rel`) | Policy C (Domain-Independent Eligibility + Intra-Domain Selection) |
| --- | --- | --- | --- |
| **AgentDS Payment (non-transfer)** (`APP=38.5%`) | Shortlist `[]` · Eligible `[]` · Safe abstention | **Shortlist `[APP]`** (`38.5% >= 30.8%` tautology!) · Eligible `[]` | Diagnostic `[APP]` (Requires Adaptation) · **Eligible `[]`** · Safe abstention |
| **AgentDS Transfer-like** (`APP=59.0%`) | Shortlist `[]` · Eligible `[]` · Safe abstention | **Shortlist `[APP]`** (`59.0% >= 47.2%` tautology!) · Eligible `[]` | Diagnostic `[APP]` (Requires Adaptation) · **Eligible `[]`** · Safe abstention |
| **AgentDS Credit-Risk** (`NPA=5.7%`) | Shortlist `[]` · Eligible `[]` · Safe abstention | **Shortlist `[NPA]`** (`5.7% >= 4.6%` **severe failure!**) · Eligible `[]` | Diagnostic `[NPA]` (Requires Adaptation) · **Eligible `[]`** · Safe abstention |
| **AgentDS Composite** (`APP=38.5%, NPA=5.7%`) | Shortlist `[]` · Eligible `[]` · Safe abstention | Shortlist `[APP]` (drops NPA, falsely shortlists incompatible APP) | Diagnostic `[APP, NPA]` (Both Require Adaptation) · **Eligible `[]`** |
| **Future Composite Stress Test** *(Native `APP=100%` + Adapted `NPA=75%`)* | Shortlist `[APP]` (blocks valid 75% NPA if threshold rigid at 80%) | **Suppresses valid `NPA` (`75% < 80%`) purely because unrelated `APP=100%`!** | **Evaluates each domain independently -> Both `[APP, NPA]` eligible!** |

### Two Mathematical Flaws Proven in Naive Policy B (`0.80 × max_relevant_coverage`)
1. **Single-model tautology:** For any single-domain event (e.g., `CREDIT_RISK_OBSERVATION` where only NPA is relevant), `c >= 0.80 * c` is **always true for every `c > 0`** — causing Policy B to shortlist NPA even at **5.71% coverage (`2/35`)**!
2. **Cross-domain suppression on composites:** Applying `max_relevant_coverage` across independent risk domains couples payment fraud to credit risk: a `100%`-coverage payment model raises the bar to `80%`, suppressing an independent credit model at `75%` even if `75%` is completely valid for that domain.

**Defensible Policy Design:** Adopt **Policy C**, refined so that:
- Each risk domain (`PAYMENT_FRAUD`, `CREDIT_DEFAULT`) is evaluated **independently** (no cross-domain suppression on composite events).
- Mandatory features, leakage-free construction, calibrated per-model minimum coverage/importance floors, semantic target alignment, and governance authorization gate **execution**.
- A relative comparison (`>= 0.80 × max_domain_coverage`) is used **only intra-domain** to shortlist/select among multiple competing candidate models registered for the **same** risk domain (e.g., `APP_B_v1` vs `AGENTDS_TXN_FRAUD_v1`).

---

## 6. Model Behavior Under Missing Features (Section 9)

### APP (`APPFraudPredictor` + `APP_B_v1`) — Safe Synthetic Probes
Verified via read-only synthetic probes (`r2_1_diag.py`):
1. **API-level omission:** Only `amount` (`gt=0`) is required in `TransactionInput`; omitting the other 38 fields does **not** raise an error — Pydantic silently injects benign defaults (`cop_result="PASS"`, `cop_override=False`, `call_before_transaction=False`, `transfer_percentage_of_balance=0.1`, `beneficiary_transaction_count=15`, `beneficiary_known=True`).
2. **Catastrophic silent-default bias verified:** A synthetic high-risk APP scam scoring **`0.998667` (`STEP_UP_AUTH_REQUIRED`, `ELEVATED_RISK`)** with all 39 features collapses to **`0.000851` (`ALLOW`, `LOW_RISK`)** when only the AgentDS-absent fields (CoP, balances, telephony, beneficiary) are omitted and silently defaulted!
3. **Raw `NaN` LightGBM traversal is unvalidated:** `APP_B_v1` trained on PaySim with **0 missing values** (`preprocessing_report.md`). Passing 15 AgentDS-like features with 24 `NaN`s directly to `model.txt` changes the output (`0.000996` vs `0.000831` defaulted), but those default-left missing branches were never trained or calibrated on real missingness.
4. **Unknown categoricals (`type="ONLINE_ATM"`):** Silently coerced to `NaN` by `prepare_features()` (`serving/predictor.py:514-515`), yet `provided_keys` still counts `type` toward reported coverage!
5. **Verdict:** **Technically executable via silent defaults or NaN fallback, but NOT reliability-validated** — unsafe for live inference on sparse/AgentDS inputs.

### NPA (`serving/npa_adapter.py` + `ReferencePreprocessor`) — Verified From Source Code (Zero Inference Executed)
1. **API-level omission:** `NPAInputValidationError` (HTTP 422) is raised if **any** of the 34 engineered keys (or `RAW_BASE_REQUIRED_FEATURES` in raw mode, or any of 35 keys/nulls in encoded mode) is omitted (`serving/npa_adapter.py:562-649`).
2. **Explicit `None` placeholders:** Passing 33/35 fields as `null` in `engineered` mode triggers silent imputation to Home Credit reference medians/modes (`EXT_SOURCE_2=0.5657`, `AMT_CREDIT=544,491`, `CODE_GENDER="F"`, etc.), feeding **94.3% fabricated Home Credit median values** (93.45% of booster gain) into a tree ensemble that never saw a single `NaN` during training (`feature_contract.py:59`).
3. **Unknown categoricals:** Silently mapped to Home Credit reference modes (`npa_adapter.py:682`).
4. **Verdict:** **Rejected at API level unless 33/35 fields are artificially nulled; null-imputation is scientifically invalid.**

---

## 7. Concrete Engineering Decisions (Answers to All 10 Section 10 Questions)

1. **Can AgentDS records validly support existing APP inference?** **No.** Post-engineering coverage is 38.46% (95.22% of txns, 9.87% booster gain) to 58.97% (4.78% transfer-like, 60.35% gain), mandatory CoP/type/balance features are impossible, `$5–$390` USD retail amounts contradict PaySim INR thresholds, and `FraudLabel` != APP scam fraud.
2. **Can AgentDS records validly support existing NPA inference, disregarding rights restrictions?** **No.** Even ignoring Home Credit licensing, post-engineering coverage is **5.71% (2/35; 6.55% gain)**, 28 features are missing, and `NPA_REF_LGBM_50` explicitly excluded revolving loans whereas AgentDS is exclusively a revolving credit-card panel.
3. **Did R1 underestimate compatibility by checking final features without reconstructing derivations?** **No.** Stage R1's `AgentDSEventBuilder` already implemented strictly past-only temporal, customer-expanding, velocity, and beneficiary derivations. Full source-code pipeline reconstruction confirms the exact same `15/39` (38.46%) non-transfer, `23/39` (58.97%) transfer-like, and `2/35` (5.71%) NPA ceilings (with only a contentious +1 generous ceiling `24/39 = 61.54%` if `DstAccount!=null` were forced to `type="TRANSFER"`).
4. **Which features remain impossible to construct?**
   - **APP (16–24 features):** `cop_result`, `cop_override`, `call_before_transaction`, `sms_before_transaction`, `balance_change_ratio`, `transfer_percentage_of_balance` (static balance leakage), `beneficiary_risk_score`, `victim_risk_score`, `victim_previous_fraud_count` (target leakage), `employment_status`, `isFlaggedFraud`, `type`, `salary_band`, `large_transfer_flag`, `round_amount_flag`, `high_risk_amount_flag` (+ all 8 beneficiary fields on the 95.22% non-transfer rows).
   - **NPA (33 features):** `EXT_SOURCE_2`, `EXT_SOURCE_3`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, all 3 loan ratios, `EMPLOYMENT_YEARS`, `REGISTRATION_YEARS`, `PHONE_CHANGE_YEARS`, all 11 `BUREAU_*` aggregates, all 6 categoricals, both `OBS_*_SOCIAL_CIRCLE`, `AMT_REQ_CREDIT_BUREAU_YEAR`, and both `REGION_RATING_*`.
5. **Could a validated sparse-feature inference adapter solve the problem?** **No.** Missingness is structural (100% missingness on the highest-importance features, plus product/target mismatch), not occasional random missingness. No adapter can recover 90.13% of APP non-transfer booster gain or 93.45% of NPA booster gain without fabricating data.
6. **Would any original model require retraining?** **Keep frozen `APP_B_v1` and `NPA_REF_LGBM_50` completely untouched** for their original PaySim/Home Credit contracts; do **not** overwrite or retrain them on incompatible AgentDS data.
7. **Would AgentDS-native research models be more scientifically defensible?** **Yes — decisively.** AgentDS-native models trained directly on AgentDS's genuine schema (`Channel`, `MCC_Group`, `Amount`, `DeviceID`/session telemetry, strictly past velocity/beneficiary stats for `FraudLabel`; `Utilisation`, `PaymentRatio`, `HardInquiries`, `CreditScore`, `Tenure`, `AnnualSalary`, `Age`, rolling past spend for `DefaultLabel`) avoid every semantic distortion, achieve **100% genuine feature coverage**, and legally resolve the Home Credit dataset-use restriction under `CC BY-NC-SA 4.0`.
8. **Can our proposed dynamic relative threshold meaningfully improve shortlisting?** **Only as an intra-domain candidate selector inside Policy C** (e.g., choosing between frozen `APP_B_v1` vs `AGENTDS_TXN_FRAUD_v1` for the same payment event), **never** as a standalone execution rule or across independent domains on composite events.
9. **Can importance-weighted coverage be supported using available metadata?** **Not via SHAP (`UNAVAILABLE`)** until full 39/35-feature validation-set SHAP tables are generated and version-pinned alongside trained models. Intrinsic LightGBM gain/split shares from frozen `.txt` boosters are available as **informational diagnostics**, and new AgentDS-native models trained in Phase R2.2 can emit full validation-set normalized SHAP tables as first-class registry metadata.
10. **What should Phase R2.2 implement?**
    - **Step 1 (AgentDS-Native Baseline Models — Research Track):** Train and version-register two cleanly separated AgentDS-native LightGBM baseline models on the Stage R1 Weeks 1–18 `train` split (validated on Weeks 19–22, tested on Weeks 23–27, 0 overlap with the 500 unlabeled test customers, strictly past-only features, zero static `Balance` leakage):
      1. `AGENTDS_TXN_FRAUD_v1` (targeting `FraudLabel`)
      2. `AGENTDS_CREDIT_DEFAULT_v1` (targeting `DefaultLabel`)
      Emit **full validation-set normalized global SHAP importance JSON** and calibrated operating thresholds as first-class model metadata for both models.
    - **Step 2 (Policy C Multi-Candidate Router Upgrade):** Extend `serving/routing/` to implement **Policy C** with domain-independent per-domain eligibility (`PAYMENT_FRAUD` & `CREDIT_DEFAULT` evaluated independently, zero cross-domain suppression) and intra-domain candidate selection (`APP_B_v1` for native PaySim APP payloads; `AGENTDS_TXN_FRAUD_v1` & `AGENTDS_CREDIT_DEFAULT_v1` for AgentDS payloads; frozen `NPA_REF_LGBM_50` kept `RESTRICTED`).
    - **Step 3 (Deferred to R2.3+):** Dashboard updates (strictly after routing & models are verified) and weekly delayed-feedback FL rounds (7-day fraud delay vs 90-day credit-default delay).

---

## Deliverables Created (Phase R2.1 Only)

- Audit Report: [SAFARI_PHASE_R2_1_FEATURE_DEPENDENCY_AUDIT.md](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/SAFARI_PHASE_R2_1_FEATURE_DEPENDENCY_AUDIT.md)
- APP Dependency Graph: [app_feature_dependency_graph.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/app_feature_dependency_graph.json)
- NPA Dependency Graph: [npa_feature_dependency_graph.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/npa_feature_dependency_graph.json)
- APP Post-Engineering Compatibility Table: [app_post_engineering_compatibility.csv](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/app_post_engineering_compatibility.csv)
- NPA Post-Engineering Compatibility Table: [npa_post_engineering_compatibility.csv](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/npa_post_engineering_compatibility.csv)
- Routing Policy Comparison: [routing_policy_comparison.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_1/routing_policy_comparison.json)

---

**Final Verdict:**

`SAFARI R2.1 COMPLETE — AGENTDS-NATIVE MODEL ADAPTATION REQUIRED`
