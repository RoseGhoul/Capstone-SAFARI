# SAFARI — Phase 2: Intelligent Routing Policy V2 (Bidirectional Feature Matching, Dynamic Shortlisting & Model Eligibility)

**Verdict:** `SAFARI PHASE 2 COMPLETE — BIDIRECTIONAL ROUTING IMPLEMENTED`  
**Routing Policy Version:** `SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0`  
**Scope Compliance:** Backend routing implementation only (`serving/routing/`). **Zero files modified under `frontend/`**, zero model retraining, zero model promotions, zero FL execution, zero protected NPA inference, zero database schema migrations, and zero modifications to frozen APP/NPA artifacts, registries, DP ledgers, datasets, or prior Stage R1 / Phase R2.1 reports.

---

## 1. Files Created & Modified

| Path | Action | Purpose |
| --- | :---: | --- |
| [serving/routing/concept_catalog.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/concept_catalog.py) | Created | Model-independent canonical banking feature concept catalog (31 semantic concepts across `PAYMENT_FRAUD` & `CREDIT_DEFAULT`), alias deduplication, non-predictive exclusion rules, and per-model usability evaluator |
| [serving/routing/schemas.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/schemas.py) | Updated | Backward-compatible Stage R1 contracts extended with Policy V2 Pydantic v2 models (`ShortlistingMode`, `ShortlistStatus`, `RoutingAssessmentOutcome`, `EligibilityGatesReport`, `DomainRoutingSummary`, bidirectional fields) |
| [serving/routing/router_engine.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/router_engine.py) | Updated | Upgraded single unified router in place with bidirectional matching (`R_m`, `S_m`), read-only frozen-booster `gain_weighted_coverage`, intra-domain shortlisting modes, 7-gate inference eligibility (Gates A–G), and deterministic 9-state routing assessment |
| [serving/routing/api.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/api.py) | Updated | Extended existing `/api/v1/soc/route/{policy,samples,preview,analyze}` routes with `shortlisting_mode`, `bank_entry_threshold`, and canonical concept catalog metadata |
| [serving/routing/\_\_init\_\_.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/__init__.py) | Updated | Exported Policy V2 enums, concept catalog utilities, and schemas |
| [tests/test_phase2_bidirectional_routing.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase2_bidirectional_routing.py) | Created | 11 comprehensive unit & FastAPI integration tests covering all 15 Section 11 scenarios, required invariants, multi-candidate intra-domain math, and frozen artifact checks |
| [scripts/phase2_evaluate_policies.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/scripts/phase2_evaluate_policies.py) | Created | Reproducible 5-policy empirical evaluation on 220 un-cherry-picked AgentDS records + API example capture |
| [docs/r2_2/phase2_five_policy_comparison.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_2/phase2_five_policy_comparison.json) | Created | Machine-readable 5-policy comparison metrics & verbatim API response examples |

**Untouched verification:** `frontend/`, `serving/main.py`, `serving/predictor.py`, `serving/npa_adapter.py`, `serving/soc/`, `models/`, `serving/npa_model/`, `docs/r1/`, `docs/r2_1/`, `datasets/external/`, and `serving/soc_data/` remain **completely unmodified**.

---

## 2. Updated Routing Architecture (Policy V2)

Policy V2 upgrades SAFARI's existing `IntelligentModelRouter` (`serving/routing/router_engine.py`) into a clean six-stage pipeline that strictly separates **domain relevance**, **candidate shortlisting**, **model-feature sufficiency**, and **authorized inference execution**:

1. **Domain Identification & Isolation:** Independently determines whether `PAYMENT_FRAUD` and/or `CREDIT_DEFAULT` apply (`ATO` and `MULE` remain `NOT_INTEGRATED`).
2. **Model-Independent Canonical Concept Extraction:** Normalizes incoming bank columns/aliases into deduplicated domain concepts while excluding IDs, metadata, labels, and irrelevant extra columns from the denominator.
3. **Bidirectional Feature Matching:** Computes **Banking-Entry Coverage (`R_m`)** alongside **Model-Feature Sufficiency (`S_m`)** and informational **Booster Gain-Weighted Coverage** (with `shap_weighted_coverage = UNAVAILABLE`).
4. **Intra-Domain Dynamic Shortlisting:** Applies the selected mode (`HYBRID_ENTRY`, `ABSOLUTE_ENTRY_80`, `RELATIVE_ENTRY_80`, or `BASELINE_MODEL_COVERAGE`) strictly **within each risk domain**, with deterministic `BEST_AVAILABLE_CANDIDATE` fallback when no model meets the 80% entry threshold.
5. **Seven-Gate Inference Eligibility (Gates A–G):** Verifies domain/target alignment, feature semantics, mandatory inputs, leakage-free engineering, missing-value support (guarding against APP's silent `TransactionInput` defaults and NPA's median imputation), model readiness/authorization, and validated reliability.
6. **Deterministic Outcome & Authorized Execution:** Assigns one of 9 explicit `routing_assessment` statuses (`APP_ONLY`, `NPA_ONLY`, `MULTI_MODEL`, `BEST_AVAILABLE_CANDIDATE`, `NEEDS_ENRICHMENT`, `REVIEW_REQUIRED`, `NO_RELEVANT_MODEL`, `MODEL_UNAVAILABLE`, `INFERENCE_NOT_AUTHORIZED`) plus backward-compatible `routing_outcome`, executing real inference **only** when all 7 gates pass.

---

## 3. Canonical Banking Feature Concept Catalog

Defined in [concept_catalog.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/concept_catalog.py) (**31 canonical concepts**):

- **Shared Demographics / Profile (4 concepts):** `CUSTOMER_AGE`, `CUSTOMER_INCOME`, `CUSTOMER_LOCATION`, `EMPLOYMENT_PROFILE`.
- **Payment-Fraud Concepts (17 concepts):** `TRANSACTION_AMOUNT`, `TRANSACTION_TIMESTAMP`, `PAYMENT_RAIL_TYPE`, `MERCHANT_CATEGORY`, `SOURCE_ACCOUNT_AGE`, `SOURCE_ACCOUNT_TYPE`, `CUSTOMER_TRANSACTION_HISTORY` (7 expanding features deduplicated to 1 concept), `TRANSACTION_VELOCITY` (1h/24h -> 1 concept), `BENEFICIARY_HISTORY_AND_FAMILIARITY` (7 beneficiary features -> 1 concept), `BENEFICIARY_ACCOUNT_AGE`, `BENEFICIARY_RISK_PROFILE`, `ACCOUNT_BALANCE_DYNAMICS` (static undated `Balance` blocked as `LEAKAGE_RISK`), `AMOUNT_RISK_FLAGS`, `CONFIRMATION_OF_PAYEE`, `PRE_TRANSACTION_TELEPHONY`, `VICTIM_RISK_HISTORY`, `DEVICE_SESSION_CONTEXT`.
- **Credit-Default Concepts (10 concepts):** `CREDIT_UTILISATION_REVOLVING`, `REPAYMENT_RATIO_REVOLVING`, `RECENT_HARD_INQUIRIES`, `EXTERNAL_CREDIT_SCORE`, `BANK_RELATIONSHIP_TENURE`, `INTERNAL_CREDIT_CARDS`, `LOAN_PRINCIPAL_AMOUNT`, `LOAN_ANNUITY_INSTALLMENT`, `FINANCED_GOODS_VALUE`, `CLIENT_REGISTRATION_AND_PHONE_RECENCY`, `EXTERNAL_BUREAU_EXPOSURE`, `DEMOGRAPHIC_PROFILE`, `SOCIAL_CIRCLE_DELINQUENCY`.
- **Strict Denominator Exclusions:**
  - Record/entity IDs (`TxnID`, `CustomerID`, `SrcAccount`, `DstAccount`, `SessionID`, `DeviceID`, `SK_ID_CURR`, etc.).
  - Administrative/prediction/verification metadata (`simulated_bank_id`, `week`, `currency`, `partition_split`, etc.).
  - Ground-truth labels (`FraudLabel`, `DefaultLabel`, `TARGET`, `isFraud`, `app_fraud_label` -> rejected by Pydantic validators).
  - Unknown/irrelevant bank columns (logged in `ignored_irrelevant_fields`, excluded so valid models are never penalized).
  - Duplicate aliases (`Amount` + `transaction_amount` + `raw_amount` -> deduplicated and counted **once** in `R_m`, tracked in `duplicate_alias_groups`).
  - Zero-concept guard: If `total_relevant_supplied_concepts == 0`, returns `banking_entry_coverage = null` and `banking_entry_coverage_status = "NO_RELEVANT_FEATURES"` (never dividing by zero or assigning 100%).

---

## 4. Metric A — Banking-Entry Coverage (`R_m`)

$$R_m = \frac{\text{usable\_relevant\_bank\_concepts}_m}{\text{supplied\_relevant\_bank\_concepts}_{\text{domain}}}$$

- **Denominator** is fixed by `extract_domain_concept_inventory(event, domain)` independently of any model.
- **Numerator** counts only supplied canonical concepts for which model $m$ has at least one semantically valid, non-leakage target feature (`evaluate_model_concept_usability`).
- Semantically incompatible concepts (AgentDS `Channel` for PaySim `type`, USD `AnnualSalary` for uncalibrated `salary_band`, FICO `CreditScore` for Home Credit `EXT_SOURCE_2`, revolving `Utilisation`/`Limit` for Cash-loan NPA, static `Balance` snapshot) remain in the denominator as supplied domain concepts but are **excluded from the numerator** and explained in `unusable_concept_reasons`.
- Default configurable experimental shortlisting threshold: `bank_entry_threshold = 0.80`.

---

## 5. Metric B — Model-Feature Sufficiency (`S_m`)

$$S_m = \frac{\text{validly\_constructible\_required\_model\_features}_m}{\text{total\_required\_model\_features}_m}$$

- Preserves exact frozen contracts: **39 features** for `APP_B_v1`, **35 features** for `NPA_REF_LGBM_50`.
- Valid aliases (`transaction_amount`/`Amount` -> `amount`, `Age` -> `customer_age`/`AGE_YEARS`, `AnnualSalary` -> `AMT_INCOME_TOTAL`, timestamp -> hour/day/weekend) are normalized cleanly without fabricating missing values or accepting semantically incompatible substitutes.
- One raw concept can legitimately expand into multiple model features in $S_m$ (e.g., `CUSTOMER_TRANSACTION_HISTORY` counts as `1` in $R_m$ and up to `7` in $S_m$), preserving the exact conceptual distinction between entry relevance and model contract sufficiency.

---

## 6. Historical Feature-Importance Weighted Coverage

- **`shap_weighted_coverage`**: Explicitly returned as `null` with `shap_weighted_coverage_status = "UNAVAILABLE"` for both APP and NPA (preserving Phase R2.1 findings: APP `metrics_report.md` only retains Top-15 of 39 on a 1,000-row test sample; NPA has zero saved SHAP artifacts for `NPA_REF_LGBM_50`).
- **`gain_weighted_coverage`**: Computed read-only from the exact frozen `.txt` LightGBM boosters (`models/app/baseline/APP_B_v1/model.txt` and `serving/npa_model/NPA_REF_LGBM_50.txt`), normalized strictly within each model separately, explicitly labeled as split-gain importance (never mislabeled as SHAP), and exposed strictly as an **informational metric** (not a hard inference gate). Zero NPA inference is executed.

---

## 7. Domain-Independent Eligibility (Gates A–G)

Each risk domain (`PAYMENT_FRAUD`, `CREDIT_DEFAULT`) is evaluated independently. After shortlisting, every domain-applicable model is evaluated against seven explicit gates returned in `eligibility_gates`:

- **Gate A (Domain & Target Alignment):** Event domain matches model domain AND target semantics match (`FraudLabel` != APP scam fraud; revolving `DefaultLabel` != Cash-loan Home Credit NPA).
- **Gate B (Feature Semantics):** Zero incompatible categoricals and zero invalid financial values (`amount <= 0`, invalid category tokens).
- **Gate C (Mandatory Inputs):** All mandatory features validly present (`APP`: `amount`, `type`, `cop_result`; `NPA`: `EXT_SOURCE_2`, `AGE_YEARS`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_INCOME_TOTAL`). Never overridden by the 80% heuristic.
- **Gate D (Feature Engineering & Leakage):** Strictly past-only derivations; blocks undated static `Balance` snapshots and label leakage.
- **Gate E (Missing-Value Support):** Enforces `S_m >= coverage_threshold` AND blocks APP silent default-filling whenever critical balance-depletion signals (`balance_change_ratio`, `transfer_percentage_of_balance`) are absent (guarding against the R2.1 finding where omitting those fields collapsed a `0.9987` scam score to `0.00085`).
- **Gate F (Model Readiness & Authorization):** Verifies live APP adapter availability and enforces NPA governance restriction (`RESTRICTED` / `INFERENCE_NOT_AUTHORIZED`).
- **Gate G (Validated Reliability):** Passes only when Gates A–F all pass; technical executability via silent defaults is never equated with reliable inference.

---

## 8–10. Shortlisting Modes, Hybrid Precedence & Fallback Behavior

Supported configurable modes (`shortlisting_mode`):
- **`HYBRID_ENTRY` (Default Policy V2):**
  1. Computes both `absolute_shortlisted` ($R_m \ge 0.80$) and `relative_shortlisted` ($R_m \ge 0.80 \times \max_{\text{domain}} R$) strictly **within the same risk domain**.
  2. **Precedence:** If any candidate in the domain achieves $R_m \ge 0.80$, all candidates in that domain satisfying $R_m \ge 0.80$ **or** $R_m \ge 0.80 \times \max_{\text{domain}} R$ are shortlisted as `CANDIDATE` (verified on the 90%/76%/48% multi-candidate unit test: cutoff = 72%, shortlisting 90% and 76%, excluding 48%).
  3. **Fallback:** If no model in the domain reaches $0.80$, the highest-relevance candidate ($\max_{\text{domain}} R > 0$) is marked `BEST_AVAILABLE_CANDIDATE`, evaluated through Gates A–G, and returned as `NEEDS_ENRICHMENT` or `REVIEW_REQUIRED` (never forced to predict).
  4. **Non-Suppression Guarantee:** An independently valid model in another risk domain (e.g., `CREDIT_DEFAULT` on a composite customer event) is never suppressed by a higher score in `PAYMENT_FRAUD`.
- **`ABSOLUTE_ENTRY_80`**, **`RELATIVE_ENTRY_80`**, and **`BASELINE_MODEL_COVERAGE`**: Retained as configurable experimental comparison modes.

---

## 11. Actual AgentDS & Edge-Case Test Results

Evaluated on the **220 un-cherry-picked AgentDS records** (100 payments, 100 credit-risk observations, 20 linked composites; seed=42) via [phase2_evaluate_policies.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/scripts/phase2_evaluate_policies.py):

| AgentDS Event Group | Count | APP `R_m` (Entry Cov.) | APP `S_m` (Sufficiency) | APP Gain-Weighted | NPA `R_m` (Entry Cov.) | NPA `S_m` (Sufficiency) | NPA Gain-Weighted | Shortlist Status (Policy E) | Top-Level Assessment | Real Inferences |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | --- | :---: |
| `PAYMENT_TRANSACTION` (94 non-xfer, 6 w/ `DstAccount`) | 100 | **54.55% – 61.54%** | 38.46% – 58.97% | 9.87% – 60.35% | N/A | 0.00% | 0.00% | APP: `BEST_AVAILABLE_CANDIDATE` (100), NPA: `NOT_APPLICABLE` | `NEEDS_ENRICHMENT` (100) | **0** |
| `CREDIT_RISK_OBSERVATION` | 100 | N/A | 0.00% | 0.00% | **22.22%** (2/9) | 5.71% (2/35) | 6.55% | NPA: `BEST_AVAILABLE_CANDIDATE` (100), APP: `NOT_APPLICABLE` | `NEEDS_ENRICHMENT` (100) | **0** |
| `COMPOSITE_CUSTOMER_CONTEXT` | 20 | **54.55%** (6/11) | 38.46% (15/39) | 9.87% | **22.22%** (2/9) | 5.71% (2/35) | 6.55% | APP & NPA: `BEST_AVAILABLE_CANDIDATE` (20 each) | `NEEDS_ENRICHMENT` (20) | **0** |

**Edge-case invariant verification (all verified in `test_phase2_bidirectional_routing.py`):**
- **Sparse 3/3 concepts** (`amount`, `timestamp`, `customer_age`): `R_APP = 100.0%` (`CANDIDATE`), `S_APP = 12.82%` (5/39), `inference_eligible = False` -> `NEEDS_ENRICHMENT` (zero predictions).
- **Native 39-feature APP + 10 irrelevant bank columns**: 10 extra columns ignored (`ignored_irrelevant_fields`), `R_APP = 100.0%`, `S_APP = 100.0%`, `APP_ONLY` -> live `APP_B_v1` prediction executed.
- **Duplicate aliases** (`raw_amount`, `transaction_amount`, `Amount`, `Age`, `age_years`): deduplicated into exactly 3 canonical concepts (`R_APP = 100.0%`, `duplicate_alias_groups` populated).
- **Zero relevant concepts** (only `loyalty_tier`, `branch_color`): `R_APP = null`, `NO_RELEVANT_FEATURES` -> `NO_RELEVANT_MODEL`.
- **Silent-default guard** (37/39 APP features missing `balance_change_ratio` & `transfer_percentage_of_balance`): blocked by Gate E & Gate G (`executed_real_inference = False`).
- **Invalid financial semantics** (`type = "CRYPTO_BRIDGE"` or static `Balance`): blocked by Gate B / Gate D -> `REVIEW_REQUIRED`.
- **Native composite** (`CTRL_NATIVE_BOTH_001`): `routing_assessment = MULTI_MODEL` — APP executes live `APP_B_v1`, NPA returns `ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED` (`prediction = null`).

---

## 12. Empirical Comparison of All Five Policies (220 AgentDS Records)

Data from [phase2_five_policy_comparison.json](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/r2_2/phase2_five_policy_comparison.json):

| Metric (n = 220 AgentDS records) | Policy A *(Fixed 80% Model `S_m`)* | Policy B *(Dynamic 80% Best `S_m`)* | Policy C *(Fixed 80% Entry `R_m`)* | Policy D *(Dynamic 80% Best `R_m`)* | Policy E *(Hybrid Bidirectional + 7-Gate Eligibility)* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate Shortlist Rate (`CANDIDATE` or fallback) | 0.00% (0) | 100.00% (220) | 0.00% (0) | 100.00% (220) | 100.00% (220 via `BEST_AVAILABLE_CANDIDATE` fallback) |
| Valid Inference-Eligible Rate | **0.00% (0)** | **0.00% (0)** | **0.00% (0)** | **0.00% (0)** | **0.00% (0)** |
| Abstention Rate (No Live Inference) | 100.00% (220) | 100.00% (220) | 100.00% (220) | 100.00% (220) | 100.00% (220) |
| Missing-Input Gate Rejections *(model-evals)* | 240 | 240 | 240 | 240 | 240 |
| Domain-Mismatch Rejections *(model-evals)* | 200 | 200 | 200 | 200 | 200 |
| Shortlist Changed vs. Policy A | 0 | 220 | 0 | 220 | 220 |
| Shortlisted / Selected but Cannot Validly Predict | 0 | 220 *(unsafe without gates!)* | 0 | 220 *(unsafe without gates!)* | 220 *(explicitly flagged `BEST_AVAILABLE_CANDIDATE` + `NEEDS_ENRICHMENT`, never executed!)* |

**Interpretation:** None of the five policies enables valid inference on AgentDS using the frozen models (0% valid inference rate across all five — confirming that higher shortlisting does **not** imply fraud-detection accuracy!). Where Policies A & C return opaque empty shortlists (`0%`) and Policies B & D blindly shortlist even 5.71%-coverage NPA without eligibility separation, **Policy E** cleanly surfaces the best domain-relevant candidate (`BEST_AVAILABLE_CANDIDATE`), reports exact bidirectional diagnostics (`R_m`, `S_m`, `gain_weighted_coverage`, `recommended_enrichment_fields`), and enforces 7-gate abstention (`NEEDS_ENRICHMENT`) with zero fabricated predictions.

---

## 13. API Response Examples (Phase 2 Policy V2)

*(New V2 fields documented below for future Phase 7 frontend integration; all Stage R1 fields remain intact and backward-compatible.)*

### Example A — `POST /api/v1/soc/route/preview` on AgentDS Transfer-like Payment
```json
{
  "event_id": "AGT_TXN_65bafab4-0fce-49cb-bf87-d59e7b6cc1ab",
  "event_domain": "PAYMENT_TRANSACTION",
  "routing_policy_version": "SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0",
  "routing_outcome": "NEITHER",
  "routing_assessment": "NEEDS_ENRICHMENT",
  "selected_policy_mode": "HYBRID_ENTRY",
  "shortlisted_models": [],
  "best_available_candidates": ["APP"],
  "authorized_inference_models": [],
  "per_model_decisions": {
    "APP": {
      "applicable_domain": "PAYMENT_FRAUD",
      "total_relevant_supplied_concepts": 13,
      "banking_entry_coverage": 0.6154,
      "model_feature_sufficiency": 0.5897,
      "gain_weighted_coverage": 0.6035,
      "shap_weighted_coverage": null,
      "shap_weighted_coverage_status": "UNAVAILABLE",
      "shortlist_status": "BEST_AVAILABLE_CANDIDATE",
      "inference_eligible": false,
      "inference_execution_status": "INSUFFICIENT_VALID_INPUT",
      "recommended_enrichment_fields": ["type", "cop_result", "balance_change_ratio", "transfer_percentage_of_balance", "cop_override", "round_amount_flag", "beneficiary_risk_score", "call_before_transaction"]
    }
  }
}
```

### Example B — `POST /api/v1/soc/route/preview` on Sparse 3/3 Payment Entry
```json
{
  "event_id": "EXAMPLE_SPARSE_3_OF_3",
  "routing_assessment": "NEEDS_ENRICHMENT",
  "shortlisted_models": ["APP"],
  "best_available_candidates": [],
  "per_model_decisions": {
    "APP": {
      "total_relevant_supplied_concepts": 3,
      "banking_entry_coverage": 1.0,
      "model_feature_sufficiency": 0.1282,
      "absolute_shortlisted": true,
      "shortlist_status": "CANDIDATE",
      "inference_eligible": false,
      "inference_execution_status": "INSUFFICIENT_VALID_INPUT"
    }
  }
}
```

### Example C — `POST /api/v1/soc/route/analyze` on Native Composite Context
```json
{
  "routing": {
    "event_id": "CTRL_NATIVE_BOTH_001",
    "routing_outcome": "BOTH_APP_AND_NPA",
    "routing_assessment": "MULTI_MODEL",
    "shortlisted_models": ["APP", "NPA"],
    "authorized_inference_models": ["APP"]
  },
  "predictions": {
    "APP": { "status": "PREDICTED", "executed_real_inference": true, "model_version": "APP_B_v1" },
    "NPA": { "status": "ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED", "executed_real_inference": false, "prediction": null }
  }
}
```

---

## 14. Automated Backend Test Results

All **74 / 74** backend unit, integration, and regression tests executed and passed:

| Test Suite | Result | Verified Scope |
| --- | :---: | --- |
| [tests/test_phase2_bidirectional_routing.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase2_bidirectional_routing.py) | **PASS (11/11)** | All 15 Section 11 scenarios, alias deduplication, zero-concept guard, extra irrelevant columns, 3/3 non-inference invariant, silent-default blocking, composite independence, 90%/76%/48% intra-domain relative shortlisting, all 4 modes, FastAPI Policy V2 fields, frozen hashes |
| [tests/test_r1_agentds_routing.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_r1_agentds_routing.py) | **PASS (12/12)** | 100% Stage R1 backward compatibility, leakage tests, 3-bank partition, frozen artifact hashes |
| [tests/test_d1_soc_mvp.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_d1_soc_mvp.py) | **PASS (9/9)** | Stage D1 SOC MVP API & SQLite isolation intact |
| [tests/test_stage4_serving_integration.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_stage4_serving_integration.py) | **PASS (28/28)** | Existing APP serving regression intact |
| [tests/npa/test_s1_npa_serving_integration.py](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/npa/test_s1_npa_serving_integration.py) | **PASS (14/14)** | Existing NPA S1-R1 serving regression intact |

---

## 15. Remaining Limitations

1. **Single candidate per domain today:** Only one APP model (`APP_B_v1`) and one restricted NPA reference (`NPA_REF_LGBM_50`) are registered, so intra-domain relative shortlisting (`RELATIVE_ENTRY_80` / `HYBRID_ENTRY` multi-candidate selection) reaches full operational power only once AgentDS-native models are registered alongside the frozen baselines.
2. **Zero valid live inference on AgentDS records:** Frozen models still cannot validly infer on AgentDS (APP max 58.97% sufficiency & missing CoP/balances/scam semantics; NPA 5.71% sufficiency, Cash-loan vs Credit-card mismatch, & `RESTRICTED`).
3. **Complete validated global SHAP vectors remain `UNAVAILABLE`** for both frozen models.
4. **Frontend Routing Inspector** intentionally untouched in Phase 2; new Policy V2 fields (`routing_assessment`, `banking_entry_coverage`, `gain_weighted_coverage`, `eligibility_gates`, `recommended_enrichment_fields`, `domain_assessments`) are ready for future Phase 7 UI integration.

---

## 16. Recommended Scope for Phase 3

1. **Train & register AgentDS-native baseline models** (`AGENTDS_TXN_FRAUD_v1` for `FraudLabel` and `AGENTDS_CREDIT_DEFAULT_v1` for `DefaultLabel`) strictly on the Stage R1 chronological `train` split (Weeks 1–18; validated on Weeks 19–22; held-out test Weeks 23–27), leaving frozen `APP_B_v1` and `NPA_REF_LGBM_50` untouched.
2. **Generate complete validation-set normalized global SHAP importance JSON** and calibrated thresholds for both new models so `shap_weighted_coverage` transitions from `UNAVAILABLE` to validated.
3. **Register both AgentDS-native models as second intra-domain candidates in `IntelligentModelRouter`** so Policy V2's intra-domain `HYBRID_ENTRY` shortlisting automatically routes native PaySim events to `APP_B_v1` and AgentDS payment/credit/composite events to `AGENTDS_TXN_FRAUD_v1` and `AGENTDS_CREDIT_DEFAULT_v1` with 100% genuine coverage and verified multi-model inference.

---

**Final Verdict:**

`SAFARI PHASE 2 COMPLETE — BIDIRECTIONAL ROUTING IMPLEMENTED`
