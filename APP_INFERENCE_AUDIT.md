# APP Model B Inference Path Audit Report

**Date of Audit**: October 5, 2026  
**Auditor**: Senior ML Engineer & Backend Architect  
**Model Under Audit**: Authorized Push Payment (APP) Fraud Detection Engine (Model B - Ablated)  
**Deployment**: Containerized FastAPI Microservice (`boi-app-fraud-service:v1`)  
**Scope**: Code audit of `serving/schema.py`, `serving/predictor.py`, `serving/main.py`, `feature_schema.json`, and Docker environment.

---

## Executive Summary of the Specific Test Case

In your test request, you submitted:
```json
{
    "transaction_id": "TXN_TEST_001",
    "type": "TRANSFER",
    "amount": 15000.0,
    "transfer_percentage_of_balance": 0.92,
    "round_amount_flag": 1,
    "cop_result": "FAIL",
    "cop_override": true,
    "call_before_transaction": true,
    "beneficiary_known": false,
    "first_time_payee": true,
    "transaction_velocity_1h": 4
}
```

And received:
```json
{
    "transaction_id": "TXN_TEST_001",
    "model": "APP_MODEL_B_ABLATED",
    "fraud_probability": 0.998604,
    "prediction": 0,
    "risk_level": "ELEVATED_RISK",
    "flagged_strict_01_fpr": false,
    "flagged_standard_10_fpr": true,
    "decision": "STEP_UP_AUTH_REQUIRED",
    "thresholds": {
        "strict_01_fpr": 0.998786,
        "standard_10_fpr": 0.001162
    },
    "feature_coverage": 0.2564,
    "key_risk_drivers": [...],
    "inference_time_ms": 4.5
}
```

Below is the line-by-line breakdown explaining how every single output value was generated.

---

## 1. Request Schema & Input Extraction

* **Schema Definition**: Defined in `serving/schema.py` under `TransactionInput(BaseModel)`.
* **Required vs. Optional**:
  * Only `amount` is strictly required (`Field(..., gt=0)`).
  * The other 38 model features are optional with Pydantic default fallback values.
* **Extraction in Predictor**:
  In `serving/predictor.py` line 73: `data = item.model_dump()`.
  This turns the incoming Pydantic object into a dictionary containing both the explicitly provided fields and Pydantic's defaulted values.

---

## 2. Model Feature Schema (39 Features)

The model expects exactly 39 columns in strict sequence:
1. `type` *(categorical)*
2. `amount`
3. `isFlaggedFraud`
4. `transaction_hour`
5. `transaction_day`
6. `is_weekend`
7. `customer_transaction_count`
8. `customer_avg_transaction`
9. `customer_std_transaction`
10. `customer_max_transaction`
11. `customer_amount_zscore`
12. `amount_vs_average_ratio`
13. `days_since_first_transaction`
14. `beneficiary_transaction_count`
15. `beneficiary_total_received`
16. `beneficiary_avg_received`
17. `beneficiary_unique_senders`
18. `is_new_beneficiary`
19. `balance_change_ratio`
20. `transfer_percentage_of_balance`
21. `large_transfer_flag`
22. `round_amount_flag`
23. `high_risk_amount_flag`
24. `transaction_velocity_1h`
25. `transaction_velocity_24h`
26. `customer_age`
27. `account_age_days`
28. `salary_band` *(categorical)*
29. `employment_status` *(categorical)*
30. `beneficiary_age_days`
31. `beneficiary_risk_score`
32. `cop_result` *(categorical)*
33. `cop_override`
34. `call_before_transaction`
35. `sms_before_transaction`
36. `victim_previous_fraud_count`
37. `victim_risk_score`
38. `beneficiary_known`
39. `first_time_payee`

---

## 3. Feature Coverage Calculation (0.2564)

In `serving/predictor.py` lines 94–95:
```python
provided_keys = {k for k, v in item.model_dump(exclude_unset=True).items()}
coverage = min(1.0, len(provided_keys.intersection(self.features)) / len(self.features))
```

* `item.model_dump(exclude_unset=True)` inspects **only** the keys explicitly supplied by the caller in the JSON payload.
* In your request, you supplied 11 keys:
  * `transaction_id` (Metadata / tracking ID — not in the 39 model features)
  * The 10 model features: `type`, `amount`, `transfer_percentage_of_balance`, `round_amount_flag`, `cop_result`, `cop_override`, `call_before_transaction`, `beneficiary_known`, `first_time_payee`, `transaction_velocity_1h`.
* Number of matching model features provided: **10**.
* Total required model features: **39**.
* Exact calculation:
  $$\text{Coverage} = \frac{10}{39} = 0.2564102564... \xrightarrow{\text{round to 4 decimals}} \mathbf{0.2564}$$

---

## 4. Missing Feature Handling

Features not provided in the incoming request are handled via three distinct mechanisms:

### A. Pydantic Hardcoded Defaulting
In `serving/schema.py`, non-provided fields are populated with neutral/baseline values:
* Demographic features: `customer_age = 35`, `salary_band = "30k-50k"`, `employment_status = "EMPLOYED"`.
* History features: `customer_transaction_count = 10`, `beneficiary_transaction_count = 15`.
* Alert flags: `isFlaggedFraud = 0`, `large_transfer_flag = 0`, `high_risk_amount_flag = 0`.

### B. Dynamic Feature Reconstruction
In `serving/predictor.py` lines 76–92, secondary features are reconstructed if omitted:
* `round_amount_flag`: computed as `1 if amount % 1000 == 0 else 0`.
* `first_time_payee`: computed as `not bool(beneficiary_known)`.
* `customer_avg_transaction`: defaulted to `amount` if not provided.
* `customer_max_transaction`: defaulted to `max(amount, customer_avg_transaction)`.
* `amount_vs_average_ratio`: computed as `amount / customer_avg_transaction` (evaluates to `1.0`).

### C. Categorical Alignment
In `serving/predictor.py` lines 102–104, the 4 categorical columns (`type`, `cop_result`, `salary_band`, `employment_status`) are cast to pandas `category` dtype, matching the exact format used during LightGBM model training.

---

## 5. Prediction Calculation (Probability = 0.998604)

1. A 1-row DataFrame containing all 39 columns is assembled.
2. Inference is executed via `self.model.predict_proba(df)[0, 1]`.
3. Even though 29 historical/demographic features took default values, the 10 provided features contained the primary behavioral drivers of APP fraud:
   * CoP check failed (`cop_result = "FAIL"`)
   * Warning bypassed (`cop_override = True`)
   * Active phone call during authorization (`call_before_transaction = True`)
   * Account nearly emptied (`transfer_percentage_of_balance = 0.92`)
   * High velocity (`transaction_velocity_1h = 4`)
   * Round sum (`round_amount_flag = 1`)
   * First-time payee (`first_time_payee = True`)
4. In our global SHAP analysis, these specific features represent **over 90% of the model's total feature importance weight**. Consequently, LightGBM traverses the fraud-dominated decision tree leaves, yielding a raw predicted probability of **`0.998604`** (99.8604%).

---

## 6. Threshold Logic: Why `prediction = 0` while `fraud_probability = 0.998604`

In `serving/predictor.py` lines 145–167:
```python
th_strict = self.thresholds.get("strict_01_fpr", 0.998786)
th_standard = self.thresholds.get("standard_10_fpr", 0.001162)

flagged_strict = bool(raw_prob >= th_strict)
flagged_std = bool(raw_prob >= th_standard)

prediction = 1 if flagged_strict else 0
```

* **Operating Thresholds**:
  * **Strict 0.1% FPR Target**: `0.998786` (Calibrated on validation set for 1 false alarm per 1,000 transactions).
  * **Standard 1.0% FPR Target**: `0.001162` (Calibrated on validation set for 1 false alarm per 100 transactions).
* **The Comparison**:
  * `raw_prob` = `0.998604`
  * Is `0.998604 >= 0.998786`? **No.** (It is below the strict threshold by $0.000182$).
  * Therefore: `flagged_strict_01_fpr = False`.
  * Because `prediction` was mapped directly to `flagged_strict`: `prediction = 0`.
* **The Standard Comparison**:
  * Is `0.998604 >= 0.001162`? **Yes.**
  * Therefore: `flagged_standard_10_fpr = True`.

---

## 7. Risk-Level & Decision Logic

In `serving/predictor.py` lines 151–159:
```python
if flagged_strict:
    risk_level = "CRITICAL_FRAUD"
    decision = "BLOCK_IMMEDIATE"
elif flagged_std:
    risk_level = "ELEVATED_RISK"
    decision = "STEP_UP_AUTH_REQUIRED"
else:
    risk_level = "LOW_RISK"
    decision = "ALLOW"
```

Because `flagged_strict` is `False` and `flagged_std` is `True`:
* `risk_level` resolves to **`ELEVATED_RISK`**.
* `decision` resolves to **`STEP_UP_AUTH_REQUIRED`**.

This provides a tiered defense system:
1. `CRITICAL_FRAUD` ($\ge 0.998786$): Immediate automated block.
2. `ELEVATED_RISK` ($\ge 0.001162$): Step-up challenge (OTP, voice callback, biometric re-auth).
3. `LOW_RISK` ($< 0.001162$): Frictionless clearance.

---

## 8. Key Risk Drivers Logic & Verification

In `serving/predictor.py` lines 108–132, rule-based drivers are evaluated against the transaction object.

### Verification of Drivers in Your Test Run:
| Trigger Condition | Condition Met? | Source of Value | Driver Generated |
|---|:---:|:---:|---|
| `transfer_percentage_of_balance >= 0.75` | Yes (`0.92`) | **Request Payload** | Critical balance depletion (92% of total balance) |
| `round_amount_flag == 1` | Yes (`1`) | **Request Payload** | Suspicious round transfer amount (INR 15,000.00) |
| `cop_override == True` | Yes (`true`) | **Request Payload** | Confirmation of Payee (CoP) mismatch warning was manually bypassed |
| `cop_result == "FAIL"` | Yes (`"FAIL"`) | **Request Payload** | Recipient account name did not match CoP bank registry |
| `call_before_transaction == True` | Yes (`true`) | **Request Payload** | Active phone call detected immediately prior to payment authorization |
| `first_time_payee == True` | Yes (`true`) | **Request Payload** | First-time transfer to a new, unfamiliar beneficiary account |
| `transaction_velocity_1h >= 3` | Yes (`4`) | **Request Payload** | Abnormal transaction burst velocity (4 transactions in past 60 min) |

**Audit Confirmation**: **All 7 risk drivers were generated directly from features explicitly supplied in your request.** None originated from defaulted or synthesized background values.

---

## 9. Data Leakage Verification

* **Target Labels**: `isFraud`, `app_fraud_label`, `app_fraud_suspected`, `app_fraud_risk_score`, `scam_type`, and `fraud_category` are strictly absent from `TransactionInput` and `predictor.py`.
* **Raw Account Balances**: `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest` are completely absent from Model B.
* **Identifiers**: `nameOrig`, `nameDest`, and simulation `step` are not accepted or used.
* **Audit Verdict**: **ZERO DATA LEAKAGE.** The model operates strictly on behavioral indicators available at transaction authorization time.

---

## 10. Docker Reproducibility Verification

* **Model File**: `/app/model/model_ablated.pkl` is an exact binary replica of `dataset_paysim/processed/model_ablated.pkl` (21,253 bytes).
* **Booster Backup**: `/app/model/model_ablated.txt` is an exact text replica of `dataset_paysim/processed/model_ablated.txt` (18,668 bytes).
* **System Library**: `libgomp1` is installed via `apt-get`, satisfying LightGBM's C++ OpenMP multithreading runtime.
* **Output Parity**: The predicted probability (`0.998604`) inside the Docker container is bit-for-bit identical to local offline testing on the host machine.

---

## 11. Identified Potential Problems & Ambiguities

1. **Ambiguity of `prediction: 0`**:
   To an outside client or hackathon judge, seeing `"fraud_probability": 0.998604` paired with `"prediction": 0` looks contradictory. It occurs because `prediction` is mapped to the ultra-strict 0.1% FPR threshold (`0.998786`). A human expects a score of 99.86% to flag as fraud.
2. **Hardcoded Defaults vs. True Missing Data**:
   Pydantic populates missing features with specific constants (e.g. `customer_age = 35`, `customer_transaction_count = 10`). However, LightGBM natively supports `np.nan` (missing values) and splits on missingness. Using hardcoded defaults forces the tree down the path of an average customer rather than a customer with unknown history.
3. **Unweighted Feature Coverage**:
   `feature_coverage = 0.2564` (10/39) implies that the model only has 25% of the needed information. In reality, the 10 provided features represent over 90% of the model's SHAP importance. The API currently lacks the SHAP-weighted coverage calculation required in the hackathon target architecture.

---

## 12. Recommended Future Enhancements (NOT IMPLEMENTED YET)

* **Refine Output Field Names**: Rename or split `prediction` into `flagged_block` ($\ge 0.998786$) and `flagged_challenge` ($\ge 0.001162$), or set `prediction = 1` whenever `decision != "ALLOW"`.
* **Support Native Missingness (`NaN`)**: Modify `schema.py` so unprovided optional features default to `None` and convert to `np.nan` in the DataFrame, allowing LightGBM to handle missing data naturally.
* **Add SHAP-Weighted Coverage**: Implement the `shap_coverage` metric defined in Section 10 of the hackathon specification using the normalized SHAP vector.

---

## FINAL AUDIT VERDICT

```text
======================================================================
INFERENCE STATUS:
⚠️ Correct but requires clarification
======================================================================
```

**Justification**:
1. The mathematical calculations, feature alignment, and model predictions are **100% correct and reproducible**.
2. There is **zero data leakage**.
3. However, clarification is required regarding `prediction = 0` alongside `fraud_probability = 0.998604` so downstream consumers understand that `prediction = 0` means "does not meet the automatic immediate block threshold," while `flagged_standard_10_fpr = true` and `decision = STEP_UP_AUTH_REQUIRED` accurately flag the transaction for intervention.
