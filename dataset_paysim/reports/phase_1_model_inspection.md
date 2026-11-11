# Phase 1 Model Inspection Report: Fraud-Detection Integration

This report documents the status, metadata, and files of the four fraud-detection models planned for the integration layer: **APP**, **ATO**, **Mule**, and **NPA**. 

As per the integration instructions, we have performed an automated inspection of the workspace to assess model readiness.

---

## 1. APP (Authorized Push Payment) Model — STATUS: READY
Our team's APP model is fully trained, serialized, and documented.

* **Model File**: `dataset_paysim/processed/model_ablated.pkl` (Estimator pickle) & `model_ablated.txt` (Booster text)
* **Model Type**: LightGBM Classifier (`LGBMClassifier` from `lightgbm` package)
* **Required Features**: **39 features** (excluding raw balance columns to prevent leakage).
* **Feature Ordering**:
  1. `type`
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
  28. `salary_band`
  29. `employment_status`
  30. `beneficiary_age_days`
  31. `beneficiary_risk_score`
  32. `cop_result`
  33. `cop_override`
  34. `call_before_transaction`
  35. `sms_before_transaction`
  36. `victim_previous_fraud_count`
  37. `victim_risk_score`
  38. `beneficiary_known`
  39. `first_time_payee`
* **Preprocessing Requirements**: 
  * Categorical string columns (`type`, `cop_result`, `salary_band`, `employment_status`) must be cast to pandas `category` dtype.
  * Missing value handling: Natively handled by LightGBM (No separate imputer object required).
  * Feature scaling: Not required (LightGBM is tree-based and invariant to scaling).
* **Expected Input Format**: `pandas.DataFrame` or `numpy.ndarray` containing 39 features in the exact ordering.
* **Output Format**: Probability (`[0.0, 1.0]` float via `predict_proba()`) and predicted binary class (`0/1` via `predict()`).
* **predict_proba() Availability**: Yes, fully supported.
* **Preprocessing Bundled**: Yes, LightGBM handles categorization and missing values natively within the model state.
* **Dependencies**: `lightgbm`, `scikit-learn`, `pickle`, `pandas`, `numpy`
* **Available Validation/Test Metrics**:
  * Test ROC-AUC: `0.9967`
  * Test PR-AUC: `0.8576` (Primary Generalization)
  * Recall at 0.1% target FPR: **93.12%**
  * Precision at 0.1% target FPR: **91.06%**
  * F1-Score at 0.1% target FPR: **0.9206**
  * Operating Threshold: `0.998786` (for 0.1% target FPR)
* **Available SHAP Information**: Yes. Global mean absolute SHAP values are extracted (e.g., `transfer_percentage_of_balance` = 137.49, `round_amount_flag` = 77.78, etc.).

---

## 2. ATO (Account Takeover) Model — STATUS: MISSING
* **Model File**: **MISSING** (No `.pkl` or `.joblib` file located in the workspace).
* **Model Type**: Unknown
* **Required Features**: Unknown
* **Feature Ordering**: Unknown
* **Preprocessing**: Unknown
* **Dependencies**: Unknown
* **Prediction Interface**: Unknown
* **Available SHAP Information**: **MISSING**
* **Available Performance Metrics**: **MISSING**

---

## 3. Mule Model — STATUS: MISSING
* **Model File**: **MISSING** (No `.pkl` or `.joblib` file located in the workspace).
* **Model Type**: Unknown
* **Required Features**: Unknown
* **Feature Ordering**: Unknown
* **Preprocessing**: Unknown
* **Dependencies**: Unknown
* **Prediction Interface**: Unknown
* **Available SHAP Information**: **MISSING**
* **Available Performance Metrics**: **MISSING**

---

## 4. NPA (Non-Performing Asset) Model — STATUS: MISSING
* **Model File**: **MISSING** (No `.pkl` or `.joblib` file located in the workspace).
* **Model Type**: Unknown
* **Required Features**: Unknown
* **Feature Ordering**: Unknown
* **Preprocessing**: Unknown
* **Dependencies**: Unknown
* **Prediction Interface**: Unknown
* **Available SHAP Information**: **MISSING**
* **Available Performance Metrics**: **MISSING**

---

## Summary of Missing Information for Teammates
To proceed past Phase 1 and build a functioning integration layer for all four models, we require our teammates to provide the following information using the **Team Model Integration Form**:

1. **Model Files**: The serialized `.pkl` or `.joblib` files for **ATO**, **Mule**, and **NPA**.
2. **Feature Schema**: The exact list and order of feature names expected by each model's `.predict()` method.
3. **Preprocessing Code**: Any scalers, encoders, or imputers used (or standard Python preprocessing scripts).
4. **Performance Metrics**: PR-AUC, ROC-AUC, Recall, Precision, and validation thresholds.
5. **SHAP values**: Global feature importances for normalized weighting calculations.
