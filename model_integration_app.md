# TEAM MODEL INTEGRATION FORM: APP FRAUD MODEL (MODEL B)

### Dataset
1. **Dataset name**: PaySim APP Fraud Dataset
2. **What does one row represent?**: A single transaction (a financial transfer or cash-out event).
3. **Number of rows**: 6,362,604
4. **Number of original features**: 11 original columns in the raw PaySim simulator.
5. **Target**: `app_fraud_label`
6. **Positive classes**: APP Fraud (1) — combines original simulator fraud (`isFraud == 1`) and newly flagged suspected cases (`app_fraud_suspected == 1` where `isFraud == 0`).
7. **Negative class**: Legitimate transaction (0).

---

### Final Model
8. **Model algorithm**: LightGBM (LGBMClassifier - Gradient Boosting Decision Tree).
9. **Final number of input features**: 39 features (Model B - Ablated Feature Set, raw balances removed).
10. **Exact final feature list**:
    ```text
    ['type', 'amount', 'isFlaggedFraud', 'transaction_hour', 'transaction_day', 'is_weekend', 
     'customer_transaction_count', 'customer_avg_transaction', 'customer_std_transaction', 
     'customer_max_transaction', 'customer_amount_zscore', 'amount_vs_average_ratio', 
     'days_since_first_transaction', 'beneficiary_transaction_count', 'beneficiary_total_received', 
     'beneficiary_avg_received', 'beneficiary_unique_senders', 'is_new_beneficiary', 
     'balance_change_ratio', 'transfer_percentage_of_balance', 'large_transfer_flag', 
     'round_amount_flag', 'high_risk_amount_flag', 'transaction_velocity_1h', 'transaction_velocity_24h', 
     'customer_age', 'account_age_days', 'salary_band', 'employment_status', 'beneficiary_age_days', 
     'beneficiary_risk_score', 'cop_result', 'cop_override', 'call_before_transaction', 
     'sms_before_transaction', 'victim_previous_fraud_count', 'victim_risk_score', 
     'beneficiary_known', 'first_time_payee']
    ```
11. **Feature dictionary/meaning (Top SHAP Drivers)**:
    * `transfer_percentage_of_balance`: Numeric (0.0 to 1.0) | Fraction of originator's balance transferred. *(High value = Scam indicator)*
    * `round_amount_flag`: Binary (0/1) | Indicates transfer of rounded value (e.g. $5,000 with zero cents). *(High value = Scam indicator)*
    * `amount`: Numeric (INR) | Absolute financial value of the transfer.
    * `cop_override`: Binary (0/1) | User ignored and manually bypassed the Confirmation of Payee mismatch alert.
    * `cop_result`: Categorical (PASS/FAIL) | Result of beneficiary name matching check.
    * `transaction_velocity_1h`: Numeric | Number of transactions initiated by the customer in the last hour.
12. **Preprocessing pipeline**:
    * **Data Cleaning**: Remove transactions with amount $\le$ 0; flag merchant destination types.
    * **Feature Engineering**: Compute expanding customer/beneficiary transaction history and rolling velocities.
    * **APP Context Enrichment**: Generate synthetic flags (CoP checking outcomes, warning bypasses, telephony call/SMS logging).
    * **Type Casting**: Categorical string columns (`type`, `cop_result`, `salary_band`, `employment_status`) are cast to pandas `category` dtype for native LightGBM processing.
13. **Saved preprocessing objects**: None required. Because LightGBM natively splits categoricals using `category` dtype and handles missing values (`NaN`) natively via default tree splits, we do not require separate saved scaling (`StandardScaler`) or imputation (`SimpleImputer`) pickle objects.
14. **Model file**: 
    * Native Booster: [model_ablated.txt](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/dataset_paysim/processed/model_ablated.txt)
    * Python Pickle: [model_ablated.pkl](file:///C:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/dataset_paysim/processed/model_ablated.pkl)

---

### Output
15. **Output type**: Probability (`[0.0, 1.0]` float) + Predicted Class (`0/1` binary flag).
16. **Output range**: `[0.0, 1.0]`
17. **Meaning of score**: Raw classifier probability of the transaction being APP Fraud.
18. **Final threshold**:
    * **0.1% FPR Target**: `0.998786` (1 false alarm per 1,000 transactions).
    * **1.0% FPR Target**: `0.001162` (1 false alarm per 100 transactions).

---

### Performance (Test Set: 80,826 Rows)
19. **Validation ROC-AUC**: `0.9997`
20. **Validation PR-AUC**: `0.8567`
21. **Validation F1**: `0.9206` (at 0.1% FPR threshold)
22. **Test ROC-AUC**: `0.9967`
23. **Test PR-AUC**: `0.8576` (Primary Generalization subset)
24. **Test precision**: **91.06%** (at 0.1% FPR target)
25. **Test recall**: **93.12%** (at 0.1% FPR target)
26. **Test F1**: **0.9206** (at 0.1% FPR target)
27. **Confusion matrix (Test Set at 0.1% FPR)**:
    * **True Positives (TP)**: 956
    * **False Positives (FP)**: 93
    * **True Negatives (TN)**: 79,705
    * **False Negatives (FN)**: 72

---

### Explainability
28. **Top 10 SHAP features**:
    1. `transfer_percentage_of_balance` (SHAP: **137.49**)
    2. `round_amount_flag` (SHAP: **77.78**)
    3. `amount` (SHAP: **65.26**)
    4. `balance_change_ratio` (SHAP: **16.22**)
    5. `customer_avg_transaction` (SHAP: **7.99**)
    6. `beneficiary_transaction_count` (SHAP: **3.89**)
    7. `type` (SHAP: **0.73**)
    8. `days_since_first_transaction` (SHAP: **0.47**)
    9. `customer_age` (SHAP: **0.23**)
    10. `cop_result` (SHAP: **0.21**)
29. **SHAP values**: Listed in brackets above.
30. **3–5 representative SHAP cases**:
    * **Case A (Legit card payment)**: Amount = $15.50, CoP = PASS. Top SHAP contributors push probability downward to `0.0008` (Legitimate).
    * **Case B (Investment Scam)**: Amount = $5,000 (round), CoP = FAIL, Override = True, call log = Active. Top SHAP contributors (`transfer_percentage_of_balance` and `round_amount_flag`) push probability upward to `0.9986` (Fraud).
    * **Case C (Romance Scam)**: Amount = $3,000 (round), CoP = FAIL, Override = True, call/SMS log = Active, balance depletion = 98%. SHAP values push probability to `0.9993` (Correctly Flagged).
31. **False-positive examples**: Legitimate customers conducting a large, round transfer to a new peer recipient on a weekend without prior history.
32. **False-negative examples**: Fraudulent transfers where the victim is scammed out of a small portion of their money (low balance depletion percent, e.g. < 10%), resulting in a score that falls slightly below the threshold (e.g. `0.9986`).

---

### Integration
33. **Which features are available at inference time?**: All 39 features are calculated at the real-time API gateway.
34. **Which features are mandatory?**: `type`, `amount`, `cop_result`, `cop_override`, `call_before_transaction`, and `sms_before_transaction`.
35. **Which features can be missing?**: Historical aggregates (e.g., `customer_avg_transaction`, `beneficiary_avg_received`, `customer_std_transaction`) can be passed as `NaN`.
36. **Can the model accept a standardized JSON input?**: Yes, it can accept a flat JSON mapping transaction keys to values.
37. **What preprocessing is required before inference?**: Casting string categoricals (`type`, `cop_result`, `salary_band`, `employment_status`) to category dtype.
38. **Can the model return probability + class in one API response?**: Yes.
39. **Can you provide predictions for 4 common test cases?**:
    * Case 1 (Clearly Legitimate): Probability = **`0.00083`** (Class: **0**)
    * Case 2 (Clearly Fraudulent - Account Emptied): Probability = **`1.00000`** (Class: **1**)
    * Case 3 (Suspicious/Ambiguous - Borderline APP): Probability = **`0.99866`** (Class: **0** - missed threshold by 0.0001)
    * Case 4 (Coached APP Scam - Override): Probability = **`0.99932`** (Class: **1**)

---

# app_model_card.json

```json
{
  "model_details": {
    "model_name": "PaySim APP Fraud Detection (Model B)",
    "algorithm": "LightGBM Classifier",
    "version": "1.0.0",
    "framework": "Scikit-learn / LightGBM",
    "developer": "APP Fraud Team"
  },
  "dataset": {
    "dataset_name": "PaySim APP Fraud Dataset",
    "entity_level": "transaction",
    "train_rows": 6166013,
    "validation_rows": 115765,
    "test_rows": 80826,
    "positive_class_ratio": "0.1083%"
  },
  "schema": {
    "feature_count": 39,
    "exclude_cols": [
      "nameOrig", "nameDest", "scam_type", "fraud_category", 
      "isFraud", "app_fraud_suspected", "app_fraud_risk_score", 
      "app_fraud_label", "is_merchant_dest", "step_as_timestamp", "step"
    ],
    "categorical_features": ["type", "cop_result", "salary_band", "employment_status"]
  },
  "thresholds": {
    "target_0.1_fpr": 0.998786,
    "target_1.0_fpr": 0.001162
  },
  "metrics": {
    "test_roc_auc": 0.9967,
    "test_pr_auc": 0.8576,
    "recall_at_01_fpr": "93.12%",
    "precision_at_01_fpr": "91.06%"
  },
  "saved_files": {
    "booster_txt": "dataset_paysim/processed/model_ablated.txt",
    "estimator_pkl": "dataset_paysim/processed/model_ablated.pkl"
  }
}
```
