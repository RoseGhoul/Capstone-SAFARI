# Model Training & Comparative Leakage Audit Report

This report compares **Model A (Full Feature Set)** and **Model B (Ablated Feature Set - No Raw Balances)**. It documents threshold selections, global test metrics, and SHAP feature importances to diagnose simulator shortcut effects.

## 1. Operating Threshold Decisions
Decision thresholds were selected strictly on the **Validation split** to prevent test overfitting:

### Model A (Full Features)
- **0.1% FPR Target Threshold**: `1.000000`
- **1.0% FPR Target Threshold**: `1.000000`

### Model B (Ablated Features)
- **0.1% FPR Target Threshold**: `0.998786`
- **1.0% FPR Target Threshold**: `0.001162`

---

## 2. Model Performance Comparison
Overall evaluation metrics computed on the **Test split**:

### At 0.1% False Positive Rate (FPR)
* **Model A (Full)**: FPR = 0.0902%, Recall = 100.0000%, Precision = 93.4545%, F1 = 0.9662
* **Model B (Ablated)**: FPR = 0.1165%, Recall = 92.9961%, Precision = 91.1344%, F1 = 0.9206

### At 1.0% False Positive Rate (FPR)
* **Model A (Full)**: FPR = 0.0902%, Recall = 100.0000%, Precision = 93.4545%, F1 = 0.9662
* **Model B (Ablated)**: FPR = 0.5100%, Recall = 99.6109%, Precision = 71.5584%, F1 = 0.8329

### General Classification Performance
* **Model A (Full)**: PR-AUC = 0.9508, ROC-AUC = 0.9997
* **Model B (Ablated)**: PR-AUC = 0.8567, ROC-AUC = 0.9967

---

## 3. SHAP Feature Importance Analysis
SHAP (SHapley Additive exPlanations) values computed on a sample of 1,000 test transactions reveal which features drive predictions:

### Model A (Full Features)
| Rank | Feature Name | Mean Absolute SHAP Value |
|:---:|--------------|:------------------------:|
| 1 | `balance_change_ratio` | 2.043089 |
| 2 | `newbalanceOrig` | 1.968009 |
| 3 | `amount` | 0.146313 |
| 4 | `transfer_percentage_of_balance` | 0.141797 |
| 5 | `cop_override` | 0.093402 |
| 6 | `oldbalanceDest` | 0.079916 |
| 7 | `transaction_velocity_24h` | 0.056403 |
| 8 | `customer_age` | 0.052104 |
| 9 | `transaction_day` | 0.037000 |
| 10 | `round_amount_flag` | 0.036678 |
| 11 | `cop_result` | 0.035957 |
| 12 | `beneficiary_risk_score` | 0.007267 |
| 13 | `newbalanceDest` | 0.003448 |
| 14 | `victim_risk_score` | 0.003410 |
| 15 | `transaction_hour` | 0.003390 |

### Model B (Ablated Features - Raw Balances Removed)
| Rank | Feature Name | Mean Absolute SHAP Value |
|:---:|--------------|:------------------------:|
| 1 | `transfer_percentage_of_balance` | 137.490011 |
| 2 | `round_amount_flag` | 77.789041 |
| 3 | `amount` | 65.261717 |
| 4 | `balance_change_ratio` | 16.218235 |
| 5 | `customer_avg_transaction` | 7.994116 |
| 6 | `beneficiary_transaction_count` | 3.890848 |
| 7 | `type` | 0.734414 |
| 8 | `days_since_first_transaction` | 0.473750 |
| 9 | `customer_age` | 0.226684 |
| 10 | `cop_result` | 0.206443 |
| 11 | `sms_before_transaction` | 0.109985 |
| 12 | `beneficiary_avg_received` | 0.109891 |
| 13 | `cop_override` | 0.072110 |
| 14 | `transaction_day` | 0.064382 |
| 15 | `victim_risk_score` | 0.052378 |
