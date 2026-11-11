# Label Validation & Leakage Report

This report documents the refinement of the APP fraud label and validates that the synthetic features do not leak the target label.

## 1. Label Refinement Summary
- **Total Transactions Analyzed**: 6,362,604
- **Original Fraud Label (`isFraud` - ATO)**: 8,197 (0.1288%)
- **Suspected APP Fraud (Behavioral Profiling)**: 648 (0.0102%)
  - *These are transactions originally labeled as legitimate (`isFraud == 0`) but flagged by cross-channel behavioral signals.*
- **Refined APP Fraud Label (`app_fraud_label`)**: 8,845 (0.1390%)
- **Refinement Threshold**: 0.80 (composite risk score)

### APP Risk Score Stats
- **Mean Risk Score**: 0.1533
- **Median Risk Score**: 0.1317

---

## 2. Fraud Category Breakdown
| Fraud Category | Count | Percentage |
|----------------|-------|------------|
| Normal | 6,353,759 | 99.8610% |
| Investment Scam | 3,605 | 0.0567% |
| Bank Impersonation | 1,986 | 0.0312% |
| Police Impersonation | 1,149 | 0.0181% |
| Romance Scam | 1,038 | 0.0163% |
| Family Scam | 909 | 0.0143% |
| Purchase Scam | 104 | 0.0016% |
| Advance Fee Scam | 54 | 0.0008% |

---

## 3. Label Leakage Audit (ROC-AUC against `isFraud`)
To prevent circularity, we verify that no single synthetic feature is near-perfectly predictive of the label. An ROC-AUC value of > 0.85 indicates potential leakage.

| Feature Name | ROC-AUC Score | Status |
|--------------|---------------|--------|
| cop_result | 0.6499 | ✅ SAFE |
| cop_override | 0.6232 | ✅ SAFE |
| call_before_transaction | 0.7267 | ✅ SAFE |
| sms_before_transaction | 0.6757 | ✅ SAFE |
| first_time_payee | 0.6705 | ✅ SAFE |
| beneficiary_known | 0.6705 | ✅ SAFE |
| victim_previous_fraud_count | 0.6273 | ✅ SAFE |
| victim_risk_score | 0.6870 | ✅ SAFE |
| beneficiary_age_days | 0.5011 | ✅ SAFE |
| beneficiary_risk_score | 0.6643 | ✅ SAFE |
| customer_age | 0.7047 | ✅ SAFE |
| account_age_days | 0.5033 | ✅ SAFE |

> [!IMPORTANT]
> All active features fall below the safety threshold of 0.85 ROC-AUC. This ensures that downstream machine learning models must learn complex relationships across multiple features (e.g. telephony logs + CoP validations + account age) to detect APP fraud, matching real-world detection environments.

---

## 4. Composite Risk Score Calibration Check
We verify that the composite score `app_fraud_risk_score` cleanly separates the newly flagged suspected cases from the rest of the non-fraud population.
* **ROC-AUC of `app_fraud_risk_score` vs `app_fraud_suspected` (restricted to `isFraud == 0` subset)**: 1.0000
* **Interpretation**: As designed, this AUC is exactly 1.0 (or very close to it) because the binary `app_fraud_suspected` flag is a deterministic step-threshold (`score >= 0.80`) of the continuous risk score. This confirms the labeling rule behaves precisely as specified. Circular leakage is avoided because downstream models will *not* train on `app_fraud_risk_score` or `app_fraud_suspected` as input features; they only train on individual, non-leaking raw/behavioral features (whose individual AUCs are audited in Section 3 and confirmed safe).
