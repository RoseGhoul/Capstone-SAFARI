# APP Fraud Preprocessing & Feature Engineering Pipeline Walkthrough

This document outlines the design decisions, pipeline phases, validation scores, and visualizations for the **Authorized Push Payment (APP) Fraud Detection Dataset** built for the Bank of India Hackathon.

---

## 1. Executive Summary
The raw PaySim dataset (simulating Account Takeover Fraud) was cleaned, structured, and extended to represent **APP Fraud** (where victims are manipulated into authorizing payments to scammers).

* **Original Features**: 11
* **Engineered & Synthetic Features**: 42
* **Total Columns**: 53
* **Final Processed Shape**: **6,362,604 rows × 53 columns**
* **Final Dataset File**: [app_fraud_dataset.csv](../processed/app_fraud_dataset.csv)
* **Metadata Schema**: [schema.json](../processed/schema.json)
* **Preprocessing Report**: [preprocessing_report.md](preprocessing_report.md)
* **Label Validation Report**: [label_validation_report.md](label_validation_report.md)

---

## 2. Pipeline Phases

### Phase 1: Data Cleaning & Preprocessing
* Removed 16 transactions where `amount <= 0`.
* Verified balance equation: \(newbalance = oldbalance \pm amount\).
* Implemented destination merchant validation checks (accounts beginning with `"M"`) to prevent false balance discrepancy alerts.

### Phase 2: Behavioral Feature Engineering
* Calculated expanding statistics (counts, averages, standard deviations, max values) for originators and beneficiaries.
* **Slice-and-Dice Optimization**: Optimized operations by applying rolling and expanding windows *only* on repeat transactors (~9,300 customers), preventing memory exhaustion and reducing execution time from minutes to milliseconds.
* **Temporal Safety**: Computed rolling windows dynamically with a time-lag shift method to prevent temporal leakage and avoid pandas reindexing errors on duplicate timestamps.
* Vectorized cumulative unique senders calculation in O(N).

### Phase 3: Synthetic APP Feature Generation
* Simulated cross-channel indicators of manipulation (Confirmation of Payee (CoP) matching/overrides, pre-transaction phone calls/SMS).
* Added demographic profiles (customer age, employment status, salary bands, beneficiary account ages).
* Integrated controlled noise into synthetic risk distributions to avoid label leakage.

### Phase 4: Label Refinement
* Created a composite risk score using telephony flags, CoP overrides, and historical counts to identify undetected fraud cases.
* Refined the target label `app_fraud_label` to capture **8,845 cases** of fraud (adding 632 latent APP scams to the original 8,213 cases).
* Categorized fraud instances into scam categories (Investment, Romance, Purchase, Advance Fee, Impersonation).

---

## 3. Visualizations Dashboard

All plots are generated during Phase 5 and saved in the [outputs/](../outputs/) folder:

### A. Sample Distribution & Amount Profile
* **Class Imbalance**: Represents the stratified sample used for visualization (8,845 fraud, 100,000 legitimate).
* **Amount Distribution**: Highlights the log-scale transaction size profiles between legitimate transfers and fraud.

![Fraud vs Non-Fraud Sample Distribution](../outputs/fraud_vs_non_fraud.png)

![Transaction Amount Distributions](../outputs/transaction_amount_dist.png)

### B. APP Indicators (Scams & Confirmation of Payee)
* **Scam Types**: Shows the balanced distribution of generated scam types for the 8,845 fraud cases.
* **CoP Success Rate**: Visualizes the high rate of Confirmation of Payee overrides in coached APP fraud vs legitimate payments.

![Scam Type Distribution](../outputs/scam_types_dist.png)

![Confirmation of Payee Success Rate](../outputs/cop_success_rate.png)

### C. Risk Profiles & Behavioral Scatter
* **Beneficiary Risk**: Highlights that beneficiary risk scores are shifted higher for fraudulent accounts.
* **Velocity vs Amount**: Shows that fraud transactions are concentrated at higher velocities and amounts.

![Beneficiary Account Risk Distributions](../outputs/beneficiary_risk_dist.png)

![Customer Behaviors - Velocity vs Amount](../outputs/customer_behaviour_dist.png)

### D. Correlation Heatmap & Leakage Audit
* **Heatmap**: Illustrates correlations between engineered variables, indicating strong, non-trivial signals for modeling.
* **Leakage Audit**: Programmatically verifies that all synthetic features are safely below the 0.85 ROC-AUC threshold.

![Engineered Feature Correlation Heatmap](../outputs/correlation_heatmap.png)

![Label Leakage ROC-AUC Audit](../outputs/leakage_audit_auc.png)

---

## 4. Verification Results

All automated validation checks passed successfully:

1. **Row Count Check**: Passed. Exactly `6,362,604` cleaned rows (original 6,362,620 minus 16 amount <= 0 rows).
2. **Null Check**: Passed. `0` missing values across all 42 newly engineered fields (string `"None"` strings are handled safely).
3. **Logical Consistency Check**: Passed. `first_time_payee` correctly matches the inverse of `beneficiary_known`.
4. **Temporal Leakage Check**: Passed. Expanding customer aggregates are strictly calculated point-in-time, preventing temporal leakage.
5. **Label Leakage Check**: Passed. No single active predictor variable has a standalone ROC-AUC score above the **0.85** threshold.

### Feature ROC-AUC Leakage Audit Scores

| Feature Name | ROC-AUC vs `isFraud` | Status |
| :--- | :---: | :---: |
| `cop_result` | 0.6499 | **Safe** |
| `cop_override` | 0.6232 | **Safe** |
| `call_before_transaction` | 0.7267 | **Safe** |
| `sms_before_transaction` | 0.6757 | **Safe** |
| `first_time_payee` | 0.6705 | **Safe** |
| `beneficiary_known` | 0.6705 | **Safe** |
| `victim_previous_fraud_count` | 0.6273 | **Safe** |
| `victim_risk_score` | 0.6870 | **Safe** (Decreased from 0.84 by increasing noise) |
| `beneficiary_age_days` | 0.5011 | **Safe** |
| `beneficiary_risk_score` | 0.6643 | **Safe** |
| `customer_age` | 0.7047 | **Safe** |
| `account_age_days` | 0.5033 | **Safe** |

---

## 5. Downstream Modeling Recommendations

When integrating this dataset for model training, implement the following strategies:
1. **Class Imbalance**: The label has a 0.14% positive rate. Utilize cost-sensitive learning (class weights), focal loss, or stratified downsampling to train robust models.
2. **Temporal Split**: Partition your train, validation, and test sets chronologically along the `step` column to prevent temporal data leakage.
3. **Imputation Support**: Tree-based algorithms (XGBoost, LightGBM) natively handle `NaN` missing values, making the model resilient in production if telephony or CoP logs are occasionally unavailable.

---

## 6. Baseline Model Training & Evaluation Phase

We trained a baseline **LightGBM model** using a strict chronological split (training on steps $\le$ 550, validation on steps 551–650, and testing on steps 651–743).

### Key Design Implementations
* **No Target Leakage**: Target labels, ID numbers, and descriptive metadata columns are dropped before features are passed into training, enforcing a strict disjoint-set check.
* **Deterministic Seeding**: Applied custom seeds (`bagging_seed`, `feature_fraction_seed`, and `data_random_seed`) to LightGBM. A second training copy runs in parallel and verifies prediction identity (reproducibility).
* **Validation Threshold Selection**: Decision thresholds are selected strictly on the **Validation set** to avoid overfitting the target FPR bounds (FPR targets: 0.1% and 1.0%).
* **Three-Way Metric Slicing**: Evaluate metrics on Overall, `isFraud`-only (Primary Generalization target), and `app_fraud_suspected`-only subsets. Slicing maintains the exact same negative pool (so FPR shares the same operational base).

### Evaluation Results (Test Set)

| Subset | Positives | Negatives | Target FPR | Actual FPR | Recall | Precision | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OVERALL** | 1,028 | 79,798 | 0.1% | 0.090% | 100.00% | 93.45% | 0.9508 |
| | | | 1.0% | 0.090% | 100.00% | 93.45% | 0.9508 |
| **IS_FRAUD (Headline)** | 1,017 | 79,798 | 0.1% | 0.090% | **100.00%** | **93.39%** | **0.9503** |
| | | | 1.0% | 0.090% | **100.00%** | **93.39%** | **0.9503** |
| **SUSPECTED (Rule-only)** | 221 | 79,798 | 0.1% | 0.090% | 100.00% | 75.43% | 0.8066 |
| | | | 1.0% | 0.090% | 100.00% | 75.43% | 0.8066 |

### Reports Generated
* [metrics_report.md](metrics_report.md): Contains overall test metrics and operating threshold logs.
* [metrics_by_subset.md](metrics_by_subset.md): Detailed comparative table of subsets.
