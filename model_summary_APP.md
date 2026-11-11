# Executive Summary: Behavioral APP Fraud Detection Model

Our project successfully delivers a production-grade, leak-free **LightGBM classifier (Model B)** to detect **Authorized Push Payment (APP) Fraud** on a dataset of **6,362,604 transactions**. 

The model achieves **93.12% Recall** on unseen test data while maintaining a strict **0.1% False Positive Rate (FPR)** target (meaning only 1 in 1,000 legitimate transactions are flagged).

---

## 1. Features Considered (39 Total Features)

To prevent target leakage and simulator cheating, the model was trained strictly without raw account balances. The feature set is broken down as follows:

### Raw Transaction Features (3)
* `type`: The transaction type (e.g. PAYMENT, TRANSFER, CASH_OUT).
* `amount`: The financial value of the transfer.
* `isFlaggedFraud`: Original simulator business rule flag (alert on transfers > 200,000).

### Time & Temporal Context Features (3)
* `transaction_hour`: Hour of the day the transaction occurred.
* `transaction_day`: Day of the month.
* `is_weekend`: Binary flag indicating if the transfer was done on a weekend.

### Customer Historical Features (7)
* `customer_transaction_count`: Total historical transactions sent by this customer.
* `customer_avg_transaction`: Historical average transfer size for the customer.
* `customer_std_transaction`: Standard deviation of customer transfer sizes.
* `customer_max_transaction`: Maximum transfer size historically sent by the customer.
* `customer_amount_zscore`: Z-score measuring current amount deviation from historical average.
* `amount_vs_average_ratio`: Ratio of current transaction amount to customer's historical average.
* `days_since_first_transaction`: Total days since the customer profile was created in the system.

### Beneficiary Historical Features (6)
* `beneficiary_transaction_count`: Total incoming transactions received by the beneficiary account.
* `beneficiary_total_received`: Total sum of funds received historically by the beneficiary account.
* `beneficiary_avg_received`: Historical average size of inbound transfers.
* `beneficiary_unique_senders`: Total unique sending accounts that have paid this beneficiary.
* `is_new_beneficiary`: Binary flag indicating if the recipient account was created on the current step.
* `beneficiary_known`: Indicates if this customer has previously sent money to this beneficiary.

### Velocity & Alert Features (7)
* `balance_change_ratio`: Mismatch ratio between requested transfer size and actual balance drop.
* `transfer_percentage_of_balance`: Fraction of the customer's current balance being transferred.
* `large_transfer_flag`: High-amount outlier flag based on general transaction distributions.
* `round_amount_flag`: Binary flag indicating if the amount is an exact rounded number (e.g. multiples of 1,000 with zero cents).
* `high_risk_amount_flag`: Indicates if the amount fits typical APP fraud scenario value bands.
* `transaction_velocity_1h`: Total transactions initiated by the customer in the last hour.
* `transaction_velocity_24h`: Total transactions initiated by the customer in the last 24 hours.

### Customer Demographics & Profile (5)
* `customer_age`: Estimated age of the customer.
* `account_age_days`: tenure of customer account in days.
* `salary_band`: Income bracket estimation.
* `employment_status`: Job class (e.g., student, employed, retired, unemployed).
* `victim_previous_fraud_count`: Number of times the customer has previously been scammed.

### Beneficiary Profile Features (3)
* `beneficiary_age_days`: Account tenure of the recipient.
* `beneficiary_risk_score`: Aggregated inbound risk probability for the beneficiary account.
* `first_time_payee`: Indicates a brand-new pairing with no prior history between sender and recipient.

### Confirmation of Payee & Communication Context (5)
* `cop_result`: Name verification matching check (PASS/FAIL).
* `cop_override`: Binary flag indicating if the customer ignored the CoP failure warning and manually bypassed it.
* `call_before_transaction`: Active phone call log activity immediately prior to the transfer.
* `sms_before_transaction`: Active SMS text exchange immediately prior to the transfer.
* `victim_risk_score`: Demographic probability of falling victim to phishing/social engineering.

---

## 2. Sequential Steps Taken in the Project

### Phase 1: Data Cleaning
* Checked balance equations and filtered out invalid records (amounts $\le$ 0).
* Handled merchant destination exclusions (merchants do not track balance fields in the simulator).

### Phase 2: Behavioral Feature Engineering
* Generated customer and beneficiary historical baselines using expanding window aggregates.
* Calculated rolling transaction frequency counters (`transaction_velocity_1h`, `transaction_velocity_24h`) to capture high-pressure velocity anomalies.

### Phase 3: Synthetic APP Scenario Generation
* Integrated simulated external indicators (Confirmation of Payee mismatches, manual overrides, and telephony call/SMS logging) to mimic real-world bank scenario datasets.

### Phase 4: Label Refinement & Disjoint Subset Audit
* Refined the target label to include newly flagged APP fraud cases (name mismatch, bypass of warnings, and balance depletion).
* Enforced target disjoint conditions to ensure `isFraud` (ATO) and `app_fraud_suspected` (APP) cases are mutually exclusive.

### Phase 5: Automated Target-Leakage Verification
* Implemented safety assertions to guarantee expanding aggregate metrics do not look ahead in time (zero look-ahead leakage).
* Verified that all feature ROC-AUC scores fell safely below the **0.85 leakage threshold**, confirming no single variable acts as a target shortcut.

### Phase 6: Model Ablation Diagnostic (Full vs. Ablated)
* Conducted a comparative study between **Model A (Full)** and **Model B (Ablated)**.
* Proved via global **SHAP feature importances** that Model A "cheats" on a simulator balance-drain shortcut (`newbalanceOrig == 0`).
* Dropped raw balance columns to train **Model B**, forcing the model to learn behavioral features.

### Phase 7: Temporal Split & Deterministic Training
* Implemented a chronological split (**6.1M train rows**, **115K validation rows**, and **80K test rows**).
* Set strict random, bagging, and feature fraction seeds to ensure bit-wise model reproducibility.
* Selected operating decision thresholds strictly on the validation set targeting **0.1% FPR** (`0.998786`) and **1.0% FPR** (`0.001162`).
* Applied thresholds to the test split exactly once to record final metrics.

---

## 3. Performance Summary (Model B)

### Test Set Metrics (80,826 Rows)
* **At 0.1% FPR Target**: **93.12% Recall** (with an outstanding **91.06% Precision**).
* **At 1.0% FPR Target**: **99.61% Recall** (71.34% Precision).
* **PR-AUC (Precision-Recall Area Under Curve)**: **0.8576** (Primary generalization target).

### Top 4 SHAP Feature Drivers
1. **`transfer_percentage_of_balance`** (SHAP: **137.49**) - Draining a massive portion of current balance.
2. **`round_amount_flag`** (SHAP: **77.78**) - Exact rounded transfers (e.g. $5,000) characteristic of scams.
3. **`amount`** (SHAP: **65.26**) - High absolute transfer values.
4. **`cop_override`** (SHAP: **0.07**) - Manually bypassing payee mismatches.
