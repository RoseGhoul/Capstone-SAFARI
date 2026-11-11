# Bank of India Hackathon — Authorized Push Payment (APP) Fraud Detection Pipeline

This project builds a modular, production-quality data preprocessing and feature engineering pipeline to extend the PaySim transaction simulator dataset for **Authorized Push Payment (APP) Fraud** detection.

---

## 1. Project Background: APP Fraud vs. Account Takeover (ATO)

* **Account Takeover (ATO) Fraud** (PaySim's original target): A hacker steals credentials, gains access to a legitimate customer account, and drains the funds (e.g. cash out or transfer).
* **Authorized Push Payment (APP) Fraud**: A victim is deceived (via social engineering) into authorizing a payment themselves to an account controlled by the fraudster.

Because the victim willingly authorizes the payment, standard ATO detection rules (e.g., login geography or device anomalies) fail. Detecting APP fraud requires looking at **behavioral context, cross-channel communication signals (telephony logs), Confirmation of Payee (CoP) responses, and beneficiary (mule account) profiles**.

---

## 2. Directory Structure

```
dataset_paysim/
│
├── original/
│   └── dataset_paysim.csv         # Original raw CSV (6.36M rows, 11 columns)
├── processed/
│   ├── app_fraud_dataset.csv      # Output processed dataset with all features
│   └── schema.json                # Complete data dictionary for model ingestion
├── reports/
│   ├── preprocessing_report.md    # Summary of Phase 1 cleaning & checks
│   ├── label_validation_report.md # Summary of Phase 4 labels and leakage audit
│   └── pipeline.log               # Pipeline execution logs
├── outputs/                       # Visualizations (.png)
│   ├── fraud_vs_non_fraud.png
│   ├── transaction_amount_dist.png
│   ├── scam_types_dist.png
│   ├── cop_success_rate.png
│   ├── beneficiary_risk_dist.png
│   ├── customer_behaviour_dist.png
│   ├── correlation_heatmap.png
│   └── leakage_audit_auc.png
├── config.py                      # Global paths and parameters
├── utils.py                       # Logging, execution timers, and leakage validators
├── preprocessing.py               # Phase 1: Data cleaning and sanity checks
├── feature_engineering.py         # Phase 2: Behavioral feature calculations
├── synthetic_app_features.py      # Phase 3: Noisy synthetic APP scenario signals
├── labeling.py                    # Phase 4: Composite risk profiling & labels
├── eda.py                         # Phase 5: EDA and visualization generation
├── validate.py                    # Phase 6: Automated verification & checks
├── run_pipeline.py                # Main pipeline orchestrator script
└── README.md                      # Project documentation (this file)
```

---

## 3. How to Run

To run the pipeline from the project root (`c:\Users\Harsh\OneDrive\Desktop\BOI_Hackathon`):

1. **Activate the virtual environment**:
   ```powershell
   .\venv\Scripts\activate
   ```
2. **Execute the pipeline**:
   ```bash
   python dataset_paysim/run_pipeline.py
   ```
This will automatically execute the modules sequentially. Intermediate logs are written to `reports/pipeline.log`.

---

## 4. Feature Dictionary & Fraud Relevance

The pipeline generates **42 engineered and synthetic columns** on top of the original **11 columns** of the PaySim dataset, resulting in a final shape of **6,362,604 rows × 53 columns**.

### Original Features (11)
* `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`.

### Phase 2: Customer Behaviour Features (7)
* `transaction_hour`: Hour of the transaction `(0-23)`. Scammers often coach victims to make payments during specific high-pressure hours.
* `transaction_day`: Day of the simulation `(1-31)`.
* `is_weekend`: Weekend indicator. Fraud is more prevalent during periods where bank staff are less available to intercept.
* `customer_transaction_count`: Number of prior transactions by this customer. Legitimate users have established frequencies.
* `customer_avg_transaction`, `customer_std_transaction`, `customer_max_transaction`: Expanding historical amount statistics. Scams often involve transferring amounts that deviate significantly from a customer's typical profile.
* `customer_amount_zscore` / `amount_vs_average_ratio`: Measures how anomalous a transaction amount is compared to the customer's typical spending habits.

### Phase 2: Beneficiary Behaviour Features (7)
* `beneficiary_transaction_count`: Total transactions received. Scammer mule accounts are typically newly created or inactive.
* `beneficiary_total_received` / `beneficiary_avg_received`: Historical volumes. Mule accounts rarely receive large amounts historically.
* `beneficiary_unique_senders`: Number of unique senders. A sudden surge of unique senders indicates a honey-pot mule account.
* `is_new_beneficiary`: True if this is the destination's first transaction. High-risk indicator for APP fraud.
* `beneficiary_age_days`: Age of the beneficiary account. Fraudulent accounts (mules) are typically young.
* `beneficiary_risk_score`: Combined risk indicator of the destination.

### Phase 2: Transaction Behaviour Features (6)
* `balance_change_ratio`: Checks if the balance decreased by exactly the transaction amount.
* `transfer_percentage_of_balance`: Percent of sender's balance drained. Victims of investment or romance scams are often coerced into draining their entire account balance (ratio close to 1.0).
* `large_transfer_flag`: Large TRANSFERS (> 200,000).
* `round_amount_flag`: Transaction is a round number (multiple of 100 or 1000). Legitimate purchases contain cents and random figures, while scams are usually rounded sums (e.g. $5,000 for a purchase or investment).
* `high_risk_amount_flag`: Flag for amounts > 50,000.
* `transaction_velocity_1h` / `transaction_velocity_24h`: Number of other transactions in the past 1/24 hours. A sudden burst of payments indicates panic or coaching by a scammer.

### Phase 3: Synthetic APP Cross-Channel Features (7)
* `scam_type`: Descriptive category (Romance, Investment, Impersonation, Purchase, etc.).
* `cop_result`: Confirmation of Payee match result (PASS/FAIL). Failed matches (mismatched names) are critical indicators of fraud.
* `cop_override`: True if the customer ignores a CoP warning. Scammers coach victims to bypass warnings by claiming the bank warning is "standard procedure".
* `call_before_transaction` / `sms_before_transaction`: Telephony log indicator. Impersonation scams involve active phone call interactions immediately before the transfer.
* `victim_previous_fraud_count` / `victim_risk_score`: Historical vulnerability. Fraud victims are frequently re-targeted.
* `beneficiary_known` / `first_time_payee`: If the originator has paid this destination before. 95%+ of APP fraud goes to first-time payees.

### Phase 4: Refined APP Fraud Labels (3)
* `app_fraud_risk_score`: Calculated via a composite behavioral formula representing overall risk.
* `app_fraud_suspected`: Suspected APP fraud cases identified by cross-channel profiling (score >= 0.80).
* `app_fraud_label`: Final refined fraud target (combining original ATO fraud cases and newly flagged APP fraud cases).
* `fraud_category`: Detailed category mapping (Normal or specific scam type).

---

## 5. Architectural & Performance Design Decisions

* **No Temporal Leakage**: Expanding features (means, counts, maxes) are computed chronologically using `shift(1)`. This ensures that a transaction's features only represent data available *before* the transaction took place, avoiding future leakage.
* **Slice-and-Dice Optimization**: Groupby operations on 6.36 million rows can take several minutes and exhaust system memory. Since 99.8% of originators in PaySim transact only once, we initialize defaults globally and run cumulative group operations *only* on the tiny subset of repeat users (~18k rows), reducing execution time from minutes to milliseconds.
* **Vectorized Unique Senders**: Beneficiary unique sender count is calculated in O(N) using `.duplicated()` and `cumsum()`, bypassing expensive expanding window functions.
* **Label Leakage Protection**: Synthetic columns are generated using a **base rate + noisy, bounded fraud lift** rather than a deterministic split. Leakage is verified programmatically via AUC limits to ensure downstream models learn multi-channel patterns rather than single-column leaks.

---

## 6. Downstream Modeling Guidelines

If you or your teammates are training machine learning models on this dataset, keep these critical guidelines in mind:

### A. Severe Class Imbalance
The dataset contains **8,845** fraudulent transactions out of **6,362,604** total rows (~0.14% fraud rate).
* **Do NOT use standard cross-entropy loss without adjustments.**
* Use algorithms that natively handle class imbalance (e.g. `scale_pos_weight` in XGBoost/LightGBM, or downsampling legitimate transactions to a manageable ratio like 10:1 or 100:1).
* Optimize for fraud-centric metrics like **PR-AUC (Precision-Recall Area Under Curve)**, **F1-Score**, and **Recall at 1% False Positive Rate (FPR)**, rather than Accuracy or ROC-AUC.

### B. Temporal Train-Test Splitting
* **Never use random K-fold cross-validation** on this data, as it will cause severe temporal leakage (using future data to predict the past).
* Split the dataset chronologically based on the `step` column (e.g. train on steps 1–550, validate on steps 551–650, test on steps 651–743).

### C. Multi-Channel Label Integration
* **`isFraud`**: Represents the raw account takeover cases.
* **`app_fraud_suspected`**: Flags the 632 synthetic cases generated from cross-channel rules.
* **`app_fraud_label`**: The unified target label. Use this as your prediction target for training APP detection models.
* **`fraud_category`**: Categorical label representing the type of scam (Investment, Romance, Purchase, Advance Fee, Impersonation) for multi-class classification tasks.
