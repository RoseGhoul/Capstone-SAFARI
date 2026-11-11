# Real-Time Behavioral APP Fraud Detection on PaySim

## Slide 1: The Problem & The Leakage-Free Approach (Model B)
* **The Core Challenge: APP vs. ATO Fraud**
  * **Account Takeover (ATO)**: Hacker drains account, leaving a clean "balance goes to zero" signature in the simulator.
  * **Authorized Push Payment (APP)**: Legit victim is manipulated into *authorizing* a transfer to a scammer (investment/romance scams). Detecting this requires behavioral signatures.
* **The Leakage Audit: Why Model B?**
  * **Model A (Full)**: Had access to raw balances. It "cheated" by memorizing the simulator's deterministic zero-balance drain signature (`newbalanceOrig == 0`). In production, this would fail.
  * **Model B (Ablated - Our Main Model)**: Completely excludes raw balance columns. This forces LightGBM to learn true behavioral signals, making it safe, robust, and leakage-free.

---

## Slide 2: Exploratory Data Analysis (EDA) Findings
* **Confirmation of Payee (CoP) Failures**
  * Legitimate transfers rarely fail name checks. In APP fraud, the CoP check fails in the vast majority of cases (destination name mismatches).
* **Customer Warning Overrides**
  * Legitimate users cancel mismatch transactions. Fraud victims, coached by scammers in real-time, manually override and bypass the warning.
* **Transaction Velocity Anomalies**
  * Scammed users exhibit sudden spikes in 1-hour and 24-hour transaction frequency compared to their historical baseline.
* **Amount Deviations**
  * Outlier transaction amounts and high z-scores strongly correlate with positive fraud targets.

---

## Slide 3: Model Selection & Dataset Volumes
* **Dataset Profile**
  * **Dataset Name**: **PaySim APP Fraud Dataset**
  * **Total Dataset Columns**: **53 columns**
  * **Model B Features Used**: **39 input features** (raw balance variables dropped to prevent leakage)
* **Model Selected: LightGBM (Light Gradient Boosting Machine)**
  * **Why LightGBM?**
    * **Efficiency**: Highly optimized gradient boosting framework that trains on 6.1 million rows in under 20 seconds.
    * **Categorical Handling**: Natively handles categorical variables (e.g. transaction `type`) without ballooning memory.
    * **Imbalance Handling**: Natively scales positive class weights (`scale_pos_weight = 922.19`).
  * **Why NOT Random Forest or Isolation Forest?** RF struggles to scale to 6M+ rows and crashes on memory. Isolation Forest is unsupervised; supervised gradient boosting is far more precise since we have labels.
* **Dataset Volumes (Chronological Split)**
  * **Training Split** (step <= 550): **6,166,013 transactions** (imbalance scale factor = `922.19`).
  * **Validation Split** (550 < step <= 650): **115,765 transactions** (used to select thresholds).
  * **Testing Split** (step > 650): **80,826 transactions** (used for final evaluation).

---

## Slide 4: Model B Performance & Failure Modes
* **Test Performance (80,826 Transactions at 0.1% FPR Target)**
  * **isFraud-Only (Headline)**: **93.12% Recall** / **91.06% Precision** (Threshold = `0.998786`).
  * **app_fraud_suspected-Only**: **81.82% Recall** / **8.82% Precision** (Threshold = `0.998786`).
* **Where the Model Fails (Failure Modes)**
  * **Low Balance Depletion Scams**: If a victim only transfers a tiny fraction of their balance (e.g. <10% of their total wealth), the key driver `transfer_percentage_of_balance` is low, pushing scores just below the strict threshold (e.g. score `0.998667` vs. threshold `0.998786`).
  * **Coached Legitimate Bypasses**: If a victim knows the scammer's real name (CoP checks PASS) and has sent them small amounts before (so `first_time_payee` = False), the model loses its strongest flags and can miss the transaction.
  * **Slow-Drip Scams**: When scams occur over weeks rather than in a high-pressure hour, the velocity features (`transaction_velocity_1h` = 1) look normal, leading to false negatives.

---

## Slide 5: Model B Interpretability (SHAP) & Live Bank Integration
* **SHAP Feature Contribution (39 Features total)**
  * **Engineered Feature Drivers**
    * `transfer_percentage_of_balance` (SHAP: **137.49**) - Ratio of transfer to current balance. (Engineered)
    * `round_amount_flag` (SHAP: **77.78**) - Multiples of 1,000 / zero cents indicator. (Engineered)
    * `balance_change_ratio` (SHAP: **16.22**) - Relative balance mismatch size. (Engineered)
    * `cop_result` (SHAP: **0.21**) - Payee name mismatch status. (Engineered)
    * `cop_override` (SHAP: **0.07**) - Ignored payee warnings flag. (Engineered)
  * **Original Simulator Feature Drivers**
    * `amount` (SHAP: **65.26**) - Absolute monetary size of transfer. (Original)
    * `type` (SHAP: **0.73**) - Transaction type (TRANSFER/CASH_OUT). (Original)
* **Live Bank Integration Pipeline**
  * **Victim APP Detector (Model B)**: Analyzes sender risk (velocity, CoP overrides, balance depletion).
  * **Mule Account Detector**: Runs in parallel, evaluating recipient risk (account age, inbound volume surge).
  * **Joint Decision Engine**: Receives scores from both detectors to trigger real-time actions (Block / SMS warning / Allow).
