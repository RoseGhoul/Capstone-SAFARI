# Presentation Guide: Real-Time Behavioral APP Fraud Detection

This document is divided into two parts:
1. **The Presentation Script**: Slide-by-slide spoken guide for presenting your work to your mentor.
2. **The Knowledge Base**: Explanations of core terms, concepts, and formulas for your own knowledge.

---

# PART 1: Slide-by-Slide Spoken Script (For your Mentor)

### Slide 1: The Problem & The Leakage-Free Approach (Model B)
> **What to Say:**
> "Hello. Today I want to walk you through our real-time behavioral fraud detection engine. 
> To start, we must distinguish between Account Takeover (ATO) and Authorized Push Payment (APP) fraud. Traditional bank rules are built to catch ATO, where a hacker breaks in and drains the account. This leaves a obvious 'balance goes to zero' signature. In APP fraud, the customer is manipulated into authorizing the transfer themselves. This is much harder to catch because the transaction looks legitimate on the surface.
> 
> When we ran our initial leakage audit on our dataset, we found that Model A, which had access to raw balances, achieved a near-perfect ROC-AUC of 99.97%. However, when we investigated using SHAP values, we realized the model was 'cheating' by memorizing a simulator shortcut—checking if the originator's balance was emptied to exactly zero. In the real world, victims don't always empty their accounts. 
> 
> To solve this, we built **Model B (Ablated)**. We completely removed raw balance columns. This forced the model to learn genuine behavioral patterns rather than simulator shortcuts, resulting in a safe, leak-free model that is ready for live production."

---

### Slide 2: Exploratory Data Analysis (EDA) Findings
> **What to Say:**
> "Before training the model, we performed exploratory data analysis on the entire dataset. We discovered several strong behavioral signatures:
> First, **Confirmation of Payee (CoP) Failures**: Legitimate transfers rarely fail name checks. In APP fraud, name checks fail in the vast majority of cases because the funds are going to a scammer's mule account under a different name.
> Second, **Customer Overrides**: Legitimate users cancel transactions when CoP fails. APP fraud victims, coached by scammers in real-time, override and bypass the warning.
> Third, **Transaction Velocity**: Scammed users exhibit sudden spikes in 1-hour and 24-hour transaction frequencies compared to their historical baselines.
> Finally, **Amount Deviations**: High outlier amounts and Z-scores strongly correlate with fraud, reflecting the scammers' attempts to maximize their payload."

---

### Slide 3: Model Selection & Dataset Volumes
> **What to Say:**
> "For our modeling framework, we selected **LightGBM**. We chose it over Random Forest because Random Forest struggles to scale to millions of rows, frequently crashing due to memory limits, and is slow to train. We chose it over Isolation Forest because Isolation Forest is unsupervised; since we have labeled target data, a supervised gradient boosting approach is far more precise. LightGBM allows us to train on over 6.1 million rows in under 20 seconds, handles class imbalance natively via pos-weight scaling, and handles categorical splits without one-hot encoding.
> 
> To ensure temporal safety, we split the **PaySim APP Fraud Dataset** chronologically:
> * We trained on **6,166,013 rows** representing steps up to 550.
> * We validated and tuned decision thresholds on **115,765 rows** representing steps 551 to 650.
> * We tested on **80,826 rows** representing steps greater than 650."

---

### Slide 4: Model B Performance & Failure Modes
> **What to Say:**
> "To select our decision thresholds, we enforced strict threshold discipline: we selected the thresholds on the validation set and applied them *exactly once* to the test split.
> 
> At a strict **0.1% False Positive Rate (FPR)** target (meaning only 1 false alarm per 1,000 transactions), Model B achieved an outstanding **93.12% Recall** on raw fraud cases, with a **91.06% Precision**. At a **1.0% FPR** target, it achieved **99.61% Recall**. 
> 
> We also analyzed where the model fails (our failure modes). The model struggles with:
> 1. **Low Balance Depletion Scams**: If a victim only transfers a tiny fraction of their wealth, the risk score drops slightly below the threshold.
> 2. **Coached Bypasses**: If a victim knows the scammer's real name (CoP check PASS) and has paid them before, the model loses its strongest warning indicators.
> 3. **Slow-Drip Scams**: When scams occur slowly over weeks rather than in a high-pressure hour, the velocity features look normal."

---

### Slide 5: Model B Interpretability (SHAP) & Live Bank Integration
> **What to Say:**
> "Finally, we used SHAP values to explain the model's decisions. The top engineered feature driver is `transfer_percentage_of_balance` (SHAP: **137.49**), followed by `round_amount_flag` (SHAP: **77.78**), which captures scammers asking for round amounts (e.g. $5,000) for packages. The top original simulator feature is the absolute transaction `amount` (SHAP: **65.26**).
> 
> In a live banking environment, this model would serve as the **Victim APP Detector**, running in parallel with a **Mule Account Detector** that tracks beneficiary risk. Their scores would feed a **Joint Decision Engine** to block transactions, trigger SMS challenges, or allow payments in real-time. This concludes my presentation. I'd be happy to take any questions."

---

# PART 2: Core Knowledge Base (For your own knowledge)

## 1. SHAP (SHapley Additive exPlanations)
**SHAP** is a game-theoretic approach to explain the output of any machine learning model. It connects optimal credit allocation from cooperative game theory with local explanations.

### The Core Concept:
Imagine a cooperative game where features (players) collaborate to predict an outcome (payout). SHAP calculates the **marginal contribution** of each feature across all possible subsets of features.

### The Shapley Value Formula:
The Shapley value $\phi_i$ for feature $i$ is calculated as:

$$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} \Big[ f_x(S \cup \{i\}) - f_x(S) \Big]$$

Where:
* $F$ is the total set of features.
* $S$ is a subset of features excluding feature $i$.
* $f_x(S)$ is the model's prediction for instance $x$ using only the features in subset $S$.
* $\frac{|S|!(|F| - |S| - 1)!}{|F|!}$ is the probability weight of choosing subset $S$.

### Why SHAP is better than Gini Importance:
Unlike traditional "Gini Importance" (which measures how many times a feature is split on in a tree), SHAP is **consistent** (if a model changes such that a feature contributes more, its importance score will never decrease) and **additive** (individual feature contributions sum up to the difference between the model output and the average baseline prediction).

---

## 2. LightGBM (Light Gradient Boosting Machine)
LightGBM is a gradient boosting framework developed by Microsoft that uses tree-based learning algorithms. 

### Why is it "Light" and Fast?
1. **Histogram-based Decision Trees**: Instead of finding splits on all sorted values (like XGBoost historically did), LightGBM bins continuous features into discrete bins (e.g., 255 bins). This reduces memory consumption and speeds up calculations from $O(\text{data})$ to $O(\text{bins})$.
2. **Gradient-based One-Side Sampling (GOSS)**: It keeps instances with large gradients (under-trained data) and randomly samples instances with small gradients. This allows it to train on a subset of data without losing accuracy.
3. **Exclusive Feature Bundling (EFB)**: It bundles mutually exclusive features (features that rarely take non-zero values simultaneously) to reduce the number of features.
4. **Leaf-wise (Best-first) Tree Growth**: LightGBM grows trees leaf-wise rather than level-wise. It splits the leaf that minimizes the global loss function the most. This can lead to deeper, more complex trees, which is why it generalizes extremely well but requires tuning parameters like `max_depth` to prevent overfitting.

---

## 3. Class Imbalance Scaling (`scale_pos_weight`)
In fraud detection, the positive class (fraud) is extremely rare (in our dataset, it is **0.1083%**). Standard models minimize overall classification error, meaning a dummy model predicting "never fraud" would achieve **99.89% accuracy**.

To prevent this, we scale the loss function using `scale_pos_weight` in LightGBM:

$$\text{scale\_pos\_weight} = \frac{\text{Count of Negative (Legitimate) Samples}}{\text{Count of Positive (Fraudulent) Samples}}$$

$$\text{Our Training Scale} = \frac{6,159,339}{6,674} \approx 922.19$$

This scale factor multiplies the gradient of the loss function for positive samples by `922.19`. If the model misses a fraud case, the penalty (loss) is 922 times larger than if it misses a legitimate transaction.

---

## 4. Evaluation Metrics & Formulas

### Receiver Operating Characteristic - Area Under Curve (ROC-AUC)
* Measures the model's ability to rank a random positive instance higher than a random negative instance across all possible thresholds.
* **Why it can mislead**: In highly imbalanced datasets, if we have 80,000 negatives and we make 80 false alarms, the False Positive Rate is only 0.1%. The ROC curve looks near-perfect, even if we only caught half of the fraud.

### Precision-Recall Area Under Curve (PR-AUC)
* Plots Precision vs. Recall across all thresholds.
* **Why it is the gold standard**: It does not include True Negatives (the massive pool of legitimate transactions). It focuses strictly on the minority class: of all transactions we flagged as fraud, how many were actually fraud (Precision), and of all actual fraud cases, how many did we catch (Recall).

### Key Formulas:

$$\text{Recall (Sensitivity)} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Negatives (FN)}}$$

$$\text{Precision (Positive Predictive Value)} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Positives (FP)}}$$

$$\text{False Positive Rate (FPR)} = \frac{\text{False Positives (FP)}}{\text{False Positives (FP)} + \text{True Negatives (TN)}}$$

$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
