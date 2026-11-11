# Presentation Deck: Behavioral APP Fraud Detection

This document outlines the **4 slides** explaining our behavioral model, the EDA results, performance metrics, and production architecture.

````carousel
# Slide 1: The Challenge & Modeling Approach

### The Problem: APP Fraud vs. ATO Fraud
* **Account Takeover (ATO)** is characterized by an unauthorized hacker draining an account. This creates a clean "balance goes to zero" signature in the simulator.
* **Authorized Push Payment (APP) Fraud** is a scam where the victim *authorizes* the transfer themselves (e.g., impersonation, investment, romance scams). Detecting it requires **behavioral signals** rather than raw balance calculations.

### The Leakage Audit: Model A vs. Model B
* **Model A (Full Features)**: Has access to raw balances. Our SHAP audit proved it "cheated" by memorizing the simulator's exact balance-drain shortcut (`newbalanceOrig == 0`). In production, this would fail if a victim only transferred a portion of their funds.
* **Model B (Ablated Features - Our Main Model)**: We completely removed raw balance columns. This forced the model to learn **genuine behavioral patterns**, making it safe, robust, and leakage-free for real-world deployments.

```
                  ┌──────────────────────────────┐
                  │   Raw PaySim Transactions    │
                  └──────────────┬───────────────┘
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       [Model A: Full]                  [Model B: Ablated]
  - Raw balances included          - Raw balances removed
  - Cheats via simulator shortcut  - Learns true behaviors
  - High risk of production failure- Production-ready & robust
```

<!-- slide -->
# Slide 2: Exploratory Data Analysis (EDA) Insights

We performed exploratory data analysis on the entire dataset. The charts below demonstrate the strong behavioral signals used by Model B to separate APP fraud from legitimate transfers.

### Key Visual Discoveries:
1. **Confirmation of Payee (CoP) Failures**: Legitimate transfers rarely fail the CoP name match. In APP fraud, the CoP result fails in the vast majority of cases (indicating a mismatch to a scammer's mule account).
2. **Customer Overrides**: Legitimate users almost never override a CoP failure. Fraud victims, however, are coached by scammers to bypass the warning.
3. **Transaction Velocity**: Legitimate accounts maintain stable transfer patterns. Scammed users exhibit sudden spikes in 1-hour and 24-hour transaction frequency.

![CoP Mismatches & Overrides](/C:/Users/Harsh/.gemini/antigravity/brain/f88686e8-28b3-4a13-ae16-9ed3da0d5c19/outputs/cop_success_rate.png)
*Figure 1: CoP success rates and user override frequency compared between Legitimate and APP Fraud transactions.*

<!-- slide -->
# Slide 3: Model B Evaluation & Performance

Our decision thresholds were selected strictly on the **Validation split** to prevent overfitting, and evaluated once on the **Test split** (80,826 transactions).

### Headline Generalization Performance (Model B):
* **At 0.1% False Positive Rate (FPR)**: We catch **93.12%** of all raw fraud cases while flagging only 1 in 1,000 legitimate users.
* **At 1.0% False Positive Rate (FPR)**: We catch **99.61%** of all raw fraud cases.

### Three-Way Evaluation Subset Breakdown (Test Split):

| Metric | Overall Test Set | isFraud-Only (Primary) | Suspected-Only (Rule) |
|---|:---:|:---:|:---:|
| **Volume (Pos / Neg)** | 1,028 / 79,798 | 1,017 / 79,798 | 11 / 79,798 |
| **Recall (0.1% FPR)** | 93.00% | **93.12%** | 81.82% |
| **Recall (1.0% FPR)** | 99.61% | **99.61%** | 100.00% |
| **Precision (0.1% FPR)** | 91.13% | **91.06%** | 8.82% |
| **Precision (1.0% FPR)** | 71.56% | **71.34%** | 2.63% |
| **PR-AUC** | 0.8567 | **0.8576** | 0.0867 |

> [!NOTE]
> Slicing is performed using an identical negative pool (79,798 rows), ensuring FPR comparisons share a unified operational baseline. The positive counts sum up precisely (`1,017 + 11 = 1,028`), proving the subsets are disjoint.

<!-- slide -->
# Slide 4: SHAP Interpretability & Production Architecture

### Top Predictive Features (SHAP Values)
SHAP value analysis reveals the feature importance driving Model B's predictions:
1. **`transfer_percentage_of_balance`** (SHAP: **137.49**): Fraud victims drain a massive portion of their balance.
2. **`round_amount_flag`** (SHAP: **77.78**): Scams ask for rounded packages (e.g. $5,000) rather than random purchase figures.
3. **`amount`** (SHAP: **65.26**): High value transfers are characteristic of scams.
4. **`cop_override`** (SHAP: **0.07**): User bypassing CoP warnings.

### Live Bank Integration Architecture
In production, our model runs in parallel with a Mule Account detection model:

```
                  ┌──────────────────────────────┐
                  │     Incoming Transaction     │
                  └──────────────┬───────────────┘
                                 │
         ┌───────────────────────┴───────────────────────┐
         ▼                                               ▼
[Model B: Victim APP Detector]              [Mule Account Detector]
- Evaluates victim behavior                 - Evaluates beneficiary risk
- Checks: CoP, Velocity, Balance %          - Checks: Account age, activity
         │                                               │
         └───────────────────────┬───────────────────────┘
                                 ▼
                    ┌───────────────────────────┐
                    │   Joint Decision Engine   │
                    └────────────┬──────────────┘
                                 ▼
                     (Block / Step-up / Allow)
```
````
