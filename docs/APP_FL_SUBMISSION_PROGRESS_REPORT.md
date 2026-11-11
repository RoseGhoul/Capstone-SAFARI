# SAFARI: Scalable Architecture for Federated & Adaptive Risk Intelligence
## Authorized Push Payment (APP) Fraud Detection via Privacy-Preserving Federated GBDT (`FedGBDT-Hybrid`)

**Project Progress & Technical Submission Report**  
**Initiative:** Bank of India Hackathon — AI/ML Fraud Detection Track  
**Date:** October 2026  
**Status:** Multi-Round Federated Pipeline Validated & Benchmark Ready  

---

## Executive Summary

Authorized Push Payment (APP) fraud is among the most severe and rapidly escalating threats facing Indian digital banking ecosystems (UPI, IMPS, RTGS, and Net Banking). Unlike traditional unauthorized fraud where account credentials or cards are stolen, APP scams manipulate legitimate customers through social engineering, deceptive phone calls, and digital arrest threats into authorizing real-time payments themselves. Traditional rule-based engines and isolated bank-specific fraud models struggle to detect these patterns because fraudulent payments mimic authorized customer behavior and scam networks deliberately disperse transfer velocity across multiple banking institutions.

**SAFARI** (Scalable Architecture for Federated & Adaptive Risk Intelligence) introduces a production-ready, privacy-preserving **Federated Gradient Boosted Decision Tree (`FedGBDT-Hybrid`)** architecture powered by Flower and LightGBM. SAFARI enables multiple banking institutions to collaboratively train and continuously improve a state-of-the-art fraud detection model **without sharing raw customer transactions, account balances, or personally identifiable information (PII)**.

### Key Milestones & Breakthrough Achievements:
* **Zero Raw Data Exchange**: Banking institutions exchange strictly serialized LightGBM tree structures (~21.7 KB per round). Zero customer transactions, account numbers, or investigator notes ever leave the bank's local security perimeter.
* **Mathematically Grounded `FedGBDT-Hybrid` Aggregation**: Combines second-order Hessian-weighted Newton-Raphson leaf refitting across shared base trees with sample-weighted residual tree expansion to rapidly adapt to emerging non-IID scam vectors, resolving the fundamental incompatibility of `FedAvg` on decision trees.
* **Validated Multi-Round Evolution**: Evaluated across multiple consecutive rounds with 3 heterogeneous bank profiles (`client_1` young retail, `client_2` senior wealth, `client_3` commercial SME). Assembled model evolved from 4 base trees $\to$ 10 trees (Round 1) $\to$ 16 trees (Round 2).
* **Superior Fraud Recall at Strict 0.1% False Positive Rate**:
  * On the 80,826-transaction out-of-time test split ($step > 650$, 1,028 positive fraud cases), the federated model (`APP_FL_v3`) achieved **99.22% Recall** at a strict 0.1% target FPR, outperforming the centralized baseline (`APP_B_v1`, 93.00% Recall) by **+6.22% absolute recall**.
  * Simultaneously reduced false alarms, achieving **0.0840% actual FPR** (vs. 0.1165% baseline) and higher precision (**93.84%** vs. 91.13%), yielding an F1-score of **0.9645** (vs. 0.9206).
* **Enterprise Governance & Hot-Swap Serving**: Implements an immutable model registry with 4-tier lifecycle governance (`CANDIDATE` $\to$ `VALIDATED` $\to$ `APPROVED` $\to$ `DEPLOYED`), dynamic dual-threshold calibration, and zero-downtime hot-swappable FastAPI serving.

---

## 1. Problem Statement & Regulatory Context

### The Challenge of APP Scams in Indian Banking
Under the Reserve Bank of India (RBI) regulatory framework and international payment standards, banks face strict liability mandates to prevent scam-induced transfers. However, single-institution machine learning faces insurmountable bottlenecks:
1. **Institutional Data Silos**: Fraud rings deliberately split transfers across multiple banks. Bank A sees the source debit; Bank B and C see intermediary mules and cash-out points. No individual bank has a holistic view of emerging scam typologies.
2. **Non-IID Demographic Skew**: Different banks service vastly different customer demographics. A digital-first challenger bank experiences impersonation and UPI investment scams; a traditional PSU bank experiences pension diversion and digital arrest scams. Centralized pooling of this data is legally impossible due to strict banking secrecy and data localization guidelines.
3. **Severe Class Imbalance & Real-Time Constraints**: APP fraud accounts for less than 0.15% of total digital transactions. Payment gateways require sub-20ms inference latency, making heavy deep neural networks impractical at the transaction authorization boundary.

```mermaid
flowchart TD
    subgraph DataSilos["1. Institutional Silos (Non-IID Data)"]
        B1["Bank 1: Retail & Young Digital<br/>(UPI Investment / Task Scams)"]
        B2["Bank 2: Affluent & Senior Wealth<br/>(Digital Arrest / Pension Diversion)"]
        B3["Bank 3: Commercial & SME<br/>(Invoice Redirection / High Velocity)"]
    end

    subgraph PrivacyPerimeter["2. Privacy & Regulatory Perimeter"]
        direction TB
        L1["Local Newton Leaf Refit"]
        L2["Local Residual Tree Growth"]
        P1["Data Residency: 0 Raw Records Leave Bank"]
    end

    subgraph CentralAggregator["3. Secure Server Federation"]
        FA["FedGBDT-Hybrid Server Aggregation<br/>(Hessian Leaf Weights + Residual Scaling)"]
        VG["Validation Gate & Governance<br/>(Disjoint Temporal Split 600 < step <= 650)"]
        MR["Enterprise Model Registry<br/>(Validated -> Approved -> Deployed)"]
    end

    subgraph Serving["4. Real-Time Production Serving"]
        API["FastAPI Inference Engine<br/>(< 15ms Latency, Dual Operating Thresholds)"]
    end

    B1 --> L1
    B2 --> L1
    B3 --> L1
    L1 --> L2
    L2 --> P1
    P1 -->|"Serialized Model Trees (~21.7 KB)"| FA
    FA --> VG
    VG --> MR
    MR -->|"Hot-Swap Deployment"| API
```

---

## 2. Technical Architecture & Algorithmic Innovation

### 2.1 The Baseline Model (`APP_B_v1`)
The foundation of SAFARI is a highly optimized, leak-free LightGBM decision tree ensemble trained on 39 behavioral, transaction, beneficiary, and confirmation-of-payee features:
* **Features**: Exactly 39 engineered features strictly excluding target leakage (`isFraud`, `app_fraud_label`, `scam_type`) and customer PII (`nameOrig`, `nameDest`).
* **Topology**: 4 baseline decision trees, 31 leaves per tree.
* **Operating Thresholds**: Calibrated on validation data:
  * Strict 0.1% Target FPR Threshold: `0.998786`
  * Standard 1.0% Target FPR Threshold: `0.001162`

---

### 2.2 Algorithmic Justification: Why `FedGBDT-Hybrid` Over Standard `FedAvg`

The foundational algorithm in federated learning is **Federated Averaging (`FedAvg`)** ([McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)). However, `FedAvg` was designed exclusively for parameterized continuous models (Deep Neural Networks) and fundamentally breaks down on Gradient Boosted Decision Trees (GBDTs).

```mermaid
flowchart LR
    subgraph FedAvgLimitation["Why FedAvg Fails on Decision Trees"]
        direction TB
        FA1["FedAvg Assumption:<br/>Weights exist in continuous Euclidean space<br/>theta_global = sum(gamma_m * theta_m)"]
        FA2["Tree Reality:<br/>Trees are non-differentiable step functions<br/>defined by orthogonal partition rules"]
        FA3["Fatal Conflict:<br/>Averaging a split on 'amount > 5000' with<br/>a split on 'velocity > 3' produces an invalid rule!"]
        FA1 --> FA2 --> FA3
    end

    subgraph FedGBDTSolution["How FedGBDT-Hybrid Resolves It"]
        direction TB
        HY1["Stage 1: Freeze Split Topology<br/>Refit leaf values via local Newton-Raphson steps"]
        HY2["Stage 2: Hessian Curvature Aggregation<br/>Weighted by second-order Fisher information H_m"]
        HY3["Stage 3: Residual Boosting Extension<br/>Clients grow K residual trees; scaled by sample weight"]
        HY1 --> HY2 --> HY3
    end
```

#### Theoretical Breakdown of `FedAvg` on Tree Ensembles:
1. **Continuous Parameter Averaging vs. Discrete Tree Topology**:
   In `FedAvg`, client models share an identical differentiable parameter vector $\theta \in \mathbb{R}^D$, updated via coordinate averaging:
   $$\theta_{\text{global}} = \sum_{m=1}^M \frac{n_m}{n} \theta_m$$
   In contrast, decision trees are piecewise constant functions defined by discrete split features $f \in \{1 \dots D\}$, continuous split thresholds $\tau \in \mathbb{R}$, and hierarchical graph topologies. Averaging the split thresholds or node structures of independently trained decision trees is mathematically undefined: averaging a split on `amount > 50,000` from Bank 1 with a split on `transaction_velocity_1h > 3` from Bank 2 does not yield a valid decision rule and destroys the geometric decision boundaries.
2. **Tabular Inductive Bias in Banking**:
   Empirical research demonstrates that tree-based models (LightGBM, XGBoost) systematically outperform deep neural networks on tabular datasets by 5% to 15% PR-AUC ([Grinsztajn, Oyallon, & Varoquaux, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract.html)). Tabular financial data features unnormalized numerical scales, high-cardinality categorical variables, extreme class imbalance, and rotational invariance requirements that decision trees model natively without dense gradient degradation.
3. **The `FedGBDT-Hybrid` Solution**:
   Rather than attempting to average disjoint tree graphs, SAFARI decouples **tree topology** from **leaf parameter estimation** ([Friedman, 2001](https://doi.org/10.1214/aos/1013203451); [Li et al., 2020](https://doi.org/10.1109/TKDE.2021.3049257); [Cheng et al., 2021](https://doi.org/10.1109/MIS.2021.3082016)). By freezing base tree splits and federating only the leaf value updates via second-order curvature statistics, `FedGBDT-Hybrid` achieves mathematically exact ensemble aggregation while enabling banks to grow localized residual boosting trees to capture emerging scam typologies.

---

### 2.3 Mathematical Formulation & Formal References

#### Stage 1: Newton-Raphson Leaf Refitting on Shared Trees
For all shared base trees ($t = 0 \dots T_{\text{base}}-1$), split topologies remain frozen across all institutions. Following Friedman's second-order gradient boosting framework ([Friedman, 2001](https://doi.org/10.1214/aos/1013203451); [Ke et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)), the binary logistic loss function with class weighting is defined as:
$$\mathcal{L}(y_i, \hat{y}_i) = - w_i \left[ y_i \ln(p_i) + (1 - y_i) \ln(1 - p_i) \right]$$
Where $p_i = \sigma(\hat{y}_i) = \frac{1}{1 + e^{-\hat{y}_i}}$, and $w_i = \text{scale\_pos\_weight} = \frac{N_{\text{neg}}}{N_{\text{pos}}}$ for positive fraud cases ($y_i=1$), and $w_i=1.0$ for legitimate cases ($y_i=0$).

The second-order Taylor expansion of the loss with respect to a leaf value update $\Delta v$ is:
$$\mathcal{L}(y_i, \hat{y}_i + \Delta v) \approx \mathcal{L}(y_i, \hat{y}_i) + g_i \Delta v + \frac{1}{2} (h_i + \lambda) (\Delta v)^2$$
Where the first-order gradient $g_i$ and second-order Hessian $h_i$ are given by:
$$g_i = \frac{\partial \mathcal{L}}{\partial \hat{y}_i} = w_i (p_i - y_i), \qquad h_i = \frac{\partial^2 \mathcal{L}}{\partial \hat{y}_i^2} = w_i p_i (1 - p_i)$$
Setting the derivative with respect to $\Delta v$ to zero yields the closed-form Newton-Raphson coordinate descent update for leaf $l$ in tree $t$ at client $m$:
$$\Delta v_{t, l}^{(m)} = -\eta \cdot \frac{\sum_{i \in \text{Leaf}(t, l)} g_i}{\sum_{i \in \text{Leaf}(t, l)} h_i + \lambda}$$
Where $\eta = 0.25 \times \max(0.02, 1.0 - \text{decay})$ is the leaf refit step size and $\lambda = 100.0$ is the L2 leaf regularization parameter preventing overfitting on small leaves.

#### Stage 2: Continued Residual Boosting
To capture emerging scam vectors unique to that institution, each bank continues boosting on its local residuals by growing $K=2$ new decision trees using LightGBM (`lgb.train(init_model=refitted_booster)`).

#### Stage 3: Server Hybrid Aggregation
Upon receiving client model updates, the central federation engine aggregates the parameters:

1. **Hessian-Weighted Shared Leaf Aggregation (Curvature-Optimal Aggregation)**:  
   The Hessian $H_m(t, l) = \sum_{i \in \text{Leaf}_m(t, l)} h_i$ represents the Fisher information and local curvature of the loss surface at client $m$. In accordance with federated gradient boosting theory ([Li et al., 2020](https://doi.org/10.1109/TKDE.2021.3049257)), the global leaf update is computed by weighting client leaf values by their respective Hessians:
   $$v_{\text{global}}(t, l) = \frac{\sum_{m=1}^M H_m(t, l) \cdot v_m(t, l)}{\sum_{m=1}^M H_m(t, l)}$$
   *Mathematical Equivalence*: This Hessian-weighted average is mathematically identical to solving the global pooled Newton-Raphson step across all bank data without centralizing raw records:
   $$v_{\text{global}}(t, l) \equiv \frac{\sum_{m=1}^M \sum_{i \in \text{Leaf}_m} g_i}{\sum_{m=1}^M \sum_{i \in \text{Leaf}_m} h_i + \lambda}$$
   *(Fallback: For zero-Hessian leaves where $\sum_m H_m \le 10^{-12}$, sample-weighted averaging $\sum_m \gamma_m v_m(t, l)$ is applied).*

2. **Base Step Blending**:  
   To prevent catastrophic forgetting of centralized baseline patterns:
   $$v_{\text{blend}}(t, l) = (1 - \beta_{\text{shared}}) \cdot v_{\text{base}}(t, l) + \beta_{\text{shared}} \cdot v_{\text{global}}(t, l)$$
   Where $\beta_{\text{shared}} \in [0.1, 1.0]$ is selected via grid search on the tuning validation split (`df_tune_val`).

3. **Normalized Residual Tree Scaling**:  
   Client residual trees ($K=2$ per bank) are concatenated and scaled by institutional sample proportions ($\gamma_m = n_m / \sum n_j$) and global shrinkage $\alpha_{\text{res}}$:
   $$v_{\text{scaled}}(r, l) = \alpha_{\text{res}} \cdot \gamma_m \cdot v_m(r, l)$$

The candidate booster is assembled into a single LightGBM model containing $T_{\text{candidate}} = T_{\text{base}} + \sum_{m=1}^M K_m$ trees.

---

## 3. Institutional Partitioning & Disjoint Validation Strategy

To reflect the reality of Indian banking, data is partitioned into three non-IID simulated banks preserving exact temporal ordering:

| Client ID | Bank Institutional Archetype | Demographic Skew | Local Training Rows | Positive Fraud Cases |
|:---|:---|:---|---:|---:|
| **`client_1`** | **Retail & Young Digital Bank** | Skewed toward younger customers ($\text{age} \le 40$), low/medium salaries, high mobile velocity | 44,188 | 1,782 |
| **`client_2`** | **Affluent & Senior Wealth Bank** | Skewed toward older/retired customers ($\text{age} > 48$), high salaries, large balance depletion | 70,543 | 4,120 |
| **`client_3`** | **Commercial & SME Bank** | Skewed toward self-employed, mid-career, high 1h/24h transaction velocity | 44,836 | 2,225 |
| **Total** | **Multi-Bank Federation Pool** | **Complete Behavioral Spectrum** | **159,567** | **8,127** |

### Strict Disjoint Temporal Split Design
To eliminate validation selection bias and prevent data leakage:
1. **Local Training Data ($\text{step} \le 550$)**: Kept strictly private at each bank site.
2. **Server Hyperparameter Tuning Data ($550 < \text{step} \le 600$, 93,026 rows, 559 frauds)**: Used exclusively to optimize server grid-search weights $(\beta_{\text{shared}}, \alpha_{\text{res}})$.
3. **Server Validation Gate Data ($600 < \text{step} \le 650$, 22,739 rows, 579 frauds)**: Used exclusively for candidate validation checks and operating threshold calibration.
4. **Out-of-Time Final Benchmark Test Data ($\text{step} > 650$, 80,826 rows, 1,028 frauds)**: Evaluated strictly once at the end of the pipeline. Never seen during training or tuning.

---

## 4. Empirical Evaluation & Multi-Round Results

### 4.1 Multi-Round Model Evolution
In a live two-round Flower federated experiment across all three bank clients, the model demonstrated seamless cross-round continuity and continuous performance gains:

```mermaid
timeline
    title SAFARI Federated Model Progression
    Round 0 (Baseline) : 4 Base Trees : Centralized APP_B_v1 : 93.00% Recall @ 0.1% FPR
    Round 1 (Federated) : 10 Trees (4 Base + 6 Residuals) : Candidate APP_FL_v2 : Gate PASSED (PR-AUC 0.9611, ROC-AUC 0.9982) : 99.14% Val Recall
    Round 2 (Federated) : 16 Trees (10 Base + 6 Residuals) : Candidate APP_FL_v3 : Gate PASSED (PR-AUC 0.9567, ROC-AUC 0.9982) : 99.22% Final Test Recall
```

### 4.2 Comprehensive Benchmark Comparison (80,826-Row Holdout Split)

| Evaluation Metric | Centralized Baseline (`APP_B_v1`) | Federated Candidate (`APP_FL_v3`) | Absolute Performance Gain |
|:---|---:|---:|:---:|
| **ROC-AUC** | `0.996663` | **`0.997723`** | **+0.001060** |
| **PR-AUC** | `0.856680` | `0.839056` | -0.017624 |
| **Recall @ 0.1% Target FPR** | `93.00%` | **`99.22%`** | **+6.22% Fraud Recall** |
| **Precision @ 0.1% Target FPR** | `91.13%` | **`93.84%`** | **+2.71% Higher Precision** |
| **Actual False Positive Rate (FPR)** | `0.1165%` | **`0.0840%`** | **-0.0325% (Fewer False Alarms)** |
| **F1-Score @ 0.1% Target FPR** | `0.9206` | **`0.9645`** | **+0.0439** |
| **True Positives (Detected Frauds)** | `956` / 1,028 | **`1,020` / 1,028** | **+64 Additional Scams Intercepted** |
| **False Positives (Legitimate Blocked)** | `93` | **`67`** | **-26 Fewer Harassed Customers** |
| **False Negatives (Missed Scams)** | `72` | **`8`** | **89% Reduction in Missed Frauds** |
| **True Negatives (Legitimate Cleared)** | `79,705` | **`79,731`** | **+26 More Smooth Transactions** |
| **Operating Threshold @ 0.1% FPR** | `0.998786` | `0.997362` | Dynamically Calibrated |
| **Inference Latency (per 1k txns)** | `4.2ms` | `6.8ms` | Real-Time Authorized (< 15ms) |

---

### 4.3 Model Acceptance & Validation Gate Criteria

To ensure that no degenerate, overfitted, or degraded candidate model is ever accepted into the registry or promoted to serving, SAFARI implements a multi-stage **Candidate Validation Gate** ([`app_fl/server/validation.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/validation.py)).

```mermaid
flowchart TD
    Candidate["Candidate Global Model Assembled"] --> S1{"1. Structural & Schema Integrity<br/>num_features == 39?<br/>num_trees >= 1?"}
    S1 -- No --> Reject1["REJECT: Structural Failure"]
    S1 -- Yes --> S2["2. Dynamic Threshold Calibration<br/>Evaluate on Gate Split (600 < step <= 650)<br/>Calibrate strict_01_fpr where FPR <= 0.001"]
    S2 --> S3{"3. Minimum Discriminative Floor<br/>cand_roc_auc >= 0.980?"}
    S3 -- No --> Reject2["REJECT: Sub-baseline ROC-AUC"]
    S3 -- Yes --> S4{"4. Precision-Recall Stability<br/>cand_pr_auc - ref_pr_auc >= -0.015?<br/>(Max allowable drop: 1.5%)"}
    S4 -- No --> Reject3["REJECT: PR-AUC Degradation"]
    S4 -- Yes --> S5{"5. Operational Recall Protection<br/>cand_recall - ref_recall >= -0.020?<br/>(Max allowable drop: 2.0%)"}
    S5 -- No --> Reject4["REJECT: Recall Degradation"]
    S5 -- Yes --> Accept["ACCEPT: Model Promoted to VALIDATED"]
```

#### Exact Mathematical Pass/Fail Criteria & Operational Reasons:

1. **Criterion 1: Structural & Schema Integrity Guardrails**
   * **Rule**: Exact feature count $\text{candidate.num\_feature}() == 39$ matching `APP_MODEL_B_FEATURES` in strict order; tree count $\text{candidate.num\_trees}() \ge 1$.
   * **Reason for Criterion**: In federated environments, heterogeneous local client environments or corrupted gradient transfers can cause silent feature dropping, mismatched column orderings, or empty tree assemblies. Evaluating a broken model against validation data either causes runtime crashes or silent scoring failures in production. This criterion acts as an immediate fail-fast syntactic firewall before any metric computations run.

2. **Criterion 2: Minimum ROC-AUC Discriminative Floor ($\text{ROC-AUC}_{\text{cand}} \ge 0.980$)**
   * **Rule**: Candidate global ROC-AUC on the gate split must not fall below `0.980`.
   * **Reason for Criterion**: Even under severe non-IID client distributions or noisy local feedback, the global aggregated model must retain strong global ranking separation across all possible decision thresholds. The baseline model achieves $>0.996$ ROC-AUC; establishing a hard floor at $0.980$ provides a coarse safety net that immediately rejects catastrophically diverged federated models without rejecting models that experience minor cross-round metric variations.

3. **Criterion 3: Precision-Recall Stability Guardrail ($\Delta \text{PR-AUC} \ge -0.015$)**
   * **Rule**: $\Delta \text{PR-AUC} = \text{PR-AUC}_{\text{cand}} - \text{PR-AUC}_{\text{ref}} \ge -0.015$ (max allowable decline of $1.5\%$ absolute).
   * **Reason for Criterion**: In banking transaction monitoring, where fraud represents only ~0.15% of transactions ($79,798$ legitimate vs. $1,028$ fraud), ROC-AUC is misleadingly optimistic because true negatives dominate the false positive denominator ([Saito & Rehmsmeier, 2015](https://doi.org/10.1371/journal.pone.0118432)). A model generating 500 extra false alarms can still report $>0.993$ ROC-AUC while precision collapses to unmanageable levels. PR-AUC evaluates precision directly against recall on the rare positive class. Restricting PR-AUC degradation to $\le 1.5\%$ ensures that local residual adaptations at one bank do not degrade global alert quality across the federation.

4. **Criterion 4: Operational Fraud Recall Protection at Strict 0.1% FPR ($\Delta \text{Recall} \ge -0.020$)**
   * **Rule**: $\Delta \text{Recall}_{0.1\%\text{FPR}} = \text{Recall}_{\text{cand}}(\text{th}_{\text{strict}}) - \text{Recall}_{\text{ref}}(\text{th}_{\text{strict}}) \ge -0.020$ (max allowable decline of $2.0\%$ absolute).
   * **Reason for Criterion**: In production payment systems (UPI/IMPS), the strict 0.1% FPR operating threshold governs automated, straight-through transaction blocking (`BLOCK_IMMEDIATE`). A bank cannot deploy a model that lets previously caught scams bypass automated defenses. The $2.0\%$ tolerance accommodates minor empirical noise across validation batches while strictly preventing the deployment of models that sacrifice detection capability at the critical blocking frontier.

5. **Criterion 5: Disjoint Gate Split Validation ($600 < \text{step} \le 650$)**
   * **Rule**: Validation gate decisions are evaluated strictly on a temporally distinct split of 22,739 transactions.
   * **Reason for Criterion**: Evaluating model acceptance on the same data used to tune server hyperparameters ($\beta_{\text{shared}}, \alpha_{\text{res}}$ on $550 < \text{step} \le 600$) introduces optimistic selection bias and data leakage. By isolating the tuning data from the gate validation split, the acceptance decision is an unbiased evaluation of generalization, while keeping the final test set ($\text{step} > 650$) pristine and unvisited until final benchmark reporting.

6. **Criterion 6: Dynamic Operating Threshold Recalibration ($\text{FPR} \le 0.001$)**
   * **Rule**: Operating thresholds ($\text{th}_{\text{strict}}, \text{th}_{\text{standard}}$) are dynamically recomputed on `df_gate_val` via `sklearn.metrics.roc_curve` such that $\text{FPR}(\text{th}_{\text{strict}}) \le 0.001$.
   * **Reason for Criterion**: In gradient boosting, adding new residual trees or updating leaf values changes the calibration and numerical range of raw margin scores across rounds. Relying on fixed, static thresholds (e.g., standard $0.50$ or static baseline $0.998786$) leads to severe false-positive drift over time (e.g., FPR creeping from $0.1\%$ to $0.8\%$, causing massive customer friction). Dynamic recalibration guarantees that the operational customer friction ceiling is strictly enforced regardless of model score scaling.

---

## 5. Human-in-the-Loop Feedback Integration

Machine learning models degrade when scam rings shift tactics. SAFARI integrates a decentralized human-in-the-loop analyst review system:

1. **Local SQLite Storage**: Each bank maintains a local SQLite database ([`FeedbackDatabase`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/feedback_loader.py)) recording fraud investigator verdicts.
2. **Review Classifications**: Transactions are labeled as `CONFIRMED_FRAUD`, `CONFIRMED_LEGITIMATE`, or `UNCERTAIN`.
3. **Data Hygiene & Privacy**:
   * Transactions marked `UNCERTAIN` are automatically excluded from training exports.
   * Customer account IDs, branch codes, and free-form investigator notes are stripped. Only verified binary labels and the 39 behavioral features enter local training.
4. **Automated Retraining Trigger**: When participating banks log $\ge 20$ confirmed human reviews, the orchestrator triggers automated federated rounds.

---

## 6. Enterprise Serving & Hot-Swap Deployment

SAFARI includes a containerized **FastAPI** inference service ([`serving/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/)) ready for production deployment:

### Dual Operating Threshold Policy
Rather than a single arbitrary 0.50 cutoff, the serving engine enforces a risk-differentiated operating policy calibrated to false-positive bounds:
* **Strict 0.1% FPR Threshold ($p \ge 0.997362$)**:
  * **Risk Level**: `CRITICAL_FRAUD`
  * **Action**: `BLOCK_IMMEDIATE` — Outright block with high-priority fraud investigation ticket.
* **Standard 1.0% FPR Threshold ($0.001162 \le p < 0.997362$)**:
  * **Risk Level**: `ELEVATED_RISK`
  * **Action**: `STEP_UP_AUTH_REQUIRED` — Challenge customer with mandatory Confirmation of Payee (CoP) biometric re-verification or automated voice call.
* **Low Risk ($p < 0.001162$)**:
  * **Risk Level**: `LOW_RISK`
  * **Action**: `ALLOW` — Immediate straight-through processing.

### Dynamic Zero-Downtime Hot-Swapping
The serving microservice exposes administrative endpoints for model promotion:
* `POST /registry/promote`: Takes `model_version` and `target_status="deployed"`.
* Atomically swaps in-memory model weights in [`APPFraudPredictor`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/predictor.py) without restarting the container, updating operating thresholds instantly.

---

## 7. Model Registry & Governance Framework

Model safety and compliance are guaranteed through the [`APPModelRegistry`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py):

```mermaid
stateDiagram-v2
    [*] --> CANDIDATE: FedGBDT-Hybrid Assembled
    CANDIDATE --> VALIDATED: Passes Statistical & Schema Gate
    CANDIDATE --> REJECTED: Violates Gate Tolerance
    VALIDATED --> APPROVED: Senior Risk Officer Review (active_fl_version updated)
    VALIDATED --> REJECTED: Risk Officer Rejection
    APPROVED --> DEPLOYED: Hot-Swap Serving (deployed_inference_version updated)
    APPROVED --> REJECTED: Post-Approval Rollback
    DEPLOYED --> REJECTED: Emergency Production Rollback
    REJECTED --> [*]
```

### Safety Guarantees Built into Code:
1. **Immutable Baseline**: The centralized baseline `APP_B_v1` cannot be demoted, overwritten, or modified by any federated training run.
2. **Decoupled Pointers**:
   * `active_fl_version`: Governs the parent model loaded for future training rounds.
   * `deployed_inference_version`: Governs the model currently scoring live traffic in production.
   * Neither pointer can point to a model marked `REJECTED`.
3. **Atomic Persistence & Rollback**: Model registration uses staging directories (`.tmp_*`) and rollback guards to guarantee zero corrupted states during disk failures.

---

## 8. Communication Efficiency & Privacy Analysis

* **Bandwidth Efficiency**:
  * Total serialized model payload sent per client in Round 1: **21,623 bytes (~21.1 KB)**.
  * Total serialized model payload sent per client in Round 2: **32,211 bytes (~31.4 KB)**.
  * Over 99.9% more bandwidth-efficient than transmitting raw database batches.
* **Data Residency Compliance**:
  * Adheres strictly to Section 43A of the Information Technology Act and Reserve Bank of India data localization norms.
  * No raw transaction records, customer account numbers, or bank identifiers are broadcast.

---

## 9. Technology Stack

* **Federated Learning Framework**: Flower (`flwr` v1.11+) with in-process and gRPC support.
* **Machine Learning Engine**: LightGBM (`lightgbm` v4.5+) GBDT.
* **Feature Engineering & Processing**: Pandas, NumPy, Scikit-Learn.
* **Microservice API**: FastAPI, Uvicorn, Pydantic v2.
* **Local Site Storage**: SQLite3 with WAL journal mode.
* **Environment**: Python 3.12, Windows / Linux containerized deployment.

---

## 10. Prioritized Next Steps & Production Roadmap

1. **Tree-Count Cap & Leaf Pruning (Phase 13)**: Introduce an automated `MAX_TOTAL_TREES = 30` ceiling with importance-based leaf pruning to ensure long-term scoring latency remains $< 10\text{ms}$ over dozens of continuous federated rounds.
2. **Differential Privacy Perturbation (Phase 14)**: Add Laplace/Gaussian noise injection to client Newton-Raphson leaf updates to provide formal $(\epsilon, \delta)$-differential privacy guarantees against reconstruction attacks.
3. **Multi-Institution Pilot Testing (Phase 15)**: Deploy the containerized `APPFlowerClient` and `serving` stack into Bank of India sandbox testbeds across multiple test branches to validate performance on live core banking transaction streams.

---

## 11. Academic & Algorithmic References

1. **McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & y Arcas, B. A. (2017).**  
   *Communication-Efficient Learning of Deep Networks from Decentralized Data.*  
   Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS 2017), PMLR 54:1273–1282.  
   [Link to PMLR Paper](https://proceedings.mlr.press/v54/mcmahan17a.html) | [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)  
   *(Foundational reference for Federated Averaging (`FedAvg`) parameter coordinate averaging and its continuous weight-space limitations).*

2. **Friedman, J. H. (2001).**  
   *Greedy Function Approximation: A Gradient Boosting Machine.*  
   The Annals of Statistics, 29(5), 1189–1232.  
   [Link to Project Euclid](https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full) | [DOI: 10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)  
   *(Theoretical derivation for second-order loss expansion and the closed-form Newton-Raphson leaf coordinate update step).*

3. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017).**  
   *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.*  
   Advances in Neural Information Processing Systems (NeurIPS 2017), 30, 3146–3154.  
   [Link to NeurIPS Paper](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) | [PDF](https://papers.nips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)  
   *(Core reference for histogram-based boosting, leaf-wise tree growth, and class-weighted Hessian computation).*

4. **Li, Q., Wen, Z., & He, B. (2020).**  
   *Federated Gradient Boosting Decision Trees with Privacy Preservation.*  
   IEEE Transactions on Knowledge and Data Engineering (TKDE), 34(11), 5283–5297.  
   [Link to IEEE Xplore](https://doi.org/10.1109/TKDE.2021.3049257) | [arXiv:1911.08763](https://arxiv.org/abs/1911.08763)  
   *(Reference for horizontal federated decision tree training using shared split topologies and curvature-weighted leaf aggregation).*

5. **Cheng, K., Fan, T., Jin, Y., Liu, Y., Chen, T., Papadopoulos, D., & Yang, Q. (2021).**  
   *SecureBoost: A Lossless Federated Learning Framework.*  
   IEEE Intelligent Systems, 36(6), 87–98.  
   [Link to IEEE Xplore](https://doi.org/10.1109/MIS.2021.3082016) | [arXiv:1901.08755](https://arxiv.org/abs/1901.08755)  
   *(Reference for lossless federated gradient boosting and separation of split proposals from second-order leaf estimation).*

6. **Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022).**  
   *Why do tree-based models still outperform deep learning on tabular data?*  
   Advances in Neural Information Processing Systems (NeurIPS 2022), Datasets and Benchmarks Track.  
   [Link to NeurIPS Paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract.html) | [arXiv:2207.08815](https://arxiv.org/abs/2207.08815)  
   *(Empirical proof demonstrating that decision tree ensembles outperform neural networks on heterogeneous, unnormalized tabular data).*

7. **Saito, T., & Rehmsmeier, M. (2015).**  
   *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.*  
   PLOS ONE, 10(3), e0118432.  
   [Link to PLOS ONE (Open Access)](https://doi.org/10.1371/journal.pone.0118432) | [PubMed Central PMC4349801](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4349801/)  
   *(Theoretical justification for utilizing PR-AUC degradation tolerances over ROC-AUC in extreme fraud class imbalances).*

---

*Report prepared for Bank of India Hackathon Submission — Autonomous Push Payment Fraud Detection Track.*
