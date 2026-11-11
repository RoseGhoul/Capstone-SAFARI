# PHASE 5 (AUDITED & UPDATED): Federated Learning Algorithm Decision for APP LightGBM Model

**Project**: Bank of India Hackathon — SAFARI  
**Target Model**: `APP Model B (Ablated)` — 39-Feature LightGBM Classifier  
**Framework**: Flower (`flwr 1.39.0`) + LightGBM (`lightgbm 4.6.0`)

---

## 1. Why Naive Neural-Network `FedAvg` is Invalid for LightGBM

In deep learning, all clients share a fixed neural network architecture where weight tensor $W^{(l)} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ has a consistent coordinate meaning across clients, allowing element-wise parameter averaging (`FedAvg`).

A LightGBM model is an additive ensemble of discrete decision trees:
$$F(x) = \sum_{t=0}^{T-1} f_t(x), \quad \hat{p}(x) = \sigma(F(x)) = \frac{1}{1 + e^{-F(x)}}$$

Each decision tree $f_t$ is defined by:
* Discrete feature indices (`split_feature` $\in \{0, \dots, 38\}$)
* Split thresholds (`threshold` $\in \mathbb{R}$ or categorical bitsets)
* Child pointers (`left_child`, `right_child`)
* Terminal leaf log-odds values (`leaf_value` $\in \mathbb{R}^{L}$)

Averaging raw `.pkl` bytes or averaging `split_feature` and `threshold` arrays across independently grown trees is **mathematically invalid** because:
1. Averaging feature index `18` (`balance_change_ratio`) and feature index `32` (`cop_override`) yields index `25` (`customer_age`), an unrelated feature.
2. Independent trees have different split topologies, so leaf $\ell$ in Client A's tree and leaf $\ell$ in Client B's tree partition different regions of the feature space.

> **Terminology Note**: This implementation is a **custom federated LightGBM aggregation strategy (`FedGBDT-Hybrid`)**. It is **not** "FedAvg for LightGBM", it is **not** mathematically equivalent to centralized single-pool LightGBM training (since residual tree split structures are grown on local bank partitions rather than via cross-bank distributed feature histograms), and it does **not** provide formal differential privacy or cryptographic secure aggregation. Its privacy guarantee is strict local data residency: raw transactions, customer IDs, and investigator notes are never transmitted to the Flower server.

---

## 2. Evaluation of Candidate Flower-Compatible LightGBM FL Strategies

| Criterion | Candidate 1: Federated Tree Bagging (Tree Concatenation) | Candidate 2: Federated Leaf Refitting (`FedLeaf`) | Candidate 3: Hybrid Federated GBDT (`FedGBDT-Hybrid`: Newton Leaf Refitting + Weighted Residual Trees) |
|---|---|---|---|
| **1. Compatibility with LightGBM** | High (native Booster text manipulation) | High (updates leaf arrays on shared topology) | **High** (combines both mechanisms) |
| **2. Local Training Supported** | Yes (`lgb.train` / `init_model`) | Yes (local Newton leaf step) | **Yes** (`refit_booster_leaves_newton` + continued boosting via `init_model`) |
| **3. Global Model Construction Valid** | Yes (concatenates trees with scaled leaf weights) | Yes (averages leaves on identical tree topology) | **Yes** (exact additive log-odds ensemble in a single Booster) |
| **4. Updates Aggregatable** | Yes (weighted tree ensemble) | Yes (Hessian-weighted leaf average) | **Yes** (Hessian-weighted shared leaves + sample-weighted residual trees) |
| **5. Remains Valid LightGBM Model** | Yes (`lgb.Booster` & `.pkl`) | Yes (`lgb.Booster` & `.pkl`) | **Yes** (`lgb.Booster` & `BoosterWrapperClassifier` `.pkl`) |
| **6. Existing 39-Feature Schema** | 100% Compatible | 100% Compatible | **100% Compatible** |
| **7. Captures New Split Boundaries** | Yes | No (fixed splits from baseline) | **Yes** (via appended residual trees) |
| **8. Calibrates Existing Rules** | Indirectly | Yes (directly updates base leaves) | **Yes** (directly refits shared leaves) |

---

## 3. Actual Implemented Algorithm: `FedGBDT-Hybrid`

Let the global model at the start of round $r$ have $T_r$ shared trees $\{f_0, f_1, \dots, f_{T_r - 1}\}$.

### Step 1: Sequential Coordinate-Descent Newton Leaf Refitting on Shared Trees (`refit_booster_leaves_newton`)

Why not use LightGBM's built-in `booster.refit()`? LightGBM's native `booster.refit()` computes unweighted binary log-loss gradients (`scale_pos_weight = 1.0`), whereas `APP Model B` was trained with class-balanced positive weighting (`scale_pos_weight = neg_count / pos_count`). Applying unweighted `booster.refit()` collapses positive leaf log-odds toward the unweighted base rate.

Instead, each client $m \in \{1, \dots, M\}$ holds local training dataset $\mathcal{D}_m = \mathcal{D}_m^{(\text{base})} \cup \mathcal{D}_m^{(\text{feedback})}$ of size $n_m$ with local positive weight $w_{m,+} = \text{clip}(n_{m,-} / n_{m,+}, 1.0, 1000.0)$ and sample weight $w_i = w_{m,+}$ if $y_i = 1$ else $1.0$.

Starting from initial raw log-odds $F^{(0)}(x_i) = \sum_{t=0}^{T_r-1} f_t(x_i)$, client $m$ iterates **sequentially** over each shared tree $t = 0, \dots, T_r - 1$:
1. Computes current probabilities $p_i = \sigma(F^{(t)}(x_i))$, first-order gradients, and second-order Hessians for the class-weighted binary log-loss objective:
   $$g_i = w_i (p_i - y_i), \qquad h_i = w_i \, p_i (1 - p_i)$$
2. Sums gradients and Hessians inside each leaf $\ell \in \{0, \dots, L_t - 1\}$ of tree $t$:
   $$G_{m, t, \ell} = \sum_{i \in I_{m, t, \ell}} g_i, \qquad H_{m, t, \ell} = \sum_{i \in I_{m, t, \ell}} h_i, \qquad C_{m, t, \ell} = |I_{m, t, \ell}|$$
3. For active leaves ($C_{m, t, \ell} > 0$ and $H_{m, t, \ell} > 10^{-12}$), computes the damped, L2-regularized Newton step:
   $$\Delta v_{m, t, \ell} = \text{clip}\left(-\eta_{\text{refit}} \frac{G_{m, t, \ell}}{H_{m, t, \ell} + \lambda}, \, -1.5, \, 1.5\right), \qquad v_{m, t, \ell} = v_{t, \ell}^{(0)} + \Delta v_{m, t, \ell}$$
   For empty/zero-Hessian leaves ($C_{m, t, \ell} = 0$ or $H_{m, t, \ell} \le 10^{-12}$), $\Delta v_{m, t, \ell} = 0$ and $H_{m, t, \ell} = 0.0$.
4. Updates the running additive log-odds score before proceeding to tree $t+1$:
   $$F^{(t+1)}(x_i) = F^{(t)}(x_i) + \Delta v_{m, t, \ell(x_i)}$$
5. Writes $v_{m, t, \ell}$ into `leaf_value=`, $H_{m, t, \ell}$ into `leaf_weight=`, and $C_{m, t, \ell}$ into `leaf_count=`.

### Step 2: Local Residual Tree Boosting (`lgb.train` with `init_model`)
Starting from the leaf-refitted booster (`init_model=refitted_booster`), each client $m$ grows $K$ additional residual trees $\{g_{m, 1}, \dots, g_{m, K}\}$ via `lgb.train` (`learning_rate = 0.015`, `num_leaves = 15`, `min_data_in_leaf = 50`, `scale_pos_weight = w_{m,+}`). LightGBM incorporates `learning_rate` directly into the exported `leaf_value=` of each residual tree.

### Step 3: Flower Server Federated Aggregation (`aggregate_boosters_hybrid`)

1. **Shared Trees ($t = 0, \dots, T_r - 1$) — Hessian-Weighted Leaf Aggregation (Default Mode `"hessian"`)**:
   For each shared tree $t$ and leaf $\ell$, the server aggregates client leaf values weighted by their exact local leaf Hessians $H_{m, t, \ell}$ (`leaf_weight`):
   $$H_{t, \ell}^{(\text{agg})} = \sum_{m=1}^M H_{m, t, \ell}, \qquad v_{t, \ell}^{(\text{agg})} = \begin{cases} \dfrac{\sum_{m=1}^M H_{m, t, \ell} \, v_{m, t, \ell}}{H_{t, \ell}^{(\text{agg})}} & \text{if } H_{t, \ell}^{(\text{agg})} > 10^{-12} \\[10pt] \sum_{m=1}^M \gamma_m \, v_{m, t, \ell} & \text{otherwise (Zero-Hessian Fallback)} \end{cases}$$
   where $\gamma_m = \frac{n_m}{\sum_{j=1}^M n_j}$ (falling back to $\frac{1}{M}$ if $\sum_j n_j = 0$). A comparison mode `leaf_aggregation_mode="sample"` is also implemented for controlled ablation experiments.
   The aggregated shared leaf value is blended with the prior global leaf value using step size $\beta_{\text{shared}} \in \{0.10, 0.25, 0.50, 1.0\}$:
   $$v_{t, \ell}^{(\text{global})} = (1 - \beta_{\text{shared}}) v_{t, \ell}^{(0)} + \beta_{\text{shared}} v_{t, \ell}^{(\text{agg})}$$

2. **Newly Grown Residual Trees ($g_{m, k}$) — Sample-Weighted Ensemble Concatenation**:
   For each client $m \in \{1, \dots, M\}$ and residual tree $g_{m, k}$ ($k = 1, \dots, K$), the server scales every leaf value by $\alpha_{\text{res}} \cdot \gamma_m$:
   $$\tilde{v}_{m, k, \ell} = \alpha_{\text{res}} \cdot \gamma_m \cdot v_{m, k, \ell}$$
   and appends the $M \times K$ scaled residual trees to the global LightGBM Booster (`Tree=T_r` through `Tree=T_r + M\cdot K - 1`).

3. **Disjoint Validation Split for Hyperparameter Tuning vs. Promotion Gating**:
   * **Tuning Validation Split (`df_tune_val`, `550 < step <= 600`, `93,026` rows)**: Used strictly to select $(\beta_{\text{shared}}, \alpha_{\text{res}})$.
   * **Gate & Threshold Calibration Validation Split (`df_gate_val`, `600 < step <= 650`, `22,739` rows)**: Used strictly to calibrate operating thresholds (`strict_01_fpr`, `standard_10_fpr`) and evaluate `validate_candidate_global_model()`.
   * **Untouched Final Test Split (`df_global_test`, `step > 650`, `80,826` rows)**: Never used during training, aggregation, tuning, threshold calibration, or gating.
