# SAFARI APP Federated Learning — Phase 2B: Mathematical Differential Privacy Design

## 1. Formal Privacy Model, Adjacency Definitions & Threat Scope

### 1.1 Record-Level Differential Privacy (Primary Objective)

Let $D_k = \{(x_i, y_i)\}_{i=1}^{n_k}$ denote the local dataset held by bank client $k \in \{1, \dots, K\}$, where each record $r_i = (x_i, y_i)$ represents a single Application Push Payment (`APP`) transaction with feature vector $x_i \in \mathcal{X} \subseteq \mathbb{R}^{39}$ and fraud label $y_i \in \{0, 1\}$.

#### Comparison of Record-Level Adjacency Definitions

1. **Add/Remove Record Adjacency ($D_k \sim_{\text{add}} D_k'$)**:
   Two local datasets $D_k$ and $D_k'$ are adjacent if $D_k'$ is obtained by adding or removing a single transaction record $r_0 = (x_0, y_0)$:
   $$D_k \sim_{\text{add}} D_k' \iff |D_k \ominus D_k'| = |(D_k \setminus D_k') \cup (D_k' \setminus D_k)| = 1$$
2. **Replacement Record Adjacency ($D_k \sim_{\text{rep}} D_k'$)**:
   Two local datasets $D_k$ and $D_k'$ are adjacent if $|D_k| = |D_k'|$ and they differ in exactly one transaction record ($D_k' = (D_k \setminus \{r_0\}) \cup \{r_0'\}$):
   $$D_k \sim_{\text{rep}} D_k' \iff |D_k| = |D_k'| \text{ and } |D_k \setminus D_k'| = 1$$

#### Selected Primary Adjacency Model: Add/Remove Record Adjacency ($\sim_{\text{add}}$)

We select **Add/Remove Record Adjacency ($\sim_{\text{add}}$)** as the primary record-level adjacency definition for the SAFARI APP pipeline for three mathematical and operational reasons:
1. **Variable-Cardinality Feedback Streams**: In SAFARI APP, investigator confirmations in `feedback.db` arrive asynchronously between rounds, changing the dataset cardinality $|D_k|$. Add/Remove adjacency naturally models the presence or absence of a single customer transaction or investigator-reviewed event without assuming that $|D_k|$ is publicly fixed.
2. **Standard Alignment with Rényi DP & Moments Accountant Literature**: Add/Remove adjacency is the standard convention in Abadi et al. (2016), Mironov (2017), and Balle et al. (2020).
3. **Exact Conversion to Replacement Adjacency**: Any replacement of $r_0$ by $r_0'$ is the composition of one removal and one addition. By the triangle inequality, for any vector sum query $S(D_k) = \sum_{r_i \in D_k} \psi(r_i)$, the Replacement $L_2$ sensitivity satisfies:
   $$\Delta_2^{\text{rep}}(S) \le 2\, \Delta_2^{\text{add}}(S)$$
   (and for non-negative Hessian queries where $\psi(r_i) \ge 0$ in disjoint leaves, $\Delta_2^{\text{rep}}(H) = \sqrt{2}\, \Delta_2^{\text{add}}(H)$). Both sensitivities are reported explicitly in our privacy accountant.

#### Deduplication & Elimination of Multi-Copy Feedback Upsampling in Record-Level DP

In the non-DP local trainer ([`app_fl/client/local_trainer.py#L62-L120`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L62-L120)), `load_client_training_data()` duplicates each confirmed investigator feedback row $U = 8$ times (`feedback_upsample_factor = 8`).
- **Privacy Implication**: If a single transaction record $r_0$ in `feedback.db` were duplicated $U = 8$ times prior to gradient computation, adding or removing $r_0$ would add or remove $8$ rows simultaneously, multiplying its sensitivity by $8\times$!
- **Mandatory DP Enforcement**: When `dp_mode == "record_level"`, `feedback_upsample_factor` is strictly forced to `1` (and `df_train` is deduplicated by `transaction_id` so each physical transaction appears **at most once**). Any emphasis on positive or confirmed records is bounded strictly within the single record's clipped gradient/Hessian cap $(C_g, C_h)$.

---

### 1.2 Client-Level Differential Privacy (Optional Secondary Mode)

We also define **Client-Level Adjacency ($D \sim_{\text{client}} D'$)** as a distinct, optional configuration (`dp_mode = "client_level"`):
- **Definition**: Two federation-wide datasets $D = \{D_1, \dots, D_K\}$ and $D' = \{D_1, \dots, D_K'\}$ are client-adjacent if they differ in the **entire local dataset $D_k$ of a single participating bank institution**.
- **Mechanism**: Each client $k$'s aggregate leaf update vector $\Delta \mathbf{v}_k = \mathbf{v}_k - \mathbf{v}^{(0)} \in \mathbb{R}^{L_{\text{total}}}$ is clipped as a single vector to $L_2$ norm $C_{\text{client}}$:
  $$\overline{\Delta \mathbf{v}}_k = \Delta \mathbf{v}_k \cdot \min\!\left(1.0,\; \frac{C_{\text{client}}}{\|\Delta \mathbf{v}_k\|_2 + 10^{-12}}\right)$$
  and perturbed with Gaussian noise $\mathcal{N}(\mathbf{0}, \sigma^2 C_{\text{client}}^2 \mathbf{I}_{L_{\text{total}}})$ using public uniform client weights ($\gamma_k = 1/K$) instead of private Hessian weights.
- **Limitation in a $K=3$ Bank Federation**: Because the SAFARI simulation has only $K = 3$ banks (Retail, Wealth, SME), hiding an entire bank's participation requires signal-to-noise ratio $\propto 1/K = 1/3$, whereas Record-Level DP averages noise over thousands of transactions per leaf. Furthermore, Client-Level DP and Record-Level DP protect fundamentally different units of privacy and are **never described or reported as equivalent**.

---

## 2. Approach A (Primary Design): Fixed-Topology Differentially Private Leaf Refitting

This section addresses all eight mathematical requirements for making leaf refitting formally $(\varepsilon, \delta)$-differentially private under Record-Level Add/Remove adjacency.

### 2.1 Per-Record Gradient and Hessian Definitions

Let the incoming global LightGBM booster at round $r$ consist of $T$ trees ($t \in \{0, \dots, T-1\}$), where tree $t$ has $L_t$ leaves ($\ell \in \{0, \dots, L_t - 1\}$) and initial leaf values $v_{t,\ell}^{(0)} \in \mathbb{R}$. Let $L_{\text{total}} = \sum_{t=0}^{T-1} L_t$ denote the total number of leaves across the ensemble (e.g., for $T=4$ and $L_t=15$, $L_{\text{total}} = 60$).

For each transaction record $r_i = (x_i, y_i) \in D_k$:
1. **Incoming Log-Odds Margin**:
   $$z_i^{(0)} = f_{\text{global}}(x_i) = \sum_{t=0}^{T-1} v_{t, \ell_t(x_i)}^{(0)}$$
   where $\ell_t(x_i) \in \{0, \dots, L_t - 1\}$ is the unique leaf into which $x_i$ is routed by the fixed split structure of tree $t$.
2. **Predicted Fraud Probability**:
   $$p_i = \sigma\!\left(z_i^{(0)}\right) = \frac{1}{1 + \exp\!\left(-z_i^{(0)}\right)} \in (0, 1)$$
3. **Unweighted Binary Cross-Entropy (Log-Loss) Derivatives**:
   $$g_i^{\text{raw}} = \frac{\partial \mathcal{L}(y_i, z_i^{(0)})}{\partial z_i^{(0)}} = p_i - y_i \in (-1, 1)$$
   $$h_i^{\text{raw}} = \frac{\partial^2 \mathcal{L}(y_i, z_i^{(0)})}{\partial (z_i^{(0)})^2} = p_i(1 - p_i) \in (0, 0.25]$$

### 2.2 Explicit Data-Independent Per-Record Gradient and Hessian Bounds

In the existing non-DP trainer ([`local_trainer.py#L187-L194`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L187-L194)), positive samples are weighted by `w_pos = np.clip(neg_count / pos_count, 1.0, 50.0)`. That weight violates DP in two ways:
1. `neg_count / pos_count` is computed from the private label counts of $D_k$.
2. A $50\times$ weight inflates the worst-case gradient sensitivity of a positive record by $50\times$.

**DP Formulation**:
Let $w_{\text{pos}}^{\text{DP}} \ge 1.0$ be a **public, data-independent hyperparameter** (default $w_{\text{pos}}^{\text{DP}} = 1.0$ for natural unweighted Newton steps, or a fixed public constant if class-weighted steps are desired), so $w(y_i) = w_{\text{pos}}^{\text{DP}}$ if $y_i = 1$ and $1.0$ if $y_i = 0$.
Let $C_g > 0$ and $C_h > 0$ be public per-record clipping thresholds (default $C_g = 1.0$, $C_h = 0.25$). Each record's first- and second-order derivatives are explicitly clipped:
$$\bar{g}_i = \text{clip}\!\left(w(y_i)\,(p_i - y_i),\; -C_g,\; +C_g\right) \in [-C_g, +C_g]$$
$$\bar{h}_i = \text{clip}\!\left(w(y_i)\,p_i(1 - p_i),\; 0.0,\; C_h\right) \in [0.0, C_h]$$

> [!NOTE]
> When $w_{\text{pos}}^{\text{DP}} = 1.0$, $C_g = 1.0$, and $C_h = 0.25$, every transaction record automatically satisfies $|\bar{g}_i| = |p_i - y_i| \le 1.0 = C_g$ and $0 \le \bar{h}_i = p_i(1-p_i) \le 0.25 = C_h$ **without clipping bias**, because logistic loss has naturally bounded first and second derivatives!

### 2.3 Replacing Sequential Coordinate Refitting with Simultaneous (Non-Cascading) Refitting

#### Why Sequential Refitting Breaks Bounded Sensitivity
In the non-DP `refit_booster_leaves_newton` ([`local_trainer.py#L202-L239`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L202-L239)), after tree $t=0$ is updated by $\Delta v_{0,\ell}$, the code executes:
```python
raw_scores = raw_scores + delta_v[leaves_t]
```
before computing $p_i, g_i, h_i$ for tree $t=1$.
Under this sequential loop:
1. Adding a single record $r_0$ changes leaf $\ell_0(x_0)$ in Tree $0$.
2. That perturbation shifts `raw_scores` for **all other records** $r_j \in D_k$ that visited leaf $\ell_0(x_0)$.
3. In Tree $1$, those records $r_j$ scatter across **all $L_1$ leaves** of Tree $1$, perturbing every leaf of Tree $1$, which then perturbs every leaf of Tree $2, \dots, T-1$.
This coupling causes per-record sensitivity to cascade across trees and makes clean per-leaf sufficient-statistic privatization impossible without re-evaluating noisy margins sequentially.

#### Simultaneous (Jacobi) Bounded Leaf Refitting
To eliminate cross-record coupling completely, DP Leaf Refitting evaluates $(\bar{g}_i, \bar{h}_i)$ **once** at the frozen incoming global margin $z_i^{(0)} = f_{\text{global}}(x_i)$.
Because $(\bar{g}_i, \bar{h}_i)$ depends **only** on record $i$'s own $(x_i, y_i)$ and the public incoming model $f_{\text{global}}$, records do not interact before aggregation. To prevent overshooting when all $T$ trees step simultaneously along the same residual direction, the per-tree step size includes an ensemble damping factor $1/T$ (or $\eta_t = \frac{\eta \cdot \gamma^t}{T}$).

### 2.4 Exact $L_2$ Sensitivity Proof (Orthogonal Leaf-Routing Theorem)

**Theorem 1 (Global $L_2$ Sensitivity of Stacked Leaf Sufficient Statistics).**
*Let $T$ be the number of shared trees with leaf counts $L_0, \dots, L_{T-1}$ and total leaves $L_{\text{total}} = \sum_{t=0}^{T-1} L_t$. Define the stacked leaf gradient sum vector $\mathbf{G}(D_k) \in \mathbb{R}^{L_{\text{total}}}$ and stacked leaf Hessian sum vector $\mathbf{H}(D_k) \in \mathbb{R}^{L_{\text{total}}}$ with components:*
$$G_{t,\ell}(D_k) = \sum_{i \in D_k} \mathbb{I}[\ell_t(x_i) = \ell]\, \bar{g}_i, \qquad H_{t,\ell}(D_k) = \sum_{i \in D_k} \mathbb{I}[\ell_t(x_i) = \ell]\, \bar{h}_i$$
*where $|\bar{g}_i| \le C_g$ and $0 \le \bar{h}_i \le C_h$ for all $i$. Under Add/Remove Record Adjacency ($D_k \sim_{\text{add}} D_k'$), the global $L_2$ sensitivities of $\mathbf{G}$ and $\mathbf{H}$ are:*
$$\Delta_2(\mathbf{G}) = \sup_{D_k \sim_{\text{add}} D_k'} \|\mathbf{G}(D_k) - \mathbf{G}(D_k')\|_2 = C_g \sqrt{T}$$
$$\Delta_2(\mathbf{H}) = \sup_{D_k \sim_{\text{add}} D_k'} \|\mathbf{H}(D_k) - \mathbf{H}(D_k')\|_2 = C_h \sqrt{T}$$

*Proof.* Without loss of generality, let $D_k' = D_k \cup \{r_0\}$ where $r_0 = (x_0, y_0)$. Because each decision tree $t \in \{0, \dots, T-1\}$ partitions $\mathcal{X}$ into mutually exclusive and collectively exhaustive leaves $\{0, \dots, L_t - 1\}$, the indicator vector $\mathbf{e}_t(x_0) = \big(\mathbb{I}[\ell_t(x_0) = 0], \dots, \mathbb{I}[\ell_t(x_0) = L_t - 1]\big)^\top \in \{0, 1\}^{L_t}$ has exactly one non-zero entry equal to $1$, so $\|\mathbf{e}_t(x_0)\|_2^2 = 1$.
Therefore:
$$\|\mathbf{G}(D_k') - \mathbf{G}(D_k)\|_2^2 = \sum_{t=0}^{T-1} \sum_{\ell=0}^{L_t - 1} \mathbb{I}[\ell_t(x_0) = \ell]\, \bar{g}_0^2 = \sum_{t=0}^{T-1} \bar{g}_0^2 \|\mathbf{e}_t(x_0)\|_2^2 = T \bar{g}_0^2 \le T C_g^2$$
Taking the square root yields $\Delta_2(\mathbf{G}) = C_g \sqrt{T}$. By identical reasoning with $0 \le \bar{h}_0 \le C_h$, $\|\mathbf{H}(D_k') - \mathbf{H}(D_k)\|_2^2 = T \bar{h}_0^2 \le T C_h^2$, giving $\Delta_2(\mathbf{H}) = C_h \sqrt{T}$. $\square$

> [!IMPORTANT]
> Notice that $\Delta_2(\mathbf{G}) = C_g \sqrt{T}$ and $\Delta_2(\mathbf{H}) = C_h \sqrt{T}$ are **completely independent of the number of leaves $L_t$ per tree**! Even though a tree has $L_t = 15$ leaves ($60$ total leaves across $T=4$ trees), a single transaction record can only enter **one leaf per tree**, so the $L_2$ sensitivity scales with $\sqrt{T} = 2$, **not** $\sqrt{L_{\text{total}}} = \sqrt{60} \approx 7.75$. This $3.87\times$ reduction in sensitivity directly reduces required Gaussian noise variance by $15\times$!

### 2.5 Privatizing Both Leaf Updates (`leaf_value`) and Hessian Weights (`leaf_weight`)

Let $\sigma_G > 0$ and $\sigma_H > 0$ be the Gaussian noise multipliers allocated to the gradient and Hessian sufficient statistics (by default $\sigma_G = \sigma_H = \sigma \sqrt{2}$ so that their combined composition equals a single mechanism with effective noise multiplier $\sigma_{\text{eff}} = \sigma$; see Section 4.2).

On client $k$:
1. **Gaussian Mechanism on Leaf Gradient Sums**:
   For every tree $t \in \{0, \dots, T-1\}$ and leaf $\ell \in \{0, \dots, L_t - 1\}$:
   $$\widetilde{G}_{k,t,\ell} = G_{t,\ell}(D_k) + \xi_{k,t,\ell}^{(G)}, \qquad \xi_{k,t,\ell}^{(G)} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}\!\left(0,\; \sigma_G^2 C_g^2 T\right)$$
2. **Gaussian Mechanism on Leaf Hessian Sums**:
   $$\widetilde{H}_{k,t,\ell}^{\text{raw}} = H_{t,\ell}(D_k) + \xi_{k,t,\ell}^{(H)}, \qquad \xi_{k,t,\ell}^{(H)} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}\!\left(0,\; \sigma_H^2 C_h^2 T\right)$$
3. **Deterministic Post-Processing to Form `leaf_weight` and `leaf_value`**:
   - **Privatized Hessian Weight (`leaf_weight`)**:
     Project $\widetilde{H}_{k,t,\ell}^{\text{raw}}$ onto the non-negative reals:
     $$\widetilde{H}_{k,t,\ell} = \max\!\left(0.0,\; \widetilde{H}_{k,t,\ell}^{\text{raw}}\right)$$
   - **Privatized Refitted Leaf Value (`leaf_value`)**:
     Using public L2 regularization $\lambda_2 > 0$ (where $\lambda_2 \ge 10.0$ ensures numerical stability even when $\widetilde{H}_{k,t,\ell} = 0$) and public step size $\eta_t = \frac{\eta \cdot \gamma^t}{T}$:
     $$\Delta \tilde{v}_{k,t,\ell} = \text{clip}\!\left(-\eta_t \frac{\widetilde{G}_{k,t,\ell}}{\widetilde{H}_{k,t,\ell} + \lambda_2},\; -\Delta_{\max},\; +\Delta_{\max}\right)$$
     $$\tilde{v}_{k,t,\ell} = v_{t,\ell}^{(0)} + \Delta \tilde{v}_{k,t,\ell}$$

**Post-Processing Guarantee**: Because $(\tilde{\mathbf{v}}_k, \widetilde{\mathbf{H}}_k)$ is a purely deterministic function of $(\widetilde{\mathbf{G}}_k, \widetilde{\mathbf{H}}_k^{\text{raw}})$ and public constants $(v^{(0)}, \eta_t, \lambda_2, \Delta_{\max})$, releasing both `leaf_value` $= \tilde{\mathbf{v}}_k$ and `leaf_weight` $= \widetilde{\mathbf{H}}_k$ in the serialized LightGBM model satisfies $(\varepsilon, \delta)$-DP with **zero privacy leakage beyond the two Gaussian mechanisms** $(\widetilde{\mathbf{G}}_k, \widetilde{\mathbf{H}}_k^{\text{raw}})$.

### 2.6 Suppression of Sample-Count Metadata (`leaf_count`, `internal_count`, `num_examples`)

As established in the Phase 2A Communication Audit:
- `leaf_count` in every tree is set to $\mathbf{0} = [0, 0, \dots, 0] \in \mathbb{Z}^{L_t}$.
- `internal_count` in every shared tree is frozen to the incoming public tree's metadata (never recomputed from $D_k$).
- `FitRes.num_examples` is set to $1$ (so normalized fallback client weights are uniform $\gamma_k = 1/K$).
- All private counts and local validation metrics in `FitRes.metrics` are zeroed out.

### 2.7 Server-Side Hessian-Weighted Aggregation on Privatized Quantities

When `LightGBMHybridFedStrategy.aggregate_fit()` invokes `aggregate_boosters_hybrid()` ([`strategy.py#L460-L488`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L460-L488)):
1. For each shared tree $t$ and leaf $\ell$, the server extracts client $k$'s privatized `leaf_value` $\tilde{v}_{k,t,\ell}$ and privatized `leaf_weight` $\widetilde{H}_{k,t,\ell} \ge 0$.
2. The server computes the aggregate noisy Hessian weight:
   $$\widetilde{H}_{t,\ell}^{\text{agg}} = \sum_{k=1}^K \widetilde{H}_{k,t,\ell}$$
3. When $\widetilde{H}_{t,\ell}^{\text{agg}} > \tau_H$ (default $\tau_H = 10^{-12}$, or a configurable positive floor under DP):
   $$\tilde{v}_{t,\ell}^{\text{agg}} = \frac{\sum_{k=1}^K \widetilde{H}_{k,t,\ell}\, \tilde{v}_{k,t,\ell}}{\widetilde{H}_{t,\ell}^{\text{agg}}}$$
   Otherwise (if all clients had $\widetilde{H}_{k,t,\ell} = 0$), it falls back gracefully to the uniform client average $\frac{1}{K} \sum_{k=1}^K \tilde{v}_{k,t,\ell}$ (since $\gamma_k = 1/K$).
4. Because server-side aggregation, $(\beta_{\text{shared}})$ step-size tuning on the server's disjoint `df_tune_val`, and validation gating on `df_gate_val` do not touch the clients' private datasets $D_1, \dots, D_K$, they are post-processing with respect to the clients' DP guarantee.

### 2.8 Treatment of Baseline Tree Topology (`APP_B_v1` Prior Scoping)

A rigorous privacy statement must explicitly address how the shared tree topology (split features and thresholds) was obtained:

1. **Starting from Baseline `APP_B_v1` (or `APP_FL_v1`, which is a byte-identical copy of `APP_B_v1`)**:
   - `APP_B_v1` is a 4-tree LightGBM model trained prior to federated learning on the historical centralized PaySim slice ($\text{step} \le 500$).
   - The federated client datasets (`client_1`, `client_2`, `client_3` local splits and `feedback.db` investigator confirmations) are disjoint from or subsequent to the baseline release, and in our threat model `APP_B_v1` is an **already-deployed public/shared prior artifact** distributed to all banks at Round 0.
   - **Formal Privacy Scope**: When Fixed-Topology DP Leaf Refitting starts from `APP_B_v1` (`starting_version = "APP_B_v1"` or `"APP_FL_v1"`), the tree split topology is fixed prior knowledge independent of the federated training rounds. The resulting federated models satisfy **unconditional $(\varepsilon, \delta)$-Record-Level Differential Privacy with respect to all client training records and investigator feedback records accessed during the federated learning rounds**, conditioned on the public prior `APP_B_v1`.
2. **Starting from Later Non-DP Federated Models (`APP_FL_v2` through `APP_FL_v10`)**:
   - `APP_FL_v2` through `APP_FL_v10` contain residual trees whose split features and thresholds were learned on `client_1`, `client_2`, and `client_3` during earlier non-DP federated rounds.
   - Therefore, running Fixed-Topology DP Leaf Refitting starting from `APP_FL_v10` privatizes **only the new leaf refit updates in subsequent rounds** and does **not** retroactively privatize the residual tree splits embedded inside `APP_FL_v10`.
   - Accordingly, all formal DP benchmarks and certifications in Phase 2 start from the 4-tree baseline prior **`APP_B_v1`** with `local_trees_per_round = 0`.

---

## 3. Approach B: Differentially Private Residual Tree Generation — Feasibility & Tradeoff Analysis

In the non-DP `FedGBDT-Hybrid` architecture, each client grows $M = 2$ new local residual trees per round using `lgb.train(..., init_model=refitted_booster, num_boost_round=2)` ([`local_trainer.py#L311-L318`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L311-L318)).

### 3.1 Why Native LightGBM `lgb.train` Cannot Be Record-Level DP

LightGBM's C++ tree learner (`gbdt`) constructs each internal node by scanning feature histograms across local training rows and deterministically selecting the split `(feature_j, threshold_s)` that maximizes exact regularised gain:
$$\text{Gain}(I_L, I_R) = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma_{\text{split}}$$
1. **Unprivatized Split Selection**: Both the chosen feature index and the continuous split threshold $s$ are deterministic functions of $D_k$. Adding or removing a single outlier transaction can flip the winning split feature or shift the bin boundary $s$, leaking private feature values ($\varepsilon = \infty$).
2. **Embedded Exact Counts & Feature Ranges**: As shown in our Phase 2A Communication Audit, `lgb.train` writes exact integer node sample counts (`internal_count[0] = 44188`), exact feature `[min:max]` intervals (`feature_infos`), and exact class ratio `[scale_pos_weight]` directly into the serialized model string.
3. **Post-Hoc Leaf Noise Is Insufficient**: Adding Gaussian noise to the leaves of a tree whose splits were chosen greedily on unprivatized local data **does not make the tree differentially private**, because the tree topology itself encodes private data dependencies.

### 3.2 What Formal DP Residual Tree Growth Would Require (DP-GBDT Literature)

To make residual tree construction formally $(\varepsilon, \delta)$-DP (following Li et al., *"Privacy-Preserving Gradient Boosting Decision Trees"*, AAAI 2020; Maddock et al., *"Federated Boosted Decision Trees with Differential Privacy"*, CCS 2022), each client would have to replace LightGBM's C++ tree builder with a custom DP tree learner:
1. **Data-Independent Feature Quantile Bins**: All 39 features must be discretized using public, data-independent bin edges (since local quantile sketching leaks private distributions).
2. **Exponential Mechanism / Report-Noisy-Max at Every Internal Node**:
   For $M = 2$ residual trees of depth $d = 4$ ($14$ internal nodes per tree, $28$ internal nodes per round), the client must evaluate split gains across all $39$ features $\times B$ public bins using the Exponential Mechanism with sensitivity $\Delta_{\text{gain}} = O(C_g^2 / \lambda)$.
3. **Depth-Wise Privacy Budget Splitting**:
   Because a single transaction record traverses $d = 4$ internal levels plus $1$ leaf in each of the $M = 2$ residual trees (in addition to the $T = 4$ shared base trees), the per-round privacy budget must be split across:
   $$N_{\text{mechanisms}} = \underbrace{2}_{\text{shared }(G, H)} + \underbrace{M \times d}_{\text{internal split levels}} + \underbrace{2 M}_{\text{residual leaf }(G, H)} = 2 + 2(4) + 4 = 14 \text{ mechanisms per round!}$$
   By RDP composition, dividing the privacy budget across $14$ mechanisms per round inflates the required noise standard deviation on every split and leaf by $\sim \sqrt{14} \approx 3.74\times$, causing random/degenerate splits on rare fraud events ($0.1\%$ positive rate) and severe PR-AUC collapse under realistic $\varepsilon \in [1, 8]$.

### 3.3 Engineering & Mathematical Decision

| Criterion | Approach A: Fixed-Topology DP Leaf Refitting (`local_trees_per_round = 0`) | Approach B: Custom DP Residual Tree Learner |
| :--- | :--- | :--- |
| **Formal $(\varepsilon, \delta)$-DP Validity** | **Exact & Proven** (Orthogonal Leaf-Routing Theorem + Gaussian Mechanism + Post-Processing) | Requires custom Python tree builder with public binning + Exponential Mechanism |
| **Mechanisms Composed per Round** | **2** ($\widetilde{\mathbf{G}}_k$ and $\widetilde{\mathbf{H}}_k$ on shared leaves) | **14+** (shared leaves + $M \cdot d$ internal split selections + residual leaves) |
| **LightGBM Native C++ Compatibility** | **100% Compatible** (Produces standard `model.txt` boosters with exact baseline topology) | **Incompatible** with `lgb.train()` C++ split learner |
| **Fraud Detection Utility at $\varepsilon \in [1, 8]$** | **High** (Preserves domain-validated baseline splits while adapting leaf log-odds to client data) | **Low** (Noisy split selection degrades rare-class fraud precision at $0.1\%$ FPR) |

**Conclusion**: For strict `record_level` and `client_level` DP modes, we select **Approach A (Fixed-Topology Differentially Private Leaf Refitting)** with `local_trees_per_round = 0` as the primary production DP mechanism. When `dp_mode == "off"`, the existing hybrid algorithm (`local_trees_per_round = 2` with Phase 1 tree pruning) remains 100% preserved.

---

## 4. Privacy Accounting Architecture (Rényi Differential Privacy)

### 4.1 Why Rényi Differential Privacy (RDP) Over Naive Basic Composition

Across $R$ federated rounds where each round releases two Gaussian mechanisms ($\widetilde{\mathbf{G}}_k$ and $\widetilde{\mathbf{H}}_k^{\text{raw}}$), basic composition scales $\varepsilon$ linearly with $2R$, whereas **Rényi Differential Privacy (RDP)** (Mironov, 2017) composes tightly and sublinearly ($\varepsilon \propto \sqrt{R}$) in exact closed form for Gaussian mechanisms without requiring external heavy dependencies (`opacus` / `tensorflow-privacy`).

### 4.2 Exact RDP Equations & Conversion to $(\varepsilon, \delta)$-DP

1. **Single Gaussian Mechanism RDP**:
   A Gaussian mechanism $M(D) = f(D) + \mathcal{N}(\mathbf{0}, \sigma_m^2 \Delta_2(f)^2 \mathbf{I})$ with noise-to-sensitivity ratio (noise multiplier) $\sigma_m = \frac{\text{std}}{\Delta_2(f)}$ satisfies $(\alpha, \rho_m(\alpha))$-RDP for all orders $\alpha > 1$, where:
   $$\rho_m(\alpha) = \frac{\alpha}{2 \sigma_m^2}$$
   *(Under Replacement Adjacency $\sim_{\text{rep}}$ where $\Delta_2^{\text{rep}} = 2 \Delta_2^{\text{add}}$, the effective noise multiplier is $\sigma_m^{\text{rep}} = \sigma_m / 2$, so $\rho_m^{\text{rep}}(\alpha) = \frac{2\alpha}{\sigma_m^2} = 4 \rho_m(\alpha)$).*

2. **Per-Round Composition of Gradient and Hessian Releases (Record-Level DP)**:
   In each round $r$, client $k$ releases $\widetilde{\mathbf{G}}_k$ (with noise multiplier $\sigma_G$) and $\widetilde{\mathbf{H}}_k^{\text{raw}}$ (with noise multiplier $\sigma_H$). By sequential composition of RDP (Mironov, 2017, Proposition 1):
   $$\rho_{\text{round}}(\alpha) = \rho_G(\alpha) + \rho_H(\alpha) = \frac{\alpha}{2\sigma_G^2} + \frac{\alpha}{2\sigma_H^2}$$
   Specifically, when we parameterize the round by a single **effective round noise multiplier $\sigma$** (`FL_DP_NOISE_MULTIPLIER`) and set:
   $$\sigma_G = \sigma \sqrt{2}, \qquad \sigma_H = \sigma \sqrt{2}$$
   the per-round RDP is exactly:
   $$\rho_{\text{round}}(\alpha) = \frac{\alpha}{4\sigma^2} + \frac{\alpha}{4\sigma^2} = \frac{\alpha}{2\sigma^2}$$
   This means the joint release of both privatized leaf values and privatized Hessian weights has the **exact same RDP curve as a single Gaussian mechanism with noise multiplier $\sigma$**!
   - Specifically, the noise standard deviations added to each leaf coordinate are:
     $$\text{std}(G_{t,\ell}) = \sigma_G \Delta_2(\mathbf{G}) = (\sigma \sqrt{2}) (C_g \sqrt{T}) = \sigma C_g \sqrt{2T}$$
     $$\text{std}(H_{t,\ell}) = \sigma_H \Delta_2(\mathbf{H}) = (\sigma \sqrt{2}) (C_h \sqrt{T}) = \sigma C_h \sqrt{2T}$$

3. **Multi-Round Composition Across $R$ Rounds**:
   After $R$ federated rounds with effective noise multipliers $\sigma^{(1)}, \dots, \sigma^{(R)}$:
   $$\rho_{\text{total}}(\alpha) = \sum_{r=1}^R \rho_{\text{round}}^{(r)}(\alpha) = \sum_{r=1}^R \frac{\alpha}{2(\sigma^{(r)})^2}$$

4. **Conversion from $(\alpha, \rho_{\text{total}}(\alpha))$-RDP to $(\varepsilon, \delta)$-DP**:
   For any target $\delta \in (0, 1)$, we evaluate a dense grid of RDP orders $\alpha \in \mathcal{A} \subset (1, \infty)$ (e.g., 128 log-spaced and linear orders from $\alpha = 1.05$ to $\alpha = 256.0$) using the tight analytical conversion bound of Balle et al. (2020, Theorem 21) / Canonne, Kamath & Steinke (2020):
   $$\varepsilon(\delta) = \min_{\alpha \in \mathcal{A}} \left\{ \rho_{\text{total}}(\alpha) + \frac{\ln(1/\delta) + (\alpha - 1)\ln(1 - 1/\alpha) - \ln(\alpha)}{\alpha - 1} \right\}$$
   (alongside the classical Mironov 2017 bound $\min_{\alpha > 1} \{\rho_{\text{total}}(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1}\}$, reporting both and using the valid analytical bound).

5. **Parallel Composition Across Disjoint Bank Clients**:
   Because bank clients $k \in \{1, \dots, K\}$ hold disjoint transaction partitions $D_1, \dots, D_K$, by parallel composition the federation-wide record-level privacy guarantee for any record $r_0 \in \bigcup_{k=1}^K D_k$ is $\max_{k} \varepsilon_k(\delta) = \varepsilon(\delta)$.

### 4.3 Concrete Numerical Example ($\delta = 10^{-5}$, $T = 4$ Trees, $R = 5$ Rounds)

Using $\delta = 10^{-5}$ (appropriate since each client holds $44{,}000$–$70{,}000$ rows, so $\delta \ll 1/\max_k |D_k| \approx 1.4 \times 10^{-5}$):

| Noise Multiplier $\sigma$ | Leaf Grad Std ($\sigma C_g \sqrt{2T}$, $C_g=1$) | Leaf Hess Std ($\sigma C_h \sqrt{2T}$, $C_h=0.25$) | 1-Round $\varepsilon$ ($\sim_{\text{add}}$) | 5-Round $\varepsilon$ ($\sim_{\text{add}}$) | 10-Round $\varepsilon$ ($\sim_{\text{add}}$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| $\sigma = 5.0$ | $14.142$ | $3.536$ | $\approx 0.78$ | $\approx 1.85$ | $\approx 2.69$ |
| $\sigma = 2.5$ | $7.071$ | $1.768$ | $\approx 1.65$ | $\approx 3.98$ | $\approx 5.86$ |
| $\sigma = 1.5$ | $4.243$ | $1.061$ | $\approx 2.91$ | $\approx 7.18$ | $\approx 10.71$ |

### 4.4 Persistent Privacy Accountant & Hard Budget Stopping

We will implement a dedicated module [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py) (`RDPPrivacyAccountant`) that:
1. Tracks the cumulative RDP vector $\boldsymbol{\rho}_{\text{total}}(\alpha)$ across all rounds.
2. Checks **before** executing round $r$ whether adding $\rho_{\text{round}}^{(r)}(\alpha)$ would cause $\varepsilon_{\text{next}}(\delta) > \varepsilon_{\max}$ (`FL_DP_MAX_EPSILON`). If so, it raises `PrivacyBudgetExhaustedError` and cleanly halts federated training before any private data is accessed in round $r$.
3. Atomically persists the full round-by-round ledger (`round`, `dp_mode`, `adjacency_type`, `noise_multiplier`, `clip_norm_g`, `clip_norm_h`, `num_trees`, `round_epsilon`, `cumulative_epsilon`, ` cumulative_epsilon_replacement`, `delta`, `timestamp`) to a JSON file (`dp_accountant_state.json`) in the active workspace/registry directory and embeds the summary in each registered model's `metadata.json`.

---

## 5. Configuration Schema & Proposed Implementation Plan (Phases 2C–2F)

### 5.1 Proposed Configuration Constants in `app_fl/common/config.py`

All DP settings default to `"off"` so existing non-DP tests and workflows remain 100% backward-compatible:

```python
# Phase 14 (Task 2): Differential Privacy Configuration
FL_DP_MODE: str = os.environ.get("FL_DP_MODE", "off")  # "off" | "record_level" | "client_level"
FL_DP_ADJACENCY: str = os.environ.get("FL_DP_ADJACENCY", "add_remove")  # "add_remove" | "replacement"
FL_DP_CLIP_NORM: float = float(os.environ.get("FL_DP_CLIP_NORM", "1.0"))  # C_g (record) or C_client (client)
FL_DP_HESSIAN_CLIP_NORM: float = float(os.environ.get("FL_DP_HESSIAN_CLIP_NORM", "0.25"))  # C_h (record)
FL_DP_NOISE_MULTIPLIER: float = float(os.environ.get("FL_DP_NOISE_MULTIPLIER", "2.5"))  # Effective sigma
FL_DP_DELTA: float = float(os.environ.get("FL_DP_DELTA", "1e-5"))  # Target delta
FL_DP_MAX_EPSILON: float = float(os.environ.get("FL_DP_MAX_EPSILON", "8.0"))  # Hard budget cap
FL_DP_POS_WEIGHT: float = float(os.environ.get("FL_DP_POS_WEIGHT", "1.0"))  # Public class weight in DP mode
```

### 5.2 Step-by-Step Implementation Plan (Awaiting Approval)

1. **Step 1 — Create `app_fl/common/dp_accountant.py` (Phase 2C)**:
   - Implement `RDPPrivacyAccountant` in pure NumPy/SciPy (zero new package installations).
   - Support both `record_level` (composing $\widetilde{\mathbf{G}}$ and $\widetilde{\mathbf{H}}$) and `client_level` (single clipped delta vector $\overline{\Delta \mathbf{v}}_k$), under both `add_remove` and `replacement` adjacency.
   - Implement `can_afford_round()`, `record_round()`, `get_epsilon()`, and atomic JSON state persistence (`save()` / `load()`).
2. **Step 2 — Implement DP Leaf Refitting & Payload Sanitization in `app_fl/client/local_trainer.py` & `app_fl/client/app_fl_client.py` (Phase 2C)**:
   - In `load_client_training_data()`: enforce `feedback_upsample_factor = 1` and strict `transaction_id` deduplication when `dp_mode == "record_level"`.
   - Implement `refit_booster_leaves_dp_record_level()` (simultaneous evaluation at frozen incoming margins $z_i^{(0)}$, explicit clipping to $[-C_g, C_g]$ and $[0, C_h]$, calibrated Gaussian noise with $\Delta_2(\mathbf{G}) = C_g \sqrt{T}$ and $\Delta_2(\mathbf{H}) = C_h \sqrt{T}$, non-negative Hessian projection, zeroed `leaf_count`, verbatim `header_lines` and `footer_block`).
   - Implement `refit_booster_leaves_dp_client_level()` ($L_2$ vector clipping of $\Delta \mathbf{v}_k$ to $C_{\text{client}}$, Gaussian noise $\mathcal{N}(0, \sigma^2 C_{\text{client}}^2 \mathbf{I})$, uniform weights, zeroed `leaf_count`).
   - Enforce `local_trees_per_round = 0` when `dp_mode in ("record_level", "client_level")`.
   - Sanitize `APPFlowerClient.fit()`, `evaluate()`, and `get_properties()` so `num_examples = 1` and all private counts/metrics are suppressed (`0` / `0.0`).
3. **Step 3 — Integrate Accountant & Budget Gate in `app_fl/server/strategy.py` & `app_fl/orchestrator.py` (Phase 2C)**:
   - Add DP parameters and `RDPPrivacyAccountant` integration to `LightGBMHybridFedStrategy` and `run_simulation_round()`.
   - Enforce pre-round budget check (`PrivacyBudgetExhaustedError` stops training cleanly when $\varepsilon > \varepsilon_{\max}$).
   - Record full DP metadata in candidate model `metadata.json` and `dp_accountant_state.json`.
4. **Step 4 — Comprehensive Unit Verification Suite in `tests/test_differential_privacy.py` (Phase 2D)**:
   - Test clipping bounds ($|\bar{g}_i| \le C_g$, $0 \le \bar{h}_i \le C_h$, and empirical $L_2$ sensitivity $\|\mathbf{G}(D) - \mathbf{G}(D')\|_2 \le C_g \sqrt{T}$ under single-record addition/removal).
   - Test deterministic noise reproducibility with fixed `np.random.Generator` seed.
   - Test complete payload sanitization (assert `leaf_count` is all zeros, `num_examples == 1`, `train_positives == 0`, `confirmed_feedback_rows == 0`, no residual trees, verbatim `header_lines` and `footer_block`).
   - Test RDP privacy accountant monotony, sublinear composition, persistence, and hard budget exhaustion stopping.
   - Verify all existing 55 tests continue to pass.
5. **Step 5 — Isolated Privacy–Utility Benchmark & Final Report (Phases 2E–2F)**:
   - Create `app_fl/simulation/run_dp_benchmark.py` running in an isolated temporary directory starting from `APP_B_v1` across:
     - Non-DP fixed-topology reference (`dp_mode="off"`, `local_trees_per_round=0`) and Non-DP hybrid reference (`dp_mode="off"`, `local_trees_per_round=2`, `combined` pruning).
     - Record-Level DP across strong ($\sigma = 5.0$, $\varepsilon \approx 1.85$), moderate ($\sigma = 2.5$, $\varepsilon \approx 3.98$), and relaxed ($\sigma = 1.5$, $\varepsilon \approx 7.18$) privacy budgets.
     - Client-Level DP comparison.
   - Save raw results to `app_fl/logs/dp_benchmark.json` and write `docs/APP_FL_DIFFERENTIAL_PRIVACY_REPORT.md`.
   - Verify 100% SHA-256 hash preservation of all protected production artifacts.
