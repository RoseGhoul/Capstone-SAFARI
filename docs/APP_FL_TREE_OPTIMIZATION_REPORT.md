# SAFARI APP Fraud Detection — Federated Tree Optimization & Maximum Tree Cap Report (Phase 1 & Phase 1.1 Audit)

**Document ID**: `APP_FL_TREE_OPTIMIZATION_REPORT`  
**Module**: Application Push Payment (APP) Fraud Detection — Federated Learning (`FedGBDT-Hybrid`)  
**Phase**: Phase 1 — Tree Budget and Maximum Tree Cap (`FL_MAX_TOTAL_TREES = 30`) & Phase 1.1 Evaluation Audit  
**Status**: Implemented, Benchmarked in Isolated Sandbox, Audited, & Regression-Verified  

---

## 1. Original Tree-Growth Behavior

In the baseline `FedGBDT-Hybrid` architecture (`app_fl/server/strategy.py`), each federated round combines two complementary update mechanisms across $K = 3$ Non-IID bank sites (`client_1` Retail, `client_2` SME, `client_3` Wealth):

1. **Shared Prefix Topology & Second-Order Hessian Leaf Refitting**:
   All $K$ clients receive the current global LightGBM booster containing $T_{\text{base}}$ shared trees. Using local investigator feedback labels (`feedback.db`), each client computes first- and second-order log-loss derivatives ($g_i, h_i$) and refits the leaf values of all $T_{\text{base}}$ shared trees without altering split features or thresholds. The server aggregates these shared leaves via precision-weighted second-order Newton-Raphson averaging:
   $$\hat{v}_{t,\ell}^{\text{global}} = \frac{\sum_{k=1}^{K} \alpha_k H_{k,t,\ell} \, v_{k,t,\ell}}{\sum_{k=1}^{K} \alpha_k H_{k,t,\ell}}$$
2. **Residual Tree Appending**:
   Each client $k \in \{1, 2, 3\}$ trains $M = \text{FL\_LOCAL\_TREES\_PER\_ROUND} = 2$ new gradient-boosted decision trees on the residual log-odds margins of its local feedback dataset. During server aggregation, all $K \times M = 3 \times 2 = 6$ newly proposed residual trees are scaled by client sample weight ($\alpha_k \cdot \gamma$) and concatenated onto the global ensemble:
   $$T^{(r)} = T^{(r-1)} + K \cdot M = 4 + 6r$$

### Unbounded Growth Trajectory (Without Pruning)
Without a tree budget, the global LightGBM ensemble grows linearly by $+6$ trees every federated round:

| Federated Round | Candidate Version | Shared Base Trees ($T_{\text{base}}$) | Appended Residual Trees ($K \times M$) | Total Ensemble Trees ($T^{(r)}$) | Serialized `model.txt` Size |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 0 (Base)** | `APP_B_v1` / `APP_FL_v1` | 4 | 0 | **4** | 18,668 B (18.2 KB) |
| **Round 1** | `APP_FL_v2` | 4 | +6 | **10** | 28,997 B (28.3 KB) |
| **Round 2** | `APP_FL_v3` | 10 | +6 | **16** | 39,752 B (38.8 KB) |
| **Round 3** | `APP_FL_v4` | 16 | +6 | **22** | 50,351 B (49.2 KB) |
| **Round 4** | `APP_FL_v5` | 22 | +6 | **28** | 61,178 B (59.7 KB) |
| **Round 5** | `APP_FL_v6` | 28 | +6 | **34** | 71,792 B (70.1 KB) |
| **Round 6** | `APP_FL_v7` | 34 | +6 | **40** | 82,369 B (80.4 KB) |
| **Round 7** | `APP_FL_v8` | 40 | +6 | **46** | 92,944 B (90.8 KB) |
| **Round 8** | `APP_FL_v9` | 46 | +6 | **52** | 103,519 B (101.1 KB) |
| **Round 9** | `APP_FL_v10` | 52 | +6 | **58** | 114,084 B (111.4 KB) |
| **Round 10** | `APP_FL_v11` | 58 | +6 | **64** | 124,645 B (121.7 KB) |

In continuous production federated learning (e.g., 50–100+ rounds), unbounded tree concatenation causes:
- **Linearly inflating model payload and network transmission overhead** ($O(r)$ growth per round).
- **Increasing real-time payment scoring latency** in the FastAPI inference engine.
- **Accumulation of collinear / redundant residual trees** fitted on overlapping client feedback windows, which degrades Precision-Recall AUC and dilutes strict-threshold recall (`0.998786`).

---

## 2. Pruning Strategies Considered

To enforce a configurable hard cap (`FL_MAX_TOTAL_TREES = 30`) while strictly protecting the 4 foundational centralized baseline trees (`FL_PROTECTED_BASE_TREES = 4`, indices `0, 1, 2, 3`), four strategies were implemented in [`app_fl/server/strategy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py) and evaluated across a 10-round federated progression:

### Strategy 1: `none` (Unbounded Reference)
- **Mechanism**: Disables tree pruning (`max_total_trees = None`). Retains all $T_{\text{base}} + 6$ trees every round ($4 \to 64$ trees over 10 rounds).
- **Purpose**: Establishes the unpruned baseline for complexity, latency, and accuracy comparison.

### Strategy 2: `gain` (Structural Split-Gain & Hessian Curvature Ranking)
- **Mechanism**: Computes a data-free structural importance score for every non-protected residual tree $t \in \{4, \dots, T_{\text{cand}}-1\}$:
  $$S_{\text{struct}}(t) = 0.65 \cdot \widetilde{G}(t) + 0.35 \cdot \widetilde{E}_H(t)$$
  where $\widetilde{G}(t)$ is the min-max normalized sum of internal node `split_gain` values in tree $t$, and $\widetilde{E}_H(t)$ is the normalized second-order Taylor leaf loss reduction energy:
  $$E_H(t) = \frac{1}{2} \sum_{\ell=1}^{L_t} H_{t,\ell} \, v_{t,\ell}^2$$
- **Selection Rule**: Preserves trees $\{0, 1, 2, 3\}$ and selects the top $30 - 4 = 26$ residual trees with the highest $S_{\text{struct}}(t)$ in ascending index order.

### Strategy 3: `val_contribution` (Cumulative Ensemble Validation-Contribution Pruning)
- **Mechanism**: Evaluates the actual marginal contribution of each residual tree to the ensemble's cumulative predictions on the server's **tuning validation split** (`df_tune_val`, $550 < \text{step} \le 600$, $N = 93,026$ rows).
- **Exact Vectorized Margin Matrix**: Rather than rebuilding and re-evaluating $O(T^2)$ LightGBM boosters from strings, the candidate $T_{\text{cand}}$-tree booster runs a single C++ leaf-index pass `cand_booster.predict(X_tune, pred_leaf=True)` (~15 ms), constructing an exact leaf-prediction matrix $M \in \mathbb{R}^{N \times T_{\text{cand}}}$ where:
  $$M_{i,t} = v_{t,\, \text{leaf}(i,t)}, \qquad \sum_{t=0}^{T_{\text{cand}}-1} M_{i,t} \equiv f_{\text{cand}}(x_i)$$
- **Stepwise Backward Elimination**: Starting from the active set $\mathcal{A} = \{0, 1, \dots, T_{\text{cand}}-1\}$ with total log-odds margin $z = \sum_{t \in \mathcal{A}} M_{:,t}$, each step evaluates the leave-one-out margin $z^{(-t)} = z - M_{:,t}$ for every removable tree $t \in \mathcal{A} \setminus \{0,1,2,3\}$ on `df_tune_val` using the composite validation objective:
  $$\mathcal{J}(z) = \text{PR-AUC}(y_{\text{tune}}, \sigma(z)) + 0.08 \cdot \overline{\text{Recall}}_{0.1\%\text{FPR}}(z) + 0.02 \cdot \overline{\text{Precision}}_{0.1\%\text{FPR}}(z)$$
  The tree $t^*$ whose removal yields the highest remaining ensemble score $\mathcal{J}(z^{(-t^*)})$ is greedily eliminated until $|\mathcal{A}| = 30$.

### Strategy 4: `combined` (Validation Contribution + Hessian Energy Regularization + Post-Prune Scale Refinement)
- **Mechanism**: Combines empirical validation contribution on `df_tune_val` with second-order Taylor Hessian leaf energy regularization and post-pruning residual scale refinement:
  1. **Regularized Backward Elimination**: At each elimination step from $T_{\text{cand}}$ down to $30$, evaluates each removable tree $t \ge 4$ via:
     $$\Phi_{\text{keep}}(t \mid \mathcal{A}) = \mathcal{J}\!\left(z - M_{:,t}\right) - \lambda_{\text{struct}} \cdot S_{\text{struct}}(t), \qquad \lambda_{\text{struct}} = 5 \times 10^{-5}$$
     Eliminating the tree $t^* = \arg\max_{t \ge 4} \Phi_{\text{keep}}(t \mid \mathcal{A})$ removes trees that hurt or contribute nothing to `df_tune_val` performance while breaking ties in favor of trees with stronger second-order Hessian curvature support.
  2. **Post-Pruning Residual Scale Refinement**: Because removing $T_{\text{cand}} - 30$ trees slightly shifts the total log-odds magnitude of the remaining 26 residual trees relative to the fixed operating threshold (`0.998786`), the server performs a lightweight 1D line search over $\beta \in \{0.85, 0.92, 0.96, 1.0, 1.04, 1.08, 1.15, 1.25\}$ on `df_tune_val`:
     $$z(\beta) = z_{\text{base}(0..3)} + \beta \, z_{\text{kept\_res}(4..29)}$$
     and rescales the kept residual tree leaves by $\beta^*$ when $\mathcal{J}(z(\beta^*)) > \mathcal{J}(z(1.0)) + 10^{-6}$.

---

## 3. Selected Strategy and Justification

**Selected Default Strategy**: `combined` (`FL_TREE_PRUNING_STRATEGY = "combined"`, `FL_MAX_TOTAL_TREES = 30`, `FL_PROTECTED_BASE_TREES = 4`).

> **Evaluation Scope Note**: All algorithmic pruning and scaling decisions inside `LightGBMHybridFedStrategy` are computed exclusively on `df_tune_val` ($550 < \text{step} \le 600$), and validation gating / threshold calibration are computed on `df_gate_val` ($600 < \text{step} \le 650$). Because `df_global_test` ($\text{step} > 650$) was evaluated across all four strategies in `run_tree_pruning_benchmark.py` for comparative analysis, `df_global_test` results are classified strictly as **exploratory comparative benchmarks** rather than an untouched final holdout (see Section 11 for full audit disclosure).

### Why `combined` Outperforms Both Unbounded Growth (`none`) and Pure Structural Pruning (`gain`)

1. **Discovery of the "Late-Round Starvation" Phenomenon in `gain`**:
   In Round 10 (`APP_FL_v11`), `gain` pruned indices `[30, 31, 32, 33, 34, 35]`—meaning it **discarded all 6 newly trained residual trees** from the three bank clients. Mathematically, as the ensemble matures across rounds, residual gradients $g_i$ shrink and the server's shrinkage grid (`selected_residual_tree_scale` $\in \{0.02, 0.05, 0.10, 0.25\}$) scales down new residual leaves. Consequently, newly proposed late-round residual trees have smaller raw split gains and leaf energies than early-round residual trees (`4..29`). Pure structural ranking (`gain`) therefore freezes the ensemble topology after Round 6, preventing new client fraud patterns from entering the model and causing fixed-threshold recall on `df_gate_val` to drop to **87.74%** (vs. **98.10%** for `combined`).
2. **Dynamic Eviction of Older Redundant Trees**:
   Both `val_contribution` and `combined` evaluate ensemble log-odds margins directly on `df_tune_val`. In Round 10, `combined` evicted older collinear trees (`[22, 24, 29]`) alongside weaker new candidates (`[32, 33, 34]`), allowing high-value new client trees (`[30, 31, 35]`) to enter the 30-tree budget.
3. **Superior Gate Validation Operating-Point Performance via Post-Prune Scale Refinement**:
   By rescaling the 26 retained residual trees on `df_tune_val` after pruning ($\beta^* = 1.25$ in Round 5 and Round 10), `combined` restores the log-odds margin distribution around the strict fixed operating point (`0.998786`). On `df_gate_val` at Round 10, `combined` achieves the highest **ROC-AUC (`0.998891`)**, the highest **PR-AUC (`0.957914`)**, and the highest **Fixed-Threshold Recall (`98.10%` at `0.0316%` Gate FPR)**—surpassing `val_contribution` (`96.55%` Gate Fixed Recall), `gain` (`87.74%` Gate Fixed Recall), and unbounded 64-tree `none` (`90.16%` Gate Fixed Recall). Exploratory comparative evaluation on `df_global_test` shows consistent fixed-threshold recall gains (`98.35%` fixed-threshold recall at `0.0827%` Test Fixed FPR for `combined`, compared to `95.91%` for `val_contribution`, `88.81%` for `gain`, and `89.98%` for `none`).

---

## 4. Before-and-After Benchmark Results (Exploratory Comparative Benchmark)

All four strategies were executed in an isolated sandbox (`app_fl/simulation/run_tree_pruning_benchmark.py`) starting from `APP_FL_v1` (4 trees). Because Rounds 1–4 have total tree counts $10, 16, 22, 28 \le 30$, all strategies share an identical trajectory through Round 4 and diverge starting at **Round 5** (where $28 + 6 = 34 \to 30$).

### 4.1 Round 5 Comparison (First Cap Enforcement: 34 Trees vs. 30 Trees)

#### Gate Validation Split (`df_gate_val`, $600 < \text{step} \le 650$, $22,739$ rows, $579$ frauds)
| Strategy | Trees | Model Size | ROC-AUC | PR-AUC | Gate Calibrated Recall | Gate Calibrated Precision | Gate Calibrated F1 | Gate Calibrated FPR | Fixed (`0.998786`) Recall | Fixed F1 | Fixed Gate FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`none` (Unbounded)** | 34 | 71,792 B | 0.998393 | 0.956054 | 99.14% (574/579) | 98.63% | 0.9888 | 0.0361% | 91.88% | 0.9517 | 0.0316% |
| **`gain`** | 30 | 64,636 B | 0.998539 | 0.956090 | 99.14% (574/579) | 98.63% | 0.9888 | 0.0361% | 91.88% | 0.9517 | 0.0316% |
| **`val_contribution`** | 30 | 64,695 B | 0.998543 | **0.956990** | 99.14% (574/579) | 98.63% | 0.9888 | 0.0361% | 94.13% | 0.9637 | 0.0316% |
| **`combined` (Selected)** | **30** | **64,641 B** | **0.998545** | 0.956946 | **99.14%** (574/579) | **98.63%** | **0.9888** | **0.0361%** | **94.30%** | **0.9647** | **0.0316%** |

#### Exploratory Comparative Test Split (`df_global_test`, $\text{step} > 650$, $80,826$ rows, $1,028$ frauds)
| Strategy | Trees | Model Size | ROC-AUC | PR-AUC | Test Calibrated Recall | Test Calibrated Precision | Test Calibrated F1 | Test Calibrated FPR | Fixed (`0.998786`) Recall | Fixed F1 | Fixed Test FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`none` (Unbounded)** | 34 | 71,792 B | 0.997919 | 0.837178 | 99.12% (1019/1028) | 93.83% | 0.9640 | 0.0840% | 91.25% | 0.9237 | 0.0815% |
| **`gain`** | 30 | 64,636 B | 0.997899 | 0.837204 | 99.12% (1019/1028) | 93.74% | 0.9636 | 0.0852% | 91.25% | 0.9237 | 0.0815% |
| **`val_contribution`** | 30 | 64,695 B | 0.998026 | **0.838456** | 99.12% (1019/1028) | 93.83% | 0.9640 | 0.0840% | **93.39%** | **0.9352** | 0.0815% |
| **`combined` (Selected)** | **30** | **64,641 B** | **0.998027** | 0.838381 | **99.12%** (1019/1028) | **93.83%** | **0.9640** | **0.0840%** | **93.39%** | **0.9352** | **0.0815%** |

---

### 4.2 Round 10 Comparison (After 6 Capped Rounds: 64 Trees vs. 30 Trees)

#### Gate Validation Split (`df_gate_val`, $22,739$ rows, $579$ frauds)
| Strategy | Trees | Model Size | ROC-AUC | PR-AUC | Gate Calibrated Recall | Gate Calibrated Precision | Gate Calibrated F1 | Gate Calibrated FPR | Fixed (`0.998786`) Recall | Fixed Precision | Fixed F1 | Fixed Gate FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`none` (Unbounded)** | 64 | 124,645 B | 0.998446 | 0.955644 | 99.48% (576/579) | 96.48% | 0.9796 | 0.0948% | 90.16% (522/579) | 98.68% | 0.9422 | 0.0316% |
| **`gain`** | 30 | 64,522 B | 0.998598 | 0.955723 | 99.14% (574/579) | 96.80% | 0.9795 | 0.0857% | 87.74% (508/579) | 98.64% | 0.9287 | 0.0316% |
| **`val_contribution`** | 30 | 64,703 B | 0.998652 | 0.957749 | 99.14% (574/579) | **98.63%** | **0.9888** | **0.0361%** | 96.55% (559/579) | 98.76% | 0.9764 | 0.0316% |
| **`combined` (Selected)** | **30** | **64,572 B** | **0.998891** | **0.957914** | **99.48%** (576/579) | 96.97% | 0.9821 | 0.0812% | **98.10%** (568/579) | **98.78%** | **0.9844** | **0.0316%** |

#### Exploratory Comparative Test Split (`df_global_test`, $80,826$ rows, $1,028$ frauds)
| Strategy | Trees | Model Size | ROC-AUC | PR-AUC | Test Calibrated Recall | Test Calibrated Precision | Test Calibrated F1 | Test Calibrated FPR | Fixed (`0.998786`) Recall | Fixed Precision | Fixed F1 | Fixed Test FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`none` (Unbounded)** | 64 | 124,645 B | 0.997940 | 0.833142 | 99.32% (1021/1028) | 89.64% | 0.9423 | 0.1479% | 89.98% (925/1028) | 93.43% | 0.9167 | 0.0815% |
| **`gain`** | 30 | 64,522 B | 0.997821 | **0.840079** | 99.32% (1021/1028) | 90.43% | 0.9467 | 0.1353% | 88.81% (913/1028) | 93.55% | 0.9112 | **0.0789%** |
| **`val_contribution`** | 30 | 64,703 B | **0.998037** | 0.839926 | 99.22% (1020/1028) | **93.84%** | **0.9645** | **0.0840%** | 95.91% (986/1028) | 93.82% | 0.9485 | 0.0815% |
| **`combined` (Selected)** | **30** | **64,572 B** | 0.997852 | 0.839917 | **99.51%** (1023/1028) | 90.61% | 0.9485 | 0.1328% | **98.35%** (1011/1028) | **93.87%** | **0.9606** | 0.0827% |

---

### 4.3 Round-by-Round Progression of Selected `combined` Strategy (Rounds 1–10)

| Round | Version | Pre-Prune Trees | Pruned Trees | Final Trees | Pruned Indices | Post-Prune Scale $\beta^*$ | Gate Val PR-AUC | Gate Val Fixed Recall | Gate Cal. FPR | Test PR-AUC | Test Fixed Recall (`0.998786`) | Test Fixed FPR | Test Cal. Recall | Test Cal. FPR |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1** | `APP_FL_v2` | 10 | 0 | **10** | `[]` | 1.00 | 0.961052 | 90.16% | 0.0361% | 0.848497 | 90.37% | 0.0815% | 99.22% | 0.0840% |
| **R2** | `APP_FL_v3` | 16 | 0 | **16** | `[]` | 1.00 | 0.956694 | 90.16% | 0.0361% | 0.839056 | 90.37% | 0.0815% | 99.22% | 0.0840% |
| **R3** | `APP_FL_v4` | 22 | 0 | **22** | `[]` | 1.00 | 0.956284 | 91.54% | 0.0361% | 0.838648 | 91.25% | 0.0815% | 99.22% | 0.0852% |
| **R4** | `APP_FL_v5` | 28 | 0 | **28** | `[]` | 1.00 | 0.956270 | 91.71% | 0.0361% | 0.838312 | 91.25% | 0.0815% | 99.03% | 0.0840% |
| **R5** | `APP_FL_v6` | 34 | 4 | **30** | `[5, 9, 17, 31]` | 1.25 | 0.956946 | 94.30% | 0.0361% | 0.838381 | 93.39% | 0.0815% | 99.12% | 0.0840% |
| **R6** | `APP_FL_v7` | 36 | 6 | **30** | `[11, 18, 21, 26, 27, 30]` | 1.25 | 0.956643 | 94.99% | 0.0316% | 0.838898 | 93.58% | 0.0815% | 99.12% | 0.0827% |
| **R7** | `APP_FL_v8` | 36 | 6 | **30** | `[11, 17, 24, 32, 33, 35]` | 1.15 | 0.956877 | 95.16% | 0.0767% | 0.839574 | 94.46% | 0.0827% | 99.42% | 0.1228% |
| **R8** | `APP_FL_v9` | 36 | 6 | **30** | `[6, 11, 12, 13, 14, 35]` | 1.25 | 0.957258 | 97.93% | 0.0812% | 0.839116 | 98.25% | 0.0827% | 99.51% | 0.1328% |
| **R9** | `APP_FL_v10` | 36 | 6 | **30** | `[8, 12, 18, 28, 31, 35]` | 1.08 | 0.957922 | 98.10% | 0.0812% | 0.839799 | 98.35% | 0.0827% | 99.51% | 0.1328% |
| **R10** | `APP_FL_v11` | 36 | 6 | **30** | `[22, 24, 29, 32, 33, 34]` | 1.25 | **0.957914** | **98.10%** | **0.0812%** | **0.839917** | **98.35%** | **0.0827%** | **99.51%** | **0.1328%** |

---

## 5. Performance Impact Analysis

Comparing the 10-round capped `combined` ensemble (30 trees) against the 10-round unpruned `none` ensemble (64 trees):

1. **PR-AUC Improvement (`+0.00227` on Gate Val, `+0.00678` on Exploratory Test)**:
   - On `df_gate_val`, PR-AUC improves from `0.955644` (`none`, 64 trees) to `0.957914` (`combined`, 30 trees).
   - On `df_global_test` (exploratory comparative split), PR-AUC improves from `0.833142` (`none`, 64 trees) to `0.839917` (`combined`, 30 trees).
   - Removing noisy/collinear client residual trees acts as an ensemble regularizer, preventing over-accumulation of small-sample client-specific false positives.
2. **Operating-Point Recall & Strict FPR Trade-Off Analysis**:
   - **Under Fixed Baseline Threshold (`0.998786`)**: Unbounded tree accumulation with small shrinkage steps causes log-odds compression, reducing fixed-threshold recall on `df_gate_val` to `90.16%` (`89.98%` on `df_global_test`) in Round 10. Under `combined` pruning, selective tree replacement plus post-pruning residual scale refinement monotonically improves fixed-threshold recall to **`98.10%`** on `df_gate_val` (at `0.0316%` Gate Fixed FPR) and **`98.35%`** (`1,011/1,028` frauds) on `df_global_test` while maintaining an actual Test Fixed FPR of **`0.0827%`** ($66 / 79,798$, below the $0.10\%$ benchmark reference) and Precision of `93.87%` (F1 = `0.9606`).
   - **Under Gate-Calibrated Threshold ($\tau_{\text{cal}} = 0.189138$ at Round 10)**: Calibrating the threshold on `df_gate_val` yields `99.48%` recall at `0.0812%` Gate Calibrated FPR ($18 / 22,160$ false positives). However, when this lowered threshold (`0.189138`) is evaluated on `df_global_test`, test recall reaches `99.51%` (`1,023/1,028` frauds) at the expense of **Test Calibrated FPR rising to `0.1328%`** ($106 / 79,798$ false positives, exceeding the $0.10\%$ target by $+0.0328\%$). A complete statistical audit of this threshold transfer behavior is provided in Section 11.2 and Section 11.3.
3. **100% Validation Gate Pass Rate Across Repeated Capped Rounds**:
   - All 6 consecutive capped rounds (Rounds 5–10) passed all 4 stages of `validate_candidate_global_model()` on `df_gate_val`.

---

## 6. Model-Size Reduction Analysis

| Metric | Round 5 Unbounded (`none`) | Round 5 Capped (`combined`) | Round 5 Reduction | Round 10 Unbounded (`none`) | Round 10 Capped (`combined`) | Round 10 Reduction | Projected Round 50 Unbounded | Projected Round 50 Capped |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tree Count** | 34 | **30** | **-11.8%** | 64 | **30** | **-53.1%** | 304 | **30 (-90.1%)** |
| **`model.txt` Size** | 71,792 B | **64,641 B** | **-10.0%** | 124,645 B | **64,572 B** | **-48.2%** | ~548 KB | **~64.6 KB (-88.2%)** |
| **Flower Payload Size** | 71.8 KB | **64.6 KB** | **-10.0%** | 124.6 KB | **64.6 KB** | **-48.2%** | ~548 KB | **~64.6 KB (-88.2%)** |

By capping the ensemble at 30 trees, the serialized model size stabilizes permanently at **~64.5–64.7 KB** (`64,522`–`64,703` bytes) regardless of how many future federated rounds are executed.

---

## 7. Inference-Latency Comparison

To eliminate background multi-client CPU contention during Flower simulation, a controlled single-thread C++ LightGBM latency benchmark (`100` warmup/timed iterations on `1,000` test transactions and `25` iterations on the full `80,826`-row split) was executed across ensemble sizes from 4 to 64 trees (`controlled_latency_benchmark` in `app_fl/logs/tree_pruning_benchmark.json`):

| Ensemble Size (Trees) | Typical Federated Stage | Serialized Size (Bytes) | Median Latency per 1,000 Txns (`ms`) | p95 Latency per 1,000 Txns (`ms`) | Full Split (`80,826` rows) Median (`ms`) | Relative Speedup vs. Round 10 Unbounded (64 Trees) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **4** | Baseline (`APP_B_v1`) | 18,358 B | 1.4687 ms | 2.3399 ms | 29.929 ms | — |
| **10** | Round 1 (`APP_FL_v2`) | 28,889 B | 1.8707 ms | 3.3775 ms | 44.808 ms | — |
| **16** | Round 2 (`APP_FL_v3`) | 39,588 B | 3.3791 ms | 5.1816 ms | 52.576 ms | — |
| **22** | Round 3 (`APP_FL_v4`) | 50,193 B | 2.0605 ms | 3.8809 ms | 58.315 ms | — |
| **28** | Round 4 (`APP_FL_v5`) | 60,826 B | 3.8421 ms | 4.4192 ms | 76.716 ms | — |
| **30** | **Rounds 5–10 Capped (`FL_MAX_TOTAL_TREES`)** | **64,379 B** | **2.9778 ms** | **5.1830 ms** | **102.095 ms** | **43.3% faster (`1.76x` throughput)** |
| **34** | Round 5 Unbounded (`none`) | 71,417 B | 4.0709 ms | 6.1070 ms | 94.048 ms | 22.5% faster |
| **64** | Round 10 Unbounded (`none`) | 124,663 B | 5.2545 ms | 6.0390 ms | 180.471 ms | Baseline (1.00x) |

At Round 10, enforcing the 30-tree cap reduces batch scoring latency per 1,000 transactions from **5.25 ms to 2.98 ms (-43.3%)** and full-dataset evaluation latency from **180.47 ms to 102.10 ms (-43.4%)**.

---

## 8. Limitations and Trade-Offs

1. **Server-Side Aggregation Compute Overhead (+1.2s per Capped Round)**:
   - Because `val_contribution` and `combined` compute leaf-index predictions on `df_tune_val` (`93,026` rows) and perform stepwise backward elimination across $T_{\text{cand}} \to 30$ trees, server-side aggregation time in Rounds 5–10 increases from `~5.25s` (`gain`) / `~5.75s` (`none`) to `~6.90s` (`combined` / `val_contribution`).
   - *Trade-off Assessment*: An extra `~1.2 seconds` once per offline federated aggregation round is negligible compared to the permanent `-43.3%` real-time inference latency reduction and `+7.94%` gate fixed-threshold recall improvement.
2. **Dependency on Representative Server Tuning Split (`df_tune_val`)**:
   - Validation-contribution pruning relies on `df_tune_val` (`550 < step <= 600`) to evaluate marginal ensemble performance. If a bank client encounters an entirely novel fraud modus operandi that is completely absent from `df_tune_val`, pure validation-contribution pruning could under-weight that tree.
   - *Mitigation*: The `combined` strategy includes the second-order Taylor Hessian energy term ($\lambda_{\text{struct}} S_{\text{struct}}(t)$) so that trees with strong local second-order curvature are protected during tie-breaking even when `df_tune_val` margin changes are neutral.
3. **Greedy Backward Elimination vs. Exhaustive Subset Selection**:
   - Choosing 26 residual trees out of 32 candidates has $\binom{32}{26} = 906,192$ combinations. Greedy stepwise backward elimination is $O(T_{\text{cand}} \cdot (T_{\text{cand}} - B))$ ($6 \times 32 = 192$ fast vectorized evaluations), making it exact for additive log-odds margins up to second-order interaction effects while running in `< 1.5s`.

---

## 9. Unit and Regression Test Results

A dedicated 7-test suite was created in [`tests/test_tree_pruning.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_tree_pruning.py) and executed alongside the existing 48 end-to-end and lifecycle regression tests (`55 / 55` total tests passing):

| Test Suite | Test Case | Purpose & Verification Scope | Status |
| :--- | :--- | :--- | :---: |
| `tests/test_tree_pruning.py` | `test_01_model_below_cap_unmodified` | Verifies that when candidate trees $< 30$ (e.g., 10 trees), 0 trees are pruned. | **PASS** |
| `tests/test_tree_pruning.py` | `test_02_model_exactly_at_cap_boundary` | Verifies that when candidate trees $= 30$ (24 base + 6 residual), all 30 trees are retained. | **PASS** |
| `tests/test_tree_pruning.py` | `test_03_model_exceeding_cap_pruned_to_exact_limit` | Verifies `34 -> 30` and `40 -> 30` exact cap enforcement across `gain`, `val_contribution`, and `combined`, plus unbounded `34 -> 34` for `none`. | **PASS** |
| `tests/test_tree_pruning.py` | `test_04_preservation_of_four_baseline_trees` | Verifies that baseline trees `0..3` are never pruned even if residual trees are artificially given $100\times$ larger gains/weights, and that shared topology verification passes. | **PASS** |
| `tests/test_tree_pruning.py` | `test_05_repeated_federated_rounds_after_reaching_cap` | Simulates consecutive rounds reaching and staying at the 30-tree cap (`16 -> 22 -> 28 -> 30 -> 30 -> 30 -> 30`) verifying shared-prefix refitting + residual pruning stability. | **PASS** |
| `tests/test_tree_pruning.py` | `test_06_lgbm_serialization_and_prediction_consistency_after_pruning` | Verifies contiguous `Tree=0..29` headers, valid `tree_sizes`, finite probabilities in $(0,1)$, and `BoosterWrapperClassifier` parity (`max_diff = 0.0`). | **PASS** |
| `tests/test_tree_pruning.py` | `test_07_reproducibility_with_fixed_seeds` | Verifies bit-for-bit identical SHA-256 booster strings and predictions across repeated runs. | **PASS** |
| `tests/test_app_fl_e2e.py` | `10 Test Methods (39 Sub-Assertions)` | Full audit compliance, non-IID partitioning, feedback DB, local training, hybrid aggregation, validation gate, registry, and FastAPI inference. | **PASS (10/10)** |
| `tests/test_model_registry_lifecycle.py` | `38 Lifecycle Tests` | Registry immutability, approval/promotion workflow, rollback, and FastAPI hot-swap. | **PASS (38/38)** |

---

## 10. Exact Commands to Reproduce the Experiment and Tests

Run all commands from the repository root (`c:\Users\Harsh\OneDrive\Desktop\BOI_Hackathon`) using the project virtual environment (`.\venv\Scripts\python.exe`):

```powershell
# 1. Run the Phase 1 Tree Pruning & Cap unit test suite (7 tests)
.\venv\Scripts\python.exe -m unittest -v tests/test_tree_pruning.py

# 2. Run the full regression suite (55 tests across all 3 test files)
.\venv\Scripts\python.exe -m unittest -v tests/test_tree_pruning.py tests/test_app_fl_e2e.py tests/test_model_registry_lifecycle.py

# 3. Run the isolated 10-round multi-strategy tree pruning benchmark
#    (Writes metrics to app_fl/logs/tree_pruning_benchmark.json without touching production models)
.\venv\Scripts\python.exe app_fl/simulation/run_tree_pruning_benchmark.py
```

---

## 11. Evaluation Limitations and Privacy Readiness

This section documents the Phase 1.1 methodological audit covering test-set reuse disclosure, strict False Positive Rate (FPR) calibration behavior across temporal splits, benchmark limitations, and mathematical requirements for bounded-sensitivity Differential Privacy in Phase 2.

### 11.1 Test-Set Reuse Disclosure (`df_global_test`)

An audit of [`app_fl/simulation/run_tree_pruning_benchmark.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/run_tree_pruning_benchmark.py) identified every location where `df_global_test` ($\text{step} > 650$, $80,826$ rows: $1,028$ positive frauds, $79,798$ negative transactions) is accessed:

1. **Line 132**: `load_or_create_bank_partitions(force_rebuild=False)` loads `df_global_test` from disk.
2. **Line 139**: `X_test_aligned = align_and_validate_features(df_global_test)` prepares the 39-feature test matrix.
3. **Line 151**: `"test_rows": int(len(df_global_test))` records the test split row count (`80826`) in the JSON metadata header.
4. **Lines 172–178**: Evaluates the centralized baseline model `APP_B_v1` on `df_global_test`.
5. **Lines 233–239**: Evaluates each pre-cap federated round candidate (`APP_FL_v2` through `APP_FL_v5`, Rounds 1–4) on `df_global_test` after the round finishes.
6. **Lines 310–316**: Evaluates each post-cap federated round candidate (`APP_FL_v6` through `APP_FL_v11`, Rounds 5–10) across all four strategies (`none`, `gain`, `val_contribution`, `combined`) on `df_global_test` after each round completes ($1 + 4 + 4 \times 6 = 29$ total evaluations).

**Separation Between In-Loop Algorithmic Decisions and Post-Hoc Strategy Comparison**:
- **Inside `LightGBMHybridFedStrategy` ([`app_fl/server/strategy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py))**: `df_global_test` is **never passed** to `LightGBMHybridFedStrategy`, `aggregate_boosters_hybrid()`, `prune_candidate_trees()`, or `validate_candidate_global_model()`. All per-round algorithmic decisions—shrinkage grid search (`selected_shared_leaf_step`, `selected_residual_tree_scale`), backward tree elimination (`prune_candidate_trees`), and post-pruning residual scale refinement (`post_prune_scale_factor`)—are computed **exclusively on `df_tune_val`** ($550 < \text{step} \le 600$, $93,026$ rows). All model acceptance gating and threshold calibrations (`calibrate_thresholds_on_val`) are computed **exclusively on `df_gate_val`** ($600 < \text{step} \le 650$, $22,739$ rows). Furthermore, the `combined` strategy parameters ($\lambda_{\text{struct}} = 5 \times 10^{-5}$ and candidate scale grid $\{0.85, \dots, 1.25\}$) were fixed in code prior to executing `run_tree_pruning_benchmark.py` and were not iteratively re-tuned against `df_global_test`.
- **At the Comparative Benchmark & Reporting Level**: Because `run_tree_pruning_benchmark.py` evaluated all four candidate strategies across 10 rounds on `df_global_test` (and `df_global_test` was previously evaluated during earlier project phases for `APP_B_v1` and `APP_FL_v1..v3`), **`df_global_test` has been used for comparative strategy evaluation and is no longer an untouched final holdout**. All `df_global_test` metrics in this report are therefore classified strictly as **exploratory comparative benchmarks**.

---

### 11.2 Gate vs. Test vs. Fixed-Threshold FPR Distinction

To avoid any ambiguity between validation-calibrated operating points and test-split realization, the table below explicitly separates the four FPR and Recall quantities at Round 5 and Round 10 across all four strategies:

1. **Gate Calibrated FPR**: Empirical FPR on `df_gate_val` ($22,160$ negatives) using the threshold $\tau_{\text{cal}}$ calibrated on `df_gate_val`.
2. **Test Calibrated FPR**: Empirical FPR on `df_global_test` ($79,798$ negatives) when applying the gate-calibrated threshold $\tau_{\text{cal}}$.
3. **Gate Fixed-Threshold FPR**: Empirical FPR on `df_gate_val` using the fixed baseline threshold $\tau_{\text{fixed}} = 0.998786$.
4. **Test Fixed-Threshold FPR**: Empirical FPR on `df_global_test` using the fixed baseline threshold $\tau_{\text{fixed}} = 0.998786$.

| Round & Strategy | Gate-Calibrated Threshold ($\tau_{\text{cal}}$) | Gate Calibrated FPR ($\le 0.1\%$ constraint) | Gate Calibrated Recall | Test Calibrated FPR (at $\tau_{\text{cal}}$) | Test Calibrated Recall (at $\tau_{\text{cal}}$) | Gate Fixed FPR ($\tau = 0.998786$) | Gate Fixed Recall ($\tau = 0.998786$) | Test Fixed FPR ($\tau = 0.998786$) | Test Fixed Recall ($\tau = 0.998786$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R5 `none` (34T)** | `0.996906` | `0.0361%` (8 FP) | `99.14%` | `0.0840%` (67 FP) | `99.12%` | `0.0316%` (7 FP) | `91.88%` | `0.0815%` (65 FP) | `91.25%` |
| **R5 `gain` (30T)** | `0.996931` | `0.0361%` (8 FP) | `99.14%` | `0.0852%` (68 FP) | `99.12%` | `0.0316%` (7 FP) | `91.88%` | `0.0815%` (65 FP) | `91.25%` |
| **R5 `val_contribution` (30T)** | `0.997146` | `0.0361%` (8 FP) | `99.14%` | `0.0840%` (67 FP) | `99.12%` | `0.0316%` (7 FP) | `94.13%` | `0.0815%` (65 FP) | `93.39%` |
| **R5 `combined` (30T)** | `0.997145` | `0.0361%` (8 FP) | `99.14%` | `0.0840%` (67 FP) | `99.12%` | `0.0316%` (7 FP) | `94.30%` | `0.0815%` (65 FP) | `93.39%` |
| **R10 `none` (64T)** | `0.847952` | `0.0948%` (21 FP) | `99.48%` | **`0.1479%`** (118 FP) | `99.32%` | `0.0316%` (7 FP) | `90.16%` | `0.0815%` (65 FP) | `89.98%` |
| **R10 `gain` (30T)** | `0.946179` | `0.0857%` (19 FP) | `99.14%` | **`0.1353%`** (108 FP) | `99.32%` | `0.0316%` (7 FP) | `87.74%` | `0.0789%` (63 FP) | `88.81%` |
| **R10 `val_contribution` (30T)** | `0.997549` | `0.0361%` (8 FP) | `99.14%` | `0.0840%` (67 FP) | `99.22%` | `0.0316%` (7 FP) | `96.55%` | `0.0815%` (65 FP) | `95.91%` |
| **R10 `combined` (30T)** | `0.189138` | `0.0812%` (18 FP) | `99.48%` | **`0.1328%`** (106 FP) | `99.51%` | `0.0316%` (7 FP) | `98.10%` | `0.0827%` (66 FP) | `98.35%` |

#### Why Test Calibrated Recall Reaches `99.51%` While Test Calibrated FPR Exceeds `0.1%` (`0.1328%`)
Along any classifier's ROC curve, True Positive Rate ($\text{Recall}(\tau)$) and False Positive Rate ($\text{FPR}(\tau)$) are monotonically non-increasing functions of the decision threshold $\tau \in [0, 1]$:
$$\tau_1 < \tau_2 \quad \Longrightarrow \quad \text{Recall}(\tau_1) \ge \text{Recall}(\tau_2) \quad \text{and} \quad \text{FPR}(\tau_1) \ge \text{FPR}(\tau_2)$$
In Round 10 (`combined`), the gate-calibrated threshold is $\tau_{\text{cal}} = 0.189138$, which is substantially lower than the fixed baseline threshold $\tau_{\text{fixed}} = 0.998786$. When moving from $\tau_{\text{fixed}} = 0.998786$ down to $\tau_{\text{cal}} = 0.189138$ on `df_global_test`:
- **True Positives increase** from $1,011 / 1,028$ (**`98.35%` recall**) to $1,023 / 1,028$ (**`99.51%` recall**, $+12$ detected frauds), while simultaneously
- **False Positives increase** from $66 / 79,798$ (**`0.0827%` FPR**, within $\le 0.1\%$) to $106 / 79,798$ (**`0.1328%` FPR**, $+40$ false positives, exceeding the $0.1\%$ target by $+0.0328\%$).

Thus, the `99.51%` test recall under $\tau_{\text{cal}}$ is **not** achieved at $\le 0.1\%$ test FPR; it is a direct consequence of operating at a looser realized test FPR (`0.1328%`). At the strict fixed threshold (`0.998786`), where realized test FPR is `0.0827%` ($\le 0.1\%$), the corresponding test recall is `98.35%`. **The model does not guarantee $\text{FPR} \le 0.1\%$ on unseen data.**

---

### 11.3 Threshold Calibration Methodology Audit

Inspection of [`calibrate_thresholds_on_val()`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/validation.py#L22-L65) in `app_fl/server/validation.py` confirms how operating thresholds are selected:

```python
fpr, tpr, thresholds = roc_curve(y_val, probs)
idx_01_candidates = np.where(fpr <= 0.001)[0]
idx_01 = idx_01_candidates[-1] if len(idx_01_candidates) > 0 else int(np.argmin(fpr))
th_01 = float(thresholds[idx_01])
```

1. **Exclusive Calibration on `df_gate_val`**:
   `validate_candidate_global_model()` invokes `calibrate_thresholds_on_val(candidate_booster, df_val)` where `df_val` is strictly `df_gate_val` ($600 < \text{step} \le 650$, $22,739$ rows: $579$ positives, $22,160$ negatives). `df_global_test` is never touched during threshold calibration.
2. **Why `df_gate_val` Threshold Calibration Does Not Maintain $\text{FPR} \le 0.1\%$ on `df_global_test`**:
   - **Aggressive Tail-Quantile Exploitation (`idx_01_candidates[-1]`)**: Selecting the last ROC index where $\widehat{\text{FPR}}_{\text{gate}}(\tau) \le 0.001$ chooses the minimum threshold $\tau_{\text{cal}}$ that allows up to $\lfloor 0.001 \times 22,160 \rfloor = 22$ false positives on `df_gate_val`. In Round 10 (`combined`), the model already achieved `98.10%` recall ($568/579$ TPs) with only $7$ FPs (`0.0316%` FPR) at $\tau_{\text{fixed}} = 0.998786$. Because $15$ additional false positives were still permissible under the $22$-FP gate budget, `idx_01_candidates[-1]` pushed $\tau_{\text{cal}}$ all the way down to `0.189138` (where $\text{FP}_{\text{gate}} = 18$, $\widehat{\text{FPR}}_{\text{gate}} = 0.0812\%$) to capture $8$ additional borderline positive transactions on `df_gate_val` ($\text{TP}_{\text{gate}}: 568 \to 576$).
   - **Temporal Distribution Shift ($600 < \text{step} \le 650$ vs. $\text{step} > 650$)**: `df_gate_val` and `df_global_test` come from disjoint chronological windows with different base fraud rates (`2.55%` vs. `1.27%`) and evolving non-fraud transaction score tails. Dropping the probability cut-off from `0.998786` (log-odds $+6.71$) to `0.189138` (log-odds $-1.46$) removed the log-odds safety margin, causing $40$ additional non-fraud transactions in the later $\text{step} > 650$ window to cross the threshold ($\text{FP}_{\text{test}}: 66 \to 106$, $\widehat{\text{FPR}}_{\text{test}}: 0.0827\% \to 0.1328\%$).
   - **Finite-Sample Order-Statistic Variance**: Estimating the $99.9\text{th}$ percentile of negative scores from $N_{\text{neg,gate}} = 22,160$ samples has a binomial standard error of $\sqrt{p(1-p)/N_{\text{neg,gate}}} \approx 0.021\%$ at $p = 0.001$. Without a conservative lower-confidence backoff (e.g., calibrating to $\widehat{\text{FPR}}_{\text{gate}} \le 0.05\%$ or enforcing a minimum probability floor near $\tau_{\text{fixed}}$), empirical quantile selection at the $0.1\%$ boundary will frequently exceed $0.1\%$ on out-of-sample data.

---

### 11.4 Limitations of the Current Benchmark

1. **Lack of a Secondary Untouched Holdout Split**: Because `df_global_test` was evaluated across all 4 pruning strategies over 10 rounds, there is no remaining unexamined temporal split beyond `step > 650` in the cached PaySim partition.
2. **Stationary Feedback Pool Across Rounds**: In the 10-round simulation, clients train on their cached local base partitions plus their local `feedback.db` records (`only_untrained_feedback=False`), meaning rounds 5–10 test iterative boosting convergence and pruning stability under a fixed feedback corpus rather than streaming arrival of new investigator batches each round.
3. **Threshold Sensitivity in Late Rounds**: As shown in Round 7–10 of `combined` and Round 10 of `none`/`gain`, unconstrained ROC boundary calibration (`fpr <= 0.001`) on `df_gate_val` can drop $\tau_{\text{cal}}$ from `~0.997` to `0.189–0.946` when high-confidence false positives are scarce on `df_gate_val`, leading to threshold drift on `df_global_test`. Using the fixed threshold (`0.998786`) avoids this drift (`0.0827%` test FPR, `98.35%` test recall).

---

### 11.5 Requirements for Valid Differential Privacy Sensitivity Bounds (Phase 2 Readiness)

In the initial Phase 1 summary, it was informally stated that capping the ensemble at $T \le 30$ trees bounds the number of shared leaves refitted per round and therefore bounds $L_2$ sensitivity. **A formal mathematical audit of [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py) confirms that $T \le 30$ alone is necessary to bound parameter dimension, but is NOT mathematically sufficient to bound $L_2$ sensitivity.**

#### Why $T \le 30$ Alone Does Not Bound $L_2$ Sensitivity
In `LocalLightGBMTrainer.train_local_round()` and `refit_booster_leaves_newton()`, six factors prevent $T \le 30$ from automatically guaranteeing bounded $L_2$ sensitivity $\Delta_2$:

1. **Number of Leaves per Tree ($L_t$) Must Also Be Bounded**:
   A tree-count cap $T \le 30$ only bounds total leaves $L_{\text{total}} = \sum_{t=0}^{T-1} L_t$ if each tree's leaf count is bounded by $L_t \le L_{\max}$ (currently $L_t \le 31$ for base trees and $L_t \le 15$ for residual trees). While a single transaction record routes to exactly one leaf per tree in a non-sequential update, multi-record user histories or sequential updates can affect up to $L_{\text{total}}$ leaves.
2. **Unbounded or Data-Dependent Per-Leaf Update Magnitude**:
   In `refit_booster_leaves_newton()` (lines 85–88), the per-leaf update is:
   $$\Delta v_{t,\ell} = \text{clip}\!\left(-\eta \frac{\sum_{i \in I_{t,\ell}} g_i}{\sum_{i \in I_{t,\ell}} h_i + \lambda_2},\, -1.5,\, 1.5\right)$$
   Even though individual leaf deltas are clipped to $[-1.5, 1.5]$, without explicit $L_2$ norm clipping across the full client update vector $\Delta \mathbf{v}_k \in \mathbb{R}^{L_{\text{total}}}$, the worst-case unclipped vector $L_2$ norm across $L_{\text{total}}$ leaves scales with $\sqrt{L_{\text{total}}} \cdot 1.5$, not with a tight single-record sensitivity.
3. **Sequential Coordinate-Descent Coupling Across Trees (Line 92)**:
   Line 92 executes `raw_scores = raw_scores + delta_v[leaves_t]` after each tree $t$ before computing gradients $g_i$ and Hessians $h_i$ for tree $t+1$. Because the transactions falling into leaf $\ell_t(x_0)$ of tree $t$ scatter across **multiple distinct leaves** in tree $t+1$, adding or removing a single record $x_0$ perturbs $\Delta v_{t,\ell_t(x_0)}$, which shifts `raw_scores` for all samples in that leaf and thereby perturbs **multiple leaves** in trees $t+1, \dots, T-1$. Thus, sequential coordinate updates break the "one record affects only one leaf per tree" property.
4. **Data-Dependent Class Weighting (`local_scale_pos_weight` up to `1000.0`, Line 283) and Upsampling (`feedback_upsample_factor = 8`, Line 194)**:
   Positive fraud records are weighted by $w_i = \text{clip}(N_{\text{neg}} / N_{\text{pos}}, 1.0, 1000.0)$ and confirmed feedback rows are duplicated $8\times$. A single positive feedback record therefore carries an effective gradient weight of up to $8 \times 1000 = 8000$, and changing $N_{\text{pos}}$ by $\pm 1$ alters $w_i$ for every positive sample across all leaves.
5. **Side-Channel Leakage via Un-Noised `leaf_weight` ($H_{k,t,\ell}$) and `leaf_count` ($n_{k,t,\ell}$)**:
   Lines 98–99 write exact `hess_sum` (`leaf_weight`) and exact integer sample counts `count_sum` (`leaf_count`) into the serialized LightGBM model string sent to the server. Adding Gaussian noise only to `leaf_value` while transmitting exact `leaf_weight` and `leaf_count` violates Differential Privacy.
6. **Data-Dependent Local Residual Tree Topologies (Lines 323–329)**:
   Standard Gaussian mechanism noise on leaf vectors does not privatize greedy split-feature and threshold selection (`lgb.train`) on private data.

#### Mandatory Mathematical Requirements Before Claiming Bounded $L_2$ Sensitivity in Phase 2
Before claiming formal $(\varepsilon, \delta)$-Differential Privacy in Phase 2, the implementation must enforce:

1. **Explicit $L_2$ Norm Clipping of the Client Update Vector**:
   Define the client update vector $\Delta \mathbf{v}_k = \mathbf{v}_k^{\text{refit}} - \mathbf{v}^{\text{global}} \in \mathbb{R}^{L_{\text{total}}}$ (with $T \le 30$ and $L_t \le L_{\max}$) and clip its global $L_2$ norm to an explicit clipping bound $C > 0$:
   $$\widetilde{\Delta \mathbf{v}}_k = \Delta \mathbf{v}_k \cdot \min\!\left(1,\, \frac{C}{\|\Delta \mathbf{v}_k\|_2}\right)$$
   before adding calibrated Gaussian noise $\mathcal{N}(0, \sigma^2 C^2 \mathbf{I})$. Under client-level (or bounded-update) adjacency, explicit vector $L_2$ clipping guarantees $\Delta_2 = C$ regardless of internal coordinate-descent coupling or class weights. (If record-level adjacency is claimed, updates must additionally be non-sequential with bounded per-record gradient/Hessian norms and fixed data-independent class weights.)
2. **Sanitization of Transmitted Tree Metadata (`leaf_weight` & `leaf_count`)**:
   Clients must not transmit raw un-noised local `leaf_count` or raw `leaf_weight` in the serialized booster string when DP is enabled (either resetting metadata to parent/uniform weights or privatizing Hessian weights under a split privacy budget).
3. **Explicit Scoping of Residual Trees Under DP Mode**:
   The DP mechanism must explicitly document whether strict $(\varepsilon, \delta)$-DP mode operates purely on the fixed-topology shared trees (disabling raw private split growth) or how residual tree structures are handled.
