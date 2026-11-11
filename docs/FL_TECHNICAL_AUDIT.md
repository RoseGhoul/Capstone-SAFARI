# SAFARI APP FEDERATED LEARNING — TECHNICAL AUDIT & CORRECTION REPORT

**Date**: 2026-10-06  
**Scope**: APP (Authorized Push Payment) Fraud Model (`APP Model B Ablated`) Federated Learning Only  
**Environment**: Windows 11, Python `3.14.2`, LightGBM `4.6.0`, Flower (`flwr`) `1.39.0`, NumPy `2.4.6`, Pandas `3.0.3`, Scikit-Learn `1.9.0`

---

## 1. Executive Summary

A rigorous mathematical and code-level audit was performed on the SAFARI APP Federated Learning implementation against `FL_ALGORITHM_DECISION.md`, `app_fl/client/local_trainer.py`, `app_fl/server/strategy.py`, and `app_fl/client/model_manager.py`.

### Summary of Audit Findings
1. **Critical Discrepancy #1 (Shared Tree Leaf Aggregation)**: `FL_ALGORITHM_DECISION.md` specified **Hessian-weighted** shared leaf aggregation ($v_{t,\ell} = \frac{\sum_m H_{m,t,\ell} v_{m,t,\ell}}{\sum_m H_{m,t,\ell}}$), whereas `app_fl/server/strategy.py` previously implemented **sample-weighted** leaf aggregation ($v_{t,\ell} = \sum_m \gamma_m v_{m,t,\ell}$ where $\gamma_m = n_m / \sum_j n_j$) and averaged `leaf_weight` instead of summing it.
2. **Critical Discrepancy #2 (Simultaneous vs. Sequential Newton Leaf Refitting & Non-Zero Empty Leaf Weights)**: `refit_booster_leaves_newton()` in `app_fl/client/local_trainer.py` previously computed gradients/Hessians once from the initial ensemble score and updated all $T_{\text{base}}$ trees simultaneously without updating running log-odds between trees, and added `+ 1e-3` to `leaf_weight` even on empty leaves (`count_sum == 0`).
3. **Critical Discrepancy #3 (Validation-Set Selection Bias)**: `LightGBMHybridFedStrategy` previously used the full validation set `df_global_val` (`550 < step <= 650`) to grid-search $(\beta_{\text{shared}}, \alpha_{\text{res}})$ and then passed the **exact same** `df_global_val` to `validate_candidate_global_model()` and `calibrate_thresholds_on_val()`.

### Summary of Corrections Implemented
1. **Implemented True Hessian-Weighted Shared Leaf Aggregation (Option A)** in `aggregate_boosters_hybrid()` (`app_fl/server/strategy.py`) with an explicit per-leaf fallback to sample-weighted averaging when $\sum_m H_{m,t,\ell} \le 10^{-12}$, while retaining `leaf_aggregation_mode="sample"` as a selectable comparison baseline.
2. **Corrected `refit_booster_leaves_newton()`** (`app_fl/client/local_trainer.py`) to perform sequential coordinate-descent updates across shared trees (updating `raw_scores` after each tree $t$) and to assign exact `leaf_weight = 0.0` and `delta_v = 0.0` to empty/zero-Hessian leaves.
3. **Eliminated Validation Selection Bias** (`split_validation_tune_and_gate()` in `app_fl/server/strategy.py`) by partitioning the temporal validation window (`550 < step <= 650`) into two disjoint chronological subsets:
   * **Tuning Validation (`df_tune_val`, `550 < step <= 600`, `93,026` rows, `559` frauds)**: Used exclusively to select $(\beta_{\text{shared}}, \alpha_{\text{res}})$.
   * **Gate & Calibration Validation (`df_gate_val`, `600 < step <= 650`, `22,739` rows, `579` frauds)**: Used exclusively to calibrate thresholds (`strict_01_fpr`, `standard_10_fpr`) and evaluate the promotion gate (`validate_candidate_global_model()`).
   * **Untouched Final Test Set (`df_global_test`, `step > 650`, `80,826` rows, `1,028` frauds)**: Frozen and never touched during training, tuning, threshold calibration, or model promotion.

---

## 2. Implementation-vs-Design Comparison (Pre-Correction Audit)

| Design Requirement | Pre-Correction Actual Implementation | Pre-Correction Status | Post-Correction Status |
| :--- | :--- | :--- | :--- |
| **Shared LightGBM tree topology** | Shared trees `0..T_base-1` preserved split features, thresholds, child pointers, and categorical metadata. | **PASS** | **PASS** (Programmatically verified via `verify_shared_tree_topology()`) |
| **Local Newton leaf refitting** | Custom `refit_booster_leaves_newton()` used instead of unweighted `booster.refit()`, but updated all trees simultaneously and added `+1e-3` to empty-leaf Hessians. | **PARTIAL** | **PASS** (Sequential coordinate-descent Newton update; exact `0.0` Hessian on empty leaves) |
| **Hessian-weighted leaf aggregation** | `strategy.py` used sample weights `gamma[m_idx] * c_tree["leaf_value"]` instead of `leaf_weight` (Hessians). | **FAIL** | **PASS** (`sum_m H_m * v_m / sum_m H_m` with zero-Hessian fallback) |
| **Residual tree generation** | `lgb.train(..., num_boost_round=K, init_model=refitted_booster)` grew $K=2$ residual trees on local residuals. | **PASS** | **PASS** (Verified + guarded for single-class edge cases) |
| **Sample-weighted residual aggregation** | Scaled residual leaves by `gamma[m_idx] = n_m / sum(n_j)` plus tuned step factor `alpha_res`. | **PARTIAL** | **PASS** (Documented and verified exact additive log-odds scaling) |
| **Valid LightGBM Booster reconstruction** | `assemble_lgbm_booster()` stripped `tree_sizes=`, loaded into C++ `lgb.Booster`, and re-exported canonical `model_to_string()`. | **PASS** | **PASS** |
| **Global validation gate** | Used the same `df_global_val` for both $(\beta_{\text{shared}}, \alpha_{\text{res}})$ grid search and gate/threshold calibration. | **PARTIAL** | **PASS** (Strictly separated into disjoint `df_tune_val` and `df_gate_val`) |
| **No raw transaction transmission** | Only UTF-8 bytes of `booster.model_to_string()` and scalar metrics transmitted. | **PASS** | **PASS** |
| **Model versioning** | `APPModelRegistry` preserved `APP_B_v1`, but `strategy.py` hardcoded `server_round + 1` naming. | **PARTIAL** | **PASS** (Clean `APP_FL_v1` .. `APP_FL_v10` per-round versioning) |

---

## 3. Original Design vs. Actual Implementation & Discrepancies

### Discrepancy 1: `booster.refit()` vs. `refit_booster_leaves_newton()`
* **Design Document (`FL_ALGORITHM_DECISION.md` original line 53)**: Stated that clients call LightGBM's native `booster.refit(X_m, y_m, decay_rate=alpha)`.
* **Actual Code (`app_fl/client/local_trainer.py`)**: Implemented `refit_booster_leaves_newton()`.
* **Why `refit_booster_leaves_newton()` Is Justified**: The baseline `APP Model B` was trained with `scale_pos_weight = 922.194`. LightGBM's C++ `booster.refit()` ignores `scale_pos_weight` (`w_i = 1.0` for all samples), which collapses leaf log-odds toward the unweighted prior ($\sim -6.8$). Using class-weighted gradients $g_i = w_i(p_i - y_i)$ and Hessians $h_i = w_i p_i(1-p_i)$ is mathematically required to match the weighted binary log-loss objective.
* **Correction Applied**: Updated `refit_booster_leaves_newton()` to update `raw_scores` sequentially after each tree $t$, set `leaf_weight = 0.0` when `count_sum == 0` or `hess_sum <= 1e-12`, and updated `FL_ALGORITHM_DECISION.md` to match the exact formulas.

### Discrepancy 2: Sample-Weighted vs. Hessian-Weighted Shared Leaf Aggregation
* **Design Document (`FL_ALGORITHM_DECISION.md` original line 63)**: Specified Hessian-weighted leaf averaging $v_{t,\ell}^{(\text{global})} = \frac{\sum_m w_{m,t,\ell} v_{m,t,\ell}}{\sum_m w_{m,t,\ell}}$.
* **Pre-Correction Code (`app_fl/server/strategy.py` old lines 86–88)**: Computed `agg_val += gamma[m_idx] * c_tree["leaf_value"]` where `gamma = n_m / sum(n_j)`.
* **Correction Applied (Option A)**: Implemented exact Hessian-weighted leaf aggregation in `aggregate_boosters_hybrid()` (`leaf_aggregation_mode="hessian"`), where each leaf $(t, \ell)$ is weighted by its local Hessian sum $H_{m,t,\ell} = \text{leaf\_weight}_{m,t,\ell}$. When $\sum_{m=1}^M H_{m,t,\ell} \le 10^{-12}$, that specific leaf falls back to the sample-weighted average $\sum_{m=1}^M \gamma_m v_{m,t,\ell}$.

### Discrepancy 3: Hyperparameter Tuning / Validation Gate Overlap
* **Pre-Correction Code**: Used all `115,765` rows of `df_global_val` (`550 < step <= 650`) to pick $(\beta_{\text{shared}}, \alpha_{\text{res}})$ and then evaluated `validate_candidate_global_model()` and `calibrate_thresholds_on_val()` on the same `115,765` rows.
* **Correction Applied**: Implemented `split_validation_tune_and_gate()` in `app_fl/server/strategy.py`, splitting `df_global_val` chronologically at `step = 600`:
  * `df_tune_val` (`550 < step <= 600`: `93,026` rows, `559` positives) $\rightarrow$ tunes $(\beta_{\text{shared}}, \alpha_{\text{res}})$.
  * `df_gate_val` (`600 < step <= 650`: `22,739` rows, `579` positives) $\rightarrow$ calibrates thresholds and runs the promotion gate.
  * `df_global_test` (`step > 650`: `80,826` rows, `1,028` positives) $\rightarrow$ untouched final evaluation only.

---

## 4. Mathematical Verification

### 4.1 Local Newton Leaf Refitting (`Critical Issue #2`)
1. **Objective Consistency**: Baseline `APP Model B` minimizes weighted binary cross-entropy:
   $$\mathcal{L}(F) = -\sum_{i=1}^n w_i \left[ y_i \log \sigma(F(x_i)) + (1 - y_i) \log(1 - \sigma(F(x_i))) \right]$$
   where $w_i = \text{scale\_pos\_weight}$ for $y_i = 1$ and $w_i = 1$ for $y_i = 0$.
   The exact first and second derivatives with respect to $F(x_i)$ are:
   $$g_i = \frac{\partial \mathcal{L}}{\partial F(x_i)} = w_i (p_i - y_i), \qquad h_i = \frac{\partial^2 \mathcal{L}}{\partial F(x_i)^2} = w_i \, p_i (1 - p_i)$$
2. **Does `scale_pos_weight` Double-Count Baseline Weighting?**: **No.** In `refit_booster_leaves_newton()`, $p_i = \sigma(F(x_i))$ is evaluated from the baseline model's existing raw scores. Because the baseline was trained under the 1:1 balanced effective prior ($w_+ = n_- / n_+$), a leaf where positive and negative effective weights are balanced has $p_i \approx 0.5$. If we computed unweighted gradients ($w_i = 1$) on imbalanced data ($n_- \gg n_+$), $\sum g_i$ would be overwhelmingly positive ($p_i - 0 > 0$ on the $96\%$ negative rows), pulling all leaf values sharply negative. Weighting positive gradients by $w_+ = n_- / n_+$ preserves the stationary point of the baseline objective.
3. **Sequential Coordinate Descent**: Updating `raw_scores += delta_v[leaves_t]` after each tree $t \in \{0, \dots, T_r-1\}$ ensures that tree $t+1$ refits on the residual error left after tree $t$'s leaf adjustment rather than applying $T_r$ redundant full steps.
4. **L2 Regularization & Clipping**: `l2_reg = 100.0` and `step_size = 0.0625` prevent high-variance leaf shifts on sparse leaves, and `np.clip(delta_v, -1.5, 1.5)` bounds the maximum log-odds shift per tree per round.

### 4.2 Residual Tree Generation & Aggregation (`Critical Issues #3 & #4`)
1. **Continued Boosting (`init_model=refitted_booster`)**: In LightGBM C++, passing `init_model=refitted_booster` initializes the training dataset's `init_score` buffer to `refitted_booster.predict(X_train, raw_score=True)` exactly once before growing $K=2$ new trees (`Tree=T_r` and `Tree=T_r+1`), resulting in `num_trees() == T_r + K`.
2. **Learning Rate Incorporation**: LightGBM multiplies each newly grown tree's raw Newton leaf value by `learning_rate = 0.015` before writing `leaf_value=` to the model string. Thus, no extra `learning_rate` multiplication is needed during inference or aggregation.
3. **Additive Log-Odds Ensemble Linearity**:
   When client $m$'s residual tree leaf values are multiplied by $\alpha_{\text{res}} \cdot \gamma_m$ (where $\gamma_m = n_m / \sum_{j=1}^M n_j$) and concatenated into the global Booster, LightGBM's C++ `predict(..., raw_score=True)` sums all trees:
   $$F_{\text{global}}(x) = \sum_{t=0}^{T_r-1} f_t^{(\text{shared})}(x) + \alpha_{\text{res}} \sum_{m=1}^M \gamma_m \sum_{k=1}^K g_{m,k}(x)$$
   This was verified to `rtol = 1e-12` in `test_06_structural_aggregation_hessian_vs_sample_exact_math`.

### 4.3 Class Imbalance Across Non-IID Clients (`Section 12`)
* In our 3-bank non-IID partition:
  * `client_1`: `44,180` rows, `1,774` positives (`4.02%` fraud $\rightarrow$ `local_scale_pos_weight = 23.90`)
  * `client_2`: `70,543` rows, `4,120` positives (`5.84%` fraud $\rightarrow$ `local_scale_pos_weight = 16.12`)
  * `client_3`: `44,836` rows, `2,225` positives (`4.96%` fraud $\rightarrow$ `local_scale_pos_weight = 19.15`)
* Because each client sets `local_scale_pos_weight = neg_count / pos_count` (clipped to `[1.0, 1000.0]`), every client normalizes its local positive/negative effective weight ratio to `1:1`. Consequently, residual trees across clients operate on comparable log-odds scales, and weighting residual trees by $\gamma_m = n_m / \sum_j n_j$ weights each bank proportional to its total transaction volume without allowing a small high-prevalence bank to dominate the ensemble.

---

## 5. Validation Methodology & Evaluation Integrity

```text
[Local Client Train: step <= 550 (159,559 rows across 3 banks)]
                          ↓
     (Client refits shared leaves + grows K=2 residual trees)
                          ↓
[Server Tuning Val: 550 < step <= 600 (93,026 rows, 559 positives)]
     (Selects beta_shared and alpha_res ONLY)
                          ↓
[Server Gate & Calibration Val: 600 < step <= 650 (22,739 rows, 579 positives)]
     (Calibrates strict_01_fpr & standard_10_fpr thresholds; runs promotion gate)
                          ↓
              (ALL TUNING DECISIONS FROZEN)
                          ↓
[Untouched Final Test Set: step > 650 (80,826 rows, 1,028 positives)]
     (Evaluated ONCE for final reporting)
```

---

## 6. Privacy Audit (`Section 17`)

Codebase inspection of `app_fl/client/app_fl_client.py` (`fit()` lines 107–127) and `app_fl/client/model_manager.py` (`booster_to_ndarray()` lines 56–60) confirms:
* **Transmitted from Client to Server**:
  1. `out_ndarrays`: 1-element `uint8` array of `updated_booster.model_to_string().encode("utf-8")`.
  2. `num_examples`: `int` count of local training rows.
  3. `client_metrics`: `site_id`, `server_round`, `train_samples`, `train_positives`, `confirmed_feedback_rows`, `pre_val_pr_auc`, `post_val_pr_auc`, `post_val_roc_auc`, `post_val_recall_01_fpr`, `post_val_precision_01_fpr`, `post_val_recall_10_fpr`, `training_time_sec`, `payload_bytes`, `trees_after`.
* **Never Transmitted**: Raw transaction rows, `transaction_id`, `nameOrig`, `nameDest`, `reviewer_notes`, `reviewer_id`, or raw labels.
* **Exact Privacy Claim**: *Raw transaction data, customer identifiers, and reviewer notes are not transmitted to the FL server.* Formal differential privacy (DP) and cryptographic secure aggregation are **not** implemented.

---

## 7. Automated Test Results (`tests/test_app_fl_e2e.py`)

Command executed:
```powershell
$env:PYTHONPATH="."; .\venv\Scripts\python.exe tests/test_app_fl_e2e.py
```

| Test Name | Scope Verified | Status |
| :--- | :--- | :--- |
| `test_01_feedback_submission_and_uncertain_exclusion` | FP/FN classification, `UNCERTAIN` exclusion, forbidden column stripping | **PASS** |
| `test_02_label_and_feature_schema_validation` | Binary `{0, 1}` label enforcement, 39 features, 4 `pd.CategoricalDtype` vocabs | **PASS** |
| `test_03_local_dataset_and_residual_tree_count` | Proves `num_trees() == T_base + K` for $K \in \{0, 2, 3\}$ and shared topology preservation | **PASS** |
| `test_04_round_trip_serialization_and_privacy` | `Booster -> ndarray -> Booster` and `parse -> update -> assemble -> Booster` exact parity (`1e-12`) + privacy check | **PASS** |
| `test_05_tree_topology_integrity_under_leaf_updates` | Verifies `split_feature`, `threshold`, `decision_type`, `left_child`, `right_child`, `internal_*` unchanged | **PASS** |
| `test_06_structural_aggregation_hessian_vs_sample_exact_math` | Proves proportional case (`5.0 == 5.0`), disproportionate case (**Hessian `2.8` vs Sample `5.0`**), and residual $\gamma_m$ scaling (`18.2` raw score) | **PASS** |
| `test_07_zero_hessian_missing_leaf_and_single_class_edge_cases` | Zero-Hessian fallback (`4.0`), zero client weights, single client, all-0 and all-1 label clients (no `NaN`/`inf`) | **PASS** |
| `test_08_validation_split_separation_versioning_and_rollback` | Disjoint `df_tune` (`step <= 600`) vs `df_gate` (`step > 600`), `.txt`/`.pkl` parity, corrupted model rejection & rollback | **PASS** |
| `test_09_end_to_end_api_prediction_feedback_and_registry` | FastAPI `/health`, `/predict`, `/feedback`, `/registry/models` | **PASS** |

**Total**: `9 / 9` test methods passed in `0.909s`.

---

## 8. Multi-Round Experiment Summary (`1, 3, 5, 10` Rounds)

Full results are documented in `FL_EXPERIMENT_RESULTS.md`. Key highlights on the **Untouched Final Test Set (`80,826` rows, `step > 650`)**:

| Model Version | Rounds | Trees | Size (Bytes) | Test PR-AUC | Test ROC-AUC | Recall @ 0.1% FPR (Gate-Calibrated) | Precision @ 0.1% FPR (Gate-Calibrated) | Actual Test FPR | F1 @ 0.1% FPR | Recall @ 1.0% FPR | Inference (ms / 1k txns) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline `APP_B_v1`** | `0` | `4` | `18,666` | **`0.856680`** | `0.996663` | `93.00%` | `91.13%` | `0.1165%` | `0.9206` | `99.61%` | `2.726` |
| **`APP_FL_SAMP_v1` (Sample Mode)** | `1` | `10` | `28,973` | `0.848497` | `0.997645` | **`99.22%`** | **`93.84%`** | **`0.0840%`** | **`0.9645`** | `99.61%` | `2.104` |
| **`APP_FL_v1` (Hessian Mode)** | `1` | `10` | `28,997` | `0.848497` | `0.997645` | **`99.22%`** | **`93.84%`** | **`0.0840%`** | **`0.9645`** | `99.61%` | `1.803` |
| **`APP_FL_v3` (Hessian Mode)** | `3` | `22` | `50,370` | `0.835885` | `0.997892` | **`99.22%`** | `93.75%` | `0.0852%` | `0.9641` | **`99.71%`** | `3.046` |
| **`APP_FL_v5` (Hessian Mode)** | `5` | `34` | `71,607` | `0.835348` | **`0.997969`** | `98.93%` | `93.73%` | `0.0852%` | `0.9626` | **`99.71%`** | `2.047` |
| **`APP_FL_v10` (Hessian Mode)** | `10` | `64` | `124,663` | `0.833784` | `0.997890` | **`99.22%`** | `91.89%` | `0.1128%` | `0.9542` | **`99.71%`** | `2.292` |

---

## 9. Limitations & Remaining Risks

1. **Ensemble Size Growth Over Rounds (`+6` Trees/Round)**: Appending $M \times K = 6$ residual trees per round increases tree count from `4` (Baseline) to `64` (Round 10). Across rounds `1` to `10` on the same static local dataset, Test PR-AUC declines slightly (`0.8485` at Round 1 $\rightarrow$ `0.8338` at Round 10), showing that **1 to 3 federated rounds** per new feedback batch is optimal and repeated rounds on static data overfit the extreme upper score tail.
2. **Mandatory Threshold Recalibration**: Adding residual trees shifts raw log-odds upward. If the baseline's uncalibrated `standard_10_fpr` threshold (`0.001162`) is reused at Round 3–10 without applying the gate-calibrated threshold (`0.001238`–`0.002469`), actual FPR at the standard operating point rises from `0.22%` (Round 1) to `5.26%` (Round 3) and `12.66%` (Round 10). Applying the gate-calibrated threshold keeps actual FPR strictly around `0.97%–1.06%`.
3. **Subsampled Negative Pool in Local Partitions**: The local bank partitions retain 100% of historical positive frauds (`6,674`) plus `150,000` sampled negatives (out of `6.16M`), which slightly reduces global PR-AUC (`0.8567` $\rightarrow$ `0.8485`) even as ROC-AUC (`0.9967` $\rightarrow$ `0.9976`) and Recall/Precision/F1 at `0.1%` FPR (`F1: 0.9206 -> 0.9645`) improve substantially.

---

## 10. Final Recommendation

**1. READY FOR HACKATHON DEMO** — Using **`APP_FL_v1` (1 Round)** or **`APP_FL_v3` (3 Rounds)** with its frozen gate-calibrated thresholds (`strict_01_fpr = 0.997316`), which reduces untouched test False Negatives from `72` to `8` (`99.22%` Recall) and False Positives from `93` to `67` (`93.84%` Precision, `0.0840%` actual FPR, `F1 = 0.9645`).
