# SAFARI APP Federated Learning — Phase 2: Differential Privacy Implementation & Mathematical Verification Report

**Document ID:** `APP_FL_DIFFERENTIAL_PRIVACY_REPORT`  
**Phase:** Phase 2 (Differential Privacy Implementation & Verification — Phases 2A through 2F)  
**Module:** Application Push Payment (`APP`) Fraud Detection (`app_fl/`)  
**Primary DP Mechanism:** Fixed-Topology Record-Level Differentially Private Leaf Refitting (`dp_mode="record_level"`)  
**Optional Secondary DP Mechanism:** Fixed-Topology Client-Level Differentially Private Leaf Refitting (`dp_mode="client_level"`, reported separately)  
**Default Operational State:** `FL_DP_MODE = "off"` (100% backward-compatible with existing non-private `FedGBDT-Hybrid` execution)

---

## 1. Executive Summary

This report documents the mathematical verification, engineering implementation, communication payload sanitization, Rényi Differential Privacy (`RDP`) accounting, and automated test verification of the Differential Privacy (`DP`) mechanism introduced into the SAFARI `APP` Federated Learning architecture.

Rather than adding heuristic noise to arbitrary LightGBM model text files and claiming privacy, we audited every byte and scalar transmitted between `APPFlowerClient` and `LightGBMHybridFedStrategy` ([`APP_FL_DP_COMMUNICATION_AUDIT.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/APP_FL_DP_COMMUNICATION_AUDIT.md)) and implemented **Fixed-Topology Record-Level Differentially Private Leaf Refitting** ([`APP_FL_DP_MATHEMATICAL_DESIGN.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/APP_FL_DP_MATHEMATICAL_DESIGN.md)).

### Key Engineering & Mathematical Guarantees Verified
1. **Conditional Scope on Baseline Prior (`APP_B_v1`)**: All federated training rounds initialize from the pre-existing centralized baseline booster `APP_B_v1` (4 trees, trained on historical steps $\le 500$). The $(\varepsilon, \delta)$-DP guarantee is explicitly **conditional on the fixed public/centralized prior `APP_B_v1`** and protects client records accessed during the federated learning rounds ($500 < \text{step} \le 650$ and investigator feedback). It does not retroactively privatize the historical dataset used to train `APP_B_v1`.
2. **Orthogonal Leaf-Routing Sensitivity Bounds**: Because each shared tree $t \in \{1, \dots, T\}$ partitions the feature space $\mathcal{X}$ into mutually exclusive and collectively exhaustive leaves $\{\mathcal{R}_{t,1}, \dots, \mathcal{R}_{t,L_t}\}$, adding or removing a single record $x^\star$ alters **at most one leaf coordinate per tree**. Evaluated simultaneously (Jacobi-style) at the frozen incoming global model margins $z_i^{(0)} = f_{\text{global}}(x_i)$, the complete stacked-vector $\ell_2$ sensitivities across all $L_{\text{total}} = \sum_{t=1}^T L_t$ leaves are:
   $$\Delta_2^{\text{add/remove}}(\mathbf{G}_k) = C_g \sqrt{T}, \qquad \Delta_2^{\text{add/remove}}(\mathbf{H}_k) = C_h \sqrt{T}$$
   which are **strictly independent of the number of leaves $L_t$**.
3. **Two-Release Gaussian Mechanism & Post-Processing**: Each client privatizes its stacked gradient vector $\mathbf{G}_k$ and stacked Hessian vector $\mathbf{H}_k$ with independent Gaussian noise calibrated to $\sigma_G = \sigma \sqrt{2}$ and $\sigma_H = \sigma \sqrt{2}$, achieving exact per-round Rényi divergence $\varepsilon_{\text{round}}(\alpha) = \frac{\alpha}{2\sigma^2}$ under Add/Remove adjacency. Deterministic post-processing projects noisy Hessians onto $\widetilde{H}_{k,t,\ell} = \max(0, \widetilde{H}_{k,t,\ell}^{\text{raw}})$ and computes damped leaf updates $\tilde{v}_{k,t,\ell}$ without incurring additional privacy loss.
4. **Complete Communication Payload Sanitization**: In DP mode, residual tree generation is disabled (`local_trees_per_round = 0`), `leaf_count` arrays are overwritten with `0`, `header_lines` and `footer_block` are copied verbatim from the incoming global model (suppressing private `num_Data` and private `scale_pos_weight`), `FitRes.num_examples` is fixed to `1`, and all private sample/positive/feedback counts and local validation metrics in `FitRes.metrics` are suppressed to `0`.
5. **Pre-Committed Persistent RDP Accounting**: [`RDPPrivacyAccountant`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L145-L479) pre-commits each round's privacy expenditure to disk (`dp_accountant_state.json`) inside `LightGBMHybridFedStrategy.configure_fit()` *before* clients execute `fit()`. Consequently, validation-gate rejections, interrupted rounds, or process restarts cannot bypass privacy accounting or allow silent budget reset.

---

## 2. Mathematical Verification of Approved Requirements

### 2.1 Adjacency Definition & Deduplication Enforcement
- **Primary Adjacency (`dp_mode="record_level"`, `dp_adjacency="add_remove"`)**: Two local datasets $D_k$ and $D_k'$ at bank client $k$ are adjacent ($D_k \sim_{\text{add/remove}} D_k'$) if and only if $|D_k \ominus D_k'| = 1$.
- **Secondary Adjacency (`dp_adjacency="replacement"`)**: If $D_k'$ is formed by replacing one record $x \in D_k$ with $x'$ ($|D_k| = |D_k'|$), the $\ell_2$ sensitivities scale by verified factors ($\Delta_2^{\text{replace}}(\mathbf{G}_k) = 2 C_g \sqrt{T}$ and $\Delta_2^{\text{replace}}(\mathbf{H}_k) = C_h \sqrt{T}$, yielding per-round RDP $\frac{5\alpha}{4\sigma^2}$). Both Add/Remove and Replacement $\varepsilon$ values are recorded in the accountant ledger.
- **Suppression of Feedback Upsampling & Duplicate Records**: In [`LocalDatasetBuilder.build_local_datasets()`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L118-L214), whenever `dp_mode == "record_level"`, `feedback_upsample_factor` is forced to `1` and `df_merged.drop_duplicates(subset=["transaction_id"], keep="last")` is executed so that every physical transaction record appears at most once per client dataset ($m_{\text{dup}} = 1$). Without this enforcement, a single feedback record replicated $m_{\text{dup}} = 5$ times would multiply sensitivity by $5\times$.

### 2.2 Simultaneous Evaluation & Exact Sensitivity Proof
In [`compute_bounded_record_statistics()`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L220-L315):
1. All $T$ shared trees are evaluated **simultaneously** at the frozen incoming global model logit margin:
   $$z_i^{(0)} = f_{\text{global}}(x_i), \qquad p_i = \sigma(z_i^{(0)}) = \frac{1}{1 + \exp(-z_i^{(0)})}$$
   Because $z_i^{(0)}$ depends exclusively on the public incoming global model and record $x_i$, there is no sequential intra-round dependency across trees $t = 1, \dots, T$.
2. Using a fixed, data-independent public positive weight $w_{\text{pos}}^{\text{DP}} = \text{FL\_DP\_POS\_WEIGHT} = 1.0$ (never the private local ratio $N_{\text{neg},k}/N_{\text{pos},k}$), the per-record gradient and Hessian are clipped to public bounds $C_g = \text{FL\_DP\_CLIP\_NORM} = 1.0$ and $C_h = \text{FL\_DP\_HESSIAN\_CLIP\_NORM} = 0.25$:
   $$\bar{g}_i = \text{clip}\!\left(w_i(p_i - y_i),\, -C_g,\, C_g\right) \in [-C_g, C_g]$$
   $$\bar{h}_i = \text{clip}\!\left(w_i p_i(1 - p_i),\, 0,\, C_h\right) \in [0, C_h]$$
3. Let $\mathbb{I}(x_i \in \mathcal{R}_{t,\ell}) \in \{0, 1\}$ denote leaf membership in tree $t$. Since leaves within tree $t$ are mutually disjoint, $\sum_{\ell=1}^{L_t} \mathbb{I}(x^\star \in \mathcal{R}_{t,\ell}) = 1$ for any added/removed record $x^\star$. Therefore:
   $$\left\|\mathbf{G}_k(D_k) - \mathbf{G}_k(D_k')\right\|_2^2 = \sum_{t=1}^T \sum_{\ell=1}^{L_t} \left(\bar{g}^\star \mathbb{I}(x^\star \in \mathcal{R}_{t,\ell})\right)^2 = \sum_{t=1}^T (\bar{g}^\star)^2 \le T C_g^2 \implies \Delta_2(\mathbf{G}_k) = C_g \sqrt{T}$$
   $$\left\|\mathbf{H}_k(D_k) - \mathbf{H}_k(D_k')\right\|_2^2 = \sum_{t=1}^T \sum_{\ell=1}^{L_t} \left(\bar{h}^\star \mathbb{I}(x^\star \in \mathcal{R}_{t,\ell})\right)^2 = \sum_{t=1}^T (\bar{h}^\star)^2 \le T C_h^2 \implies \Delta_2(\mathbf{H}_k) = C_h \sqrt{T}$$

### 2.3 Two-Release Gaussian Calibration & Post-Processing Invariance
In [`refit_booster_leaves_dp_record_level()`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L318-L458):
- Given overall round noise multiplier $\sigma = \text{FL\_DP\_NOISE\_MULTIPLIER}$, each client allocates half of the Rényi divergence budget to the gradient vector release ($\sigma_G = \sigma\sqrt{2}$) and half to the Hessian vector release ($\sigma_H = \sigma\sqrt{2}$), drawing i.i.d. Gaussian perturbations using cryptographically seeded `np.random.default_rng()`:
  $$\widetilde{G}_{k,t,\ell} = G_{k,t,\ell} + \mathcal{N}\!\left(0,\, \left(\sigma_G \Delta_2(\mathbf{G}_k)\right)^2\right), \qquad \widetilde{H}_{k,t,\ell}^{\text{raw}} = H_{k,t,\ell} + \mathcal{N}\!\left(0,\, \left(\sigma_H \Delta_2(\mathbf{H}_k)\right)^2\right)$$
- By sequential composition of Rényi Differential Privacy (Mironov, 2017, Proposition 1):
  $$\varepsilon_{\text{round}}(\alpha) = \frac{\alpha}{2\sigma_G^2} + \frac{\alpha}{2\sigma_H^2} = \frac{\alpha}{4\sigma^2} + \frac{\alpha}{4\sigma^2} = \frac{\alpha}{2\sigma^2}$$
- **Post-Processing**:
  1. Non-negative Hessian projection: $\widetilde{H}_{k,t,\ell} = \max(0.0, \widetilde{H}_{k,t,\ell}^{\text{raw}})$.
  2. Damped regularized Newton leaf update:
     $$\tilde{v}_{k,t,\ell} = v_{t,\ell}^{(0)} - \frac{\eta_{\text{DP}}}{T} \cdot \frac{\widetilde{G}_{k,t,\ell}}{\widetilde{H}_{k,t,\ell} + \lambda_{\text{DP}}}$$
  Because $v_{t,\ell}^{(0)}, \eta_{\text{DP}}, T, \lambda_{\text{DP}}$ are public constants and $(\widetilde{G}_{k,t,\ell}, \widetilde{H}_{k,t,\ell})$ are already $(\alpha, \varepsilon_{\text{round}}(\alpha))$-RDP, releasing both $\tilde{v}_{k,t,\ell}$ (embedded in `leaf_value=` of the serialized model text) and $\widetilde{H}_{k,t,\ell}$ (transmitted in `shared_leaf_hessians_json`) is a deterministic post-processing mapping (Proposition 2 of Mironov, 2017) and consumes **zero additional privacy budget**.

### 2.4 Rényi Differential Privacy (`RDP`) Accounting & Conversion Verification
Implemented in [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py):
- **Evaluated Order Grid**: 91 Rényi orders $\alpha \in \{1.25, 1.5, 1.75, 2.0, \dots, 64.0, 128.0, 256.0, 512.0\}$.
- **Primary Conversion (`conversion="analytical"`, Balle et al., AISTATS 2020, Theorem 21)**:
  $$\varepsilon(\delta) = \min_{\alpha > 1} \left\{ \varepsilon_{\text{RDP}}(\alpha) + \frac{\log(1/\delta) + (\alpha - 1)\log(1 - 1/\alpha) - \log(\alpha)}{\alpha - 1} \right\}$$
- **Classical Reference Conversion (`conversion="classical"`, Mironov, CSF 2017, Proposition 3)**:
  $$\varepsilon_{\text{classical}}(\delta) = \min_{\alpha > 1} \left\{ \varepsilon_{\text{RDP}}(\alpha) + \frac{\log(1/\delta)}{\alpha - 1} \right\}$$
- Both values (`cumulative_epsilon` and `cumulative_epsilon_classical_mironov`), along with the optimal order $\alpha^\star$ (`optimal_rdp_order_alpha`), are computed and persisted in every round ledger entry and model registry `dp_metadata` block.

---

## 3. Communication Channel Sanitization Verification

Every channel identified in the Phase 2A audit ([`APP_FL_DP_COMMUNICATION_AUDIT.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/APP_FL_DP_COMMUNICATION_AUDIT.md)) is sanitized when `dp_mode in ("record_level", "client_level")`:

| Channel | Non-DP Mode (`dp_mode="off"`) | DP Mode (`record_level` / `client_level`) | Verification Test |
| :--- | :--- | :--- | :--- |
| `leaf_value=` in shared trees | Exact local Newton-refitted leaf values | Privatized $\tilde{v}_{k,t,\ell}$ post-processed from noisy $(\widetilde{G}, \widetilde{H})$ | `test_02`, `test_05` |
| `shared_leaf_hessians_json` | Exact local leaf Hessian sums $H_{k,t,\ell}$ | Clipped noisy Hessians $\widetilde{H}_{k,t,\ell} = \max(0, \widetilde{H}^{\text{raw}})$ (`record_level`) or uniform `1.0` (`client_level`) | `test_02`, `test_05` |
| Residual trees ($t > T$) | $M = 2$ new local residual trees per client per round | **Disabled** (`local_trees_per_round = 0`); tree count stays fixed at $T=4$ | `test_05`, `test_06` |
| `leaf_count=` in LightGBM text | Exact per-leaf training sample counts | Overwritten with all zeros (`leaf_count=0 0 ... 0`) | `test_05` |
| `header_lines` & `footer_block` | Updated with local booster `num_Data` and local `scale_pos_weight` | Copied **verbatim** from incoming global model (`APP_B_v1`); zero local parameter leakage | `test_05` |
| `FitRes.num_examples` | Exact local sample count $N_k$ | Fixed constant `1` | `test_05` |
| `FitRes.metrics` private counts (`train_samples`, `train_positives`, `feedback_positives`, `val_samples`) | Exact local counts | Set to `0` | `test_05` |
| `FitRes.metrics` local validation metrics (`local_val_roc_auc`, `local_val_pr_auc`, `local_val_recall_at_0_1_fpr`) | Exact local validation metrics | Set to `0.0` | `test_05` |
| `EvaluateRes` & `get_properties` | Returns local counts | Returns `num_examples = 1` and suppressed counts (`0`) | `APPFlowerClient` |

---

## 4. Separate Analysis: Record-Level DP vs. Optional Client-Level DP

In accordance with Section 2E of the Phase 2 Approval instructions, Record-Level DP (`dp_mode="record_level"`) and Client-Level DP (`dp_mode="client_level"`) are strictly separated in code, metadata, and reporting:

| Attribute | Primary Mode: Record-Level DP (`dp_mode="record_level"`) | Optional Mode: Client-Level DP (`dp_mode="client_level"`) |
| :--- | :--- | :--- |
| **Adjacency Unit** | Single transaction record $x^\star$ within a bank client ($|D_k \ominus D_k'| = 1$) | Entire bank institution $k^\star$ participating in a round |
| **What is Protected** | Whether any individual customer transaction or investigator review was present in bank $k$'s dataset | Whether bank $k$'s aggregate leaf-update direction participated in the round |
| **Sensitivity Bound** | $\Delta_2(\mathbf{G}_k) = C_g \sqrt{T}, \quad \Delta_2(\mathbf{H}_k) = C_h \sqrt{T}$ | $\Delta_2(\Delta\mathbf{v}_k) = C_{\text{client}}$ (via $\ell_2$ norm clipping of $\Delta\mathbf{v}_k$) |
| **Suitability for $K=3$ Silos** | **High (Primary Production Recommendation)**: Signal scales with local sample size $N_k \in [43\text{k}, 70\text{k}]$, whereas noise scales only with $C_g\sqrt{T} = 2.0$. | **Exploratory Only for $K=3$**: With only $K=3$ banks, client-level noise calibrated to hide an entire bank's update ($\sigma \cdot C_{\text{client}}$) is only averaged over $3$ clients. |

---

## 5. Summary of Source Files Modified & Created

### New Files Created
- [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py): Implements `RDPPrivacyAccountant`, `PrivacyBudgetExhaustedError`, `compute_single_gaussian_rdp()`, `compute_two_release_gaussian_rdp()`, and `rdp_to_epsilon()` with pre-committed disk persistence (`dp_accountant_state.json`).
- [`tests/test_differential_privacy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_differential_privacy.py): 8 unit and integration tests (`test_01` through `test_08`) verifying orthogonal leaf-routing sensitivity, Gaussian calibration, RDP conversion, feedback deduplication, payload sanitization, persistent accounting across rejected rounds/restarts, budget exhaustion blocking, and registry metadata guards.
- [`app_fl/simulation/run_dp_benchmark.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/run_dp_benchmark.py): Isolated 5-round benchmark runner evaluating non-DP and DP configurations in temporary workspaces (`tempfile.mkdtemp`).
- [`docs/APP_FL_DP_COMMUNICATION_AUDIT.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/APP_FL_DP_COMMUNICATION_AUDIT.md): Phase 2A communication & privacy surface audit.
- [`docs/APP_FL_DP_MATHEMATICAL_DESIGN.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/APP_FL_DP_MATHEMATICAL_DESIGN.md): Phase 2B mathematical privacy specification.
- [`docs/APP_FL_DIFFERENTIAL_PRIVACY_REPORT.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/APP_FL_DIFFERENTIAL_PRIVACY_REPORT.md): Phase 2C–2F engineering & verification report (this document).
- [`docs/APP_FL_DP_PRIVACY_UTILITY_BENCHMARK.md`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/docs/APP_FL_DP_PRIVACY_UTILITY_BENCHMARK.md): Phase 2E isolated privacy–utility benchmark report.

### Existing Source Files Modified
- [`app_fl/common/config.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/config.py): Added `FL_DP_MODE = "off"` (default) and configurable DP parameters (`FL_DP_ADJACENCY`, `FL_DP_CLIP_NORM`, `FL_DP_HESSIAN_CLIP_NORM`, `FL_DP_NOISE_MULTIPLIER`, `FL_DP_DELTA`, `FL_DP_MAX_EPSILON`, `FL_DP_POS_WEIGHT`, `FL_DP_STEP_SIZE`, `FL_DP_L2_REG`).
- [`app_fl/common/schemas.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/schemas.py): Extended `ModelVersionMetadata` with `dp_metadata: Optional[Dict[str, Any]] = None`.
- [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py): Implemented `compute_bounded_record_statistics()`, `refit_booster_leaves_dp_record_level()`, `refit_booster_leaves_dp_client_level()`, feedback deduplication (`feedback_upsample_factor=1` in record-level DP), and payload sanitization in `LocalLightGBMTrainer.train_local_round()`.
- [`app_fl/client/app_fl_client.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py): Updated `APPFlowerClient` (`fit`, `evaluate`, `get_properties`) to sanitize `num_examples` and private metrics when DP is enabled.
- [`app_fl/server/strategy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py): Integrated `RDPPrivacyAccountant` into `LightGBMHybridFedStrategy` (`configure_fit` pre-commit, `aggregate_fit` server-side sanitization assertions and `finalize_round`).
- [`app_fl/server/model_registry.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py): Added `dp_metadata` persistence and strict validation in `register_federated_model()` so models cannot be marked DP-trained when `dp_mode == "off"` or when required DP fields are missing.
- [`app_fl/orchestrator.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/orchestrator.py): Wired DP configuration arguments through `APPFederatedOrchestrator`.

### Dependency Changes
- **None.** All DP mechanisms, Rényi divergence accounting, and Gaussian sampling are implemented using the existing `numpy`, `pandas`, `lightgbm`, and Python standard library (`math`, `secrets`, `json`) dependencies in `.\venv\Scripts\python.exe`.

---

## 6. Automated Test Suite Verification

Command executed:
```powershell
.\venv\Scripts\python.exe -m unittest tests/test_differential_privacy.py tests/test_tree_pruning.py tests/test_app_fl_e2e.py tests/test_model_registry_lifecycle.py -v
```

### Summary of Test Results (`63 / 63 Passed` in `56.909s`)
- **`tests/test_differential_privacy.py` (8/8 Passed)**:
  - `test_01_record_level_orthogonal_leaf_routing_and_sensitivity`: Confirms each record enters exactly 1 leaf per tree across all $T=4$ trees and verifies empirical $\ell_2$ sensitivity under single-record addition, removal, and replacement matches $\Delta_2(\mathbf{G}) \le C_g\sqrt{T} = 2.0$ and $\Delta_2(\mathbf{H}) \le C_h\sqrt{T} = 0.5$ to machine precision.
  - `test_02_gaussian_noise_calibration_and_zero_noise_limit`: Verifies zero-noise determinism, stochastic perturbation when $\sigma > 0$, empirical sample standard deviation matching $\sigma\sqrt{2}\Delta_2$, and non-negative post-processed Hessians $\widetilde{H}_{t,\ell} \ge 0$.
  - `test_03_rdp_accountant_mathematical_verification`: Verifies single-release and two-release Gaussian RDP formulas, sub-linear $\sqrt{R}$ composition, Balle et al. (2020) analytical conversion vs. Mironov (2017) classical conversion, and Add/Remove vs. Replacement accounting.
  - `test_04_feedback_upsampling_disabled_and_deduplicated_in_record_dp`: Verifies that adding an investigator feedback record with `feedback_upsample_factor=5` adds at most 1 net record when `dp_mode="record_level"`, while preserving `5x` upsampling when `dp_mode="off"`.
  - `test_05_payload_sanitization_and_suppression_of_private_metadata`: Verifies `leaf_count=0`, verbatim `header_lines` and `footer_block` matching `APP_B_v1`, zero residual trees, `FitRes.num_examples == 1`, and zeroed private sample/positive/feedback counts and local validation metrics.
  - `test_06_persistent_accounting_across_rejected_rounds_and_restarts`: Verifies that rejected candidate rounds still increment cumulative $\varepsilon$ in `dp_accountant_state.json`, and a newly instantiated strategy/accountant recovers the exact ledger after process restart.
  - `test_07_privacy_budget_exhaustion_blocks_training_and_registry_validation`: Verifies `PrivacyBudgetExhaustedError` blocks Round 2 when `dp_max_epsilon` would be exceeded, and confirms `ModelRegistry.register_federated_model()` rejects fraudulent or incomplete `dp_metadata`.
  - `test_08_client_level_dp_mode_and_non_dp_backward_compatibility`: Verifies `dp_mode="client_level"` ($\ell_2$ clipping + Gaussian perturbation) and `dp_mode="off"` backward compatibility.
- **`tests/test_tree_pruning.py` (8/8 Passed)**
- **`tests/test_app_fl_e2e.py` (32/32 Passed)**
- **`tests/test_model_registry_lifecycle.py` (15/15 Passed)**

---

## 7. Known Limitations & Operational Scope Disclosures

1. **Conditional Guarantee on Centralized Baseline Prior (`APP_B_v1`)**: Because `APP_B_v1` was trained centrally on historical transactions ($\text{step} \le 500$) without DP before federated learning begins, the $(\varepsilon, \delta)$-DP guarantee applies conditionally given `APP_B_v1` and protects only the client data accessed during the federated learning rounds. Every DP ledger entry and model metadata record carries an explicit `prior_privacy_scope` disclosure stating this condition.
2. **Fixed Tree Topology in Strict Record-Level DP Mode**: To prevent unbounded privacy leakage from data-dependent split-threshold selection (`threshold=`), split-gain reporting (`split_gain=`), and categorical bitset construction, residual tree generation is disabled (`local_trees_per_round = 0`) when `dp_mode="record_level"`. Extending record-level DP to grow new private decision trees would require an Exponential Mechanism or smooth sensitivity tree-induction protocol over quantized feature histograms.
3. **Server-Side Tuning on Disjoint Public/Centralized Validation Splits**: Server-side selection of the global damping factor $\beta \in \{0.1, 0.25, 0.5, 1.0\}$ and validation gate checks operate on the server's centralized datasets (`df_tune_val` and `df_gate_val`), which are disjoint from the client training partitions. In a deployment where the server validation dataset itself contains private customer records, its evaluation metrics should not be released externally without separate threshold-out/sparse-vector privacy accounting.
