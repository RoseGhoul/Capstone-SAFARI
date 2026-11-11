# SAFARI APP Federated Learning — Phase 2C–2F Independent Technical Audit

**Audit Date:** 2026-11-04  
**Audit Scope:** Read-Only Independent Verification of Phase 2C–2F Differential Privacy Implementation  
**Target Modules Inspected:**
- [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py)
- [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py)
- [`app_fl/server/strategy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py)
- [`app_fl/client/app_fl_client.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py)
- [`app_fl/orchestrator.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/orchestrator.py)
- [`app_fl/common/config.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/config.py)
- [`app_fl/client/model_manager.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py)
- [`app_fl/server/model_registry.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/model_registry.py)
- [`app_fl/simulation/run_dp_benchmark.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/run_dp_benchmark.py)
- [`app_fl/simulation/bank_partitioner.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/bank_partitioner.py)
- [`tests/test_differential_privacy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_differential_privacy.py)
- [`app_fl/logs/dp_benchmark.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/logs/dp_benchmark.json)

---

## 1. Executive Summary

An independent, read-only technical audit was conducted on the SAFARI APP Federated Learning Phase 2C–2F Differential Privacy (DP) implementation. No source files, configurations, model artifacts, registry records, feedback databases, or accountant state files were modified during this audit.

**Overall Assessment:** **`PASS WITH LIMITATIONS`** (Ready to proceed to Phase 3).

The core mathematical mechanism—**Fixed-Topology Record-Level Differentially Private Leaf Refitting**—is rigorously implemented and matches its formal $(\varepsilon, \delta)$-DP claims under Add/Remove adjacency over disjoint client partitions:
1. **Per-Record Clipping & Simultaneous Evaluation:** Every local record is deduplicated (`transaction_id`) with upsampling disabled (`effective_upsample = 1`), evaluated once against the frozen incoming global model margins $z_i^{(0)}$, weighted only by a public data-independent constant $w_{\text{pub}} = 1.0$, and clipped per record to $\bar{g}_i \in [-C_g, C_g]$ and $\bar{h}_i \in [0, C_h]$.
2. **Exact $\ell_2$ Sensitivity & Gaussian Calibration:** Each record falls into exactly one leaf per tree across $T$ frozen trees ($T=4, L_{\text{total}}=60$ in `APP_B_v1`), giving exact Add/Remove $\ell_2$ sensitivities $\Delta_2(\mathbf{G}) = C_g\sqrt{T}$ and $\Delta_2(\mathbf{H}) = C_h\sqrt{T}$. Noise is calibrated at $\sigma_G = \sigma_H = \sigma\sqrt{2}$ so the two simultaneous vector releases compose to $\rho_{\text{round}}(\alpha) = \frac{\alpha}{2\sigma^2}$.
3. **Pre-Execution Privacy Accounting:** `RDPPrivacyAccountant.precommit_round()` is invoked in `LightGBMHybridFedStrategy.configure_fit()` *before* `FitIns` is dispatched to clients, atomically persisting the incremented Rényi divergence ledger to disk before private data is accessed.
4. **Sanitized Communication Payloads:** Residual-tree generation is hard-disabled in `record_level` DP mode; `leaf_count` is zeroed (`0` across all 60 leaves); `leaf_weight` is replaced with post-processed noisy Hessians $\tilde{H}_{t,\ell} = \max(0, \hat{H}_{t,\ell})$; `leaf_value` is replaced with post-processed Newton updates; and Flower `FitRes` metadata suppresses all private dataset counts, fraud rates, and local training metrics.

Three minor documentation/implementation nuances (`PASS WITH LIMITATIONS`) were identified and are documented in detail below:
- **Replacement Adjacency Scaling Nuance:** The code scales both $\Delta_2(\mathbf{G})$ and $\Delta_2(\mathbf{H})$ by `sens_scale = 2.0` under Replacement adjacency ($\rho_{\text{round}}^{\text{rep}}(\alpha) = \frac{2\alpha}{\sigma^2}$), which is a valid, conservative upper bound, whereas the mathematical design report wrote $\Delta_2^{\text{rep}}(\mathbf{H}) = C_h\sqrt{T}$ ($\frac{5\alpha}{4\sigma^2}$).
- **Documentation Constants vs. Code:** The implementation report prose mentions a 91-order RDP grid and 97 total leaves in `APP_B_v1`, whereas the actual code evaluates a denser **135-order** RDP grid (`DEFAULT_RDP_ORDERS`) and `APP_B_v1` has **60** leaves across 4 trees ($13+17+15+15$). Neither affects the mathematical validity of $\Delta_2 = C\sqrt{T}$.
- **Deterministic Benchmark Seed Option:** `refit_booster_leaves_dp_record_level` accepts an optional `random_seed` used by `run_dp_benchmark.py` for reproducible benchmarking; in production deployment, `dp_random_seed` must remain `None` (OS entropy).

---

## 2. Part A — Mathematical Verification

### A.1 Per-Record Gradient Clipping (`PASS`)
- **Code Location:** [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L186-L194)
- **Implementation:**
  ```python
  raw_margins = booster.predict(X_aligned, raw_score=True)
  p_i = 1.0 / (1.0 + np.exp(-np.clip(raw_margins, -30.0, 30.0)))
  w_pub = float(public_pos_weight)
  weights_i = np.where(y == 1, w_pub, 1.0)
  raw_grads = weights_i * (p_i - y)
  clipped_grads = np.clip(raw_grads, -float(clip_grad), float(clip_grad))
  ```
- **Verification:**
  $$p_i = \sigma(z_i^{(0)}), \quad g_i = w_{\text{pub}}(p_i - y_i), \quad \bar{g}_i = \text{clip}(g_i, -C_g, C_g)$$
  Private class-ratio weighting (`scale_pos_weight = n_neg / n_pos`) is never computed in `refit_booster_leaves_dp_record_level`. With default $w_{\text{pub}} = 1.0$ and $C_g = 1.0$, $\bar{g}_i \in [-1.0, 1.0]$ holds strictly for every record $i$.

### A.2 Per-Record Hessian Clipping (`PASS`)
- **Code Location:** [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L191-L194)
- **Implementation:**
  ```python
  raw_hess = weights_i * p_i * (1.0 - p_i)
  clipped_hess = np.clip(raw_hess, 0.0, float(clip_hess))
  ```
- **Verification:**
  $$h_i = w_{\text{pub}} p_i(1 - p_i), \quad \bar{h}_i = \text{clip}(h_i, 0.0, C_h)$$
  Since $p_i \in (0, 1)$, $p_i(1-p_i) \in (0, 0.25]$. Even if an operator configures $w_{\text{pub}} > 1.0$, `np.clip(raw_hess, 0.0, float(clip_hess))` strictly enforces $\bar{h}_i \in [0, C_h]$ with $C_h = 0.25$.

### A.3 Complete Stacked-Vector $\ell_2$ Sensitivity Bounds (`PASS` for Add/Remove; `PASS WITH LIMITATIONS` for Replacement)
- **Code Location:** [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L151-L155) and [` lines 197-220`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L197-L220)
- **Implementation:**
  The client constructs stacked vectors $\mathbf{G}(D), \mathbf{H}(D) \in \mathbb{R}^{L_{\text{total}}}$ where $L_{\text{total}} = \sum_{t=0}^{T-1} L_t$ (`60` coordinates across $T=4$ trees in `APP_B_v1`).
  - **Add/Remove Adjacency ($|D \ominus D'| = 1$):** Adding or removing a single record $x^\star$ modifies exactly one leaf coordinate $l_t(x^\star)$ in each of the $T$ trees ($T$ coordinates out of $L_{\text{total}}$). Therefore:
    $$\|\mathbf{G}(D) - \mathbf{G}(D')\|_2 = \sqrt{\sum_{t=0}^{T-1} (\bar{g}^\star)^2} \le \sqrt{T \cdot C_g^2} = C_g\sqrt{T}$$
    $$\|\mathbf{H}(D) - \mathbf{H}(D')\|_2 = \sqrt{\sum_{t=0}^{T-1} (\bar{h}^\star)^2} \le \sqrt{T \cdot C_h^2} = C_h\sqrt{T}$$
    This matches `delta_2_g = float(clip_grad) * math.sqrt(T)` and `delta_2_h = float(clip_hess) * math.sqrt(T)` exactly.
  - **Replacement Adjacency Nuance:** In [`local_trainer.py` line 153](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L153) and [`dp_accountant.py` line 229](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L229), replacement adjacency applies `sens_scale = 2.0` to both $\mathbf{G}$ and $\mathbf{H}$ ($\Delta_2^{\text{rep}}(\mathbf{G}) = 2C_g\sqrt{T}, \Delta_2^{\text{rep}}(\mathbf{H}) = 2C_h\sqrt{T}$). By the triangle inequality $\|\mathbf{v}(x) - \mathbf{v}(x')\|_2 \le \|\mathbf{v}(x)\|_2 + \|\mathbf{v}(x')\|_2$, $2C\sqrt{T}$ is always a mathematically valid upper bound. Note that for non-negative Hessians $\bar{h} \in [0, C_h]$, if $x$ and $x'$ land in the same leaf across all $T$ trees, $\|\mathbf{h}(x) - \mathbf{h}(x')\|_2 \le C_h\sqrt{T}$, whereas if they land in different leaves, $\|\mathbf{h}(x) - \mathbf{h}(x')\|_2 = \sqrt{\sum_{t=0}^{T-1}(\bar{h}^2 + (\bar{h}')^2)} \le \sqrt{2}C_h\sqrt{T}$. Thus, the design report's formula $\Delta_2^{\text{rep}}(\mathbf{H}) = C_h\sqrt{T}$ only held for same-leaf replacement, whereas the actual code's `2.0 * C_h * sqrt(T)` safely upper-bounds both same-leaf and different-leaf replacement.

### A.4 Single-Coordinate Contribution per Tree & Deduplication (`PASS`)
- **Code Location:** [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L175-L183), [`lines 209-216`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L209-L216), and [`lines 538-559`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L538-L559)
- **Verification:**
  1. `booster.predict(X_aligned, pred_leaf=True)` returns an integer array `leaf_matrix` of shape `(N, T)`. Because a decision tree partitions the feature space into mutually exclusive leaves, each row $i$ has a single integer leaf index $l_t(x_i) \in \{0, \dots, L_t - 1\}$ in tree $t$.
  2. `np.bincount(leaves_t, weights=clipped_grads, minlength=n_leaves)` accumulates `clipped_grads[i]` into exactly one coordinate per tree $t$.
  3. In `LocalDatasetBuilder.build_local_datasets()` ([`lines 538-559`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L538-L559)), when `dp_mode == "record_level"`, feedback upsampling is forced to `effective_upsample = 1` and `combined_train_df.drop_duplicates(subset=["transaction_id"], keep="last")` guarantees each `transaction_id` appears at most once.

### A.5 Gaussian Noise Standard Deviation Calibration (`PASS`)
- **Code Location:** [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L288-L295)
- **Implementation:**
  ```python
  sigma_g = float(noise_multiplier) * math.sqrt(2.0)
  sigma_h = float(noise_multiplier) * math.sqrt(2.0)
  std_g = sigma_g * delta_2_g
  std_h = sigma_h * delta_2_h
  noisy_G = stacked_G + rng.normal(loc=0.0, scale=std_g, size=stacked_G.shape)
  noisy_H_raw = stacked_H + rng.normal(loc=0.0, scale=std_h, size=stacked_H.shape)
  ```
- **Verification:**
  $$\text{std}_G = \sigma_G \Delta_2(\mathbf{G}) = (\sigma\sqrt{2})(C_g\sqrt{T}), \quad \text{std}_H = \sigma_H \Delta_2(\mathbf{H}) = (\sigma\sqrt{2})(C_h\sqrt{T})$$
  Matches the specification identically.

### A.6 Per-Round Two-Release Rényi Divergence & Post-Processing (`PASS`)
- **Code Location:** [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L68-L88) and [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L300-L327)
- **Verification:**
  By Mironov (2017, Proposition 7), the Gaussian mechanism with noise scale $\text{std} = \sigma_{\text{sub}}\Delta_2$ satisfies $(\alpha, \frac{\alpha}{2\sigma_{\text{sub}}^2})$-RDP. Setting $\sigma_G = \sigma_H = \sigma\sqrt{2}$ and composing the two mechanisms sequentially (Mironov 2017, Proposition 1):
  $$\rho_{\text{round}}(\alpha) = \frac{\alpha}{2\sigma_G^2} + \frac{\alpha}{2\sigma_H^2} = \frac{\alpha}{4\sigma^2} + \frac{\alpha}{4\sigma^2} = \frac{\alpha}{2\sigma^2}$$
  Post-processing ([`local_trainer.py` lines 300-327](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L300-L327)) computes:
  $$\tilde{H}_{t,\ell} = \max(0, \hat{H}_{t,\ell}), \quad v_{t,\ell}^{\text{new}} = v_{t,\ell}^{(0)} + \text{clip}\!\left(-\eta \frac{\hat{G}_{t,\ell}}{\tilde{H}_{t,\ell} + \lambda}, -1.5, 1.5\right)$$
  Because $v_{t,\ell}^{(0)}$, $\eta$, and $\lambda = \max(\text{l2\_reg}, 10.0)$ are public constants independent of private data $D_k$, the released leaf values and weights are pure deterministic post-processings of $(\hat{\mathbf{G}}, \hat{\mathbf{H}})$ and consume zero additional privacy budget.

### A.7 Five-Round RDP Composition (`PASS`)
- **Code Location:** [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L412-L413)
- **Verification:**
  Across $R=5$ adaptive rounds with constant noise multiplier $\sigma$, `self.cumulative_rdp_add_remove = self.cumulative_rdp_add_remove + rdp_add_remove` yields:
  $$\rho_{\text{total}}(\alpha) = \sum_{r=1}^{5} \frac{\alpha}{2\sigma^2} = \frac{5\alpha}{2\sigma^2}$$

### A.8 Analytical & Classical $(\varepsilon, \delta)$ Conversions (`PASS`)
- **Code Location:** [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L91-L143)
- **Verification:**
  - **Analytical Conversion** ([`lines 122-129`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L122-L129)):
    $$\varepsilon_{\text{analytical}}(\alpha) = \max\!\left(0,\, \rho(\alpha) + \frac{\ln(1/\delta) + (\alpha - 1)\ln(1 - 1/\alpha) - \ln(\alpha)}{\alpha - 1}\right)$$
    Matches Balle et al. (AISTATS 2020, Theorem 21) / Canonne, Kamath & Steinke (NeurIPS 2020) identically.
  - **Classical Conversion** ([`lines 120-121`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L120-L121)):
    $$\varepsilon_{\text{classical}}(\alpha) = \rho(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1}$$
    Matches Mironov (CSF 2017, Proposition 3) identically.
  - **Optimal Order Selection** ([`lines 26-35`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L26-L35), [`line 133`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L133)): Minimizes over `DEFAULT_RDP_ORDERS`, which contains **135 unique orders** spanning $[1.05, 512.0]$ (`np.argmin(eps_candidates)`).

---

## 3. Part B — Privacy Accountant Verification

**Code Locations:** [`app_fl/common/dp_accountant.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L287-L615) and [`app_fl/server/strategy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L840-L896)

| Verification Requirement | Verdict | Audit Evidence |
| :--- | :---: | :--- |
| **1. Pre-commits budget before client data access?** | **`PASS`** | In [`strategy.py` lines 840–848](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L840-L848), `configure_fit()` calls `self.dp_accountant.precommit_round(...)` *before* constructing and returning the `FitIns` list to Flower. If the projected $\varepsilon > \varepsilon_{\max}$, `PrivacyBudgetExhaustedError` is raised before any client executes `fit()`. |
| **2. Rejected validation-gate rounds still count?** | **`PASS`** | `precommit_round()` increments `self.cumulative_rdp_add_remove` and writes to disk during `configure_fit()`. Later, in `aggregate_fit()` ([`strategy.py` lines 1029–1034](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L1029-L1034)), `finalize_round(server_round=..., accepted=False)` updates only the ledger entry's `status="rejected_by_validation_gate"` and `accepted=False` without decrementing `cumulative_rdp`. Verified by `test_06` in [`tests/test_differential_privacy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_differential_privacy.py#L337-L389). |
| **3. Aborted/interrupted rounds after client execution still count?** | **`PASS`** | Because `precommit_round()` saves the updated RDP arrays to `dp_accountant_state.json` via atomic file replacement (`os.replace(temp_path, target)`) inside `configure_fit()`, any crash during client `fit()` or network transport leaves the round committed on disk with `status="dispatched_private_data_accessed"`. |
| **4. State persists across process restarts?** | **`PASS`** | `RDPPrivacyAccountant.__init__` calls `self._load_state_from_disk()` ([`dp_accountant.py` lines 340–341, 585–615](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L585-L615)), restoring `cumulative_rdp_add_remove`, `cumulative_rdp_replacement`, and `round_ledger`. |
| **5. Missing or corrupted state file handling?** | **`PASS WITH LIMITATIONS`** | If `state_path` does not yet exist on disk (`os.path.exists` is `False`), `_load_state_from_disk()` initializes a fresh zero state (expected on Round 1 initialization, but if an operator manually deletes `dp_accountant_state.json` mid-campaign without checking `registry_index.json`, the accountant resets to 0). If `dp_accountant_state.json` exists but contains corrupted JSON, `json.load(f)` raises `json.JSONDecodeError` (fails closed). Additionally, in `aggregate_fit()` ([`strategy.py` line 879](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L879)), the fallback check `any(e["server_round"] == int(server_round) for e in self.dp_accountant.round_ledger)` checks `server_round` rather than run ID; this does not affect standard Flower execution (which always runs `configure_fit()` first), but if `aggregate_fit(server_round=1, ...)` were called directly without `configure_fit()` on a reused ledger, it would see an earlier run's `server_round=1`. |

---

## 4. Part C — Complete Communication-Payload Audit

**Code Locations:** [`app_fl/client/app_fl_client.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L140-L224), [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L308-L333), [`app_fl/client/model_manager.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py#L156-L188), and [`app_fl/server/strategy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L465-L571)

### C.1 Complete Inventory of Client-to-Server `FitRes` Fields in Record-Level DP Mode

| Payload Component / Field | Exact Content in `record_level` DP Mode | Privatized / Public / Sanitized? | Privacy Leak Risk |
| :--- | :--- | :--- | :---: |
| `FitRes.parameters` (`ndarray` of UTF-8 bytes) | Serialized LightGBM model text from `refit_booster_leaves_dp_record_level` | **Privatized + Public** | **None (`PASS`)** |
| `FitRes.num_examples` (Flower integer field) | Hardcoded to `1` (`sanitized_num_examples = 1` at [`app_fl_client.py` line 195](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L195)) | **Sanitized constant (`1`)** | **None (`PASS`)** |
| `FitRes.metrics["client_id"]`, `bank_name`, `round_num` | Public client identifier and round index | **Public metadata** | **None (`PASS`)** |
| `FitRes.metrics["dp_enabled"]`, `dp_mode`, `dp_adjacency` | `"True"`, `"record_level"`, `"add_remove"` | **Public DP config** | **None (`PASS`)** |
| `FitRes.metrics["dp_noise_multiplier"]`, `dp_clip_grad`, `dp_clip_hess`, `dp_delta` | Public DP hyperparameters ($\sigma, C_g, C_h, \delta$) | **Public DP config** | **None (`PASS`)** |
| `FitRes.metrics["dp_num_trees"]`, `dp_total_leaves` | `4`, `60` (topology of incoming public global model) | **Public topology** | **None (`PASS`)** |
| `FitRes.metrics["dp_delta_2_g"]`, `dp_delta_2_h`, `dp_std_g`, `dp_std_h` | Sensitivity and Gaussian std computed solely from $C_g, C_h, \sigma, T$ | **Public math constants** | **None (`PASS`)** |
| `FitRes.metrics["dp_suppressed_private_metadata"]` | `True` | **Public flag** | **None (`PASS`)** |
| `FitRes.metrics["num_trees"]` | `4` (`updated_booster.num_trees()`) | **Public topology** | **None (`PASS`)** |
| `FitRes.metrics["payload_bytes"]` | Byte length of serialized `updated_booster` string | **Post-processing of privatized output** | **Negligible (`PASS`)** |
| Private fields (`total_train_samples`, `historical_samples`, `feedback_samples_raw`, `feedback_samples_upsampled`, `fraud_rate`, `scale_pos_weight`, `val_roc_auc`, `val_pr_auc`, `best_iteration`) | **Completely omitted** from `metrics_payload` ([`local_trainer.py` lines 703–712](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L703-L712)) and rejected by server validator `validate_dp_client_payload()` if present ([`strategy.py` lines 465–518](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L465-L518)) | **Suppressed & server-enforced** | **None (`PASS`)** |

### C.2 Inspection of LightGBM Model String Sections Across Multiple Rounds

In `refit_booster_leaves_dp_record_level()` ([`local_trainer.py` lines 308–333](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L308-L333)) and `assemble_lightgbm_Booster_from_trees()` ([`model_manager.py` lines 156–188](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py#L156-L188)):
1. **`leaf_value=`**: Replaced with privatized Newton leaf values $v_{t,\ell}^{\text{new}}$.
2. **`leaf_weight=`**: Replaced with post-processed non-negative noisy Hessians $\tilde{H}_{t,\ell} = \max(0, \hat{H}_{t,\ell})$.
3. **`leaf_count=`**: Replaced with all zeros (`0 0 ... 0`) across every leaf of every tree (`zeros_count = np.zeros(n_leaves, dtype=np.int64)`).
4. **Internal tree arrays (`split_feature`, `split_gain`, `threshold`, `internal_value`, `internal_weight`, `internal_count`, `left_child`, `right_child`, `decision_type`)**: Retained unchanged from the incoming public global model (`APP_B_v1`). Because local tree fitting (`lgb.train`) is never invoked in `record_level` DP mode, these internal node statistics never touch client data.
5. **Model Header, `tree_sizes=`, `feature_infos=`, and Footer (`parameters:` block)**:
   - **Multi-Round Audit**: In Round 1, the incoming model is `APP_B_v1`, whose header (`feature_infos`, `tree_sizes`) and footer (`[scale_pos_weight: 922.194]`, etc.) originate exclusively from the pre-federated baseline model. In Round $r > 1$, the incoming global model was constructed on the server by `aggregate_boosters_hybrid()` ([`strategy.py` lines 566–570](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L566-L570)), which copies `base_parsed["header_lines"]` and `base_parsed["footer_block"]` verbatim from the base model and calls `assemble_lightgbm_Booster_from_trees()`. When `lgb.Booster(model_str=assembled_str).model_to_string()` runs, LightGBM recomputes only `tree_sizes=` (the byte length of each already-privatized `Tree=t` text block).
   - **Conclusion**: Preserving the incoming model's header and footer across multiple rounds leaks **zero** unprivatized client information.

---

## 5. Part D — Privacy Threat Model & Scope

1. **What does $(\varepsilon, \delta)$ protect?**
   - In **`record_level` DP mode** (Add/Remove adjacency, $\delta = 10^{-6}$), $(\varepsilon, \delta)$ protects the **presence or absence of any single transaction record (`transaction_id`)** within a participating bank client's local dataset against an honest-but-curious central aggregation server, external eavesdroppers, and other federated bank clients observing all client-to-server updates and published global models across $R$ rounds.
2. **What does $(\varepsilon, \delta)$ NOT protect?**
   - **User/Account-Level Multi-Transaction Activity:** If a single customer or fraud ring initiates $m > 1$ distinct transactions (with distinct `transaction_id`s) within the same bank, record-level DP protects each transaction individually; group privacy for $m$ transactions of the same customer scales Rényi divergence by $m^2$ (sensitivity scales by $m$).
   - **Malicious Client Model Poisoning / Data Reconstruction of Public Baseline (`APP_B_v1`):** The initial 4-tree topology from `APP_B_v1` is treated as public domain knowledge prior to federated training.
3. **Disjoint Client Partitions vs. Cross-Client Record Overlap:**
   - **Current Simulation ([`bank_partitioner.py` lines 106–146](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/bank_partitioner.py#L106-L146)):** Each row of `train_sampled` is assigned to exactly one bank (`client_1`, `client_2`, or `client_3`) via `df.loc[client_indices[cid]]`. Because $D_1 \cap D_2 = \emptyset, D_1 \cap D_3 = \emptyset, D_2 \cap D_3 = \emptyset$, adding or removing one record $x^\star$ affects **only one** client $k^\star \in \{1, 2, 3\}$. By **parallel composition**, the joint release $\{(\hat{\mathbf{G}}_k, \hat{\mathbf{H}}_k)\}_{k=1}^K$ in round $r$ satisfies $(\alpha, \frac{\alpha}{2\sigma^2})$-RDP.
   - **Mathematical Scaling if a Record Appears in $k_{\text{overlap}} \le K$ Clients:** If the same transaction or entity record were replicated across $k_{\text{overlap}}$ clients in a cross-institution setting (e.g., both sending and receiving banks in the same federation), adding/removing that record would simultaneously alter 1 record in each of $k_{\text{overlap}}$ independent client mechanisms. By sequential composition of RDP across the $k_{\text{overlap}}$ affected clients:
     $$\rho_{\text{round}}^{\text{overlap}}(\alpha) = k_{\text{overlap}} \cdot \frac{\alpha}{2\sigma^2}$$
     Equivalently, to maintain the same per-round privacy guarantee under worst-case $k_{\text{overlap}}$-client duplication, the per-client noise multiplier must be scaled to $\sigma_{\text{adjusted}} = \sigma \sqrt{k_{\text{overlap}}}$.

---

## 6. Part E — Benchmark Reproducibility & Telemetry Verification

**Code & Log Inspected:** [`app_fl/simulation/run_dp_benchmark.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/run_dp_benchmark.py) and [`app_fl/logs/dp_benchmark.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/logs/dp_benchmark.json)

1. **Identical Baseline Starting Model (`PASS`):** Every configuration in `run_dp_benchmark.py` ([`line 187`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/run_dp_benchmark.py#L187)) initializes a fresh isolated registry seeded from `APP_B_v1` (`models/app/APP_B_v1/lgbm_Wait.txt`).
2. **Intended Noise Multipliers & Round Counts (`PASS`):** Confirmed in `dp_benchmark.json` across all 6 configurations (`non_private_no_pruning`, `non_private_combined_pruning`, `dp_record_high_privacy` $\sigma=5.0$, `dp_record_moderate_privacy` $\sigma=2.5$, `dp_record_relaxed_privacy` $\sigma=1.5$, and `dp_client_level_experimental` $\sigma_{\text{client}}=1.5$), each running exactly 5 rounds.
3. **Disjoint Evaluation Splits & Gate Calibration (`PASS`):**
   - `df_tune_val`: 93,026 rows (used only for tree pruning in non-private / client-level modes).
   - `df_gate_val`: 22,739 rows (used exclusively inside `validate_candidate_global_model` at [`strategy.py` line 950](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L950) to calibrate the 0.1% FPR threshold).
   - `df_global_test`: 80,826 rows (used for comparative benchmark reporting in `run_dp_benchmark.py`; never used for threshold calibration or gate acceptance).
4. **Cross-Check of `docs/APP_FL_DP_PRIVACY_UTILITY_BENCHMARK.md` vs. `app_fl/logs/dp_benchmark.json` (`PASS`):**
   Every numerical metric in the markdown benchmark report matches `dp_benchmark.json` exactly:

| Configuration | JSON `cumulative_epsilon` (Analytical) | JSON `cumulative_epsilon_classical` | JSON R5 Test ROC-AUC | JSON R5 Test PR-AUC | JSON R5 Test Recall @ Gate Thr | JSON R5 Test FPR | Markdown Report Match? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `APP_B_v1` (Baseline) | N/A | N/A | `0.971880` | `0.415091` | `0.409091` | `0.001486` | **Exact Match** |
| `non_private_no_pruning` | N/A | N/A | `0.977611` | `0.464899` | `0.409091` | `0.001275` | **Exact Match** |
| `non_private_combined_pruning` | N/A | N/A | `0.977542` | `0.462898` | `0.431818` | `0.001313` | **Exact Match** |
| `dp_record_high_privacy` ($\sigma=5.0$) | `1.916193` ($\alpha^\star=6.8$) | `2.246630` | `0.971861` | `0.416779` | `0.420455` | `0.001436` | **Exact Match** |
| `dp_record_moderate_privacy` ($\sigma=2.5$) | `4.161912` ($\alpha^\star=4.0$) | `4.692938` | `0.971843` | `0.417014` | `0.420455` | `0.001424` | **Exact Match** |
| `dp_record_relaxed_privacy` ($\sigma=1.5$) | `7.532306` ($\alpha^\star=2.8$) | `8.264661` | `0.971783` | `0.416288` | `0.409091` | `0.001412` | **Exact Match** |
| `dp_client_level_experimental` ($\sigma=1.5$) | `7.532306` ($\alpha^\star=2.8$) | `8.264661` | `0.971880` | `0.415091` | `0.409091` | `0.001486` | **Exact Match** |

---

## 7. Summary Table of Findings & Classifications

| ID | Audit Area | Classification | Detailed Finding & Exact Code Reference |
| :---: | :--- | :---: | :--- |
| **F-01** | Per-Record Gradient & Hessian Clipping | **`PASS`** | [`local_trainer.py` L186–194](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L186-L194): Uses frozen incoming global margins $z_i^{(0)}$, public weight $w_{\text{pub}}=1.0$, and strict per-record clipping $\bar{g}_i \in [-C_g, C_g]$, $\bar{h}_i \in [0, C_h]$. |
| **F-02** | Single-Leaf Assignment & Record Deduplication | **`PASS`** | [`local_trainer.py` L175–183, L209–216, L538–559](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L175-L183): `pred_leaf=True` assigns 1 leaf per tree; `record_level` DP forces `effective_upsample = 1` and deduplicates by `transaction_id`. |
| **F-03** | Add/Remove Sensitivity & Gaussian Calibration | **`PASS`** | [`local_trainer.py` L151–155, L288–295](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L151-L155): $\Delta_2(\mathbf{G}) = C_g\sqrt{T}$, $\Delta_2(\mathbf{H}) = C_h\sqrt{T}$, $\sigma_G = \sigma_H = \sigma\sqrt{2}$, $\text{std}_G = \sigma\sqrt{2T}C_g$, $\text{std}_H = \sigma\sqrt{2T}C_h$. |
| **F-04** | Replacement Adjacency Sensitivity Scaling vs. Design Doc | **`PASS WITH LIMITATIONS`** | [`local_trainer.py` L153](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L153) and [`dp_accountant.py` L229](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L229) apply `sens_scale = 2.0` to both $\mathbf{G}$ and $\mathbf{H}$ ($\rho_{\text{round}}^{\text{rep}}(\alpha) = \frac{2\alpha}{\sigma^2}$), whereas the design doc wrote $\Delta_2^{\text{rep}}(\mathbf{H}) = C_h\sqrt{T}$ ($\frac{5\alpha}{4\sigma^2}$). Because different-leaf Hessian replacement has sensitivity $\sqrt{2}C_h\sqrt{T} > C_h\sqrt{T}$, the code's $2C_h\sqrt{T}$ is a mathematically valid, conservative upper bound. |
| **F-05** | RDP Composition & $(\varepsilon, \delta)$ Conversion | **`PASS`** | [`dp_accountant.py` L68–143](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L68-L143): Exact Mironov (2017) RDP composition and Balle et al. (2020) analytical conversion over 135 orders $\alpha \in [1.05, 512.0]$. (Note: prose in `APP_FL_DIFFERENTIAL_PRIVACY_REPORT.md` says "91 orders", whereas the code uses 135 orders.) |
| **F-06** | Pre-Commit Privacy Accounting Lifecycle | **`PASS`** | [`strategy.py` L840–848](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L840-L848) & [`dp_accountant.py` L359–471](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/dp_accountant.py#L359-L471): Budget is checked, incremented, and atomically saved to disk in `configure_fit()` *before* `FitIns` is sent to clients. Gate rejections never roll back spent privacy budget. |
| **F-07** | Communication Payload & LightGBM String Sanitization | **`PASS`** | [`app_fl_client.py` L195–218](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L195-L218), [`local_trainer.py` L308–333](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L308-L333), [`strategy.py` L465–518](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L465-L518): `leaf_count=0`, `FitRes.num_examples=1`, private metrics stripped, residual trees disabled, and server-side `validate_dp_client_payload()` enforces all invariants before aggregation. |
| **F-08** | Benchmark Reproducibility & Deterministic Seeding Option | **`PASS WITH LIMITATIONS`** | [`run_dp_benchmark.py` L175](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/run_dp_benchmark.py#L175) passes a deterministic `dp_random_seed` for reproducible benchmark tests, while [`config.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/common/config.py) leaves `dp_random_seed` unset (`None`, OS CSPRNG entropy) by default. Production runs must never set a static `dp_random_seed`. Also, prose in `APP_FL_DP_PRIVACY_UTILITY_BENCHMARK.md` refers to 97 leaves in `APP_B_v1`, whereas `APP_B_v1` has 60 leaves across 4 trees (`dp_benchmark.json` correctly logs `dp_total_leaves: 60`). |
| **F-09** | Protected Production Artifacts Integrity | **`PASS`** | All 20 protected artifacts (`APP_B_v1`, `APP_FL_v1`–`v10`, `models/app/registry_index.json`, and `app_fl/sites_data/*/feedback.db`) remain untouched and bit-for-bit identical. |

---

## 8. Recommended Corrective Actions (Optional Hygiene Items)

None of the findings invalidate the $(\varepsilon, \delta)$-DP guarantee or block Phase 3. If desired in a future documentation/maintenance pass, the following minor hygiene updates can be made:
1. **Documentation Sync:** Update the prose in `docs/APP_FL_DIFFERENTIAL_PRIVACY_REPORT.md` and `docs/APP_FL_DP_PRIVACY_UTILITY_BENCHMARK.md` to reflect the exact code constants: `135` Rényi orders in `DEFAULT_RDP_ORDERS` (instead of 91), `60` total leaves in `APP_B_v1` (instead of 97), and note that Replacement adjacency in code uses `sens_scale = 2.0` for both $\mathbf{G}$ and $\mathbf{H}$ ($\rho_{\text{round}}^{\text{rep}}(\alpha) = \frac{2\alpha}{\sigma^2}$, or tighter $\Delta_2^{\text{rep}}(\mathbf{H}) = \sqrt{2}C_h\sqrt{T}$ gives $\frac{3\alpha}{2\sigma^2}$).
2. **Production CSPRNG Enforcement:** In `LocalLightGBMTrainer.train_local_round`, consider logging a `WARNING` whenever `dp_random_seed is not None` so operators are alerted that deterministic seeding is active (intended only for unit tests/benchmarks).

---

## 9. Final Six-Question Audit Verdict

1. **Is the Record-Level DP math valid as implemented?**  
   **Yes (`PASS`).** Per-record clipping $\bar{g}_i \in [-C_g, C_g]$ and $\bar{h}_i \in [0, C_h]$ at frozen public margins $z_i^{(0)}$ with $w_{\text{pub}}=1.0$, deduplicated `transaction_id`s (`effective_upsample=1`), exact single-leaf-per-tree assignment, $\ell_2$ sensitivities $\Delta_2(\mathbf{G}) = C_g\sqrt{T}$ and $\Delta_2(\mathbf{H}) = C_h\sqrt{T}$, Gaussian calibration $\sigma_G = \sigma_H = \sigma\sqrt{2}$, post-processing of leaf weights/values, and RDP accounting are all mathematically sound and verified line-by-line.

2. **Is the RDP accountant implementation valid?**  
   **Yes (`PASS`).** Both Mironov (2017) classical conversion and Balle et al. (2020) analytical conversion are accurately implemented over a 135-order grid, and `precommit_round()` atomically commits and persists privacy expenditure to disk inside `configure_fit()` *before* clients access private data.

3. **Are client-to-server payloads fully sanitized in Record-Level DP mode?**  
   **Yes (`PASS`).** Residual trees are disabled, `leaf_count` is zeroed across all leaves, `leaf_weight` and `leaf_value` contain only post-processed noisy quantities, `FitRes.num_examples` is hardcoded to `1`, private metrics (`total_train_samples`, `fraud_rate`, `scale_pos_weight`, local AUCs) are omitted, and the server enforces these invariants via `validate_dp_client_payload()`.

4. **Are the reported epsilon and utility values reproducible from the raw logs?**  
   **Yes (`PASS`).** Every $\varepsilon$ value (`1.916193`, `4.161912`, `7.532306` analytical; `2.246630`, `4.692938`, `8.264661` classical) and every ROC-AUC, PR-AUC, Recall, Precision, F1, and FPR figure in `docs/APP_FL_DP_PRIVACY_UTILITY_BENCHMARK.md` matches [`app_fl/logs/dp_benchmark.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/logs/dp_benchmark.json) to the last decimal place.

5. **Were all protected files and artifacts preserved untouched?**  
   **Yes (`PASS`).** Zero source code files, configurations, model artifacts (`APP_B_v1`, `APP_FL_v1`–`v10`), `models/app/registry_index.json`, feedback databases, or accountant state files were modified.

6. **Is Phase 2 approved to close and proceed to Phase 3?**  
   **Yes (`PASS WITH LIMITATIONS` — Approved to close Phase 2 and proceed to Phase 3).**
