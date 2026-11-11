# SAFARI APP Federated Learning — Phase 2E: Isolated Privacy–Utility Benchmark Report

**Document ID:** `APP_FL_DP_PRIVACY_UTILITY_BENCHMARK`  
**Phase:** Phase 2E (Isolated Privacy–Utility Benchmark)  
**Benchmark Script:** [`app_fl/simulation/run_dp_benchmark.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/simulation/run_dp_benchmark.py)  
**Raw Telemetry Artifact:** [`app_fl/logs/dp_benchmark.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/logs/dp_benchmark.json)  
**Execution Timestamp (UTC):** `2026-11-03T16:00:11Z`

---

## 1. Experimental Setup & Mandatory Methodological Disclosures

### 1.1 Strict Workspace Isolation
All six 5-round federated benchmark configurations were executed inside ephemeral temporary directories (`tempfile.mkdtemp(prefix="safari_dp_bench_")`) initialized with a read-only copy of the baseline prior `APP_B_v1` and isolated SQLite feedback databases. All temporary workspaces were cleaned up upon completion, leaving the production registry (`models/app/registry_index.json`), `APP_B_v1`, `APP_FL_v1` through `APP_FL_v10`, and `app_fl/logs/tree_pruning_benchmark.json` 100% untouched.

### 1.2 Mandatory Disclosure 1: Conditional Scope on Baseline Prior (`APP_B_v1`)
> [!IMPORTANT]
> **Baseline Prior Scope (`APP_B_v1`)**: Every benchmark run initializes from `APP_B_v1` (4 trees, 18,666 bytes), which was trained centrally on historical transactions ($\text{step} \le 500$). All $(\varepsilon, \delta)$ Differential Privacy guarantees reported in this benchmark are **conditional on the fixed prior `APP_B_v1`** and protect client records accessed during the federated learning rounds ($500 < \text{step} \le 650$ and investigator feedback). They do not retroactively protect the historical records used to train `APP_B_v1`.

### 1.3 Mandatory Disclosure 2: Exploratory Comparative Status of `df_global_test`
> [!NOTE]
> **Exploratory Comparative Test Split (`df_global_test`)**: Because `df_global_test` ($\text{step} > 650$, 80,826 rows, 1,028 positives) was previously evaluated across multiple pruning strategies in Phase 1, it is classified and reported throughout this document strictly as an **exploratory comparative benchmark split** rather than an untouched final holdout. All server-side hyperparameter tuning ($\beta_{\text{shared}}, \alpha_{\text{res}}$) used `df_tune_val` ($550 < \text{step} \le 600$, 93,026 rows, 559 positives), and all multi-stage validation gate checks and threshold calibrations used `df_gate_val` ($600 < \text{step} \le 650$, 22,739 rows, 579 positives).

### 1.4 Dual Threshold Reporting Protocol (Phase 1.1 Alignment)
To ensure transparent comparison across models with different logit scales, every model is evaluated under two operating threshold protocols at the strict $0.1\%$ False Positive Rate (`FPR`) target:
1. **Gate-Calibrated Threshold (`Calibrated @ 0.1% FPR`)**: For each candidate model, the operating threshold $\tau_{\text{cal}}$ is calibrated exclusively on `df_gate_val` to maximize recall subject to $\text{FPR}_{\text{gate}} \le 0.1\%$, and that exact threshold $\tau_{\text{cal}}$ is then applied without modification to `df_global_test`.
2. **Fixed Baseline Threshold (`Fixed @ τ = 0.998786`)**: Every model is evaluated at the fixed baseline threshold $\tau_0 = 0.998786$ (calibrated on `APP_B_v1`). Note that because DP leaf refitting uses unit positive weight ($w_{\text{pos}}^{\text{DP}} = 1.0$) rather than the unclipped baseline `scale_pos_weight = 922.194`, DP leaf updates slightly shift raw margins downward ($\tau_{\text{cal}} \approx 0.99864$ vs. $\tau_0 = 0.998786$), making Gate-Calibrated evaluation essential for fair operating-point comparison.

---

## 2. Primary Benchmark Comparison: Non-DP vs. Record-Level DP (Round 5 Final Active Models)

### 2.1 Gate Validation Split (`df_gate_val`: 22,739 rows, 579 positives)

| Configuration | DP Mode & Adjacency | Noise $\sigma$ ($\sigma_G, \sigma_H$) | Cumul. $\varepsilon$ (Balle / Mironov) at $\delta=10^{-5}$ | Rounds Accepted | Trees / Size (Bytes) | Latency (ms / 1k rows) | ROC-AUC | PR-AUC | Calibrated Recall @ 0.1% FPR | Calibrated Precision | Calibrated F1 | Calibrated Actual FPR | Fixed ($\tau_0$) Recall | Fixed ($\tau_0$) Precision | Fixed ($\tau_0$) Actual FPR |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`APP_B_v1` (Baseline Prior)** | None (Central Prior) | — | — | 0 | 4 / 18,666 B | 3.639 ms | 0.997880 | 0.959059 | 93.26% | 96.60% | 0.9490 | 0.0857% | 93.26% | 96.60% | 0.0857% |
| **`non_dp_fixed_topology`** | Off (`none`) | — | $0.0$ | 5 / 5 | 4 / 18,415 B | 3.419 ms | 0.998250 | **0.960331** | 95.68% | 96.18% | 0.9593 | 0.0993% | 75.82% | 96.91% | 0.0632% |
| **`non_dp_hybrid_pruned`** | Off (`none`) | — | $0.0$ | 5 / 5 | 30 / 64,430 B | 9.910 ms | **0.998254** | 0.956240 | **99.48%** | 96.48% | **0.9796** | 0.0948% | **94.30%** | **98.73%** | **0.0316%** |
| **`record_dp_sigma_5_0` (High Privacy)** | Record Add/Remove | $5.0$ ($7.071, 7.071$) | **$1.9162$** / $2.2466$ | 5 / 5 | 4 / 17,925 B | 9.922 ms | 0.998011 | 0.958328 | 93.26% | **96.60%** | 0.9490 | 0.0857% | 75.82% | 96.91% | 0.0632% |
| **`record_dp_sigma_2_5` (Moderate Privacy)** | Record Add/Remove | $2.5$ ($3.536, 3.536$) | **$4.1619$** / $4.6929$ | 5 / 5 | 4 / 17,947 B | 10.056 ms | 0.998011 | 0.958915 | 93.26% | **96.60%** | 0.9490 | 0.0857% | 75.82% | 96.91% | 0.0632% |
| **`record_dp_sigma_1_5` (Higher Utility)** | Record Add/Remove | $1.5$ ($2.121, 2.121$) | **$7.5323$** / $8.2647$ | 5 / 5 | 4 / 17,965 B | 11.016 ms | 0.998011 | 0.958915 | 93.26% | **96.60%** | 0.9490 | 0.0857% | 75.82% | 96.91% | 0.0632% |

---

### 2.2 Exploratory Comparative Test Split (`df_global_test`: 80,826 rows, 1,028 positives)

| Configuration | DP Mode & Adjacency | Noise $\sigma$ | Cumul. $\varepsilon$ ($\delta=10^{-5}$) | Trees / Size (Bytes) | Latency (ms / 1k rows) | ROC-AUC | PR-AUC | Calibrated Recall @ $\tau_{\text{cal}}$ | Calibrated Precision | Calibrated F1 | Calibrated Test FPR | Fixed ($\tau_0$) Recall | Fixed ($\tau_0$) Precision | Fixed ($\tau_0$) Test FPR |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`APP_B_v1` (Baseline Prior)** | None (Central Prior) | — | — | 4 / 18,666 B | 3.511 ms | 0.996663 | **0.856680** | 93.00% | **91.13%** | 0.9206 | 0.1165% | **93.00%** | 91.13% | 0.1165% |
| **`non_dp_fixed_topology`** | Off (`none`) | — | $0.0$ | 4 / 18,415 B | 4.063 ms | 0.997527 | 0.856626 | 94.46% | 90.16% | 0.9226 | 0.1328% | 77.72% | 91.52% | 0.0927% |
| **`non_dp_hybrid_pruned`** | Off (`none`) | — | $0.0$ | 30 / 64,430 B | 11.911 ms | **0.997530** | 0.837921 | **99.42%** | 89.89% | **0.9441** | 0.1441% | 92.70% | **93.71%** | **0.0802%** |
| **`record_dp_sigma_5_0` (High Privacy)** | Record Add/Remove | $5.0$ | **$1.9162$** | 4 / 17,925 B | 12.853 ms | **0.996700** | 0.855556 | 93.00% | **91.13%** | 0.9206 | 0.1165% | 77.72% | 91.52% | 0.0927% |
| **`record_dp_sigma_2_5` (Moderate Privacy)** | Record Add/Remove | $2.5$ | **$4.1619$** | 4 / 17,947 B | 11.058 ms | **0.996700** | 0.856411 | 93.00% | **91.13%** | 0.9206 | 0.1165% | 77.72% | 91.52% | 0.0927% |
| **`record_dp_sigma_1_5` (Higher Utility)** | Record Add/Remove | $1.5$ | **$7.5323$** | 4 / 17,965 B | 10.498 ms | 0.996698 | 0.856411 | 93.00% | **91.13%** | 0.9206 | 0.1165% | 77.72% | 91.52% | 0.0927% |

---

## 3. Round-by-Round Progression Across All Record-Level DP & Non-DP Configurations

### 3.1 Record-Level DP — High Privacy (`record_dp_sigma_5_0`, $\sigma = 5.0, C_g = 1.0, C_h = 0.25$)
- **Per-Round Sensitivity & Noise**: $\Delta_2(\mathbf{G}) = 2.0$, $\Delta_2(\mathbf{H}) = 0.5$, $\sigma_G = 7.071068$, $\sigma_H = 7.071068$, single-round $\varepsilon = 0.794522$ ($\delta = 10^{-5}$).

| Round | Candidate Version | Accepted | Cumul. $\varepsilon$ (Add/Remove) | Cumul. $\varepsilon$ (Mironov) | Cumul. $\varepsilon$ (Replacement) | Optimal $\alpha^\star$ | Gate ROC-AUC | Gate PR-AUC | Gate Cal. Recall | Test ROC-AUC | Test PR-AUC | Test Cal. Recall | Comm. Bytes |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `APP_DP_RECORD_DP_SIGMA_5_0_v1` | Yes | $0.7945$ | $0.9797$ | $1.6937$ | $22.0$ | 0.997923 | 0.959133 | 93.26% | 0.996865 | 0.856611 | 93.00% | 52,183 B |
| **2** | `APP_DP_RECORD_DP_SIGMA_5_0_v2` | Yes | $1.1582$ | $1.3972$ | $2.4843$ | $16.0$ | 0.997919 | 0.959133 | 93.26% | 0.996861 | 0.856611 | 93.00% | 51,868 B |
| **3** | `APP_DP_RECORD_DP_SIGMA_5_0_v3` | Yes | $1.4456$ | $1.7224$ | $3.1167$ | $13.0$ | 0.997921 | 0.959135 | 93.26% | 0.996862 | 0.856611 | 93.00% | 51,986 B |
| **4** | `APP_DP_RECORD_DP_SIGMA_5_0_v4` | Yes | $1.6937$ | $1.9994$ | $3.6659$ | $12.0$ | 0.997921 | 0.959135 | 93.26% | 0.996652 | 0.856606 | 93.00% | 52,210 B |
| **5** | `APP_DP_RECORD_DP_SIGMA_5_0_v5` | Yes | **$1.9162$** | **$2.2466$** | **$4.1619$** | $11.0$ | **0.998011** | 0.958328 | **93.26%** | **0.996700** | 0.855556 | **93.00%** | 52,077 B |

### 3.2 Record-Level DP — Moderate Privacy (`record_dp_sigma_2_5`, $\sigma = 2.5, C_g = 1.0, C_h = 0.25$)
- **Per-Round Sensitivity & Noise**: $\Delta_2(\mathbf{G}) = 2.0$, $\Delta_2(\mathbf{H}) = 0.5$, $\sigma_G = 3.535534$, $\sigma_H = 3.535534$, single-round $\varepsilon = 1.693718$ ($\delta = 10^{-5}$).

| Round | Candidate Version | Accepted | Cumul. $\varepsilon$ (Add/Remove) | Cumul. $\varepsilon$ (Mironov) | Cumul. $\varepsilon$ (Replacement) | Optimal $\alpha^\star$ | Gate ROC-AUC | Gate PR-AUC | Gate Cal. Recall | Test ROC-AUC | Test PR-AUC | Test Cal. Recall | Comm. Bytes |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `APP_DP_RECORD_DP_SIGMA_2_5_v1` | Yes | $1.6937$ | $1.9994$ | $3.6659$ | $12.0$ | 0.997922 | 0.959090 | 93.26% | 0.996865 | 0.856694 | 93.00% | 52,340 B |
| **2** | `APP_DP_RECORD_DP_SIGMA_2_5_v2` | Yes | $2.4843$ | $2.8745$ | $5.4527$ | $8.75$ | 0.997919 | 0.959133 | 93.26% | 0.996861 | 0.856611 | 93.00% | 51,982 B |
| **3** | `APP_DP_RECORD_DP_SIGMA_2_5_v3` | Yes | $3.1167$ | $3.5647$ | $6.9090$ | $7.25$ | 0.997921 | 0.959135 | 93.26% | 0.996862 | 0.856611 | 93.00% | 52,082 B |
| **4** | `APP_DP_RECORD_DP_SIGMA_2_5_v4` | Yes | $3.6659$ | $4.1588$ | $8.1957$ | $6.5$ | 0.997921 | 0.958805 | 93.26% | 0.996652 | 0.856377 | 93.00% | 52,353 B |
| **5** | `APP_DP_RECORD_DP_SIGMA_2_5_v5` | Yes | **$4.1619$** | **$4.6929$** | **$9.3676$** | $6.0$ | **0.998011** | **0.958915** | **93.26%** | **0.996700** | **0.856411** | **93.00%** | 52,150 B |

### 3.3 Record-Level DP — Higher Utility (`record_dp_sigma_1_5`, $\sigma = 1.5, C_g = 1.0, C_h = 0.25$)
- **Per-Round Sensitivity & Noise**: $\Delta_2(\mathbf{G}) = 2.0$, $\Delta_2(\mathbf{H}) = 0.5$, $\sigma_G = 2.121320$, $\sigma_H = 2.121320$, single-round $\varepsilon = 2.984800$ ($\delta = 10^{-5}$).

| Round | Candidate Version | Accepted | Cumul. $\varepsilon$ (Add/Remove) | Cumul. $\varepsilon$ (Mironov) | Cumul. $\varepsilon$ (Replacement) | Optimal $\alpha^\star$ | Gate ROC-AUC | Gate PR-AUC | Gate Cal. Recall | Test ROC-AUC | Test PR-AUC | Test Cal. Recall | Comm. Bytes |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `APP_DP_RECORD_DP_SIGMA_1_5_v1` | Yes | $2.9848$ | $3.4213$ | $6.6067$ | $7.5$ | 0.997922 | 0.959090 | 93.26% | 0.996861 | 0.856694 | 93.00% | 52,471 B |
| **2** | `APP_DP_RECORD_DP_SIGMA_1_5_v2` | Yes | $4.4200$ | $4.9693$ | $9.9898$ | $5.75$ | 0.997919 | 0.959133 | 93.26% | 0.996861 | 0.856611 | 93.00% | 52,173 B |
| **3** | `APP_DP_RECORD_DP_SIGMA_1_5_v3` | Yes | $5.5849$ | $6.2089$ | $12.8017$ | $4.75$ | 0.997921 | 0.959135 | 93.26% | 0.996862 | 0.856611 | 93.00% | 52,188 B |
| **4** | `APP_DP_RECORD_DP_SIGMA_1_5_v4` | Yes | $6.6067$ | $7.2894$ | $15.3266$ | $4.25$ | 0.997921 | 0.958805 | 93.26% | 0.996652 | 0.856377 | 93.00% | 52,457 B |
| **5** | `APP_DP_RECORD_DP_SIGMA_1_5_v5` | Yes | **$7.5323$** | **$8.2647$** | **$17.6647$** | $4.0$ | **0.998011** | **0.958915** | **93.26%** | **0.996698** | **0.856411** | **93.00%** | 52,253 B |

---

## 4. Separate Reporting: Optional Client-Level DP Mode (`client_dp_sigma_1_5`)

> [!WARNING]
> **Strictly Separate Adjacency Definition**: The table below reports **Client-Level DP** (`dp_mode="client_level"`, `adjacency_model="client_level_add_remove"`), where adjacency is defined as adding or removing an entire bank client's model update vector ($\|\Delta\mathbf{v}_k\|_2 \le C_{\text{client}} = 0.5$, single-release Gaussian noise $\sigma = 1.5$, uniform Hessian weight $1.0$). These $(\varepsilon, \delta)$ numbers measure **bank-level participation privacy** and must never be conflated with the **record-level transaction privacy** reported in Sections 2 and 3.

| Round | Candidate Version | Accepted | Client-Level Cumul. $\varepsilon$ ($\delta=10^{-5}$) | Optimal $\alpha^\star$ | Gate ROC-AUC | Gate PR-AUC | Gate Cal. Recall (@ 0.1% FPR) | Gate Cal. Precision | Gate Cal. Actual FPR | Test ROC-AUC | Test PR-AUC | Test Cal. Recall | Test Cal. Actual FPR |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `APP_DP_CLIENT_DP_SIGMA_1_5_v1` | Yes | $2.9848$ | $7.5$ | 0.997760 | 0.958725 | 93.26% | 96.60% | 0.0857% | 0.996799 | 0.855745 | 93.00% | 0.1165% |
| **2** | `APP_DP_CLIENT_DP_SIGMA_1_5_v2` | Yes | $4.4200$ | $5.75$ | 0.997335 | 0.957916 | 93.96% | 96.45% | 0.0903% | 0.997658 | 0.854380 | 93.39% | 0.1203% |
| **3** | `APP_DP_CLIENT_DP_SIGMA_1_5_v3` | Yes | $5.5849$ | $4.75$ | 0.998843 | 0.957854 | 93.96% | 96.45% | 0.0903% | 0.997932 | 0.854872 | 93.39% | 0.1203% |
| **4** | `APP_DP_CLIENT_DP_SIGMA_1_5_v4` | Yes | $6.6067$ | $4.25$ | 0.998855 | 0.957929 | 93.96% | 96.45% | 0.0903% | 0.997811 | 0.854441 | 93.39% | 0.1203% |
| **5** | `APP_DP_CLIENT_DP_SIGMA_1_5_v5` | Yes | **$7.5323$** | $4.0$ | **0.999108** | **0.958315** | **95.68%** | **96.18%** | **0.0993%** | **0.997954** | **0.856009** | **94.46%** | **0.1328%** |

---

## 5. Analysis of Privacy–Utility Trade-offs

1. **Why Record-Level DP Preserves High Ranking Utility (`ROC-AUC = 0.998011` on Gate, `0.996700` on Exploratory Test)**:
   - Because each bank client aggregates bounded gradients and Hessians over $43,220$ to $69,583$ transactions into only $L_{\text{total}} = 97$ leaf coordinates across $T = 4$ trees, the true leaf Hessian sums $H_{k,t,\ell}$ in populated leaves are on the order of $10^2$ to $10^3$, whereas the per-coordinate Gaussian noise standard deviation is $\sigma\sqrt{2}\Delta_2(\mathbf{G}) \in [4.24, 14.14]$ and $\sigma\sqrt{2}\Delta_2(\mathbf{H}) \in [1.06, 3.54]$.
   - Consequently, even at **High Privacy ($\sigma = 5.0$, 5-round cumulative $\varepsilon = 1.9162$ at $\delta = 10^{-5}$)**, the signal-to-noise ratio in the populated leaves remains high enough to improve Gate `ROC-AUC` from `0.997880` (`APP_B_v1`) to `0.998011` and Exploratory Test `ROC-AUC` from `0.996663` to `0.996700`, while maintaining exact `93.26%` Gate Recall (`93.00%` Test Recall) at the calibrated $0.1\%$ FPR operating point.
2. **Recommended Default DP Operating Point (`FL_DP_NOISE_MULTIPLIER = 2.5`)**:
   - At $\sigma = 2.5$ (`record_dp_sigma_2_5`), 5 rounds of federated leaf refitting consume $\varepsilon = 4.1619$ ($\delta = 10^{-5}$, well within the default `FL_DP_MAX_EPSILON = 8.0` budget), achieve `100%` validation gate acceptance across all 5 rounds, and preserve `0.958915` Gate `PR-AUC` (`0.856411` Test `PR-AUC`, within $0.00027$ of the non-private fixed-topology benchmark).
3. **Structural Cost of Strict Record-Level DP (`4 Trees` vs. `30 Trees`)**:
   - Comparing `non_dp_hybrid_pruned` (30 trees, `99.48%` Gate Recall) against `non_dp_fixed_topology` (4 trees, `95.68%` Gate Recall) and `record_dp_sigma_2_5` (4 trees, `93.26%` Gate Recall) demonstrates that the primary utility cost in strict record-level DP stems from **disabling data-dependent residual tree structure learning** (`local_trees_per_round = 0`) and **replacing the unclipped local `scale_pos_weight` (`~922`) with bounded unit-weighted gradients (`C_g = 1.0`)**, rather than from the Gaussian perturbation itself.

---

## 6. Protected Artifact Integrity Verification (Pre- vs. Post-Implementation SHA-256)

All 20 protected project files were hashed via `Get-FileHash -Algorithm SHA256` before Phase 2C implementation and re-verified after completing Phase 2E benchmarking:

| Protected File Path | Pre-Implementation SHA-256 | Post-Implementation SHA-256 | Status |
| :--- | :--- | :--- | :---: |
| `models/app/registry_index.json` | `C921F11F163CEBD5D87D9D2660A97706D79874A98F6B65392341DFF768C89986` | `C921F11F163CEBD5D87D9D2660A97706D79874A98F6B65392341DFF768C89986` | **IDENTICAL** |
| `models/app/baseline/APP_B_v1/model.txt` | `7C822B8ABEB4DB717CD49698E71C0FDF1F7D48CABD28F3868448CDBD8053AA07` | `7C822B8ABEB4DB717CD49698E71C0FDF1F7D48CABD28F3868448CDBD8053AA07` | **IDENTICAL** |
| `models/app/baseline/APP_B_v1/model.pkl` | `9A514ADACD2584C439118734BEEBE2F8B36E20C2A3A5B938B70BB3153E2C3CDE` | `9A514ADACD2584C439118734BEEBE2F8B36E20C2A3A5B938B70BB3153E2C3CDE` | **IDENTICAL** |
| `models/app/baseline/APP_B_v1/metadata.json` | `45A6055FEF38532D35BA87B69BD98A89DCDB665E4C7E08DDF35C9710BC594470` | `45A6055FEF38532D35BA87B69BD98A89DCDB665E4C7E08DDF35C9710BC594470` | **IDENTICAL** |
| `app_fl/sites_data/client_1/feedback.db` | `0D9F8C34B6CC7881C38BA7F8CB3C358C62B9AC0268B46E060875119C528B301C` | `0D9F8C34B6CC7881C38BA7F8CB3C358C62B9AC0268B46E060875119C528B301C` | **IDENTICAL** |
| `app_fl/sites_data/client_2/feedback.db` | `01D0460166B2064F26209B1CDB703D84C35C3B2A3054BC12713A45298B698547` | `01D0460166B2064F26209B1CDB703D84C35C3B2A3054BC12713A45298B698547` | **IDENTICAL** |
| `app_fl/sites_data/client_3/feedback.db` | `A55E7443EA85B158E84FAD587D0497F1E7473078AACFE3BDE84CEE0C3A59A7A3` | `A55E7443EA85B158E84FAD587D0497F1E7473078AACFE3BDE84CEE0C3A59A7A3` | **IDENTICAL** |
| `app_fl/logs/tree_pruning_benchmark.json` | `79D3B5A9A5626DEFFE01EA6EA7ADE0B4BC990604FFB342F1F7C0D61504EA44F5` | `79D3B5A9A5626DEFFE01EA6EA7ADE0B4BC990604FFB342F1F7C0D61504EA44F5` | **IDENTICAL** |
| `dataset_paysim/processed/model_ablated.txt` | `7C822B8ABEB4DB717CD49698E71C0FDF1F7D48CABD28F3868448CDBD8053AA07` | `7C822B8ABEB4DB717CD49698E71C0FDF1F7D48CABD28F3868448CDBD8053AA07` | **IDENTICAL** |
| `dataset_paysim/processed/model_ablated.pkl` | `9A514ADACD2584C439118734BEEBE2F8B36E20C2A3A5B938B70BB3153E2C3CDE` | `9A514ADACD2584C439118734BEEBE2F8B36E20C2A3A5B938B70BB3153E2C3CDE` | **IDENTICAL** |
| `models/app/federated/APP_FL_v1/model.txt` .. `APP_FL_v10/model.txt` | All 10 SHA-256 hashes recorded pre-implementation | All 10 SHA-256 hashes match bit-for-bit | **IDENTICAL** |
