# SAFARI APP Fraud Detection — Controlled Multi-Round Federated Learning Experiment Results

**Project:** BOI Hackathon — SAFARI Platform  
**Subsystem:** APP (Authorized Push Payment) Federated Learning (`FedGBDT-Hybrid`)  
**Log Artifact:** [`app_fl/logs/experiment_10rounds.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/logs/experiment_10rounds.json)

---

## 1. Experimental Setup & Chronological Split Hygiene

All experiments were executed deterministically on the 353,270-row APP fraud dataset (`sentinel_v2_clean.parquet`) partitioned chronologically and across 3 non-IID institutional bank branches:

| Split Name | Temporal Window | Rows | Positives (`is_fraud = 1`) | Negatives (`is_fraud = 0`) | Fraud Rate | Role in Pipeline |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Client 1 Local Train** | `step <= 550` | `43,220` | `1,294` | `41,926` | `2.994%` | Retail / Younger demographic (`mean_age = 37.01`); augmented with 121 confirmed analyst feedback rows (`24x` weight -> `44,188` effective rows) |
| **Client 2 Local Train** | `step <= 550` | `69,583` | `3,640` | `65,943` | `5.231%` | Affluent / Senior demographic (`mean_age = 42.10`); augmented with 120 confirmed analyst feedback rows (`24x` weight -> `70,543` effective rows) |
| **Client 3 Local Train** | `step <= 550` | `43,876` | `1,745` | `42,131` | `3.977%` | Commercial / Self-Employed demographic (`mean_age = 40.82`); augmented with 120 confirmed analyst feedback rows (`24x` weight -> `44,836` effective rows) |
| **Server Tuning Split (`df_tune_val`)** | `550 < step <= 600` | `93,026` | `559` | `92,467` | `0.601%` | Used **exclusively** inside `aggregate_boosters_hybrid()` to select $(\beta_{\text{shared}}, \alpha_{\text{res}})$ |
| **Server Gate & Calibration Split (`df_gate_val`)** | `600 < step <= 650` | `22,739` | `579` | `22,160` | `2.546%` | Used **exclusively** inside `validate_candidate_global_model()` to calibrate `strict_01_fpr` and `standard_10_fpr` thresholds and gate promotion |
| **Untouched Final Test Split (`df_global_test`)** | `step > 650` | `80,826` | `1,028` | `79,798` | `1.272%` | **Strict holdout**: never seen by local training, hyperparameter tuning, threshold calibration, or candidate promotion gating |

---

## 2. Same-Data Controlled Comparison on Untouched Final Test Set (`80,826` Rows)

All models below (`APP_B_v1`, `APP_FL_v1`, `APP_FL_v3`, `APP_FL_v5`, `APP_FL_v10`, and `APP_FL_SAMP_v1`) were evaluated on the **exact same untouched final test set (`80,826` rows, `1,028` positives, `79,798` negatives)**.

### 2.1 Mode B: Gate-Calibrated Thresholds (Frozen on `df_gate_val` Before Test Evaluation)

Each federated model uses the operating thresholds calibrated on `df_gate_val` (`600 < step <= 650`) during its round's promotion gate and frozen before evaluating `df_global_test` (`step > 650`):

| Metric | Baseline `APP_B_v1` | `APP_FL_v1` (1 Round) | `APP_FL_v3` (3 Rounds) | `APP_FL_v5` (5 Rounds) | `APP_FL_v10` (10 Rounds) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Trees (`num_trees`)** | `4` | `10` | `22` | `34` | `64` |
| **Model Size (Bytes)** | `18,666` | `28,997` | `50,370` | `71,607` | `124,663` |
| **Inference Latency (`ms / 1k rows`)** | `2.726` | `1.803` | `3.046` | `2.047` | `2.292` |
| **Test PR-AUC** | **`0.856680`** | `0.848497` | `0.835885` | `0.835348` | `0.833784` |
| **Test ROC-AUC** | `0.996663` | `0.997645` | `0.997892` | **`0.997969`** | `0.997890` |
| **Frozen `strict_01_fpr` Threshold** | `0.998786` | `0.997316` | `0.997125` | `0.995923` | `0.915098` |
| **Recall @ 0.1% FPR** | `93.00%` (`0.929961`) | **`99.22%`** (`0.992218`) | **`99.22%`** (`0.992218`) | `98.93%` (`0.989300`) | **`99.22%`** (`0.992218`) |
| **Precision @ 0.1% FPR** | `91.13%` (`0.911344`) | **`93.84%`** (`0.938362`) | `93.75%` (`0.937500`) | `93.73%` (`0.937327`) | `91.89%` (`0.918919`) |
| **Actual Test FPR (@ 0.1% Gate)** | `0.1165%` | **`0.0840%`** | `0.0852%` | `0.0852%` | `0.1128%` |
| **F1 @ 0.1% FPR** | `0.9206` | **`0.9645`** | `0.9641` | `0.9626` | `0.9542` |
| **Confusion Matrix @ 0.1% (`TP / FP / TN / FN`)** | `956 / 93 / 79705 / 72` | **`1020 / 67 / 79731 / 8`** | `1020 / 68 / 79730 / 8` | `1017 / 68 / 79730 / 11` | `1020 / 90 / 79708 / 8` |
| **Frozen `standard_10_fpr` Threshold** | `0.001162` | `0.001087` | `0.001238` | `0.001802` | `0.002469` |
| **Recall @ 1% FPR** | `99.61%` (`0.996109`) | `99.61%` (`0.996109`) | **`99.71%`** (`0.997082`) | **`99.71%`** (`0.997082`) | **`99.71%`** (`0.997082`) |
| **Precision @ 1% FPR** | **`84.70%`** (`0.846981`) | `51.46%` (`0.514573`) | `54.78%` (`0.547835`) | `56.35%` (`0.563496`) | `56.85%` (`0.568497`) |
| **Actual Test FPR (@ 1% Gate)** | `0.2318%` | `1.2106%` | `1.0602%` | `0.9950%` | `0.9750%` |
| **F1 @ 1% FPR** | **`0.9155`** | `0.6786` | `0.7071` | `0.7201` | `0.7241` |
| **Confusion Matrix @ 1% (`TP / FP / TN / FN`)** | `1024 / 185 / 79613 / 4` | `1024 / 966 / 78832 / 4` | `1025 / 846 / 78952 / 3` | `1025 / 794 / 79004 / 3` | `1025 / 778 / 79020 / 3` |

---

### 2.2 Mode A: Fixed Baseline Thresholds (`0.998786` / `0.001162` Uncalibrated)

Evaluating all models with the static baseline thresholds (`strict_01_fpr = 0.998786`, `standard_10_fpr = 0.001162`) without accounting for additive log-odds shifts across rounds:

| Metric | Baseline `APP_B_v1` | `APP_FL_v1` (1 Round) | `APP_FL_v3` (3 Rounds) | `APP_FL_v5` (5 Rounds) | `APP_FL_v10` (10 Rounds) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Fixed `strict_01_fpr` Threshold** | `0.998786` | `0.998786` | `0.998786` | `0.998786` | `0.998786` |
| **Recall @ Fixed `0.998786`** | **`93.00%`** (`0.929961`) | `90.37%` (`0.903696`) | `91.25%` (`0.912451`) | `91.63%` (`0.916342`) | `89.59%` (`0.895914`) |
| **Precision @ Fixed `0.998786`** | `91.13%` (`0.911344`) | `93.46%` (`0.934608`) | `93.52%` (`0.935194`) | **`93.55%`** (`0.935452`) | `93.41%` (`0.934077`) |
| **Actual Test FPR @ Fixed `0.998786`** | `0.1165%` | `0.0815%` | `0.0815%` | `0.0815%` | `0.0815%` |
| **F1 @ Fixed `0.998786`** | `0.9206` | `0.9189` | `0.9237` | **`0.9258`** | `0.9146` |
| **Confusion Matrix @ `0.998786` (`TP / FP / TN / FN`)** | `956 / 93 / 79705 / 72` | `929 / 65 / 79733 / 99` | `938 / 65 / 79733 / 90` | `942 / 65 / 79733 / 86` | `921 / 65 / 79733 / 107` |
| **Fixed `standard_10_fpr` Threshold** | `0.001162` | `0.001162` | `0.001162` | `0.001162` | `0.001162` |
| **Recall @ Fixed `0.001162`** | `99.61%` (`0.996109`) | `99.61%` (`0.996109`) | `99.71%` (`0.997082`) | `99.81%` (`0.998054`) | `99.81%` (`0.998054`) |
| **Precision @ Fixed `0.001162`** | `84.70%` (`0.846981`) | **`85.19%`** (`0.851913`) | `19.62%` (`0.196247`) | `9.70%` (`0.097049`) | `9.22%` (`0.092175`) |
| **Actual Test FPR @ Fixed `0.001162`** | `0.2318%` | **`0.2231%`** | `5.2608%` | `11.9627%` | `12.6632%` |
| **F1 @ Fixed `0.001162`** | `0.9155` | **`0.9184`** | `0.3279` | `0.1769` | `0.1688` |
| **Confusion Matrix @ `0.001162` (`TP / FP / TN / FN`)** | `1024 / 185 / 79613 / 4` | **`1024 / 178 / 79620 / 4`** | `1025 / 4198 / 75600 / 3` | `1026 / 9546 / 70252 / 2` | `1026 / 10105 / 69693 / 2` |

---

## 3. Complete 10-Round Progression (`APP_FL_v1` through `APP_FL_v10`)

### 3.1 Server-Side Aggregation, Gating, and Operational Cost per Round

| Round | Candidate Version | Accepted | Base Trees | Residual Trees Added | Final Trees | Selected $(\beta_{\text{shared}}, \alpha_{\text{res}})$ | Gate Val PR-AUC (`df_gate_val`) | Gate Val ROC-AUC (`df_gate_val`) | Gate Recall @ 0.1% FPR | Client Train Time Sum (s) | Server Agg Time (s) | Total Comm Payload (B) | Model Size (B) |
| ---: | :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | `APP_B_v1` (Base) | — | `4` | `0` | `4` | — | `0.959059` | `0.997880` | `93.26%` | — | — | — | `18,666` |
| **1** | `APP_FL_v1` | `True` | `4` | `6` | `10` | `(0.10, 1.00)` | `0.961052` | `0.998221` | `99.14%` | `3.18` | `5.03` | `65,011` | `28,997` |
| **2** | `APP_FL_v2` | `True` | `10` | `6` | `16` | `(0.10, 0.10)` | `0.960506` | `0.998249` | `99.14%` | `3.38` | `5.16` | `97,298` | `39,747` |
| **3** | `APP_FL_v3` | `True` | `16` | `6` | `22` | `(0.50, 0.25)` | `0.960095` | `0.998349` | `99.14%` | `3.02` | `5.24` | `129,572` | `50,370` |
| **4** | `APP_FL_v4` | `True` | `22` | `6` | `28` | `(1.00, 0.50)` | `0.959843` | `0.998395` | `99.14%` | `3.13` | `5.49` | `161,468` | `60,963` |
| **5** | `APP_FL_v5` | `True` | `28` | `6` | `34` | `(0.10, 1.00)` | `0.959656` | `0.998404` | `98.79%` | `3.32` | `5.43` | `193,189` | `71,607` |
| **6** | `APP_FL_v6` | `True` | `34` | `6` | `40` | `(0.10, 0.10)` | `0.959449` | `0.998407` | `98.79%` | `4.30` | `6.05` | `225,112` | `82,284` |
| **7** | `APP_FL_v7` | `True` | `40` | `6` | `46` | `(0.10, 0.10)` | `0.959429` | `0.998409` | `99.14%` | `3.40` | `5.59` | `257,154` | `92,937` |
| **8** | `APP_FL_v8` | `True` | `46` | `6` | `52` | `(0.10, 0.50)` | `0.959224` | `0.998409` | `99.14%` | `4.06` | `6.14` | `289,089` | `103,525` |
| **9** | `APP_FL_v9` | `True` | `52` | `6` | `58` | `(0.10, 1.00)` | `0.958585` | `0.998299` | `99.14%` | `3.40` | `5.84` | `320,899` | `114,126` |
| **10** | `APP_FL_v10` | `True` | `58` | `6` | `64` | `(0.50, 1.00)` | `0.958586` | `0.998324` | `99.14%` | `4.08` | `6.85` | `352,695` | `124,663` |

### 3.2 Untouched Test Set Performance Across All 10 Rounds (`80,826` Rows)

| Round | Model Version | Trees | Test PR-AUC | Test ROC-AUC | Calibrated Strict Threshold | Calibrated Recall @ 0.1% FPR | Calibrated Precision @ 0.1% FPR | Calibrated F1 @ 0.1% FPR | Calibrated TP / FP / FN (@ 0.1%) | Fixed `0.998786` Recall | Fixed `0.998786` Precision | Fixed `0.998786` F1 | Latency (`ms / 1k`) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **0** | `APP_B_v1` | `4` | **`0.856680`** | `0.996663` | `0.998786` | `93.00%` | `91.13%` | `0.9206` | `956 / 93 / 72` | **`93.00%`** | `91.13%` | `0.9206` | `2.726` |
| **1** | `APP_FL_v1` | `10` | `0.848497` | `0.997645` | `0.997316` | **`99.22%`** | **`93.84%`** | **`0.9645`** | **`1020 / 67 / 8`** | `90.37%` | `93.46%` | `0.9189` | **`1.803`** |
| **2** | `APP_FL_v2` | `16` | `0.838950` | `0.997728` | `0.997363` | **`99.22%`** | **`93.84%`** | **`0.9645`** | **`1020 / 67 / 8`** | `90.37%` | `93.46%` | `0.9189` | `2.326` |
| **3** | `APP_FL_v3` | `22` | `0.835885` | `0.997892` | `0.997125` | **`99.22%`** | `93.75%` | `0.9641` | `1020 / 68 / 8` | `91.25%` | `93.52%` | `0.9237` | `3.046` |
| **4** | `APP_FL_v4` | `28` | `0.835702` | `0.997963` | `0.996046` | `99.12%` | `93.74%` | `0.9636` | `1019 / 68 / 9` | **`91.83%`** | **`93.65%`** | **`0.9273`** | `1.829` |
| **5** | `APP_FL_v5` | `34` | `0.835348` | `0.997969` | `0.995923` | `98.93%` | `93.73%` | `0.9626` | `1017 / 68 / 11` | `91.63%` | `93.55%` | `0.9258` | `2.047` |
| **6** | `APP_FL_v6` | `40` | `0.833738` | `0.997973` | `0.995801` | `98.93%` | `93.73%` | `0.9626` | `1017 / 68 / 11` | `91.54%` | `93.54%` | `0.9253` | `2.205` |
| **7** | `APP_FL_v7` | `46` | `0.833424` | `0.997976` | `0.994399` | `99.12%` | `93.74%` | `0.9636` | `1019 / 68 / 9` | `91.54%` | `93.54%` | `0.9253` | `3.266` |
| **8** | `APP_FL_v8` | `52` | `0.833653` | **`0.997979`** | `0.839564` | **`99.32%`** | `89.72%` | `0.9428` | `1021 / 117 / 7` | `89.98%` | `93.43%` | `0.9167` | `3.154` |
| **9** | `APP_FL_v9` | `58` | `0.832674` | `0.997826` | `0.859083` | `99.22%` | `90.19%` | `0.9449` | `1020 / 111 / 8` | `89.40%` | `93.39%` | `0.9135` | `1.968` |
| **10** | `APP_FL_v10` | `64` | `0.833784` | `0.997890` | `0.915098` | `99.22%` | `91.89%` | `0.9542` | `1020 / 90 / 8` | `89.59%` | `93.41%` | `0.9146` | `2.292` |

---

## 4. Hessian-Weighted vs Sample-Weighted Leaf Aggregation Comparison

### 4.1 Controlled Synthetic Non-IID Proof (Unit Test `test_04_leaf_aggregation_math_hessian_vs_sample`)

Consider Leaf $\ell=0$ where Client 1 (`100` total samples) has high local curvature $H_{1,0} = 90.0, v_{1,0} = 2.0$, and Client 2 (`900` total samples) has low local curvature $H_{2,0} = 10.0, v_{2,0} = 10.0$:

- **Hessian-Weighted Leaf Aggregation (`leaf_aggregation_mode="hessian"`)**:
  $$v_{0}^{(\text{hessian})} = \frac{90 \times 2.0 + 10 \times 10.0}{90 + 10} = \mathbf{2.800000}$$
  Correctly weights each client by the second-order curvature $H_{m,t,\ell} = \sum_{i \in I_{m,t,\ell}} p_i(1-p_i)$ inside that specific leaf, recovering the exact centralized Newton step.
- **Sample-Weighted Leaf Aggregation (`leaf_aggregation_mode="sample"`)**:
  $$v_{0}^{(\text{sample})} = 0.1 \times 2.0 + 0.9 \times 10.0 = \mathbf{9.200000}$$
  Incorrectly weights by global client dataset size ($N_m / N$), allowing Client 2 (which barely routed any informative samples into Leaf $0$) to dominate the leaf value.

### 4.2 Empirical APP Dataset Comparison (Round 1: `APP_FL_v1` vs `APP_FL_SAMP_v1`)

| Metric | `APP_FL_v1` (`hessian` Mode) | `APP_FL_SAMP_v1` (`sample` Mode) | Difference (`hessian - sample`) |
| :--- | ---: | ---: | ---: |
| **Gate Validation PR-AUC (`df_gate_val`)** | `0.96105167` | `0.96105170` | `-0.00000003` |
| **Gate Validation ROC-AUC (`df_gate_val`)** | `0.99822121` | `0.99822199` | `-0.00000078` |
| **Untouched Test PR-AUC (`80,826` rows)** | **`0.8484971225`** | `0.8484971212` | **`+0.0000000013`** |
| **Untouched Test ROC-AUC (`80,826` rows)** | `0.9976451666` | `0.9976451666` | `0.0000000000` |
| **Untouched Test Recall @ 0.1% FPR (Calibrated)** | `99.22%` (`1020 / 1028`) | `99.22%` (`1020 / 1028`) | `0.00%` |
| **Untouched Test Precision @ 0.1% FPR (Calibrated)** | `93.84%` (`FP = 67`) | `93.84%` (`FP = 67`) | `0.00%` |
| **Serialized Model Size (Bytes)** | `28,997` | `28,973` | `+24` (stores summed leaf Hessians) |

**Why the empirical difference on the APP dataset is tiny while the mathematical difference is critical**:
1. On the 159,567-row APP dataset, the 4 shared base trees are shallow (`num_leaves <= 63`), so every leaf contains thousands of samples across all 3 clients, making the client leaf Hessian ratios $H_{m,t,\ell} / \sum_j H_{j,t,\ell}$ closely track the client sample ratios $\gamma_m = N_m / \sum_j N_j$. Moreover, `selected_shared_leaf_step = 0.1` damps the shared leaf adjustment relative to the 6 newly appended residual trees (`selected_residual_tree_scale = 1.0`).
2. However, under severe non-IID specialization (where specific leaves isolate rare demographic or institutional segments present primarily at one bank branch, as proven in `test_04_leaf_aggregation_math_hessian_vs_sample`), sample-weighted averaging corrupts the leaf value whereas Hessian-weighted averaging preserves the exact second-order Newton optimum.

---

## 5. Key Engineering Conclusions from Multi-Round Experiments

1. **Significant Gain at the Primary Strict Operating Point (`0.1%` FPR)**:
   - After 1 federated round (`APP_FL_v1`), **Test ROC-AUC improves from `0.996663` to `0.997645`**, and with gate-calibrated thresholds (`0.997316`), **Recall @ 0.1% FPR jumps from `93.00%` (`956` TP, `72` FN) to `99.22%` (`1,020` TP, `8` FN)** while **simultaneously reducing False Positives from `93` (`0.1165%` FPR) to `67` (`0.0840%` FPR)**, raising Precision @ 0.1% FPR from `91.13%` to `93.84%` and F1 from `0.9206` to `0.9645`.
   - Even under **uncalibrated fixed thresholds (`0.998786` / `0.001162`)**, `APP_FL_v4` and `APP_FL_v5` achieve higher F1 (`0.9273` and `0.9258`) and Precision (`93.65%` and `93.55%`, `FP = 64–65`) than the baseline (`F1 = 0.9206, Precision = 91.13%, FP = 93`).
2. **Diminishing Returns & Tree Growth Over 10 Rounds**:
   - Each round appends $M \times K_{\text{new}} = 3 \times 2 = 6$ residual trees (`4 -> 10 -> 22 -> 34 -> 64` trees across 10 rounds; model size grows linearly from `18.7 KB` to `124.7 KB`).
   - Test ROC-AUC peaks around Rounds 5–8 (`0.997969`–`0.997979`), while Test PR-AUC gradually drifts from `0.856680` (baseline) to `0.848497` (Round 1) and `0.833784` (Round 10) due to the `24x` upweighting of hard FP/FN analyst reviews in the static simulation loop.
   - **Operational Recommendation**: Run **1 to 3 federated rounds** per analyst feedback batch (yielding `10–22` trees, `< 51 KB` model artifact, `99.22%` recall and `93.84%` precision at `0.084%` actual test FPR, and `~1.8–3.0 ms / 1k rows` latency).
