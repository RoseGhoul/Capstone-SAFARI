# SAFARI — Phase 6: Model Calibration, Comparative Validation, Controlled Promotion and Rollback Report

- **Phase**: Phase 6 of 7 — Model Calibration, Comparative Validation, Single-Shot Lockbox Evaluation, Controlled Research Promotion & Rollback Governance
- **Promotion Policy**: `SAFARI_AGENTDS_RESEARCH_PROMOTION_POLICY_v1` (11 Pre-Registered Gates: A–K)
- **Single-Shot Lockbox Run ID**: `PHASE6_LOCKBOX_2C70A79095` (Protocol Seal SHA-256: `5b6128b05edd085e61a36b9b5a9b54ef258a6c25db965a32091b7790e29ce58d`)
- **Fraud Challenger Gate Verdict**: **`REGRESSION_DETECTED`** (10/11 gates PASS; **Gate F FAILED**: `-1` TP / `-3.45` pp recall at frozen `0.5%` FPR threshold on `29` protected test positives) $\Rightarrow$ **Frozen Baseline `AGENTDS_TXN_FRAUD_v1.0.0` RETAINED ACTIVE**
- **Credit FL Gate Verdict**: **`TEMPORALLY_NON_DEPLOYABLE`** (permanently blocked; frozen baseline `AGENTDS_CREDIT_DEFAULT_v1.0.0` RETAINED ACTIVE)
- **Final Phase 6 Verdict**: `SAFARI PHASE 6 COMPLETE — MODEL EVALUATION AND PROMOTION GOVERNANCE VERIFIED`
- **Machine-Readable Evidence Directory**: [`models/research/agentds/phase6/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/phase6/)
- **Isolated Research Serving Registry**: [`models/research/agentds/research_serving_registry.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/research_serving_registry.json)
- **Reproducible CLI & Backend Package**: [`scripts/phase6_cli.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/scripts/phase6_cli.py), [`serving/routing/research_eval/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/research_eval/)

---

## Executive Summary

Phase 6 rigorously evaluated whether any Phase 5 federated LightGBM fraud candidate should replace the frozen AgentDS baseline (`AGENTDS_TXN_FRAUD_v1.0.0`) inside SAFARI's isolated research-serving environment — **without training new models, running additional FL rounds, tuning against test labels, or touching the frontend/dashboard**.

1. **False-Positive Explosion Root Cause Diagnosed (Read-Only)**: On the identical shared prospective validation cohort (`Weeks 20–22`, `17,520` rows, `62` positives), the Phase 5 FL updates under `scale_pos_weight = 264.16791` **stretched the upper tail of the log-odds score distribution** (`p95` jumped from `0.6582` to `0.7400`, `p99` from `0.7889` to `0.8465`) while actually lowering the overall negative median (`0.0318 -> 0.0192`) and improving standardized class separation (`1.277 -> 1.322`, Spearman $\rho = 0.9677$). Reusing the uncalibrated legacy threshold `0.685237` forced `1,197` upper-tail legitimate transactions into false positives (`724 -> 1,921`, `0` resolved), proving the FP surge was predominantly a **score-scale / threshold mismatch**.
2. **Model-Specific Platt Calibration Restored Probability Reliability**: Fitting a 2-parameter, strictly monotonic Platt/Sigmoid log-odds calibrator per model on shared `Weeks 20–22` (verified via 5-fold customer-grouped OOF CV and inner `Weeks 20–21 -> Week 22` forward checks, preserving exact ROC/PR ranking with `0.000000` rank distortion) reduced Brier score by **>96.7%** and Log-Loss by **>93.3%** on validation, and **>98.8% Brier / >97.1% Log-Loss** on unseen `Weeks 23–27` (`M1` test Brier `0.141435 -> 0.001255`, Log-Loss `0.372856 -> 0.008693`). At the frozen calibrated primary `0.5%` FPR threshold, `M1` false positives on unseen test data collapsed by **96.3%** (`2,351 -> 87` FPs, `0.381%` FPR — `3` fewer FPs than baseline `M0`'s `90`).
3. **Single-Shot Protected Final-Test Lockbox Outcome (`Weeks 23–27`, `22,841` rows, `29` fraud positives, prevalence `0.127%`)**:
   - **Pre-test protocol sealed BEFORE test access**: `M1` (`AGENTDS_TXN_FRAUD_FL_FRAUD_W18_R05`) was deterministically selected over `M2` (`R06`) prior to test access (higher shared W20–W22 PR-AUC `0.194973` vs `0.193824`, higher Recall@0.1%FPR `20.97%` vs `17.74%`, full W19–W22 prospectivity).
   - **Unseen test discrimination improved**: `M1` beat `M0` on `ROC-AUC` (`0.916290 -> 0.920049`, `Δ = +0.003759`, customer-clustered 95% CI `[+0.000523, +0.013350]`, `P(Δ > 0) = 99.4%`) across all three banks, and on `PR-AUC` (`0.254491 -> 0.261441`, `Δ = +0.006950`, 95% CI `[-0.002689, +0.031361]`).
   - **Operational Gate F failed (zero retrospective relaxation)**: At the frozen pre-registered primary `0.5%` FPR threshold, `M1` achieved **`34.48%` recall (`10 / 29` TP, `87` FP, `0.381%` FPR)** vs `M0`'s **`37.93%` recall (`11 / 29` TP, `90` FP, `0.395%` FPR)** — a `-1` TP (`-3.45` pp recall) regression on `client_3` (although at the frozen strict `0.1%` threshold `M1` caught `+2` more frauds: `8/29` [`27.59%`, `28` FP] vs `M0`'s `6/29` [`20.69%`, `12` FP]).
   - **Governance verdict enforced**: Under `SAFARI_AGENTDS_RESEARCH_PROMOTION_POLICY_v1`, `M1` returned **`REGRESSION_DETECTED`** (10/11 gates PASS; Gate F FAIL), promotion was automatically blocked without retrospective tuning, and **frozen baseline `AGENTDS_TXN_FRAUD_v1.0.0` remains the active research serving model**.
4. **Controlled Promotion & Rollback Verified**: Isolated [`research_serving_registry.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/research_serving_registry.json), atomic version switching, cache invalidation/reload, idempotent two-step approval+promotion, immutable audit logging, and full rollback were verified both in an isolated rollback drill and in automated tests (`96 / 96` total backend tests PASS).

---

## A. Candidate Comparison & False-Positive Explosion Diagnostics (Permissible Weeks 19–22 ONLY)

### A.1 Evaluated Model Hashes & Integrity Verification

All artifacts passed SHA-256, 26-feature schema (`2d4e7f531f6e...`), and fixed 68-tree topology (`47f06e22463b...`) checks ([`phase6_integrity_check.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/phase6/phase6_integrity_check.json)):

| Alias | Model Version | Cutoff Timestamp | Artifact SHA-256 | Role |
|---|---|---|---|---|
| **M0** | `AGENTDS_TXN_FRAUD_v1.0.0` | `2025-03-25T23:59:59` | `a1f478e08aa0002f25759822b494cc36fcc3b14db09a2c8897505522518d6f51` | Frozen Phase 3 Baseline |
| **M1** | `AGENTDS_TXN_FRAUD_FL_FRAUD_W18_R05` | `2025-05-07T00:00:00` | `e085bae4cebe05777941e77dabba2db0534922e6292cd6579870831157b5e147` | Phase 5 FL R05 (Selected Pre-Test Challenger) |
| **M2** | `AGENTDS_TXN_FRAUD_FL_FRAUD_W19_R06` | `2025-05-14T00:00:00` | `db395e169d44fe87a9eb99d6fe6c55959deadf85e9f3930bd9ef9a7c1d5ced60` | Phase 5 FL R06 (Evaluated on Shared W20–W22 Only) |

*Disclosure of prior inspection*: Weeks 19–22 were previously inspected during Phases 3 and 5 for baseline threshold selection and FL progress monitoring; they are therefore **not** an unseen dataset. Only Weeks 23–27 remained strictly sealed prior to protocol freezing.

### A.2 Exact Common-Cohort Three-Way Comparison (`Weeks 20–22`, `17,520` rows, `62` positives, prevalence `0.354%`)

Because `M2` (`R06`) has cutoff `2025-05-14T00:00:00`, all three models (`M0`, `M1`, `M2`) were recalculated strictly on the **identical eligible Weeks 20–22 prospective cohort** (`event_timestamp >= 2025-05-14T00:00:00`; separate Weeks 19–22 two-way `M0` vs `M1` results on `23,254` rows / `70` positives are recorded independently in [`phase6_validation_diagnostics.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/phase6/phase6_validation_diagnostics.json)):

| Model | ROC-AUC (Δ vs M0; 95% CI) | PR-AUC (Δ vs M0; 95% CI) | Legacy `0.685237` (TP / FP / FPR) | Max Val Recall @ FPR≤0.5% (TP) | Max Val Recall @ FPR≤0.1% (TP) | Raw Brier / Log-Loss |
|---|---|---|---|---|---|---|
| **M0** | `0.833610` (ref) | `0.184255` (ref) | `21 / 724` (`4.15%`) | `22.58%` (`14/62`) | `17.74%` (`11/62`) | `0.107143` / `0.304327` |
| **M1 (R05)** | `0.841855` (`+0.008245`; `[-0.0029, +0.0246]`) | **`0.194973`** (`+0.010718`; `[-0.0021, +0.0301]`) | `27 / 1,921` (`11.00%`) | `22.58%` (`14/62`) | **`20.97%` (`13/62`)** | `0.145604` / `0.383494` |
| **M2 (R06)** | **`0.845181`** (`+0.011571`; `[-0.0018, +0.0327]`) | `0.193824` (`+0.009569`; `[-0.0015, +0.0271]`) | `26 / 1,905` (`10.91%`) | `22.58%` (`14/62`) | `17.74%` (`11/62`) | `0.144951` / `0.381280` |

*Per-bank W20–W22 deltas vs M0*:
- `client_1` (`5,662` rows, `26` pos): `M1 ΔROC = +0.0254`, `ΔPR = +0.0148`; `M2 ΔROC = +0.0324`, `ΔPR = +0.0134`.
- `client_2` (`5,994` rows, `17` pos): `M1 ΔROC = +0.0003`, `ΔPR = -0.000005`; `M2 ΔROC = +0.0010`, `ΔPR = +0.00003`.
- `client_3` (`5,864` rows, `19` pos): `M1 ΔROC = -0.0065`, `ΔPR = +0.00005`; `M2 ΔROC = -0.0051`, `ΔPR = +0.0026`.

### A.3 False-Positive Explosion Diagnostic Findings (`M0` vs `M1` vs `M2` on Shared `Weeks 20–22`)

| Distribution Diagnostic | M0 (Baseline) | M1 (R05) | M2 (R06) | Finding |
|---|---:|---:|---:|---|
| Mean Raw Score (All) | `0.208449` | `0.234306` (`+0.0259`) | `0.232415` (`+0.0240`) | Upper tail lifted overall mean |
| Median Raw Score (`p50`, All / Neg) | `0.031849` / `0.031832` | `0.019246` / `0.019244` | `0.017268` / `0.017207` | Low-risk negatives actually moved *down* |
| Median Raw Score (Positives) | `0.557520` | `0.664514` (`+0.1070`) | `0.663871` (`+0.1064`) | Positives shifted strongly upward |
| Upper Quantiles (`p95` / `p99`) | `0.6582` / `0.7889` | `0.7400` / `0.8465` | `0.7396` / `0.8517` | `+0.082` jump at `p95` pushed `1,197` legit rows over `0.685237` |
| Mean Margin Shift (Pos / Neg) | ref | `+0.4388` / `-0.1474` | `+0.4494` / `-0.2168` | Class separation widened (`1.277 -> 1.322 / 1.331`) |
| Spearman Rank Correlation vs M0 | `1.0000` | `0.9677` | `0.9626` | Strong global rank preservation |
| Legacy `0.685237` FP Crossings | `724` FP | `1,921` FP (`+1,197` new, `0` resolved) | `1,905` FP (`+1,181` new, `0` resolved) | `1,152` of `M1`'s FPs clustered in `[0.685, 0.750]` |

**Conclusion**: The Phase 5 FP surge was **not** a collapse of global ranking — it was an **uncalibrated upper-tail log-odds expansion** under `scale_pos_weight = 264.17` that made legacy threshold `0.685237` obsolete.

---

## B. Score Calibration (Model-Specific Platt/Sigmoid vs. Isotonic)

- **Calibration Dataset**: Shared permissible validation cohort `Weeks 20–22` (`17,520` rows, `62` positives across `500` customers; ZERO protected test access).
- **Method Comparison**: Evaluated 2-parameter **Platt/Sigmoid Logistic Calibration on raw LightGBM log-odds margins** ($\hat{p} = \sigma(a \cdot m + b)$) vs **Isotonic Regression** via 5-fold customer-grouped CV (`CustomerID`, stratified by positive customers, `seed=42`) plus a strict inner chronological check (`Weeks 20–21` fit $\to$ `Week 22` forward holdout).
- **Selected Method**: **Platt/Sigmoid (`PLATT_SIGMOID_LOGIT`)** for all three models — strictly monotonic ($a > 0$, verified `0.000000` ROC/PR rank distortion), low complexity under only `62` positives (avoiding piecewise-constant step ties and extrapolation cliffs on unseen test tails), and verified improvement across both OOF CV and inner `Week 22` forward checks.

| Model | Platt Slope ($a$) / Intercept ($b$) | Raw Brier $\to$ Platt OOF Brier (Iso OOF) | Raw Log-Loss $\to$ Platt OOF LL (Iso OOF) | W22 Forward Raw $\to$ Platt LL | Calibrator SHA-256 (prefix) |
|---|---|---|---|---|---|
| **M0** | `1.026427` / `-4.934004` | `0.107143` $\to$ **`0.003485`** (`0.003062`) | `0.304327` $\to$ **`0.020397`** (`0.019033`) | `0.306800` $\to$ `0.023145` | `6ba5e268af74...` |
| **M1** | `0.930499` / `-5.266499` | `0.145604` $\to$ **`0.003489`** (`0.003050`) | `0.383494` $\to$ **`0.020326`** (`0.018754`) | `0.387647` $\to$ `0.022903` | `a454d1296734...` |
| **M2** | `0.923644` / `-5.259358` | `0.144951` $\to$ **`0.003487`** (`0.003109`) | `0.381280` $\to$ **`0.020255`** (`0.018993`) | `0.385395` $\to$ `0.022875` | `8b7dc7389aab...` |

*Pure-JSON Artifacts (zero pickle)*: saved under [`models/research/agentds/phase6/calibrators/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/phase6/calibrators/), each cryptographically bound to its exact model SHA-256. Calibration improves probability reliability without inflating discrimination (`abs_roc_diff = 0.0`).

---

## C. Model-Specific Operational Threshold Selection (Validation-Only Provenance)

Thresholds were selected strictly on shared `Weeks 20–22` Platt-calibrated probabilities (never test labels) and audited with fold-invariant 5-fold customer-grouped OOF margin transfer checks ([`phase6_calibration_report.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/phase6/phase6_calibration_report.json)):

| Model | Primary Target (`FPR ≤ 0.5%`) Cal Thr (Raw Equiv) | W20–22 Val @ Primary Thr (TP / FP / FPR / FA per 10k / Recall / Prec) | 5-Fold OOF Transfer @ 0.5% (TP / FP / FPR) | Strict Target (`FPR ≤ 0.1%`) Cal Thr (Raw Equiv) | W20–22 Val @ Strict Thr (TP / FP / FPR / Recall / Prec) |
|---|---|---|---|---|---|
| **M0** | `0.029273` (`0.801506`) | `14 / 79` (`0.453%`, `45.25`/10k, `22.58%`, `15.05%`) | `13 / 78` (`0.447%`) | `0.036004` (`0.830062`) | `11 / 10` (`0.057%`, `17.74%`, `52.38%`) |
| **M1** | `0.026772` (`0.856900`) | `14 / 77` (`0.441%`, `44.11`/10k, `22.58%`, `15.38%`) | `13 / 73` (`0.418%`) | `0.029102` (`0.868183`) | **`13 / 17`** (`0.097%`, **`20.97%`**, `43.33%`) |
| **M2** | `0.028470` (`0.862919`) | `14 / 63` (`0.361%`, `36.09`/10k, `22.58%`, `18.18%`) | `13 / 61` (`0.349%`) | `0.032295` (`0.875706`) | `11 / 9` (`0.052%`, `17.74%`, `55.00%`) |

**Pre-Test Challenger Selection**: Before opening Weeks 23–27, **`M1` (`AGENTDS_TXN_FRAUD_FL_FRAUD_W18_R05`)** was deterministically selected and frozen in [`phase6_pretest_protocol.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/phase6/phase6_pretest_protocol.json) (higher shared W20–W22 PR-AUC `0.194973` vs `0.193824`, higher Recall@0.1%FPR `20.97%` vs `17.74%`, and strictly prospective across all of Weeks 19–22; note that `M2` had slightly higher ROC-AUC `0.845181` vs `0.841855` and a slightly smaller W20–W22 `client_3` dip `-0.0051` vs `-0.0065`).

---

## D. Single-Shot Protected Final-Test Lockbox Evaluation (`Weeks 23–27`)

- **Cohort**: `22,841` transactions (`2025-06-04T00:01:00` to `2025-06-30T23:55:00`), **`29` fraud positives** (`22,812` negatives, prevalence = **`0.1270%`** vs validation `0.354%`; **1 fraud case = `3.45` percentage points of recall**).
- **Lockbox Integrity**: Executed **exactly once** after verifying `phase6_pretest_protocol.json` SHA-256 seal (`5b6128b05edd...`). Attempting any second run raises a hard lockbox `RuntimeError` (verified in automated tests). Zero test-set threshold tuning was performed.

### D.1 Baseline (`M0`) vs. Selected Challenger (`M1`) on Unseen Weeks 23–27

| Metric / Operating Point | M0 (`AGENTDS_TXN_FRAUD_v1.0.0`) | M1 (`FRAUD_W18_R05`) | Delta (M1 − M0) | Customer-Clustered 95% CI (500 reps) |
|---|---|---|---|---|
| **ROC-AUC** | `0.916290` | **`0.920049`** | **`+0.003759`** | **`[+0.000523, +0.013350]`** (`P>0 = 99.4%`) |
| **PR-AUC** | `0.254491` | **`0.261441`** | `+0.006950` | `[-0.002689, +0.031361]` (`P>0 = 83.6%`) |
| **Raw $\to$ Calibrated Brier** | `0.103489` $\to$ `0.001250` | `0.141435` $\to$ `0.001255` | `+0.000005` (cal) | — |
| **Raw $\to$ Calibrated Log-Loss** | `0.295106` $\to$ `0.008588` | `0.372856` $\to$ `0.008693` | `+0.000105` (cal) | — |
| **Legacy Uncalibrated `0.685237`** | `TP=19, FP=905, FN=10` (`3.97%` FPR, `396.7`/10k) | `TP=21, FP=2,351, FN=8` (`10.31%` FPR, `1,030.6`/10k) | `+2 TP, +1,446 FP` | Confirms legacy threshold unsuitability |
| **Frozen Primary (`0.5%` FPR Target)** | `thr=0.029273`: **`TP=11`, `FP=90`, `FN=18`, `TN=22,722`** (`Recall=37.93%`, `Prec=10.89%`, `F1=0.1692`, `FPR=0.395%`, `39.45`/10k, `9.18` alerts/TP) | `thr=0.026772`: **`TP=10`, `FP=87`, `FN=19`, `TN=22,725`** (`Recall=34.48%`, `Prec=10.31%`, `F1=0.1587`, `FPR=0.381%`, `38.14`/10k, `9.70` alerts/TP) | **`-1 TP` (`-3.45` pp recall)**, **`-3 FP`** (`-1.31`/10k) | `ΔRecall CI [-7.69 pp, 0.00 pp]`, `ΔFPR CI [-0.063%, +0.044%]` |
| **Frozen Strict (`0.1%` FPR Target)** | `thr=0.036004`: `TP=6, FP=12, FN=23` (`Recall=20.69%`, `Prec=33.33%`, `FPR=0.053%`, `5.26`/10k) | `thr=0.029102`: **`TP=8`, `FP=28`, `FN=21`** (`Recall=27.59%`, `Prec=22.22%`, `FPR=0.123%`, `12.27`/10k) | **`+2 TP` (`+6.90` pp)**, `+16 FP` | Strict FPR stayed within pre-registered `0.20%` tol |
| *Descriptive-Only Test Oracle (`0.5%` FPR — NOT for promotion)* | `TP=11, FP=90` (`37.93%`) | `TP=12, FP=95` (`41.38%`) | *Descriptive only* | *Never used to select serving threshold* |

### D.2 Per-Bank Protected Final-Test Breakdown (`Weeks 23–27`)

| Bank | Rows / Pos (Prev) | M0 $\to$ M1 ROC-AUC (Δ) | M0 $\to$ M1 PR-AUC (Δ) | M0 $\to$ M1 Primary TP / FP (FPR) | Gate H Status |
|---|---|---|---|---|---|
| `client_1` | `7,458 / 13` (`0.174%`) | `0.9824` $\to$ `0.9837` (`+0.0012`) | `0.5953` $\to$ `0.6167` (`+0.0214`) | `10 / 28` (`0.376%`) $\to$ `10 / 31` (`0.416%`, `1.11x`) | **PASS** |
| `client_2` | `7,921 / 2` (`0.025%`) | `0.7940` $\to$ `0.8181` (`+0.0241`) | `0.0023` $\to$ `0.0023` (`-0.00003`) | `0 / 39` (`0.493%`) $\to$ `0 / 35` (`0.442%`) | `INSUFFICIENT_BANK_SAMPLE` (`<5` pos) |
| `client_3` | `7,462 / 14` (`0.188%`) | `0.8731` $\to$ `0.8766` (`+0.0035`) | `0.0248` $\to$ `0.0171` (`-0.0076`) | **`1 / 23`** (`0.309%`) $\to$ **`0 / 21`** (`0.282%`, `0.91x`) | **PASS** *(single-case TP loss caused Gate F fail)* |

### D.3 Pre-Registered Promotion Gates Summary (`SAFARI_AGENTDS_RESEARCH_PROMOTION_POLICY_v1`)

| Gate | Requirement | Observed Result (`M1` vs `M0`) | Status |
|---|---|---|---|
| **Gate A** | Artifact SHA-256 integrity | Baseline & M1 hashes match frozen protocol | **PASS** |
| **Gate B** | 26-feature schema compatibility | Exact `agentds_txn_fraud_v1` schema unchanged | **PASS** |
| **Gate C** | Temporal eligibility | Cutoff `2025-05-07` < test start `2025-06-04` | **PASS** |
| **Gate D** | Calibration & threshold validity | Bound Platt calibrator improved test Brier (`0.1414 -> 0.0013`) & Log-Loss (`0.3729 -> 0.0087`) | **PASS** |
| **Gate E** | Operational FPR (`<=0.65%` / `<=0.20%` tol) | Primary `0.381%` (`<=0.50%` nominal!), strict `0.123%` (`<=0.20%` tol) | **PASS** |
| **Gate F** | Fraud recall preservation (`ΔRecall >= 0.0`) | **`34.48%` (`10/29`) vs baseline `37.93%` (`11/29`), `Δ = -3.45` pp (`-1` TP)** | **FAIL** |
| **Gate G** | Ranking quality (`ΔROC >= -0.005`, `ΔPR >= -0.010`) | `ΔROC = +0.003759`, `ΔPR = +0.006950` (positive lift achieved) | **PASS** |
| **Gate H** | Per-bank guardrail (`>=5` pos) | `client_1` & `client_3` PASS (`client_2` marked `INSUFFICIENT_BANK_SAMPLE`) | **PASS** |
| **Gate I** | Evaluation sufficiency | `ΔROC` 95% CI `[+0.000523, +0.013350]` excludes zero (though `N_pos = 29` remains small: 1 case = `3.45` pp) | **PASS** |
| **Gate J** | Original model & registry preservation | All original baselines, APP/NPA, and `registry.json` verified bit-for-bit unchanged | **PASS** |
| **Gate K** | Governance & isolation | Isolated research serving only; SynSEPA block intact; no production APP impact | **PASS** |
| **Final Gate Verdict** | **All 11 gates required for eligibility** | **`REGRESSION_DETECTED` (`eligible_for_explicit_approval = false`)** | **BASELINE RETAINED** |

---

## E. Controlled Promotion System, Rollback & Backend Integration

- **Isolated Research Serving Registry**: [`models/research/agentds/research_serving_registry.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/research_serving_registry.json) (`registry_version = 3`; leaves original [`models/research/agentds/registry.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/registry.json) completely untouched).
- **Active Research Models Retained**:
  - `AGENTDS_TXN_FRAUD_v1` $\to$ **`AGENTDS_TXN_FRAUD_v1.0.0`** (latest gate verdict recorded: `REGRESSION_DETECTED`).
  - `AGENTDS_CREDIT_DEFAULT_v1` $\to$ **`AGENTDS_CREDIT_DEFAULT_v1.0.0`** (latest gate verdict recorded: `TEMPORALLY_NON_DEPLOYABLE`).
- **Two-Step Explicit Approval & Atomicity**: `ResearchServingRegistryManager` uses temp-file + `fsync` + `os.replace()` atomic swaps, rejects approvals for non-`PROMOTION_ELIGIBLE` candidates (`REGRESSION_DETECTED`, `INSUFFICIENT_EVIDENCE`, `TEMPORALLY_NON_DEPLOYABLE`), rejects promotions without an explicit `approval_id`, supports idempotent replay, and appends every attempt (including denials) to [`promotion_audit_log.jsonl`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/phase6/promotion_audit_log.jsonl).
- **Automatic Reload & Rollback Verification**: Verified via [`scripts/phase6_cli.py test-rollback-cycle`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/scripts/phase6_cli.py) ([`phase6_rollback_drill_verification.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/phase6/phase6_rollback_drill_verification.json)) and [`tests/test_phase6_validation_and_promotion.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase6_validation_and_promotion.py): promoting an authorized candidate atomically switches live `ResearchModelRegistry` inference to the candidate + bound Platt calibrator + calibrated threshold, and `rollback()` restores `AGENTDS_TXN_FRAUD_v1.0.0` while preserving candidate files and full audit logs.
- **Routing & Inference Provenance**: Preserves `SAFARI_R2_BIDIRECTIONAL_ROUTER_v2.0` unchanged; [`ResearchPredictionRecord`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/schemas.py) now includes `model_artifact_hash`, `research_promotion_policy_version`, `calibration_version`, `calibrated_probability`, and `active_model_registry_version`.
- **Read-Only Local-Research-Gated Endpoints** mounted in [`serving/main.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py) (`/api/v1/soc/research/evaluation/{models,comparisons,calibration,promotion-policy,promotion-status,audit}`), returning HTTP `403` when `SAFARI_ENV=production`.

---

## F. Credit-Default & SynSEPA Restrictions Preserved

- **Credit Default (`AGENTDS_CREDIT_DEFAULT_FL_CREDIT_RETRO_R01`)**: Permanently blocked under Gate C as **`TEMPORALLY_NON_DEPLOYABLE`** (created at `2025-08-05` after +90d delay; zero post-cutoff prospective observations exist in AgentDS). Frozen `AGENTDS_CREDIT_DEFAULT_v1.0.0` remains active. Future prospective validation requires a genuinely post-`2025-08-05` multi-quarter credit evaluation horizon.
- **SynSEPA Cross-Dataset Block Preserved**: Neither `AGENTDS_TXN_FRAUD_v1` (`14/26` features, `6.05%` SHAP coverage) nor `APP_B_v1` (`21/39` features, missing `type`/`cop_result`/balances) can run on SynSEPA; Phase 6 makes **zero APP-specific generalization claims** from AgentDS general-fraud results.

---

## G. Automated Verification & Scope Compliance (`96 / 96` PASS)

- **New Phase 6 Suite ([`tests/test_phase6_validation_and_promotion.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase6_validation_and_promotion.py))**: **7 / 7 test groups PASS** covering all **35 required Section 17 tests**.
- **Full Backend Regression Suite** (`test_phase6_validation_and_promotion.py` + `test_synsepa_compatibility_gate.py` + `test_phase5_weekly_fl.py` + `test_phase4_bank_simulation.py` + `test_phase3_agentds_inference.py` + `test_phase2_bidirectional_routing.py` + `test_r1_agentds_routing.py` + `test_d1_soc_mvp.py` + `test_stage4_serving_integration.py` + `test_s1_npa_serving_integration.py`): **96 / 96 PASS (0 Failures)**.
- **Zero Out-of-Scope Edits**: Zero changes under `frontend/`, `serving/soc/`, `serving/soc_data/`, `models/app/`, `serving/npa_model/`, `app_fl/`, `npa_fl/`, `datasets/external/`, `models/research/agentds/registry.json`, Phase 3 baselines, Phase 5 FL candidates, or AgentDS feedback databases.

---

### Final Verdict

`SAFARI PHASE 6 COMPLETE — MODEL EVALUATION AND PROMOTION GOVERNANCE VERIFIED`
