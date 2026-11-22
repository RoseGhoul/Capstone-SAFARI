# SAFARI — Restored Original FedGBDT-Hybrid Federated Learning Experiment Report

- **Date:** 2026-11-22
- **Experiment Artifact:** `serving/simulation_data/r5_hybrid_experiment/hybrid_experiment_report.json`
- **Algorithm:** **FedGBDT-Hybrid** (Hessian-weighted shared-tree Newton leaf refinement + bank-local residual-tree expansion via Flower `LightGBMHybridFedStrategy`)
- **Privacy Classification:** **`NON_DP_FEDGBDT_HYBRID`** (`dp_enabled = False`, `dp_mode = "off"` — zero DP epsilon claims)
- **Parent Model:** `APP_B_v1` (`4` trees, `124` leaves, `39` features, SHA-256 `7c822b8abeb4db717cd49698e71c0fdf1f7d48cabd28f3868448cdbd8053aa07`)
- **Candidate Model:** `APP_FL_HYBRID_R5_v1` (`10` trees = `4` shared refined + `6` local residual trees, SHA-256 `066807c3176128003bdfcf2b05a71c17be51db254dc664fdd1043ff533ce46e8`)
- **Governance Decision:** **`NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED`** (`APP_B_v1` retained in production; `auto_deployed = False`)

---

## 1. Training-Sufficiency Audit & Approved Feedback-Pool Expansion

Before running FedGBDT-Hybrid, `audit_hybrid_feedback_sufficiency()` audited whether the 180-record R4 showcase alone could support shared-tree Newton refinement and 15-leaf local residual-tree growth:

| Metric | 180-Record R4 Subset Only | Approved Full `step 651..688` Pool |
| :--- | :---: | :---: |
| **Total Verified APP Rows** | `180` (`client_1: 81, client_2: 54, client_3: 45`) | **`17,407`** (`180` R4 preserved + `17,227` unused pool rows) |
| **Fraud Positives / Prevalence** | `37` (`20.56%`) | `380` (**`2.18%`** natural prevalence) |
| **Fraud Enrichment Factor** | **`9.42×`** (artificial stratified enrichment) | **`1.00×`** (zero cherry-picking; complete enumeration) |
| **Shared-Tree Leaf Occupancy** | `22–25 / 124` (`17.7%–20.2%`; **~80% empty leaves**) | `48–61 / 124` (`38.7%–49.2%`) |
| **Strict-Threshold Error Signal** | `client_1` had `0` FNs and `0` FPs | All 3 banks have genuine TP, TN, FP, and FN signals |
| **Overlap vs Historical FL / Val / Final** | `0 / 0 / 0` | **`0 / 0 / 0`** |

**Expansion Integrity Protocol:**
- The original `180` R4 records and SQLite databases (`serving/simulation_data/r4_feedback/`) remain **completely untouched**.
- All `17,227` additional approved 39-feature rows from PaySim `step 651..688` were assigned deterministically to the 3 banks using the exact R2.1 non-IID bank-assignment rule (`seed=143`), passed through **genuine `APP_B_v1` inference FIRST**, and then matched via **privileged delayed verification** before being written into each bank's isolated experiment feedback store (`serving/simulation_data/r5_hybrid_experiment/clients/client_{1,2,3}/hybrid_local_feedback.db`).
- **Strict Partition Disjointness Verified:** Baseline training (`step <= 550`), historical gating (`step 551..650`, `361` consumed rows), feedback pool (`step 651..688`, `17,407` rows), candidate validation (`step 689..700`, `9,012` rows), and retrospective final evaluation (`step 701..743`, `4,485` rows) have **zero record overlap** and **zero cross-bank duplicates**.

---

## 2. Three-Bank Participation & Flower Round 1 Execution Evidence

Flower executed 1 genuine federated round (`flwr.server.Server` + `SimpleClientManager` + `InProcessFlowerClientProxy` + `LightGBMHybridFedStrategy`, elapsed **`9.39s`**, `0` failed clients, `0` skipped clients):

| Simulated Bank | R4 Rows + Pool Exp. = Total | Positives (Prev) | Pre-FL Strict Outcomes (TP/TN/FP/FN) | Local Trees | Shared Leaves Changed | Local Shared L2 / L∞ Δ | Local Model SHA-256 (prefix) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`client_1`** | `81 + 5,372 = 5,453` | `77` (`1.41%`) | `72 / 5,373 / 3 / 5` | `4 → 6` (`+2` res) | `42 / 124` | `0.2432 / 0.1242` | `b16864c3cbfef14d...` |
| **`client_2`** | `54 + 7,023 = 7,077` | `210` (`2.97%`) | `198 / 6,851 / 16 / 12` | `4 → 6` (`+2` res) | `49 / 124` | `0.2147 / 0.1088` | `54880421feb251c4...` |
| **`client_3`** | `45 + 4,832 = 4,877` | `93` (`1.91%`) | `87 / 4,773 / 11 / 6` | `4 → 6` (`+2` res) | `41 / 124` | `0.3984 / 0.2532` | `829d9f968aad66e3...` |

### Global Hessian Aggregation & Structural Diff (`APP_B_v1` → `APP_FL_HYBRID_R5_v1`)
- **Aggregation Mode:** `leaf_aggregation_mode = "hessian"`, normalized client weights `[0.313265, 0.406561, 0.280175]`.
- **Adaptive Blending Selected on Validation Tune Subsplit (`step 689..691`):** `β_shared = 0.1`, `α_res = 0.5`.
- **Shared-Tree Refinement (`trees 0..3`):** `shared_topology_verified = True` (`0` mismatches); **`50 / 124`** shared leaves updated (`L2 = 0.035566`, `L∞ = 0.024618`, mean abs `0.000897`).
- **Local Residual-Tree Expansion (`trees 4..9`):** **`+6`** residual trees merged (`2` per bank, `15` leaves each; `pruning_applied = False` since `10 <= max_total_trees=30`).
- **Reload Inference Parity:** Reloading `APP_FL_HYBRID_R5_v1/model.txt` from disk matches in-memory predictions with `reload_max_abs_diff = 0.0`.

---

## 3. Parent (`APP_B_v1`) vs Candidate (`APP_FL_HYBRID_R5_v1`) Evaluation

> **Retrospective Exposure Disclosure:** Both `step 689..700` (`N = 9,012`, `1.69%` prev) and `step 701..743` (`N = 4,485`, `10.84%` prev due to PaySim tail benign-volume collapse + 39-feature filtering) originate from previously inspected `global_test.pkl`. `blind_holdout_claim = False` (`PREVIOUSLY_EXPOSED_RETROSPECTIVE_FINAL_EVALUATION`).

### A. Candidate Validation Cohort (`step 689..700`, `N = 9,012`, `152` pos / `8,860` neg)
| Mode | Model | Strict Threshold | ROC-AUC | PR-AUC | Recall (Strict) | Precision | Actual FPR | Confusion (TP/FP/TN/FN) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed** | `APP_B_v1` (4t) | `0.998786` | `0.999575` | `0.951765` | `96.05%` | `94.81%` | `0.0903%` | `146 / 8 / 8,852 / 6` |
| **Fixed** | `APP_FL_HYBRID_R5_v1` (10t) | `0.998786` | `0.999668` | `0.949168` | `95.39%` | `97.97%` | **`0.0339%`** | `145 / 3 / 8,857 / 7` |
| **Calibrated** | `APP_B_v1` (4t) | `0.998786` | `0.999575` | `0.951765` | `96.05%` | `94.81%` | `0.0903%` | `146 / 8 / 8,852 / 6` |
| **Calibrated** | `APP_FL_HYBRID_R5_v1` (10t) | **`0.997426`** | `0.999668` | `0.949168` (`-0.0026`) | **`100.00%`** (`+3.95 pp`) | **`98.06%`** | **`0.0339%`** | **`152 / 3 / 8,857 / 0`** |

### B. Retrospective Final Evaluation (`step 701..743`, `N = 4,485`, `486` pos / `3,999` neg, `10.84%` prev)
- **Score Shift Summary:** `mean_abs_shift = 0.000561`, `max_abs_shift = 0.73364`, `58` rows shifted `> 1e-4`.

| Mode | Model | Strict Threshold | ROC-AUC | PR-AUC | Recall (Strict) | Precision | Actual FPR | F1 | Confusion (TP/FP/TN/FN) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed** | `APP_B_v1` (4t) | `0.998786` | `0.995093` | `0.978485` | `91.36%` | `98.67%` | `0.1500%` | `0.9487` | `444 / 6 / 3,993 / 42` |
| **Fixed** | `APP_FL_HYBRID_R5_v1` (10t) | `0.998786` | **`0.996965`** | **`0.980972`** (`+0.0025`) | `89.92%` (`-1.44 pp`) | **`99.32%`** | **`0.0750%`** | `0.9438` | `437 / 3 / 3,996 / 49` |
| **Calibrated** | `APP_B_v1` (4t) | `0.998786` | `0.995093` | `0.978485` | `91.36%` | `98.67%` | `0.1500%` | `0.9487` | `444 / 6 / 3,993 / 42` |
| **Calibrated** | `APP_FL_HYBRID_R5_v1` (10t) | **`0.997426`** | **`0.996965`** (`+0.0019`) | **`0.980972`** (`+0.0025`) | **`97.94%`** (**`+6.58 pp`**) | **`99.37%`** | **`0.0750%`** (≤0.10%) | **`0.9865`** | **`476 / 3 / 3,996 / 10`** |

- **Bootstrap 95% CIs (500 resamples, seed=42, Calibrated):**
  - Parent `APP_B_v1`: ROC-AUC `[0.9898, 0.9989]`, PR-AUC `[0.9637, 0.9926]`, Recall `[88.61%, 93.74%]`, FPR `[0.0496%, 0.2519%]`.
  - Candidate `APP_FL_HYBRID_R5_v1`: ROC-AUC `[0.9923, 0.9997]`, PR-AUC `[0.9638, 0.9978]`, Recall **`[96.43%, 99.03%]`**, FPR **`[0.0000%, 0.1505%]`**.
- **Per-Bank Calibrated Retrospective Breakdown (`step 701..743`):**
  - `client_1` (`1,471` rows, `84` pos): PR-AUC `0.9419 → 0.9481`, Recall `90.48% → 96.43%`, FPR `0.2163% → 0.1442%`.
  - `client_2` (`1,787` rows, `286` pos): PR-AUC `0.9903 → 0.9912`, Recall `91.26% → 98.95%`, FPR `0.1999% → 0.0666%`.
  - `client_3` (`1,227` rows, `116` pos): PR-AUC `0.9782 → 0.9873`, Recall `92.24% → 96.55%`, FPR `0.0000% → 0.0000%`.

### C. Why Residual Trees Helped (Shadow Inference Evidence)
On near-boundary legitimate transaction `EVT_0199_C4D06275` (`client_1`), `APP_B_v1` scored `0.997431` (forcing the baseline strict threshold up to `0.998786` to keep validation FPR ≤ `0.10%`). The 6 merged local residual trees suppressed `EVT_0199_C4D06275` from **`0.997431 → 0.502052`** (`Δ = -0.495379`), clearing the boundary region so validation-only calibration could safely lower the strict threshold to **`0.997426`** — catching all 3 R4 strict FNs (`EVT_0002_BABEE011`, `EVT_0185_02682537`, `EVT_0014_A1B0E4EB`) while halving final false positives (`6 → 3`, `FPR 0.1500% → 0.0750%`).

---

## 4. Honest Privacy & Governance Enforcement

- **Privacy Posture (`NON_DP_FEDGBDT_HYBRID`):** Raw banking transactions never leave each bank's isolated SQLite database. However, `dp_mode="off"` means **no formal differential privacy (`ε`) or secure aggregation is claimed**. Model parameter updates can still carry membership/attribute risk without additional privacy mechanisms.
- **Four-Stage Governance Outcome:**
  1. **Technical Verification (`8/8` checks):** `PASSED` (`allow_non_dp_promotion=True`).
  2. **FedGBDT-Hybrid Training Completion:** `COMPLETED_HISTORICAL` (`4 → 10` trees, Flower verified).
  3. **Retrospective Evaluation:** `RETROSPECTIVE_VERIFIED` (`+6.58 pp` calibrated recall, FPR halved to `0.0750%`, `blind_holdout_claim=False`).
  4. **Production Promotion Policy (`APPModelRegistry.verify_model_for_promotion(..., allow_non_dp_promotion=False)`):** Raises `ValueError` blocking non-DP promotion → **`NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED`**. Production retains **`APP_B_v1`** (`auto_deployed = False`).
- **NPA Federated Learning:** Remains **`NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK`** (`fl_executed = False`, `0` rounds).

---

## 5. Concise Mentor-Demo Explanation: How the Three Banks Contribute to FedGBDT-Hybrid

> *"In SAFARI's original **FedGBDT-Hybrid** algorithm, all three banks (`client_1`, `client_2`, and `client_3`) start from the same deployed 4-tree baseline `APP_B_v1` — and **no raw customer transactions ever leave a bank**. Each bank waits for delayed fraud verification on its own transactions, then performs a two-part local update on its isolated database: first, it computes second-order Newton-Raphson adjustments (gradients and Hessians) to refine the leaf weights of the 4 shared baseline trees; second, it trains **2 new bank-local residual LightGBM trees** (`4 → 6` trees locally) that specifically correct the edge cases and false-positive boundaries that the baseline missed at that bank. Each bank sends only its tree parameters and leaf Hessians to the Flower coordinator. The coordinator combines the shared-tree leaf updates using **Hessian-weighted averaging** (weighting each leaf by how much statistical evidence each bank observed) and appends all `2 + 2 + 2 = 6` scaled bank-local residual trees to form the 10-tree global candidate `APP_FL_HYBRID_R5_v1`. On retrospective final evaluation, those residual trees suppress near-boundary false alarms — cutting false positives in half (`FPR 0.1500% → 0.0750%`) and lifting calibrated strict-threshold fraud recall from `91.36%` to `97.94%` (`32` fewer missed frauds). Finally, because FedGBDT-Hybrid is honestly classified as **non-DP (`NON_DP_FEDGBDT_HYBRID`)**, SAFARI's governance gate blocks automatic production rollout and keeps `APP_B_v1` deployed until formal privacy controls are approved."*
