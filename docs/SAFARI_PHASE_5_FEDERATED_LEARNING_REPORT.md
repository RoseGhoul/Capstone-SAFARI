# SAFARI — Phase 5: Genuine Weekly Federated Learning Report

- **Phase**: Phase 5 of 7 — Genuine Weekly Federated Learning with Bank-Local Verified Feedback
- **Status / Verdict**: `SAFARI PHASE 5 CONDITIONAL — GENUINE FL IMPLEMENTED WITH DATA OR TEMPORAL LIMITATIONS`
- **Machine-Readable Evidence Directory**: [`models/research/agentds/fl_runs/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/fl_runs/phase5_fl_summary.json)
- **Isolated Phase 5 Simulation Storage**: [`serving/research_data/agentds_phase5/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/research_data/agentds_phase5/)
- **Primary Execution Script**: [`scripts/phase5_run_weekly_fl.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/scripts/phase5_run_weekly_fl.py)
- **Automated Verification Suite**: [`tests/test_phase5_weekly_fl.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase5_weekly_fl.py) (3/3 PASS; 86/86 total backend tests PASS)

---

## Executive Summary

Phase 5 implements **genuine, auditable, bank-local federated model updating** for SAFARI's AgentDS-native LightGBM research models (`AGENTDS_TXN_FRAUD_v1` and `AGENTDS_CREDIT_DEFAULT_v1`) without centralizing bank-local rows, modifying any frozen baseline or production model, accessing the sealed Weeks 23–27 final test set, or touching the dashboard/frontend.

1. **Full Reserved Weeks 13–18 Replay Completed**: All **38,146** reserved events (`35,155` transaction events with `140` fraud positives + `2,991` credit-risk observations with `275` default positives) were replayed through genuine frozen-baseline LightGBM inference across three isolated SQLite bank stores (`client_1`, `client_2`, `client_3`) with checkpointed persistence and strict non-early delayed verification (+7 days for fraud, +90 days for credit default).
2. **Genuine Fixed-Topology Sufficient-Statistics Federated Learning Implemented**: Each bank locally reconstructs the exact frozen Phase 3 feature pipeline (`26` fraud features / `22` credit features), maps its matured local feedback rows to shared tree leaf indices, computes weighted logistic first- and second-order sufficient statistics `(G_k, H_k, occupancy_k)`, and transmits **only aggregate leaf sufficient statistics** (never raw rows) to the isolated coordinator (`DIRECT_ISOLATED_COORDINATOR_SUFFICIENT_STATS`). The coordinator updates exact LightGBM leaf values via native C++ `Booster.set_leaf_output()`, verifies zero roundtrip serialization error (`max_leaf_roundtrip_error = 0.0`) and topological invariance (`topology_invariant = true`), writes immutable candidate artifacts under [`models/research/agentds/fl_runs/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/fl_runs/), and atomically transitions feedback records `UNCONSUMED -> RESERVED -> CONSUMED_BY_FL` (with rollback on skip or failure).
3. **Honest Scientific Assessment (Why Conditional, Not Unconditional)**:
   - **Genuine parameter updates & rank-ordering gains**: Across 6 chronological weekly transaction-fraud FL rounds (`FRAUD_W14_R01`–`FRAUD_W19_R06`, preceded by an honest `FRAUD_W13_SKIP` when 0 labels had matured under +7d delay), prospective ROC-AUC rose steadily from frozen baseline `0.830344` to `0.838559` (`+0.008215`) at `FRAUD_W18_R05` on full Weeks 19–22 (`23,254` rows, `70` positives), and from `0.833610` to `0.845181` (`+0.011571`) at `FRAUD_W19_R06` on strictly post-cutoff Weeks 20–22 (`17,520` rows, `62` positives). PR-AUC also moved above frozen baseline at `R05` (`0.181104 -> 0.187107`, `+0.006003`) and `R06` (`0.184255 -> 0.193824`, `+0.009569`).
   - **Critical caveat 1 — Uncalibrated score drift & frozen-threshold FP surge**: Under the inherited positive class weight `scale_pos_weight = 264.16791`, cumulative leaf updates shifted raw probabilities upward. While **controlled low-FPR recall** matched or slightly exceeded baseline at `FRAUD_W18_R05` (`Recall @ FPR <= 0.5%` = `22.86%` [16/70], tied; `Recall @ FPR <= 0.1%` = `20.00%` [14/70] vs baseline `18.57%` [13/70]), **false positives at the frozen baseline threshold `0.685237` climbed sharply from `933` (`4.02%`) to `2,616` (`11.28%`)** (while FN fell `46 -> 40`). Candidates therefore **require probability recalibration and threshold re-selection in Phase 6** before any promotion consideration.
   - **Critical caveat 2 — Small validation positive count & bank-level heterogeneity**: Customer-clustered bootstrap 95% confidence intervals vs the frozen baseline cross zero (`ΔROC-AUC 95% CI [-0.002038, +0.022138]` at `R05`; `[-0.001657, +0.030550]` at `R06`) because only `70` (`62` post-W19) fraud positives exist in Weeks 19–22, and `client_3` experienced a slight per-bank ROC-AUC drop (`-0.0013` at `R05`, `-0.0051` at `R06`) while `client_1` gained strongly (`+0.0240` at `R05`, `+0.0324` at `R06`).
   - **Critical caveat 3 — Deferred residual-tree growth & credit-default temporal limitation**: Residual-tree growth is explicitly deferred (`DEFERRED_TO_FUTURE_PHASE_FIXED_TOPOLOGY_ONLY`). Credit-default FL (`+90d` verification delay) legitimately skipped all weekly May 2025 cutoffs (`CREDIT_W19_SKIP`) and produced one explicitly labeled **`TEMPORALLY_NON_DEPLOYABLE`** retrospective research candidate (`CREDIT_RETRO_R01`, cutoff `2025-08-05`) that cannot be prospectively evaluated on Weeks 19–22.
   - **Critical caveat 4 — Privacy scope**: Formal differential privacy is **NOT** enabled (`differential_privacy_enabled = false`); no privacy guarantees are claimed and zero APP/NPA DP budget was consumed.

---

## A. Dataset and Feedback Evidence

### A.1 Full Reserved Weeks 13–18 Inventory & Replay Coverage

All records originate exclusively from the Phase 3/4 reserved `future_weekly_feedback` partition (`Weeks 13–18`, `2025-03-26` through `2025-05-06`). Zero validation (`Weeks 19–22`) or protected final test (`Weeks 23–27`) records were ingested into bank feedback stores.

| Metric | Transaction Fraud (`AGENTDS_TXN_FRAUD_v1`) | Credit Default (`AGENTDS_CREDIT_DEFAULT_v1`) | Combined Total |
|---|---:|---:|---:|
| Reserved Weeks 13–18 records available | 35,155 | 2,991 | 38,146 |
| Total records replayed (checkpointed batches) | 35,155 | 2,991 | 38,146 |
| Abstentions during replay | 0 | 0 | 0 |
| Matured simulated ground-truth verifications | 35,155 | 2,991 | 38,146 |
| Pending verifications at end of schedule (`2025-08-05`) | 0 | 0 | 0 |
| Matured positives (`y = 1`) | 140 (0.398%) | 275 (9.194%) | 415 |
| Matured negatives (`y = 0`) | 35,015 (99.602%) | 2,716 (90.806%) | 37,731 |
| Frozen baseline replay confusion matrix (at frozen thresholds) | TP=48, TN=33,509, FP=1,506, FN=92 | TP=261, TN=2,650, FP=66, FN=14 | — |
| Total records consumed by FL (`CONSUMED_BY_FL`) | 35,155 | 2,991 | 38,146 |
| Unconsumed FL-eligible records remaining | 0 | 0 | 0 |

### A.2 Weekly Partition & Per-Bank Positive Distribution (Weeks 13–18)

| Sim Week | Event Window | Fraud Total | Fraud Pos (`c1 / c2 / c3`) | Fraud Maturity (+7d) | Credit Total | Credit Pos (`c1 / c2 / c3`) | Credit Maturity (+90d) |
|---|---|---:|---|---:|---:|---|---:|
| Week 13 | `2025-03-26` – `2025-04-01` | 5,912 | 32 (`17 / 7 / 8`) | `2025-04-02` – `2025-04-08` | 498 | 49 (`21 / 17 / 11`) | `2025-06-24` – `2025-06-30` |
| Week 14 | `2025-04-02` – `2025-04-08` | 5,712 | 21 (`6 / 9 / 6`) | `2025-04-09` – `2025-04-15` | 497 | 45 (`21 / 14 / 10`) | `2025-07-01` – `2025-07-07` |
| Week 15 | `2025-04-09` – `2025-04-15` | 5,883 | 19 (`5 / 6 / 8`) | `2025-04-16` – `2025-04-22` | 500 | 44 (`20 / 14 / 10`) | `2025-07-08` – `2025-07-14` |
| Week 16 | `2025-04-16` – `2025-04-22` | 5,957 | 31 (`12 / 8 / 11`) | `2025-04-23` – `2025-04-29` | 498 | 44 (`20 / 15 / 9`) | `2025-07-15` – `2025-07-21` |
| Week 17 | `2025-04-23` – `2025-04-29` | 5,840 | 20 (`10 / 4 / 6`) | `2025-04-30` – `2025-05-06` | 499 | 47 (`21 / 16 / 10`) | `2025-07-22` – `2025-07-28` |
| Week 18 | `2025-04-30` – `2025-05-06` | 5,851 | 17 (`6 / 4 / 7`) | `2025-05-07` – `2025-05-13` | 499 | 46 (`20 / 16 / 10`) | `2025-07-29` – `2025-08-04` |
| **Total** | **`2025-03-26` – `2025-05-06`** | **35,155** | **140 (`56 / 38 / 46`)** | **Completed by `2025-05-14`** | **2,991** | **275 (`123 / 92 / 60`)** | **Completed by `2025-08-05`** |

*Note on exact timestamp boundary alignment*: In `FRAUD_W16_R03` (`cutoff = 2025-04-23T00:00:00`), `5,884` rows were consumed (`+1` row from Week 17's `00:00:00` boundary timestamp matching `<= cutoff`), leaving `5,839` rows for `FRAUD_W18_R05` (`5,884 + 5,839 = 11,723 = 5,883 + 5,840`), with exact sum `35,155` and zero double-counting.

### A.3 Chronological Round Schedule, Per-Bank Consumption, and Skipped Rounds

| Round ID | Model | Cutoff Sim Timestamp | Status | Participating Banks | Consumed Total (`c1 / c2 / c3`) | Positives Used | Skip Reason / Outcome |
|---|---|---|---|---|---:|---:|---|
| `FRAUD_W13_SKIP` | Fraud | `2025-04-01T23:59:59` | `INSUFFICIENT_ELIGIBLE_DATA` | `0` (none) | `0` (`0 / 0 / 0`) | 0 | Zero matured fraud labels before +7d delay elapsed (`min_samples_per_client=100`). |
| `FRAUD_W14_R01` | Fraud | `2025-04-09T00:00:00` | `ROUND_COMPLETED` | `3` (`c1, c2, c3`) | `5,912` (`1,982 / 2,062 / 1,868`) | 32 | Candidate created (`REGRESSION_DETECTED` vs baseline) |
| `FRAUD_W15_R02` | Fraud | `2025-04-16T00:00:00` | `ROUND_COMPLETED` | `3` (`c1, c2, c3`) | `5,712` (`1,859 / 1,980 / 1,873`) | 21 | Candidate created (`NO_MEASURABLE_IMPROVEMENT` vs R01) |
| `FRAUD_W16_R03` | Fraud | `2025-04-23T00:00:00` | `ROUND_COMPLETED` | `3` (`c1, c2, c3`) | `5,884` (`1,889 / 2,019 / 1,976`) | 19 | Candidate created (`NO_MEASURABLE_IMPROVEMENT` vs R02) |
| `FRAUD_W17_R04` | Fraud | `2025-04-30T00:00:00` | `ROUND_COMPLETED` | `3` (`c1, c2, c3`) | `5,957` (`1,989 / 1,999 / 1,969`) | 31 | Candidate created (`NO_MEASURABLE_IMPROVEMENT` vs R03) |
| `FRAUD_W18_R05` | Fraud | `2025-05-07T00:00:00` | `ROUND_COMPLETED` | `3` (`c1, c2, c3`) | `5,839` (`1,921 / 1,989 / 1,929`) | 20 | Candidate created (`IMPROVED_ON_DEFINED_METRICS` vs R04; caveat: FP drift at frozen threshold) |
| `FRAUD_W19_R06` | Fraud | `2025-05-14T00:00:00` | `ROUND_COMPLETED` | `3` (`c1, c2, c3`) | `5,851` (`1,885 / 2,037 / 1,929`) | 17 | Candidate created (`NO_MEASURABLE_IMPROVEMENT` vs R05; +0.0033 ROC-AUC) |
| `CREDIT_W19_SKIP` | Credit | `2025-05-14T00:00:00` | `INSUFFICIENT_ELIGIBLE_DATA` | `0` (none) | `0` (`0 / 0 / 0`) | 0 | Zero matured credit labels under +90d delay. |
| `CREDIT_RETRO_R01` | Credit | `2025-08-05T00:00:00` | `ROUND_COMPLETED` | `3` (`c1, c2, c3`) | `2,991` (`971 / 1,064 / 956`) | 275 | Retrospective experiment (`TEMPORALLY_NON_DEPLOYABLE`) |

*Per-bank positivity check*: Every participating bank in all 6 completed fraud rounds had between `4` and `17` fraud positives (minimum observed was `4` positives for `client_2` in Weeks 17 and 18). With `min_positives_per_client = 1` and `min_total_positives_round = 3`, all three banks cleared minimum-participation guards on every matured week. Note that `4–17` positives per bank per week is still statistically sparse, directly motivating the strong L2 damping (`λ = 25.0`), per-tree step normalization, and leaf delta clipping (`±0.05`).

---

## B. Federated Learning Implementation

### B.1 Algorithm, Transport, and Scope

- **Aggregation Strategy ID**: `FIXED_TOPOLOGY_SUFFICIENT_STATS_LEAF_REFIT_v1` ([`leaf_math.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/research_fl/leaf_math.py))
- **Coordinator Transport Mode**: `DIRECT_ISOLATED_COORDINATOR_SUFFICIENT_STATS` ([`coordinator.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/research_fl/coordinator.py)) — direct in-process isolated client/coordinator execution without Flower RPC networking.
- **Residual-Tree Growth Status**: `DEFERRED_TO_FUTURE_PHASE_FIXED_TOPOLOGY_ONLY` — zero new trees are appended in Phase 5; all tree split structures, feature indices, thresholds, and leaf counts remain strictly identical (`topology_invariant = true`, verified by SHA-256 topology fingerprint on every round).
- **Differential Privacy Status**: `differential_privacy_enabled = false` — no DP noise, clipping sensitivity proofs, or privacy accounting are claimed in Phase 5; existing APP/NPA DP budgets remain untouched.

### B.2 Bank-Local Training Mathematics & Federated Aggregation

Each bank client $k \in \{\text{client\_1}, \text{client\_2}, \text{client\_3}\}$ ([`client.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/research_fl/client.py)) reads **only** its own SQLite feedback store (`bank_client_k.db`), reconstructs the exact frozen Phase 3 feature matrix $X_k$ (`26` features for fraud; `22` features for credit) via [`prepare_research_dataframe()`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/research_inference.py), and evaluates the current parent LightGBM booster $F^{(r-1)}$ locally:

1. **Raw Margin & Probability**:
   $$s_i = F^{(r-1)}(x_i), \qquad p_i = \sigma(s_i) = \frac{1}{1 + e^{-s_i}}$$
2. **Weighted Binary Cross-Entropy First & Second Derivatives** (matching frozen Phase 3 class weights $w_+ = 264.16791$ for fraud and $w_+ = 9.74955$ for credit, $w_- = 1.0$):
   $$w_i = y_i w_+ + (1 - y_i), \qquad g_i = w_i (p_i - y_i), \qquad h_i = w_i \cdot \max\!\big(p_i (1 - p_i),\, 10^{-6}\big)$$
3. **Local Leaf Sufficient Statistics** (mapped via `booster.predict(X_k, pred_leaf=True)` across all $T$ trees and leaves $j \in \{0,\dots,L_t-1\}$):
   $$G_{k,t,j} = \sum_{i \in \mathcal{I}_{k,t,j}} g_i, \qquad H_{k,t,j} = \sum_{i \in \mathcal{I}_{k,t,j}} h_i, \qquad N_{k,t,j} = |\mathcal{I}_{k,t,j}|$$
   Only the aggregate arrays $(G_k, H_k, N_k)$ and scalar summary metadata leave bank $k$. No raw transactions, features, customer IDs, or labels are sent to the coordinator.
4. **Exact Federated Aggregation & Shared-Tree Leaf Refit**:
   $$G_{t,j} = \sum_{k \in \mathcal{P}} G_{k,t,j}, \qquad H_{t,j} = \sum_{k \in \mathcal{P}} H_{k,t,j}, \qquad N_{t,j} = \sum_{k \in \mathcal{P}} N_{k,t,j}$$
   $$\eta_{\text{eff}} = \frac{\eta_{\text{base}}}{T} \quad (\eta_{\text{base}} = 0.20,\; T_{\text{fraud}} = 68 \Rightarrow \eta_{\text{eff}} = 0.00294118;\; T_{\text{credit}} = 250 \Rightarrow \eta_{\text{eff}} = 0.0008)$$
   $$\Delta v_{t,j} = \text{clip}\!\left(-\eta_{\text{eff}} \frac{G_{t,j}}{H_{t,j} + \lambda},\; -0.05,\; +0.05\right), \qquad \lambda = 25.0$$
   $$v^{(r)}_{t,j} = v^{(r-1)}_{t,j} + \Delta v_{t,j} \quad \text{applied via native C++ } \texttt{Booster.set\_leaf\_output}(t, j, v^{(r)}_{t,j})$$
5. **Serialization Integrity**: Models are written atomically using UTF-8 LF bytes (preserving LightGBM's exact `tree_sizes=` byte offsets on Windows), reloaded from disk, and checked for zero leaf roundtrip error (`max_leaf_roundtrip_error = 0.0`).

### B.3 Feature-Schema Consistency, Model Hashes, and Genuine Parameter Changes

- **Schema Invariance**: Both models use the exact frozen Phase 3 feature lists (`26` fraud features, `22` credit features) with identical column order, imputation defaults, and LightGBM booster input dimensions.
- **Frozen Baseline SHA-256 Hashes (Verified Unchanged Before & After Run)**:
  - `AGENTDS_TXN_FRAUD_v1/model.txt`: `a1f478e08aa0002f25759822b494cc36fcc3b14db09a2c8897505522518d6f51` (Topology SHA-256: `47f06e22463b4e0f0c5bd261611ba4141875ec3ff5fa040ec42624a2c503fdce`, `68` trees, `806` leaves)
  - `AGENTDS_CREDIT_DEFAULT_v1/model.txt`: `932a04a0eef3bab816d7ebdc805a0b2dea7dd95b13559faa2f0b959570271e47` (Topology SHA-256: `902900afb66f24069668054444f1ec123cb88a269631e972d5ffc97a86f3f72f`, `250` trees, `2,838` leaves)
  - `NPA_REF_LGBM_50` (`serving/npa_model/npa_lgbm_model.txt`): `629801708f451c677c0d24daf1c33be2d515feb7520772f790777577ec7b82b0`

| Round / Candidate ID | Candidate Artifact SHA-256 (prefix) | Leaves Updated / Total | Max $|\Delta v|$ | $\|\Delta v\|_2$ | Directional Derivative $G \cdot \Delta v$ | Clipped Leaves | Roundtrip Error |
|---|---|---:|---:|---:|---:|---:|---:|
| `FRAUD_W14_R01` | `135494bb0d72...` | 755 / 806 | 0.014949 | 0.075126 | -143.91 | 0 | 0.0 |
| `FRAUD_W15_R02` | `66a65a6dc158...` | 744 / 806 | 0.015506 | 0.064234 | -106.03 | 0 | 0.0 |
| `FRAUD_W16_R03` | `d180f3c0f822...` | 746 / 806 | 0.015921 | 0.068089 | -118.23 | 0 | 0.0 |
| `FRAUD_W17_R04` | `f82f4e9aa21b...` | 748 / 806 | 0.013880 | 0.074940 | -149.25 | 0 | 0.0 |
| `FRAUD_W18_R05` | `c8a3788b7bc2...` | 735 / 806 | 0.012465 | 0.055563 | -85.46 | 0 | 0.0 |
| `FRAUD_W19_R06` | `db395e169d44...` | 733 / 806 | 0.021283 | 0.066697 | -94.33 | 0 | 0.0 |
| `CREDIT_RETRO_R01` | `156c35da4e45...` | 2,812 / 2,838 | 0.000730 | 0.012211 | -10.90 | 0 | 0.0 |

Every completed round produces a unique SHA-256 model hash, strictly negative directional descent derivative ($G \cdot \Delta v < 0$) on the aggregated local feedback objective, zero leaf clipping, zero roundtrip serialization drift, and 100% unchanged tree topology.

---

## C. Fraud-Model Evaluation (Strictly Permissible Weeks 19–22 Validation)

### C.1 Temporal Validity & Scope

- Evaluation runs **exclusively** on permissible `Weeks 19–22` (`2025-05-07` through `2025-06-03`, `23,254` transactions, `70` fraud positives across `500` customers).
- **Protected Final Test (`Weeks 23–27`) was NEVER accessed or loaded** (`protected_test_accessed = false`).
- **Strict Prospective Cutoff Enforcement**:
  - Rounds `FRAUD_W14_R01` through `FRAUD_W18_R05` have cutoffs $\le$ `2025-05-07T00:00:00`, so **all `23,254` Weeks 19–22 rows (`70` positives) are strictly prospective**.
  - Round `FRAUD_W19_R06` has cutoff `2025-05-14T00:00:00` (inside Week 20), so its primary prospective evaluation uses **only `17,520` post-cutoff Weeks 20–22 rows (`62` positives)**; full Weeks 19–22 is isolated strictly as a secondary diagnostic comparison.

### C.2 Cumulative Comparison vs. Frozen Baseline (`AGENTDS_TXN_FRAUD_v1.0.0`)

| Model / Round | Prospective Window (Rows / Pos) | ROC-AUC (Δ vs Base) | ROC 95% CI (Clustered) | PR-AUC (Δ vs Base) | PR 95% CI (Clustered) | Recall @ FPR≤0.5% (TP) | Recall @ FPR≤0.1% (TP) | Frozen `0.685237` (TP / FP / FN / FA per 10k) |
|---|---|---:|---|---:|---|---:|---:|---|
| **Frozen Baseline** | W19–W22 (`23,254 / 70`) | `0.830344` (ref) | — | `0.181104` (ref) | — | `22.86%` (16) | `18.57%` (13) | `24 / 933 / 46` (`402.43`/10k) |
| `FRAUD_W14_R01` | W19–W22 (`23,254 / 70`) | `0.833376` (`+0.003032`) | `[-0.0007, +0.0102]` | `0.169194` (`-0.011910`) | `[-0.0359, +0.0001]` | `21.43%` (15) | `15.71%` (11) | `24 / 1,234 / 46` (`532.26`/10k) |
| `FRAUD_W15_R02` | W19–W22 (`23,254 / 70`) | `0.833148` (`+0.002804`) | `[-0.0020, +0.0101]` | `0.167376` (`-0.013728`) | `[-0.0392, +0.0002]` | `21.43%` (15) | `15.71%` (11) | `24 / 1,617 / 46` (`697.46`/10k) |
| `FRAUD_W16_R03` | W19–W22 (`23,254 / 70`) | `0.833730` (`+0.003386`) | `[-0.0027, +0.0111]` | `0.176066` (`-0.005038`) | `[-0.0269, +0.0076]` | `21.43%` (15) | `15.71%` (11) | `27 / 1,986 / 43` (`856.63`/10k) |
| `FRAUD_W17_R04` | W19–W22 (`23,254 / 70`) | `0.836439` (`+0.006095`) | `[-0.0021, +0.0161]` | `0.170727` (`-0.010377`) | `[-0.0351, +0.0024]` | `21.43%` (15) | `15.71%` (11) | `29 / 2,558 / 41` (`1,103.35`/10k) |
| **`FRAUD_W18_R05`** | **W19–W22 (`23,254 / 70`)** | **`0.838559` (`+0.008215`)** | `[-0.0020, +0.0221]` | **`0.187107` (`+0.006003`)** | `[-0.0093, +0.0261]` | **`22.86%` (16)** | **`20.00%` (14)** | **`30 / 2,616 / 40` (`1,128.36`/10k)** |
| **Frozen Baseline** *(W20–22)* | W20–W22 (`17,520 / 62`) | `0.833610` (ref) | — | `0.184255` (ref) | — | `22.58%` (14) | `17.74%` (11) | `21 / 724 / 41` (`414.71`/10k) |
| **`FRAUD_W19_R06`** | **W20–W22 (`17,520 / 62`)** | **`0.845181` (`+0.011571`)** | `[-0.0017, +0.0306]` | **`0.193824` (`+0.009569`)** | `[-0.0024, +0.0252]` | **`22.58%` (14)** | **`17.74%` (11)** | **`26 / 1,905 / 36` (`1,091.19`/10k)** |

### C.3 Low-FPR Operating Points, Confusion Matrices, and the FP/FN Calibration Trade-Off

Comparing **Frozen Baseline** vs **`FRAUD_W18_R05`** on the identical `23,254`-row Weeks 19–22 cohort (`70` positives, `23,184` negatives):

| Operating Point | Model | Threshold | TP | FP | TN | FN | Precision | Recall | FPR | False Alerts / 10k Legit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Primary (`0.685237`) | Baseline | `0.685237` | 24 | 933 | 22,251 | 46 | 2.51% | 34.29% | 4.02% | 402.43 |
| Frozen Primary (`0.685237`) | `FRAUD_W18_R05` | `0.685237` | 30 | **2,616** | 20,568 | 40 | 1.13% | 42.86% | **11.28%** | **1,128.36** |
| Frozen Strict (`0.801506`) | Baseline | `0.801506` | 15 | 102 | 23,082 | 55 | 12.82% | 21.43% | 0.44% | 44.00 |
| Frozen Strict (`0.801506`) | `FRAUD_W18_R05` | `0.801506` | 20 | **628** | 22,556 | 50 | 3.09% | 28.57% | **2.71%** | **270.88** |
| **Controlled FPR ≤ 0.5%** | Baseline | `0.807027` | 16 | 115 | 23,069 | 54 | 12.21% | 22.86% | 0.496% | 49.60 |
| **Controlled FPR ≤ 0.5%** | `FRAUD_W18_R05` | `0.856198` | 16 | 114 | 23,070 | 54 | 12.31% | 22.86% | 0.492% | 49.17 |
| **Controlled FPR ≤ 0.1%** | Baseline | `0.824052` | 13 | 23 | 23,161 | 57 | 36.11% | 18.57% | 0.099% | 9.92 |
| **Controlled FPR ≤ 0.1%** | `FRAUD_W18_R05` | `0.868171` | **14** | 23 | 23,161 | **56** | **37.84%** | **20.00%** | 0.099% | 9.92 |

**Root-Cause Diagnosis of the FP/FN Trade-Off**:
Notice that the threshold required to hold `FPR <= 0.5%` shifted upward from `0.8070` (baseline) to `0.8562` (`FRAUD_W18_R05`), and for `FPR <= 0.1%` from `0.8241` to `0.8682`. That `+0.045–0.050` probability shift occurs because applying weighted logistic Newton leaf updates with `scale_pos_weight = 264.16791` pushes leaf log-odds upward across rounds. Consequently:
- **At fixed legacy thresholds (`0.685237`, `0.801506`)**, false alerts nearly tripled (`402 -> 1,128` per 10k legit; `44 -> 271` per 10k legit) even though false negatives fell (`46 -> 40`; `55 -> 50`). Deploying any candidate at the legacy threshold without recalibration would overwhelm SOC analysts.
- **At controlled FPR (`<=0.5%`, `<=0.1%`)**, rank-ordering held steady or marginally improved (`+1` TP at `FPR <= 0.1%` for `R05`; tied at `R06`), confirming that the underlying ranking signal improved while probability calibration drifted.

### C.4 Bank-Level Heterogeneity (vs. Frozen Baseline)

| Bank | `FRAUD_W18_R05` (W19–W22: Rows / Pos) | Baseline -> R05 ROC-AUC (Δ) | Baseline -> R05 PR-AUC (Δ) | `FRAUD_W19_R06` (W20–W22: Rows / Pos) | Baseline -> R06 ROC-AUC (Δ) | Baseline -> R06 PR-AUC (Δ) |
|---|---|---|---|---|---|---|
| `client_1` | `7,565 / 28` | `0.8270 -> 0.8510` (`+0.0240`) | `0.4363 -> 0.4514` (`+0.0151`) | `5,662 / 26` | `0.8272 -> 0.8596` (`+0.0324`) | `0.4366 -> 0.4500` (`+0.0134`) |
| `client_2` | `7,994 / 17` | `0.8149 -> 0.8153` (`+0.0005`) | `0.0057 -> 0.0057` (`0.0000`) | `5,994 / 17` | `0.8192 -> 0.8202` (`+0.0010`) | `0.0077 -> 0.0078` (`+0.00003`) |
| `client_3` | `7,695 / 25` | `0.8430 -> 0.8417` (`-0.0013`) | `0.0736 -> 0.0451` (`-0.0285`) | `5,864 / 19` | `0.8530 -> 0.8479` (`-0.0051`) | `0.0727 -> 0.0753` (`+0.0026`) |

*Finding*: Gains are concentrated in `client_1`, neutral in `client_2`, and slightly negative in ROC-AUC on `client_3` (`-0.0013` at `R05`, `-0.0051` at `R06`).

### C.5 Uncertainty & Sample-Size Limitations

- Only `70` total fraud positives (`62` post-Week 19) exist across `500` customers in Weeks 19–22 (`17–28` positives per bank).
- Using `n = 200` customer-clustered bootstrap replicates (`seed = 42`):
  - `FRAUD_W18_R05` vs Frozen Baseline: `ΔROC-AUC = +0.008215` (95% CI `[-0.002038, +0.022138]`, `P(Δ > 0) = 90.5%`); `ΔPR-AUC = +0.006003` (95% CI `[-0.009340, +0.026093]`, `P(Δ > 0) = 62.5%`).
  - `FRAUD_W19_R06` vs Frozen Baseline: `ΔROC-AUC = +0.011571` (95% CI `[-0.001657, +0.030550]`, `P(Δ > 0) = 93.5%`); `ΔPR-AUC = +0.009569` (95% CI `[-0.002352, +0.025180]`, `P(Δ > 0) = 91.5%`).
  - Step-over-step `FRAUD_W19_R06` vs `FRAUD_W18_R05`: `ΔROC-AUC = +0.003326` (95% CI `[+0.000465, +0.007920]`, `P(Δ > 0) = 100.0%`), though `ΔPR-AUC = -0.001149`.
- Because cumulative 95% confidence intervals against the frozen baseline cross zero and low-FPR recall changes by only `0–1` true positives, **Phase 5 does NOT claim statistically decisive fraud-detection superiority** — only genuine federated convergence with positive directional rank-ordering trends that warrant calibrated Phase 6 evaluation.

---

## D. Credit-Default Secondary Track Status

### D.1 Maturation Chronology & Honest Weekly Skip

- Credit-default observations (`2,991` records, `275` defaults across Weeks 13–18: `2025-03-26` to `2025-05-06`) enforce a strict **+90-day verification delay** (`maturity_dates` spanning `2025-06-24` through `2025-08-04`).
- At `CREDIT_W19_SKIP` (`2025-05-14T00:00:00`), **0 credit labels had matured**. The coordinator honestly recorded `INSUFFICIENT_ELIGIBLE_DATA` with zero candidate creation and zero state corruption.

### D.2 Retrospective Research Experiment (`CREDIT_RETRO_R01`)

- Advancing the simulation clock **only** (zero Weeks 19–27 events ingested) to `2025-08-05T00:00:00` released all `2,991` matured Weeks 13–18 credit verifications (`client_1`: 971, `client_2`: 1,064, `client_3`: 956; `275` defaults).
- Executing `CREDIT_RETRO_R01` genuinely updated `2,812 / 2,838` leaves across `250` trees (`max |Δv| = 0.000730`, `||Δv||_2 = 0.012211`, `G · Δv = -10.90`, `max_leaf_roundtrip_error = 0.0`, unique SHA-256 `156c35da4e45...`).
- **Explicit Temporal Restriction (`TEMPORALLY_NON_DEPLOYABLE`)**: Because the training cutoff `2025-08-05` occurs **after** the entire permissible Weeks 19–22 validation window (`2025-05-07` to `2025-06-03`), `prospective_rows = 0` and the candidate is permanently flagged `TEMPORALLY_NON_DEPLOYABLE`.
- **Diagnostic-Only Retrospective Check (NOT Prospective Evidence)**: On chronological-prior W19–W22 (`1,988` rows, `184` positives), ROC-AUC moved `0.983748 -> 0.983878` (`+0.000130`) and PR-AUC `0.859557 -> 0.861054` (`+0.001497`), with zero confusion-matrix changes at `0.668636` (`TP=173, FP=45, FN=11, TN=1,759`) or low-FPR operating points (`36.41%` @ 0.5% FPR; `16.85%` @ 0.1% FPR).
- **Requirements for Prospective Credit Validation**: A future evaluation window strictly post-dating `2025-08-05` (beyond the current 27-week AgentDS timeline, which ends `2025-07-08`) or an external multi-quarter credit cohort is required before any credit FL candidate can be prospectively validated or promoted.

---

## E. Reliability, Isolation, and Verification Audit

- **Idempotency**: Re-submitting an existing `round_id` (`FRAUD_W14_R01`) returns the stored manifest immediately (`idempotent_replay = true`) with zero duplicate artifact creation and zero re-consumption of feedback (`idempotency_verified = true`).
- **Atomic Consumption & Failure Recovery**: Feedback rows transition strictly `UNCONSUMED -> RESERVED (round_id) -> CONSUMED_BY_FL (round_id)`. Automated tests verified that forced mid-round failures and skipped rounds roll back all `RESERVED` rows back to `UNCONSUMED` across all bank SQLite stores with zero orphaned reservations or partial artifacts.
- **Consumption Audit**: Across `client_1` (`12,496`), `client_2` (`13,150`), and `client_3` (`12,500`), all `38,146` replayed records are `CONSUMED_BY_FL` with zero unconsumed leftovers and exact per-round reconciliation.
- **Registry, Storage & Baseline Isolation**:
  - Phase 5 FL artifacts live exclusively under [`models/research/agentds/fl_runs/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/fl_runs/).
  - [`models/research/agentds/registry.json`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/research/agentds/registry.json), Phase 3 frozen baselines, Phase 4 store ([`serving/research_data/agentds/`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/research_data/agentds/)), production APP/NPA models (`APP_B_v1`, `APP_FL_v1`, `NPA_REF_LGBM_50`), `app_fl/`, `npa_fl/`, and `serving/soc/` remain **100% unmodified** (`serving_baseline_modified = false`, `auto_promotion_enabled = false`).
  - **Zero Protected-Test Access**: `ValidationEvaluator` slices source tables at `week <= 22` prior to feature construction (`protected_test_accessed = false`).
  - **Zero Frontend Changes**: `git status --short` confirms zero edits anywhere under `frontend/`.
  - **Local-Research-Gated Backend Endpoints**: Mounted in [`serving/main.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/main.py) via [`serving/routing/research_fl/api.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/serving/routing/research_fl/api.py) (`/api/v1/soc/research/fl/{status,rounds,rounds/{round_id},rounds/execute,candidates}`), returning HTTP `403` when `SAFARI_ENV=production`.
- **Automated Test Results — 86 / 86 PASS (0 Failures)**:
  - [`tests/test_phase5_weekly_fl.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/tests/test_phase5_weekly_fl.py): **3 / 3 PASS** (math/leaf-refit/topology/roundtrip, end-to-end 3-bank FL + skip + rollback + idempotency + baseline hash + protected-test guard, FastAPI endpoints + production HTTP 403 gating).
  - Full regression across all 7 existing backend test suites (`test_phase4_bank_simulation.py` 3, `test_phase3_agentds_inference.py` 6, `test_phase2_bidirectional_routing.py` 11, `test_r1_agentds_routing.py` 12, `test_d1_soc_mvp.py` 9, `test_stage4_serving_integration.py` 28, `test_s1_npa_serving_integration.py` 14): **83 / 83 PASS**.

---

## F. Phase 6 Readiness (Validation, Calibration & Promotion Governance)

1. **Trained Candidates Created (`7` Total)**:
   - Fraud FL chain (`6` candidates): `AGENTDS_TXN_FRAUD_FL_FRAUD_W14_R01` through `AGENTDS_TXN_FRAUD_FL_FRAUD_W19_R06`.
   - Credit FL retrospective experiment (`1` candidate): `AGENTDS_CREDIT_DEFAULT_FL_CREDIT_RETRO_R01`.
2. **Candidates Eligible for Formal Phase 6 Validation**:
   - **`AGENTDS_TXN_FRAUD_FL_FRAUD_W18_R05`** (primary prospective candidate covering full Weeks 19–22, `ROC-AUC = 0.838559`, `PR-AUC = 0.187107`, `Recall@0.1%FPR = 20.00%`) and **`AGENTDS_TXN_FRAUD_FL_FRAUD_W19_R06`** (latest candidate with highest ROC-AUC `0.845181` and PR-AUC `0.193824` on post-cutoff Weeks 20–22) — **strictly after Phase 6 probability calibration and threshold re-selection** on Weeks 19–22 before any single-shot Weeks 23–27 final evaluation.
3. **Candidates Lacking Sufficient Evaluation Evidence**:
   - `AGENTDS_TXN_FRAUD_FL_FRAUD_W14_R01`–`R04`: Regressed in PR-AUC (`-0.005` to `-0.014`) and low-FPR recall relative to frozen baseline; retained for lineage only, not promotion.
   - `AGENTDS_CREDIT_DEFAULT_FL_CREDIT_RETRO_R01`: Permanently ineligible for promotion (`TEMPORALLY_NON_DEPLOYABLE`, `0` prospective validation rows).
4. **Pre-Registered Performance Gates Recommended for Phase 6**:
   - **Calibration & Alert-Volume Gate**: Post-calibration (Platt/isotonic on W19–W22) operating threshold must maintain `FPR <= 0.5%` (`<= 50` false alerts / 10k legit) and `FPR <= 0.1%` (`<= 10` false alerts / 10k legit) without alert-volume inflation relative to frozen baseline.
   - **Primary Effectiveness Gate**: Non-inferiority on `PR-AUC` (`ΔPR-AUC >= 0.0` or lower 95% CI `>= -0.005`), positive `ΔROC-AUC > 0`, and `Recall @ FPR <= 0.5%` $\ge$ frozen baseline (`>= 22.86%`).
   - **Per-Bank Guardrail Gate**: No participating bank (`client_1`, `client_2`, `client_3`) may suffer `ΔROC-AUC < -0.01` or `FPR` violation exceeding `1.25x` its baseline rate.
   - **Integrity & Governance Gate**: Immutable SHA-256 lineage, verified zero protected-test leakage prior to final lockbox evaluation, manual human sign-off, and rollback capability to frozen `AGENTDS_TXN_FRAUD_v1.0.0`.
5. **Requirements Before Approval & Promotion**:
   - (a) Probability recalibration + threshold refit on Weeks 19–22 to eliminate the `scale_pos_weight = 264.17` score shift (or unweighted/calibrated local FL step variant in Phase 6).
   - (b) Single-shot, lockbox evaluation on sealed Weeks 23–27 **only** after Phase 6 gates and calibration parameters are frozen.
   - (c) Formal registry promotion workflow (`candidate -> shadow -> active`) with instant rollback and explicit dashboard disclosure (Phase 7).
6. **Need for Additional Feedback / Later Evaluation Period**:
   - For **fraud**: Weeks 19–22 contains only `70` positives (`17–28` per bank); unsealing Weeks 23–27 once in Phase 6 will provide final holdout confirmation, and longer multi-month feedback horizons (or residual-tree FL in a future phase) are needed for statistically narrow CIs.
   - For **credit default**: A post-`2025-08-05` prospective evaluation horizon is **mandatory**; the existing 27-week AgentDS timeline cannot prospectively validate a 90-day delayed credit FL round.
