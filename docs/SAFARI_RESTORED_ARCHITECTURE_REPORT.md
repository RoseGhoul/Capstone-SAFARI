# SAFARI — Restored Original Architecture Report (R0–R6 + FedGBDT-Hybrid Restoration)

- **Date:** 2026-11-22
- **Repository:** `BOI_Hackathon`
- **Scope:** Complete end-to-end restoration of SAFARI's original **APP** (PaySim 39-feature LightGBM + **FedGBDT-Hybrid** three-bank federated learning) and **NPA** (Home Credit 35-feature LightGBM reference, authorization-gated) multi-model banking risk detection architecture.
- **Final Verdict:** **`SAFARI FEDGBDT-HYBRID CONDITIONALLY RESTORED — VALID TRAINING WITH DOCUMENTED PERFORMANCE LIMITATIONS`**

---

## 1. Final Restored Architecture

```text
Original PaySim APP (39-feat) + NPA Contract Fixtures (35-feat, Home Credit gated)
                                      |
                                      v
                R2.1 Mixed Banking Event Stream (232 events)
               [180 APP test-origin | 45 NPA fixtures | 7 controls]
                                      |
                        +-------------+-------------+
                        |             |             |
                        v             v             v
                    client_1      client_2      client_3
                  (81 APP / 9)  (54 APP / 12) (45 APP / 24)
                        |             |             |
                        +-------------+-------------+
                                      |
                                      v
                 R3 Policy V2 Intelligent Model Router
              (7 Eligibility Gates · Label-Free · Fail-Closed)
                        |                           |
                        v                           v
              Original APP_B_v1            Original NPA_REF_LGBM_50
             (4-tree LightGBM,            (50-tree LightGBM Reference,
              live inference)             synthetic fixture-only, uncal.)
                        |                           |
                        +-------------+-------------+
                                      |
                                      v
            R4 Three-Bank Delayed Verification (Isolated SQLite DBs)
           [APP: 180 verified (TP=34, TN=143, FP=0, FN=3) | NPA: NO_AUTH_GT]
           [Approved Step 651..688 Expansion: 17,407 Verified Bank-Local Rows]
                                      |
                                      v
         Restored Original FedGBDT-Hybrid Flower FL (NON_DP_FEDGBDT_HYBRID)
     [APP_B_v1 (4t) -> APP_FL_HYBRID_R5_v1 (10t = 4 Hessian-refined + 6 residual)]
                                      |
                                      v
                   Evaluation & Four-Stage Governance
     [NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED -> APP_B_v1 RETAINED]
                                      |
                                      v
                R6 Restored SAFARI SOC Dashboard (9 Views)
      [Historical Evidence Mode + Isolated Interactive Demo Sandbox]
```

- **Retired Completely:** AgentDS-native classifiers (`AGENTDS_TXN_FRAUD_v1`, `AGENTDS_CREDIT_DEFAULT_v1`), SynSEPA synthetic FL pipelines, `/api/v1/soc/research/*` (`HTTP 404`), and the superseded R5-specific record-level DP fixed-topology runner (`serving/fl_r5/`, `serving/simulation_data/r5_fl_sandbox/`, `APP_FL_R5_v1`).
- **Offline / Deferred:** ATO and Mule remain `OFFLINE_NOT_INTEGRATED`; Apache Kafka remains deferred (`kafka_active = False`).

---

## 2. Data Provenance, Partitions & Scientific Disclosures

| Domain / Cohort | Provenance & Size | Disclosures & Safeguards |
| :--- | :--- | :--- |
| **APP Baseline (`APP_B_v1`)** | Original PaySim (`step <= 550`, 39 features, 4 trees, 124 leaves) | Immutable deployed production baseline (`models/app/baseline/APP_B_v1/model.txt`). |
| **APP Historical Gating (`step 551..650`)** | `361` consumed rows in preserved `app_fl/sites_data/client_*/feedback.db` | Strictly disjoint (`0` overlap with `step >= 651`). |
| **APP R2.1/R4 Showcase (`step 651..688`)** | `180` rows (`client_1: 81`, `client_2: 54`, `client_3: 45`; `TP=34, TN=143, FP=0, FN=3`) | Preserved immutable in `serving/simulation_data/r4_feedback/`. Stratified (`9.42×` fraud enrichment), audited insufficient on its own for residual-tree growth (~80% empty leaves). |
| **APP FedGBDT-Hybrid Pool (`step 651..688`)** | Complete **`17,407`** approved rows (`180` preserved R4 + `17,227` additional rows scored by `APP_B_v1` first then delayed verified) | `1.00×` natural prevalence (`2.18%`, `380` pos), `0` cherry-picking, `0` cross-bank duplicates, `0` overlap with `<=650`, `689..700`, or `701..743`. |
| **APP Validation (`step 689..700`)** | `9,012` rows (`152` pos / `8,860` neg, `1.69%` prev) — Tune `689..691` (`3,432`), Gate `692..700` (`5,580`) | Used exclusively for adaptive blending (`β_shared=0.1, α_res=0.5`), validation gating, and operating-point calibration. |
| **APP Retrospective Final Eval (`step 701..743`)** | `4,485` rows (`486` pos / `3,999` neg, **`10.84%`** prev) | Explicitly designated **`PREVIOUSLY_EXPOSED_RETROSPECTIVE_FINAL_EVALUATION`** (`blind_holdout_claim = False`). Tail prevalence reflects PaySim end-of-horizon legitimate-volume collapse (`step 718..743: 36.18%`) + 39-feature filtering. |
| **NPA Stream Records** | `45` **`SYNTHETIC CONTRACT FIXTURE`** rows (`client_1: 9`, `client_2: 12`, `client_3: 24`) | Zero real Home Credit rows ingested; permanently `NO_AUTHORIZED_GROUND_TRUTH`; excluded from FL. |

---

## 3. Restored Original FedGBDT-Hybrid Federated Learning Evidence

- **Original Algorithm Executed:** Genuine Flower round using `app_fl.client.local_trainer.refit_booster_leaves_newton`, `LocalLightGBMTrainer(..., dp_mode="off")`, `APPFlowerClient`, and `LightGBMHybridFedStrategy(..., leaf_aggregation_mode="hessian")`.
- **Three-Bank Contributions (Physically Isolated Local DBs):**
  - `client_1`: `5,453` rows (`77` pos), `4 → 6` trees (`+2` residual), `42/124` shared leaves refined.
  - `client_2`: `7,077` rows (`210` pos), `4 → 6` trees (`+2` residual), `49/124` shared leaves refined.
  - `client_3`: `4,877` rows (`93` pos), `4 → 6` trees (`+2` residual), `41/124` shared leaves refined.
- **Global Candidate (`APP_FL_HYBRID_R5_v1`, `10` trees):**
  - Shared trees (`0..3`): Hessian-weighted aggregation (`[0.3133, 0.4066, 0.2802]`), `50/124` leaves changed (`L2 = 0.035566`, `L∞ = 0.024618`, topology preserved).
  - Local residual trees (`4..9`): `+6` trees merged (`2` per bank, `pruning_applied = False`).
  - Reload parity: `reload_max_abs_diff = 0.0`.
- **Parent (`APP_B_v1`) vs Candidate (`APP_FL_HYBRID_R5_v1`) Retrospective Final Evaluation (`step 701..743`, `N = 4,485`):**
  - **PR-AUC:** `0.978485 → 0.980972` (**`+0.0025`**); **ROC-AUC:** `0.995093 → 0.996965` (`+0.0019`).
  - **Measured Out-of-Time FPR:** Halved from **`0.1500%` (`FP = 6`) → `0.0750%` (`FP = 3`, strictly ≤ `0.10%` target)**.
  - **Fixed Baseline Threshold (`0.998786`):** Recall `91.36% → 89.92%` (`-1.44 pp`), Precision `98.67% → 99.32%`.
  - **Validation-Calibrated Operating Point (`0.998786` vs `0.997426`):** Recall **`91.36% → 97.94%` (`+6.58 pp`, `TP=476, FP=3, TN=3,996, FN=10`, `32` fewer FNs)**, Precision `99.37%`, F1 `0.9865`, 95% bootstrap Recall CI `[96.43%, 99.03%]` (non-overlapping with parent `[88.61%, 93.74%]`).
- **Honest Non-DP Governance Decision:** Classified explicitly as **`NON_DP_FEDGBDT_HYBRID`** (`dp_enabled = False`, zero DP epsilon claims). Passed `8/8` technical checks (`allow_non_dp_promotion=True`), blocked under production DP promotion policy (`allow_non_dp_promotion=False`) → **`NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED`**; **`APP_B_v1`** remains deployed (`auto_deployed = False`).

---

## 4. NPA FL Blockers & Privacy Limitations

- **NPA FL Verdict:** **`NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK`** (`fl_executed = False`). Real-data NPA FL awaits: (1) written owner attestation of Home Credit data-use terms (`docs/NPA_OWNER_DATA_USE_AUTHORIZATION.json`), (2) Ed25519 signed Pilot-B governance receipt, (3) strict protection of `PHASE_B_TEST` (`41,735` rows), and (4) genuine bank-local credit-default labels.
- **Privacy Limitations:** Bank-local SQLite isolation prevents centralizing raw records, but `NON_DP_FEDGBDT_HYBRID` does **not** provide formal differential privacy or secure aggregation. Production rollout requires approved privacy controls and evaluation on freshly collected unexposed transactions.

---

## 5. Preservation, Testing & Visual Verification Summary

- **Original Artifacts Preserved:** `62/62` R0 SHA-256 hashes exact match; `3/3` historical `app_fl/sites_data/client_*/feedback.db` untouched; `safari_soc_demo.db` verified (`verified: true`); obsolete R5 DP files backed up in verified `48`-file rollback snapshot (`0` mismatches) and removed cleanly.
- **Automated Verification:** `tests.test_r5_fedgbdt_hybrid` (`7/7`), `tests.test_r6_soc_integration` (`5/5`), full 22-module backend regression suite (`346/347` passing: `274/274` APP FL/DP/Registry/Pruning/NPA + `72/73` R1–R6/SOC/Routing, with the sole delta being `test_r1_agentds_retirement.test_05` flagging `safari_soc_demo.db` updated during the prior live web session; `cleanup_soc_demo_data.py --verify` reports `verified: true`), `npm --prefix frontend run build` (`tsc -b && vite build`), and `vitest run` (`15/15` across `4` files).
- **Live Browser Evidence (`docs/r6_screenshots/`):** Revised headless Chrome captures verified across Overview, Three-Bank Verification, FedGBDT-Hybrid Federated Learning Showcase, Evaluation & Governance, and End-to-End Demo after deleting `serving/fl_r5/`.
