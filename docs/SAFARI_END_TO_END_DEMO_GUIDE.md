# SAFARI End-to-End Local Demo Guide (Restored Original APP/NPA & FedGBDT-Hybrid)

- **Updated:** 2026-11-22 (Post FedGBDT-Hybrid Restoration & R6 Reintegration)
- **Active Scope:** Original **APP** (`APP_B_v1`, 39-feature PaySim LightGBM + restored **FedGBDT-Hybrid** candidate `APP_FL_HYBRID_R5_v1`) and **NPA** (`NPA_REF_LGBM_50`, 35-feature Home Credit Reference LightGBM, synthetic contract fixtures only).
- **Retired / Excluded:** AgentDS-native models, SynSEPA FL pipelines, superseded R5 record-level DP leaf-refitting (`APP_FL_R5_v1`), ATO/Mule (`OFFLINE_NOT_INTEGRATED`), and Apache Kafka (`deferred`).

---

## 1. Starting the Local Restored SAFARI Stack

### Backend (FastAPI — Port `8000` or `8765`)
```powershell
cd C:\Users\Harsh\OneDrive\Desktop\BOI_Hackathon
.\venv\Scripts\uvicorn.exe serving.main:app --host 127.0.0.1 --port 8000
```
Verify live health:
```powershell
curl.exe -s http://127.0.0.1:8000/health
```
Confirm `APP_B_v1` is deployed (`active_model_version == "APP_B_v1"`) and retired `/api/v1/soc/research/status` returns `404`.

### Frontend (Vite React SOC Dashboard — Port `5173`)
```powershell
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```
Open `http://127.0.0.1:5173` in Chrome/Edge.

---

## 2. Eleven-Step Mentor & Judge Presentation Walkthrough

Navigate to **End-to-End Demo** (`/demo-walkthrough`) or walk sequentially through the 9 primary sidebar views:

1. **Overview (`/`):** Show the restored original SAFARI architecture strip (`232` R2.1 mixed events → `3` banks → `APP_B_v1` & `NPA_REF_LGBM_50` → `180` verified APP feedback / `3` strict FNs → **FedGBDT-Hybrid** `APP_FL_HYBRID_R5_v1` `4→10` trees → `NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED` → `APP_B_v1` retained). Highlight the strict separation between completed research evidence and the isolated synthetic SOC demo DB (`safari_soc_demo.db`).
2. **Banking Event Stream (`/stream`):** Filter by bank (`client_1`, `client_2`, `client_3`), domain (`APP Payment`, `NPA Credit Fixture`, `Negative Controls`), and provenance (`ORIGINAL DATASET` vs `SYNTHETIC CONTRACT FIXTURE`). Click any event to inspect its label-free 39-feature APP or 35-feature NPA contract.
3. **Intelligent Routing & Inference (`/routing`):** Inspect the `232` persisted R3 records (`181` Original APP inferences, `45` NPA Fixture-Only inferences, `6` Incompatible Abstained controls, `0` Unauthorized executions). Point out that APP fraud probabilities and uncalibrated NPA fixture scores are never mixed or compared.
4. **Alert Center (`/alerts`) & Investigations (`/investigations`):** Show cleaned synthetic SOC grouped incidents (`safari_soc_demo.db`, zero ATO/Mule) alongside the dedicated **`R3 Research APP Alerts (Model-Flagged)`** tab (`38` idempotent `APP_B_v1` research alerts: `34` CRITICAL / `4` HIGH, zero privileged label leakage).
5. **Three-Bank Verification (`/verification`):**
   - Show the 3 physically isolated bank-local SQLite stores (`client_1: 81 APP / 9 NPA`, `client_2: 54 APP / 12 NPA`, `client_3: 45 APP / 24 NPA`, plus the Section 6 approved FedGBDT-Hybrid training pools `5,453 / 7,077 / 4,877` rows & `+2` residual trees per bank) and permanent `NO_AUTHORIZED_GROUND_TRUTH` status for all 45 NPA fixtures.
   - Click **Load Server-Authorized R4 Verification Evidence** to inspect `TP=34, TN=143, FP=0, FN=3` and the **3 inspectable genuine strict APP false negatives** (`EVT_0002_BABEE011`, `EVT_0185_02682537`, `EVT_0014_A1B0E4EB`).
6. **Federated Learning Showcase (`/federated-learning`):**
   - Walk through **Three-Bank FedGBDT-Hybrid Execution (Flower Round 1)**: explain how all 3 banks start from `APP_B_v1` (`4` trees), keep raw records bank-local, perform Newton-Raphson leaf refinement on the 4 shared trees (`42 / 49 / 41` leaves locally), and each train **2 local residual trees** (`4 → 6` trees locally) before Flower Hessian-weighted aggregation combines them into `APP_FL_HYBRID_R5_v1` (`10` trees: `4` shared refined `50/124` leaves + `6` residual trees; `β_shared=0.1, α_res=0.5`).
   - Note the transparent **Approved Feedback-Pool Expansion** banner (`17,407` rows in `step 651..688`, `1.00×` natural prevalence, `0` overlap with `689..700` validation or `701..743` final eval).
   - Toggle **Separately Calibrated** vs **Fixed Parent Threshold** on Validation (`N = 9,012`) and Retrospective Final Evaluation (`N = 4,485`, `10.84%` prev, `blind_holdout_claim = false`): highlight PR-AUC `0.9785 → 0.9810` (`+0.0025`), measured FPR halved (`0.1500% → 0.0750% ≤ 0.10%`), Fixed Recall `91.36% → 89.92%` (`-1.44 pp`), and Validation-Calibrated Recall **`91.36% → 97.94%` (`+6.58 pp`, FN `42 → 10`)**. Expand **Bootstrap 95% CIs, Per-Bank Breakdown & Shadow Inference** to show how residual trees suppressed near-boundary `EVT_0199_C4D06275` (`0.997431 → 0.502052`).
   - Emphasize the honest **FedGBDT-Hybrid Privacy & Governance Posture** (`NON_DP_FEDGBDT_HYBRID`, `dp_enabled=false`, zero DP epsilon claims) and the **NPA FL Readiness** blocker (`NPA_FL_BLOCKED_PENDING_AUTHORIZED_LABELED_FEEDBACK`).
   - Scroll to **Original APP Model Lineage** showing preserved `APP_B_v1` & `APP_FL_v1..v12` alongside `APP_FL_HYBRID_R5_v1` (`4 → 10` trees, NOT DEPLOYED).
7. **Evaluation & Governance (`/governance`):** Walk through the 4 decoupled stages (`1. Structural Verification PASSED`, `2. Three-Bank FedGBDT-Hybrid COMPLETED`, `3. Retrospective Evaluation RETROSPECTIVE_VERIFIED`, `4. Production Promotion Policy NON_DP_RESEARCH_CANDIDATE_PROMOTION_BLOCKED`). Confirm `APP_B_v1` stays deployed and no bypass Promote button exists.
8. **End-to-End Demo (`/demo-walkthrough`) — Interactive Sandbox Mode:** Toggle from **Historical Evidence Mode (Read-Only)** to **Interactive Demo Mode (Isolated Sandbox)** to run bank selection, stream replay, routing inspection, simulated `+8d` clock advance, server-authorized sandbox verification, and **Reset Isolated Sandbox** without modifying any R2.1–R5 files or triggering FL training.

---

## 3. Verification Commands

```powershell
# Restored FedGBDT-Hybrid + R6 SOC integration suites
.\venv\Scripts\python.exe -m unittest tests.test_r5_fedgbdt_hybrid tests.test_r6_soc_integration -v

# Full backend regression suite
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"

# Verify cleaned SOC demo DB remains intact
.\venv\Scripts\python.exe scripts\cleanup_soc_demo_data.py --verify

# Frontend TypeScript build & Vitest suite (15 tests)
npm --prefix frontend run build
npm --prefix frontend test -- --run
```
