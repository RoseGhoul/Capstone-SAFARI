# SAFARI APP Fraud Detection — Federated Learning Architecture & Operations Guide

## 1. Executive Summary

This document specifies the **Local + Federated Learning (FL)** architecture implemented for the **APP (Authorized Push Payment) Fraud Detection Model (`APP Model B Ablated`)** within the Bank of India SAFARI system.

### Key Architectural Guarantees
1. **Immutable Baseline**: The validated 39-feature LightGBM baseline model (`dataset_paysim/processed/model_ablated.pkl` and `model_ablated.txt`) is preserved read-only and registered as `models/app/baseline/APP_B_v1/`.
2. **Mathematically Valid Tree Federation (`FedGBDT-Hybrid`)**: Because standard neural-network `FedAvg` cannot average decision-tree split structures, SAFARI implements a two-part **Hybrid Federated GBDT (`FedGBDT-Hybrid`)** algorithm over Flower (`flwr`):
   - **Part A — Class-Balanced Newton-Raphson Leaf Refitting** on shared global trees (`0 .. T_base - 1`), updating leaf log-odds using local first-order gradients ($g_i$) and second-order Hessians ($h_i$) while preserving the exact 1:1 positive/negative effective prior.
   - **Part B — Sample-Weighted Residual Tree Ensemble Concatenation**, growing $K$ new local trees per site via LightGBM continued boosting (`init_model`), scaling their leaf contributions by $\gamma_m = \frac{n_m}{\sum_j n_j}$, and calibrating step weights $(\beta_{\text{shared}}, \alpha_{\text{res}})$ on the temporal validation gate.
3. **Strict Data Privacy & Local Residency**: Raw transaction rows, customer identifiers (`nameOrig`, `nameDest`), timestamps, account balances, and investigator notes **never leave the local bank site**. Only serialized LightGBM tree structures (`~21.7 KB` per client) and aggregate telemetry counters are transmitted to the Flower server.
4. **Human-in-the-Loop Label Hygiene**: Investigator reviews (`CONFIRMED_FRAUD`, `LEGITIMATE`, `UNCERTAIN`) are stored in per-site SQLite databases (`app_fl/sites_data/{site_id}/feedback.db`). Records marked `UNCERTAIN` are strictly excluded from training datasets.
5. **Controlled Promotion & Automatic Rollback**: Candidate global models must pass the server-side validation gate (`validate_candidate_global_model`) before being marked `validated`. Failed candidates are automatically marked `rejected` and rolled back so the previous active model remains untouched.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph BankSites["Participating Bank Sites (Non-IID Local Data Residency)"]
        direction LR
        subgraph SiteA["Site A: client_1 (Retail / Young)"]
            A_API["FastAPI /predict & /feedback"] --> A_DB[("SQLite feedback.db")]
            A_DB --> A_DS["LocalDatasetBuilder\n(Excludes UNCERTAIN & Forbidden Cols)"]
            A_DS --> A_TR["LocalLightGBMTrainer\n(Newton Leaf Refit + K Residual Trees)"]
        end
        subgraph SiteB["Site B: client_2 (Senior / Affluent)"]
            B_API["FastAPI /predict & /feedback"] --> B_DB[("SQLite feedback.db")]
            B_DB --> B_DS["LocalDatasetBuilder\n(Excludes UNCERTAIN & Forbidden Cols)"]
            B_DS --> B_TR["LocalLightGBMTrainer\n(Newton Leaf Refit + K Residual Trees)"]
        end
        subgraph SiteC["Site C: client_3 (Commercial / Self-Employed)"]
            C_API["FastAPI /predict & /feedback"] --> C_DB[("SQLite feedback.db")]
            C_DB --> C_DS["LocalDatasetBuilder\n(Excludes UNCERTAIN & Forbidden Cols)"]
            C_DS --> C_TR["LocalLightGBMTrainer\n(Newton Leaf Refit + K Residual Trees)"]
        end
    end

    A_TR <-->|"Flower NumPyClient\n(~21.7 KB Booster String Only)"| FL_SRV
    B_TR <-->|"Flower NumPyClient\n(~21.7 KB Booster String Only)"| FL_SRV
    C_TR <-->|"Flower NumPyClient\n(~21.7 KB Booster String Only)"| FL_SRV

    subgraph Coordinator["Central Flower Federated Coordinator"]
        FL_SRV["Flower Server (LightGBMHybridFedStrategy)"]
        FL_AGG["FedGBDT-Hybrid Aggregator\n(Shared Leaf Averaging + Scaled Residual Trees)"]
        FL_VAL["Validation Gate & Threshold Calibrator\n(550 < step <= 650)"]
        FL_REG[("APPModelRegistry\nmodels/app/baseline/APP_B_v1\nmodels/app/federated/APP_FL_v*")]

        FL_SRV --> FL_AGG --> FL_VAL
        FL_VAL -->|"PASS: status=validated"| FL_REG
        FL_VAL -->|"FAIL: status=rejected (Rollback)"| FL_REG
    end

    FL_REG -->|"Explicit Promotion\nPOST /registry/promote"| A_API
```

---

## 3. Repository & Directory Structure

```text
BOI_Hackathon/
├── app_fl/
│   ├── common/
│   │   ├── config.py              # 39 features, categorical vocabs, thresholds, automation flags
│   │   ├── logging.py             # Privacy-safe structured logger -> app_fl/logs/app_fl.log
│   │   └── schemas.py             # Pydantic schemas for feedback, error types, and model metadata
│   ├── client/
│   │   ├── feedback_loader.py     # Per-site SQLite FeedbackDatabase (excludes UNCERTAIN)
│   │   ├── validation.py          # 39-feature schema alignment, categorical locking, leakage checks
│   │   ├── model_manager.py       # LightGBM string parser, leaf updater, BoosterWrapperClassifier
│   │   ├── local_trainer.py       # LocalDatasetBuilder + LocalLightGBMTrainer (Newton + Residual)
│   │   └── app_fl_client.py       # Flower NumPyClient (APPFlowerClient)
│   ├── server/
│   │   ├── strategy.py            # aggregate_boosters_hybrid + LightGBMHybridFedStrategy
│   │   ├── validation.py          # Server validation gate + threshold calibration + rollback
│   │   ├── model_registry.py      # Versioned model registry (APP_B_v1, APP_FL_v1, APP_FL_v2...)
│   │   └── flower_server.py       # Official Flower Server runner (in-process & gRPC modes)
│   ├── simulation/
│   │   └── bank_partitioner.py    # Non-IID 3-bank partitioner + realistic analyst feedback seeder
│   └── orchestrator.py            # End-to-end pipeline runner & evaluation report generator
├── models/
│   └── app/
│       ├── registry_index.json
│       ├── baseline/
│       │   └── APP_B_v1/          # Immutable baseline model (.txt, .pkl, metadata.json)
│       └── federated/
│           ├── APP_FL_v1/         # Federated seed initialized from APP_B_v1
│           └── APP_FL_v2/         # Round 1 validated federated global model (10 trees)
├── serving/
│   ├── main.py                    # FastAPI service (/predict, /feedback, /registry/models, /registry/promote)
│   ├── predictor.py               # APPFraudPredictor with explicit reload_from_path support
│   └── schema.py                  # Request/Response schemas including Feedback & Promotion
├── docs/
│   ├── APP_FL_BASELINE_AUDIT.md   # Phase 0 baseline inspection report
│   ├── FL_ALGORITHM_DECISION.md   # Phase 5 mathematical justification of FedGBDT-Hybrid
│   ├── APP_FL_EVALUATION_REPORT.md# Phase 8 & 9 objective evaluation metrics
│   └── APP_FL_ARCHITECTURE.md     # Phase 13 architecture & operations guide
└── tests/
    └── test_app_fl_e2e.py         # Phase 13 unit, integration, rollback, and E2E API test suite
```

---

## 4. Running the Pipeline & Tests

### 4.1 Run the Full Multi-Bank Federated Learning Round & Evaluation
```powershell
$env:PYTHONPATH="."; .\venv\Scripts\python.exe app_fl/orchestrator.py
```

### 4.2 Run the Phase 13 Automated Test Suite
```powershell
$env:PYTHONPATH="."; .\venv\Scripts\python.exe tests/test_app_fl_e2e.py
```

### 4.3 Run the FastAPI Inference + Feedback + Registry Service
```powershell
$env:PYTHONPATH="."; .\venv\Scripts\uvicorn.exe serving.main:app --host 0.0.0.0 --port 8000
```

### 4.4 Explicit Model Promotion via API
To promote a validated federated model (`APP_FL_v2`) to active inference without overwriting the baseline:
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/registry/promote" -Method Post -ContentType "application/json" -Body '{"version": "APP_FL_v2", "new_status": "deployed", "reload_inference": true}'
```
