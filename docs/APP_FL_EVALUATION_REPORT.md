# PHASE 8 & 9: APP Federated Learning Round & Objective Evaluation Report

**Baseline Model**: `APP_B_v1` (`APP Model B Ablated` — 4 Trees, 39 Features)  
**Federated Model**: `APP_FL_v1` (`FedGBDT-Hybrid` [hessian] — 10 Trees, 39 Features)  
**Tuning Validation Split**: `93,026` transactions (`550 < step <= 600`, `559` Fraud)  
**Gate & Calibration Validation Split**: `22,739` transactions (`600 < step <= 650`, `579` Fraud)  
**Untouched Final Test Set**: `80,826` transactions (`step > 650`, `1028` Fraud)

---

## 1. Multi-Bank Non-IID Partition & Client Telemetry

| Bank Site | Local Train Rows | Positive Frauds | Confirmed Analyst Feedback | Pre-Fit Local Val PR-AUC | Post-Fit Local Val PR-AUC | Local Val Recall @ 0.1% FPR | Payload Transmitted | Local Fit Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `client_3` | 44,836 | 2,225 | 120 | 0.8312 | 0.8306 | 77.78% | 21,676 B | 0.89s |
| `client_2` | 70,543 | 4,120 | 120 | 0.8887 | 0.8778 | 78.24% | 21,838 B | 0.86s |
| `client_1` | 44,188 | 1,782 | 121 | 0.8351 | 0.8543 | 72.89% | 21,497 B | 0.95s |


* **Total Federated Training Samples**: `159,567` (`8,127` positives)
* **Total Model Update Communication Size**: `65,011` bytes (`63.49 KB`)
* **Raw Transactions Transmitted**: `0` (Strict local data residency enforced)
* **Validation Gate Status**: `PASSED`

---

## 2. Disjoint Gate Validation Set Comparison (`600 < step <= 650`, `22,739` Rows)

| Metric | Baseline (`APP_B_v1` Fixed Threshold `0.998786`) | Federated (`APP_FL_v1` Fixed Baseline Threshold `0.998786`) | Federated (`APP_FL_v1` Gate-Calibrated Threshold `0.997316`) |
|---|---:|---:|---:|
| **ROC-AUC** | `0.997880` | `0.998221` | `0.998221` |
| **PR-AUC** | `0.959059` | `0.961052` | `0.961052` |
| **Operating Threshold @ 0.1% FPR** | `0.998786` | `0.998786` | `0.997316` |
| **Recall @ 0.1% Target FPR** | `93.26%` | `90.16%` | `99.14%` |
| **Precision @ 0.1% Target FPR** | `96.60%` | `98.68%` | `98.63%` |
| **Actual FPR @ 0.1% Target** | `0.0857%` | `0.0316%` | `0.0361%` |
| **F1-Score @ 0.1% Target FPR** | `0.9490` | `0.9422` | `0.9888` |
| **True Positives (TP @ 0.1%)** | `540` | `522` | `574` |
| **False Positives (FP @ 0.1%)** | `19` | `7` | `8` |
| **True Negatives (TN @ 0.1%)** | `22,141` | `22,153` | `22,152` |
| **False Negatives (FN @ 0.1%)** | `39` | `57` | `5` |
| **Operating Threshold @ 1.0% FPR** | `0.001162` | `0.001162` | `0.001087` |
| **Recall @ 1.0% Target FPR** | `99.65%` | `99.65%` | `99.65%` |
| **Precision @ 1.0% Target FPR** | `93.97%` | `94.13%` | `74.36%` |
| **Actual FPR @ 1.0% Target** | `0.1670%` | `0.1625%` | `0.8980%` |
| **F1-Score @ 1.0% Target FPR** | `0.9673` | `0.9681` | `0.8517` |

---

## 3. Untouched Final Test Set Comparison (`step > 650`, `80,826` Rows)

| Metric | Baseline (`APP_B_v1`) | Federated (`APP_FL_v1` Fixed Threshold) | Federated (`APP_FL_v1` Gate-Calibrated Threshold) |
|---|---:|---:|---:|
| **ROC-AUC** | `0.996663` | `0.997645` | `0.997645` |
| **PR-AUC** | `0.856680` | `0.848497` | `0.848497` |
| **Recall @ 0.1% Target FPR** | `93.00%` | `90.37%` | `99.22%` |
| **Precision @ 0.1% Target FPR** | `91.13%` | `93.46%` | `93.84%` |
| **Actual FPR @ 0.1% Target** | `0.1165%` | `0.0815%` | `0.0840%` |
| **F1-Score @ 0.1% Target FPR** | `0.9206` | `0.9189` | `0.9645` |
| **True Positives (TP @ 0.1%)** | `956` | `929` | `1020` |
| **False Positives (FP @ 0.1%)** | `93` | `65` | `67` |
| **True Negatives (TN @ 0.1%)** | `79,705` | `79,733` | `79,731` |
| **False Negatives (FN @ 0.1%)** | `72` | `99` | `8` |
| **Recall @ 1.0% Target FPR** | `99.61%` | `99.61%` | `99.61%` |
| **Precision @ 1.0% Target FPR** | `84.70%` | `85.19%` | `51.46%` |
| **Actual FPR @ 1.0% Target** | `0.2318%` | `0.2231%` | `1.2106%` |
| **F1-Score @ 1.0% Target FPR** | `0.9155` | `0.9184` | `0.6786` |
