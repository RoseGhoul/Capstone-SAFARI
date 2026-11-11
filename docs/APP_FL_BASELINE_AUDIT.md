# PHASE 0: APP Model B Federated Learning Baseline Audit

**Project**: Bank of India Hackathon — SAFARI  
**Scope**: Local & Federated Learning Baseline Audit for Authorized Push Payment (APP) Fraud Model (Model B Ablated)  
**Status**: Phase 0 Inspection Complete (Read-Only Audit — No Baseline Files Modified)

---

## 1. Model Type & Architecture

* **Model Name**: `APP Model B (Ablated)`
* **Algorithm**: Gradient Boosted Decision Trees (`gbdt`) implemented via **LightGBM** (`lightgbm.LGBMClassifier`, version `4.6.0` locally / `4.7.0` in Docker).
* **Objective Function**: `binary` (`sigmoid:1` log-loss optimization).
* **Evaluation Metric**: `auc` (Area Under the ROC Curve during early stopping).
* **Ensemble Structure**:
  * Configured with `n_estimators = 150`, `num_leaves = 31`, `learning_rate = 0.05`.
  * Due to early stopping (`stopping_rounds = 15` on the temporal validation set), the saved baseline booster contains **4 trees** (`Tree=0` through `Tree=3`), each with `31` leaves (`tree_sizes = 3438, 3444, 3465, 3502` bytes).

---

## 2. Model Artifacts

The baseline model is serialized in two bit-for-bit consistent formats across both the training repository and the containerized microservice:

| Artifact Path | Format | Size | Role |
|---|---|---:|---|
| `dataset_paysim/processed/model_ablated.pkl` | Python Pickle (`LGBMClassifier`) | 21,253 bytes | Primary training output & scikit-learn interface (`predict_proba`) |
| `dataset_paysim/processed/model_ablated.txt` | LightGBM Native Booster Text (`v4`) | 18,668 bytes | Portable C++ Booster representation (`lgb.Booster`) |
| `serving/model/model_ablated.pkl` | Python Pickle (`LGBMClassifier`) | 21,253 bytes | Active artifact inside Docker container |
| `serving/model/model_ablated.txt` | LightGBM Native Booster Text (`v4`) | 18,668 bytes | Fallback artifact inside Docker container |
| `serving/model/feature_schema.json` | JSON Schema | 3,451 bytes | Feature metadata, types, thresholds, and baseline test metrics |

---

## 3. Feature Count & Exact Feature Ordering

The model consumes **39 features** in a strict positional sequence (indices `0` to `38`):

| Index | Feature Name | Data Type | Category Group |
|---:|---|---|---|
| 0 | `type` | `category` | Raw Transaction |
| 1 | `amount` | `float32` | Raw Transaction |
| 2 | `isFlaggedFraud` | `int8` | Raw Transaction |
| 3 | `transaction_hour` | `int` | Temporal |
| 4 | `transaction_day` | `int` | Temporal |
| 5 | `is_weekend` | `int` | Temporal |
| 6 | `customer_transaction_count` | `int` | Customer History |
| 7 | `customer_avg_transaction` | `float` | Customer History |
| 8 | `customer_std_transaction` | `float` | Customer History |
| 9 | `customer_max_transaction` | `float` | Customer History |
| 10 | `customer_amount_zscore` | `float` | Customer History |
| 11 | `amount_vs_average_ratio` | `float` | Customer History |
| 12 | `days_since_first_transaction` | `float` | Customer History |
| 13 | `beneficiary_transaction_count` | `int` | Beneficiary History |
| 14 | `beneficiary_total_received` | `float` | Beneficiary History |
| 15 | `beneficiary_avg_received` | `float` | Beneficiary History |
| 16 | `beneficiary_unique_senders` | `int` | Beneficiary History |
| 17 | `is_new_beneficiary` | `int` | Beneficiary History |
| 18 | `balance_change_ratio` | `float` | Behavioral Drain |
| 19 | `transfer_percentage_of_balance` | `float` | Behavioral Drain |
| 20 | `large_transfer_flag` | `int` | Behavioral Alert |
| 21 | `round_amount_flag` | `int` | Behavioral Alert |
| 22 | `high_risk_amount_flag` | `int` | Behavioral Alert |
| 23 | `transaction_velocity_1h` | `int` | Velocity |
| 24 | `transaction_velocity_24h` | `int` | Velocity |
| 25 | `customer_age` | `int` | Demographic |
| 26 | `account_age_days` | `int` | Demographic |
| 27 | `salary_band` | `category` | Demographic |
| 28 | `employment_status` | `category` | Demographic |
| 29 | `beneficiary_age_days` | `float` | Beneficiary Profile |
| 30 | `beneficiary_risk_score` | `float` | Beneficiary Profile |
| 31 | `cop_result` | `category` | APP Context |
| 32 | `cop_override` | `bool` / `int` | APP Context |
| 33 | `call_before_transaction` | `bool` / `int` | Telephony Context |
| 34 | `sms_before_transaction` | `bool` / `int` | Telephony Context |
| 35 | `victim_previous_fraud_count` | `int` | Victim Profile |
| 36 | `victim_risk_score` | `float` | Victim Profile |
| 37 | `beneficiary_known` | `bool` / `int` | APP Context |
| 38 | `first_time_payee` | `bool` / `int` | APP Context |

### Excluded Columns (13 Columns Dropped from the 52-Column Preprocessed CSV)
1. **Identifiers & Time Index (4)**: `nameOrig`, `nameDest`, `step_as_timestamp`, `step`
2. **Target & Intermediate Labels (6)**: `isFraud`, `app_fraud_suspected`, `app_fraud_risk_score`, `app_fraud_label`, `scam_type`, `fraud_category`
3. **Helper Column (1)**: `is_merchant_dest`
4. **Ablated Raw Balances (4)**: `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` (removed to prevent simulator balance-drain shortcut leakage).

---

## 4. Preprocessing & Categorical Handling

### Numerical Features
* No external `StandardScaler` or `SimpleImputer` is used.
* LightGBM natively bins continuous values (`max_bin = 255`) and handles missing values (`use_missing = 1`, `NaN` routed to default split directions).

### Categorical Features
Four columns (`[0, 27, 28, 31]`) are converted to pandas `category` dtype prior to training/inference.
Inspection of line 246 of `model_ablated.txt` reveals the exact embedded category dictionary (`pandas_categorical`):
1. `type` (Index 0): `["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]`
2. `salary_band` (Index 27): `["High", "Low", "Medium", "Very High"]`
3. `employment_status` (Index 28): `["Employed", "Retired", "Self-Employed", "Student", "Unemployed"]`
4. `cop_result` (Index 31): `["FAIL", "PASS"]`

> **Critical Audit Finding for Federated Learning**:  
> In `train_model.py`, categorical columns were cast via `X_train[col].astype("category")`. On the full 6.16M-row dataset, all category levels are present and sorted alphabetically. However, in local client datasets or small human-feedback batches, a category level might be absent (e.g., no `"DEBIT"` transactions in a small batch), which would cause `.astype("category")` to assign misaligned integer codes.  
> **Requirement**: All FL clients and local dataset builders MUST enforce explicit `pd.CategoricalDtype(categories=..., ordered=False)` using the exact category lists above.

---

## 5. Training & Evaluation Procedure

### Chronological Dataset Split (`dataset_paysim/train_model.py`)
The preprocessed dataset (`dataset_paysim/processed/app_fraud_dataset.csv`, `6,362,604` rows) is split strictly by simulation time `step` (`1 step = 1 hour`):

| Split | Time Window (`step`) | Total Rows | Positive (`app_fraud_label == 1`) | Negative (`0`) | Fraud Rate |
|---|---|---:|---:|---:|---:|
| **Train** | `step <= 550` | 6,166,013 | 6,674 | 6,159,339 | `0.1082%` |
| **Validation** | `550 < step <= 650` | 115,765 | 630 | 115,135 | `0.5442%` |
| **Test** | `step > 650` | 80,826 | 1,028 | 79,798 | `1.2719%` |

### Training Hyperparameters
```python
params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'n_estimators': 150,
    'learning_rate': 0.05,
    'random_state': 42,
    'bagging_seed': 42,
    'feature_fraction_seed': 42,
    'data_random_seed': 42,
    'scale_pos_weight': 922.194,  # neg_count / (pos_count + 1e-5)
    'verbose': -1,
    'n_jobs': -1
}
```
* Trained with `callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)]` evaluated on `(X_val, y_val)`.

### Threshold Selection & Baseline Test Metrics
Operating thresholds are calibrated on the Validation split via `roc_curve` and evaluated once on the untouched Test split (`80,826` rows):

| Metric | Overall Test Set (`1,028` Pos / `79,798` Neg) | `isFraud`-Only Subset (`1,017` Pos) | `app_fraud_suspected`-Only (`11` Pos) |
|---|---:|---:|---:|
| **ROC-AUC** | `0.996663` | `0.9967` | `0.9921` |
| **PR-AUC** | `0.856680` | `0.8576` | `0.0725` |
| **Threshold @ 0.1% Target FPR** | `0.998786` | `0.998786` | `0.998786` |
| — Recall @ 0.1% FPR | `93.00%` (956 / 1,028) | `93.12%` | `81.82%` |
| — Precision @ 0.1% FPR | `91.13%` | `91.06%` | `8.82%` |
| — Actual FPR @ 0.1% FPR | `0.1165%` (93 FP / 79,705 TN) | `0.1165%` | `0.1165%` |
| — F1-Score @ 0.1% FPR | `0.9206` | `0.9208` | `0.1593` |
| **Threshold @ 1.0% Target FPR** | `0.001162` | `0.001162` | `0.001162` |
| — Recall @ 1.0% FPR | `99.61%` (1,024 / 1,028) | `99.61%` | `100.00%` |
| — Precision @ 1.0% FPR | `84.70%` | `84.57%` | `5.61%` |
| — Actual FPR @ 1.0% FPR | `0.2318%` (185 FP / 79,613 TN) | `0.2318%` | `0.2318%` |
| — F1-Score @ 1.0% FPR | `0.9155` | `0.9148` | `0.1063` |

---

## 6. Availability of Training Data & Local Retraining

1. **Raw Dataset**: Present at `dataset_paysim/original/dataset_paysim.csv`.
2. **Preprocessed Dataset**: Present at `dataset_paysim/processed/app_fraud_dataset.csv` (`6,362,604` rows, `52` columns).
3. **Reproducibility**: `train_model.py` includes `assert_reproducible()`, confirming that retraining with identical seeds and data yields bit-for-bit identical probabilities (`rtol=1e-6`).
4. **Local Retraining Feasibility**: **100% Supported**. Full retraining on 6.16M rows completes in ~18 seconds on CPU; local client training on partitioned bank datasets (e.g., 50k–500k rows + feedback) completes in **< 2 seconds**.

---

## 7. Current Model Limitations

1. **Low Balance Depletion False Negatives**: Because `transfer_percentage_of_balance` is the #1 SHAP feature (`137.49`), scams that drain only a small fraction of a wealthy victim's balance (<10%) can score slightly below the strict `0.998786` threshold.
2. **Shallow Tree Ensemble (4 Trees)**: Because `scale_pos_weight = 922.194` is very aggressive, the first 4 trees rapidly push positive probabilities to extremes (`0.0008` vs `0.9986+`), triggering early stopping on AUC after 4 iterations.
3. **Coached Repeat-Payee Bypasses**: When a scammer convinces a victim to make multiple smaller transfers over time (`first_time_payee = False`, low velocity), risk scores drop.
4. **Schema Default Mismatch in Serving API**: `serving/schema.py` currently uses `"30k-50k"` and `"EMPLOYED"` as defaults if omitted, whereas `model_ablated.txt` expects `"Low"/"Medium"/"High"/"Very High"` and `"Employed"`.

---

## 8. Incremental Training & What Constitutes a "Model Update" in LightGBM

Unlike neural networks (which have fixed-shape continuous weight tensors updated via SGD), a LightGBM model is a sequence of discrete decision trees:
$$F_T(x) = \sum_{t=0}^{T-1} f_t(x)$$
where each tree $f_t(x)$ maps an input $x$ to one of $L=31$ leaves with leaf value $v_{t, \ell} \in \mathbb{R}$.

LightGBM natively supports two forms of incremental adaptation on local client data:

1. **Continued Boosting (`init_model`)**:
   Calling `lgb.train(params, train_set, num_boost_round=K, init_model=global_booster)` keeps all existing trees $f_0, \dots, f_{T-1}$ frozen and appends $K$ newly grown trees $f_T, \dots, f_{T+K-1}$ fit to the local pseudo-residuals (gradients and Hessians).
2. **Tree Leaf Refitting (`Booster.refit`)**:
   Calling `global_booster.refit(X_local, y_local, decay_rate=alpha)` preserves the exact split topology (`split_feature`, `threshold`) of every tree in `global_booster` and recomputes the leaf values `leaf_value` using the local data's leaf gradients and Hessians:
   $$v_{\text{new}} = \alpha \cdot v_{\text{old}} + (1 - \alpha) \cdot v_{\text{local}}$$

---

## 9. Candidate Flower-Compatible Federated Learning Strategies

Standard neural-network `FedAvg` on raw `.pkl` bytes or split thresholds is **mathematically invalid** for decision trees (averaging split feature index `18` and `21` yields `19.5`, which destroys tree structure).

We identify **three technically valid, Flower-compatible strategies** for LightGBM (to be formally selected in Phase 5):

### Candidate 1: Federated Tree Bagging / Ensemble Aggregation (Flower GBDT Standard)
* **Mechanism**: In each round, the Flower server broadcasts the global LightGBM model string (`model_to_string()`). Each client $m \in \{1..M\}$ trains $K$ new trees locally (via `init_model` continued boosting on local data + confirmed human feedback) and sends the serialized new trees back to the server.
* **Aggregation**: The server scales the `leaf_value` of each client's newly contributed trees by the client's sample weight $w_m = \frac{n_m}{\sum_j n_j}$ (so the sum of the $M$ client tree blocks equals their weighted average log-odds contribution) and appends them into a single unified LightGBM `Booster` text model.
* **Validity**: The resulting global model is a 100% valid, standard LightGBM `Booster` that can be loaded directly by `lgb.Booster` or wrapped in `LGBMClassifier` without changing the inference API.

### Candidate 2: Federated Leaf Refitting (`FedLeaf` / Sufficient Statistics Aggregation)
* **Mechanism**: All clients share the exact same tree structures from the global model. Each client runs `booster.refit(X_local, y_local)` (or computes leaf sufficient statistics) on its local dataset + feedback, producing updated `leaf_value` and `leaf_weight` ($\sum H_i$) arrays for each tree.
* **Aggregation**: Because every client's tree $t$ and leaf $\ell$ represent the exact same subspace of the 39 features, the Flower server performs Hessian-weighted (or sample-weighted) averaging of `leaf_value` across clients:
  $$v_{t, \ell}^{(\text{global})} = \frac{\sum_{m=1}^M w_{m, t, \ell} \, v_{m, t, \ell}}{\sum_{m=1}^M w_{m, t, \ell}}$$
* **Validity**: Preserves compact tree count (no tree count explosion across rounds) while mathematically adapting leaf log-odds to distributed client feedback.

### Candidate 3: Hybrid Federated Boosting (Leaf Refitting + Appended Client Trees)
* **Mechanism**: Combines Candidate 2 (updating leaf values of existing baseline trees via weighted aggregation) with Candidate 1 (appending $K$ new trees per client with $w_m$-scaled leaf values to capture novel fraud patterns discovered by human reviewers).
* **Validity**: Allows both calibration of existing rules and discovery of new split boundaries while outputting a single standard LightGBM model artifact.

---

## 10. Information Exchanged Between Clients and Flower Server

Under all valid strategies above, **zero raw transaction data, customer IDs, or reviewer notes ever leave the client**:
* **Server $\rightarrow$ Client**: Serialized global LightGBM Booster model string (`str` / `bytes` via Flower `Parameters` / `ndarrays`) and current round configuration.
* **Client $\rightarrow$ Server**:
  * Serialized tree structures / leaf values & leaf weights (`leaf_value`, `leaf_weight`).
  * Aggregate sample count $n_m$, positive label count, and local validation metrics (`PR-AUC`, `ROC-AUC`, `Recall@0.1%FPR`).

---

## 11. Blockers & Prerequisites Identified

1. **Flower Package Installation**: `flwr` is not currently installed in the local `./venv` (`lightgbm 4.6.0`, `scikit-learn 1.9.0`, `pandas 3.0.3`, `numpy 2.4.6` are installed). We will need to install `flwr` in `./venv` prior to Phase 4/6 execution.
2. **Categorical Dtype Enforcement**: Must lock the 4 categorical feature vocabularies to `pandas_categorical` in `model_ablated.txt` across all local builders and FL clients.
3. **Extreme `scale_pos_weight` Care**: On small local feedback batches where confirmed fraud proportion may be higher (e.g., 20% fraud in human-reviewed queue vs. 0.1% in raw stream), dynamically recomputing `scale_pos_weight = neg / pos` blindly could distort log-odds calibration relative to the baseline model. The local trainer must blend base partition data with feedback data or cap/calibrate `scale_pos_weight`.
