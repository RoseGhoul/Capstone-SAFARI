# SAFARI APP Federated Learning — Phase 2A: Client-to-Server Communication Payload Audit

## 1. Executive Summary & Audit Scope

Before introducing a formal Differential Privacy (DP) mechanism into the SAFARI Application Push Payment (`APP`) `FedGBDT-Hybrid` Federated Learning pipeline, every byte transmitted from each bank client (`APPFlowerClient`) to the central coordinator (`LightGBMHybridFedStrategy` / `FlowerServer`) must be audited.

In Differential Privacy, the privacy guarantee applies to the **entire released output** of the randomized mechanism $\mathcal{M}(D_k)$ produced by client $k$ on its private local dataset $D_k$. If a client privatizes its tree leaf updates with calibrated Gaussian noise yet simultaneously transmits exact integer leaf sample counts (`leaf_count`), exact positive fraud label counts (`train_positives`), exact local feature minimum/maximum bounds (`feature_infos`), or unprivatized residual tree split thresholds in the same RPC response, the formal $(\varepsilon, \delta)$-DP guarantee is invalidated by side-channel leakage.

This audit traces **all four Flower client RPC entry points** in [`app_fl/client/app_fl_client.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py), the local model update pipeline in [`app_fl/client/local_trainer.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py), the model serialization utilities in [`app_fl/client/model_manager.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py), and the server ingestion pipeline in [`app_fl/server/strategy.py`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py).

---

## 2. End-to-End Client-to-Server Transmission Architecture

```mermaid
flowchart LR
    subgraph BankClient["Bank Client (APPFlowerClient)"]
        DB[("Private Local Data\n1. Base Train CSV\n2. Base Val CSV\n3. SQLite feedback.db")]
        LT["train_client_round()\n1. refit_booster_leaves_newton()\n2. lgb.train() residual trees"]
        SER["booster_to_ndarray()\nUTF-8 model.txt bytes -> uint8 ndarray"]
        DB --> LT --> SER
    end

    subgraph WirePayload["Flower RPC Channels (Client -> Server)"]
        CH1["Channel 1: FitRes.parameters\n1D uint8 ndarray (serialized LightGBM model.txt)"]
        CH2["Channel 2: FitRes.num_examples\nint (exact local training row count)"]
        CH3["Channel 3: FitRes.metrics\nDict[str, Scalar] (13 telemetry/validation fields)"]
        CH4["Channel 4: EvaluateRes\n(loss, num_val, 6 local val metrics)"]
    end

    subgraph CentralServer["Coordinator (LightGBMHybridFedStrategy)"]
        AGG["aggregate_fit()\nndarray_to_booster()\naggregate_boosters_hybrid()"]
        REG["APPModelRegistry\nmetadata.json & model.txt"]
    end

    SER --> CH1 --> AGG
    LT --> CH2 --> AGG
    LT --> CH3 --> AGG
    DB --> CH4 --> CentralServer
    AGG --> REG
```

### 2.1 Audited Client Methods (`APPFlowerClient`)

| Method | Location | Invoked By Server During FL Round? | Transmits Private Data? |
| :--- | :--- | :--- | :--- |
| `get_properties(config)` | [`app_fl_client.py#L61-L68`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L61-L68) | Optional handshake | **Yes (Partial)**: Sends `confirmed_feedback_rows` (`int`), `base_train_rows` (`int`), `base_val_rows` (`int`), plus static `site_id` and `feature_count`. |
| `get_parameters(config)` | [`app_fl_client.py#L70-L76`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L70-L76) | Only if `initialize_parameters` is absent (overridden by server at [`strategy.py#L749-L751`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L749-L751)) | **No**: Returns public baseline `APP_B_v1` booster bytes. |
| `fit(parameters, config)` | [`app_fl_client.py#L78-L128`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L78-L128) | **Every round** (`configure_fit` / `aggregate_fit`) | **Yes (Critical)**: Returns `(out_ndarrays, num_examples, client_metrics)`. |
| `evaluate(parameters, config)` | [`app_fl_client.py#L130-L151`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L130-L151) | **Every round** (post-aggregation client evaluation) | **Yes (Validation Split)**: Returns `(loss, num_val, flat_metrics)` computed on client's local `df_base_val`. |

---

## 3. Exhaustive Communication Payload Audit Table

Every field leaving the client across Channels 1–4 is cataloged below, classified by its exact source in the codebase, whether it depends on private local records, how the server uses it, and its required treatment under Differential Privacy.

### 3.1 Channel 1: Serialized LightGBM Model String (`FitRes.parameters`)

`booster_to_ndarray(updated_booster)` ([`model_manager.py#L133-L140`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py#L133-L140)) encodes `booster.model_to_string()` into a 1D `np.uint8` array. When parsed by `parse_lgbm_model_string()` ([`model_manager.py#L31-L85`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py#L31-L85)), this string contains three structural regions:

#### Region 1A: Model Header (`header_lines`)

| Field Name | Source in Code / Model String | Data Type | Depends on Private Client Data? | Used by Server Aggregation? | Privacy Leak Vector & Required DP Treatment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `tree` / `version=v4` / `num_class=1` / `num_tree_per_iteration=1` / `label_index=0` / `max_feature_idx=38` / `objective=binary sigmoid:1` | [`model.txt#L1-L7`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L1-L7) | `str` / `int` | **No** (Static schema constants) | Validated by `validate_candidate_global_model` | **Retain unchanged** (public schema metadata). |
| `feature_names` | [`model.txt#L8`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L8) | `List[str]` (39 names) | **No** (Fixed `APP_MODEL_B_FEATURES`) | Checked for exact 39-feature alignment | **Retain unchanged** (public schema metadata). |
| `feature_infos` | [`model.txt#L9`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L9) | `List[str]` (`[min:max]` per feature) | **YES if `lgb.train` runs!** When `lgb.train(..., init_model=...)` executes on `lgb_train` ([`local_trainer.py#L311-L318`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L311-L318)), LightGBM recomputes `[min_val:max_val]` bounds from the client's local feature matrix. | Server discards client `header_lines` and uses `base_parsed["header_lines"]` ([`strategy.py#L554`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L554)), **but the raw client payload over the wire carries it**. | **CRITICAL LEAK**: `min`/`max` has unbounded sensitivity to a single extreme transaction. **Treatment**: Under DP mode, client must never overwrite `header_lines` from local data; `header_lines` must be copied verbatim from the incoming global booster. |
| `tree_sizes` | [`model.txt#L10`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L10) | `List[int]` | **Indirectly** (byte length of serialized `Tree=t` blocks) | Recomputed by `assemble_lgbm_booster()` ([`model_manager.py#L118`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py#L118)) | **Post-processing**: Deterministic byte length of the already-privatized tree text blocks. Zero additional privacy cost. |

#### Region 1B: Shared Trees (`Tree=0` to `Tree=T_base-1`)

Modified by `refit_booster_leaves_newton()` ([`local_trainer.py#L156-L246`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L156-L246)):

| Field Name | Source in Code | Data Type | Depends on Private Client Data? | Used by Server Aggregation? | Privacy Leak Vector & Required DP Treatment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `num_leaves`, `num_cat`, `split_feature`, `threshold`, `decision_type`, `left_child`, `right_child`, `cat_boundaries`, `cat_threshold`, `is_linear`, `shrinkage` | Copied from incoming global tree in `update_tree_leaves()` ([`model_manager.py#L88-L106`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/model_manager.py#L88-L106)) | Arrays of `int` / `float` | **No** (Frozen to incoming global model topology; verified by `verify_shared_tree_topology()` at [`strategy.py#L633`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L633)) | Yes (defines shared tree routing structure) | **Retain unchanged** (public/prior global topology; see Mathematical Design Section 2.8 for baseline prior scoping). |
| `split_gain` | Inherited from incoming global tree ([`model.txt#L15`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L15)) | `float32[L-1]` | **No** (Not recomputed on client during `refit_booster_leaves_newton`) | Used only if `gain` pruning runs on non-protected trees | **Retain unchanged** from incoming global tree (never recomputed from private client data). |
| `leaf_value` | [`local_trainer.py#L225-L234`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L225-L234): `new_v = old_v + delta_v` | `float64[L]` ($L=15$) | **YES (Primary Model Update)**: Computed from local first- and second-order log-loss derivatives $(g_i, h_i)$. | **Yes**: Aggregated across clients in `aggregate_boosters_hybrid()` ([`strategy.py#L454-L485`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L454-L485)). | **PRIVATIZE**: Must be computed solely from bounded, clipped, Gaussian-privatized sufficient statistics (Record-Level DP) or $L_2$-clipped + Gaussian-noised leaf delta vectors (Client-Level DP). |
| `leaf_weight` | [`local_trainer.py#L236`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L236): `hess_sum` per leaf | `float64[L]` ($L=15$) | **YES (Hessian Aggregation Weights)**: Sum of weighted second-order derivatives $\sum_{i \in I_{t,\ell}} w_i p_i(1-p_i)$ in leaf $\ell$. | **Yes**: Used as the denominator and weighting factor $H_{k,t,\ell}$ in Hessian-weighted leaf aggregation ([`strategy.py#L460-L479`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L460-L479)). | **PRIVATIZE**: Unprivatized `leaf_weight` leaks exact local curvature sums per leaf. Must either be bounded and privatized via the Gaussian Mechanism ($\widetilde{H}_{k,t,\ell} = \max(0, H_{k,t,\ell} + \xi_{H,t,\ell})$) with explicit RDP accounting, or replaced with public/constant weights if uniform aggregation is used. |
| `leaf_count` | [`local_trainer.py#L237`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L237): `count_sum` per leaf | `int64[L]` ($L=15$) | **YES (Direct Integer Count Leak)**: Exact integer count of local training rows falling into each leaf $\ell$. | **No functional impact on predictions!** Server sums `count_matrix` into `agg_c` ([`strategy.py#L469`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L469)) and writes `leaf_count=` into `model.txt`, but LightGBM `predict()` ignores `leaf_count` completely. | **SUPPRESS / ZERO OUT**: Adding 1 transaction increments exactly one leaf's integer `leaf_count` by $+1$ in every tree, revealing the exact leaf path of the added record with certainty ($\varepsilon = \infty$). Under DP mode, client must set `leaf_count = np.zeros(num_leaves, dtype=np.int64)` (or preserve incoming public counts). |
| `internal_value`, `internal_weight`, `internal_count` | Inherited from incoming global tree ([`model.txt#L22-L24`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L22-L24)) | Arrays of `float` / `int` ($L-1=14$) | **No** for shared trees (not modified by `update_tree_leaves()`). | Ignored by LightGBM leaf prediction. | **Sanitize**: Keep frozen at incoming global values (or zero out `internal_count` so no historical count metadata is carried). |

#### Region 1C: Client-Grown Residual Trees (`Tree=T_base` to `Tree=T_base + M - 1`)

Generated when `local_trees_per_round > 0` via `lgb.train(..., init_model=refitted_booster, num_boost_round=local_trees_per_round)` ([`local_trainer.py#L311-L318`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L311-L318)):

| Field Name | Source in Code | Data Type | Depends on Private Client Data? | Used by Server Aggregation? | Privacy Leak Vector & Required DP Treatment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `split_feature`, `threshold`, `decision_type`, `left_child`, `right_child`, `cat_boundaries`, `cat_threshold` | Native C++ `lgb.train()` greedy split finder | Arrays of `int` / `float` | **YES (Unbounded Topology Leak)**: Every split feature and threshold is chosen greedily on exact local data without noise. Continuous `threshold` values can bisect two adjacent private transaction amounts. | Yes (appended to global ensemble scaled by $\alpha_{\text{res}} \gamma_k$ at [`strategy.py#L492-L505`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L492-L505)). | **DISABLE IN STRICT DP MODE (`local_trees_per_round = 0`)**: Native LightGBM greedy split finding is non-DP ($\varepsilon = \infty$). See Mathematical Design Section 3 for full proof and DP-Tree analysis. |
| `split_gain`, `internal_value`, `internal_weight`, `internal_count`, `leaf_value`, `leaf_weight`, `leaf_count` | Native C++ `lgb.train()` | Arrays of `float` / `int` | **YES (Direct Leak)**: In `APP_FL_v2/model.txt` lines 207, 266, 304, `internal_count[0]` literally prints the exact client training dataset sizes (`44188`, `44836`, `70543`) in plain text! | Yes (`leaf_value`, `leaf_weight`, `split_gain`). | **DISABLE IN STRICT DP MODE (`local_trees_per_round = 0`)**. |

#### Region 1D: Model Footer (`footer_block`)

Located from `end of trees` to the end of `model.txt` ([`model.txt#L204-L246`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L204-L246)):

| Field Name | Source in Code / Model String | Data Type | Depends on Private Client Data? | Used by Server Aggregation? | Privacy Leak Vector & Required DP Treatment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `feature_importances:` | [`model.txt#L206-L237`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L206-L237) | `Dict[str, int]` | **YES if `lgb.train` runs** (updates split counts from newly grown local residual trees). **No** if only `refit_booster_leaves_newton` runs. | Server replaces client footer with `base_parsed["footer_block"]` ([`strategy.py#L556`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L556)), **but client transmits it over the wire**. | **Preserve incoming public `footer_block` verbatim** on the client under DP mode. |
| `parameters:` (`[scale_pos_weight: ...]`, etc.) | [`local_trainer.py#L276-L296`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L276-L296) written into footer by `lgb.train` | Text key-value lines | **YES (Exact Class Ratio Leak!)**: `local_trainer.py` line 276 computes `local_spw = neg_count_raw / pos_count_raw` and passes it to `lgb.train()`, which writes `[scale_pos_weight: ...]` in plain text at the bottom of the client's `model.txt`! | Discarded by server, **but transmitted in `FitRes.parameters`**. | **CRITICAL LEAK**: `neg_count_raw / pos_count_raw` reveals exact fraud prevalence to floating-point precision. **Treatment**: With `local_trees_per_round = 0` and verbatim `footer_block` preservation, local parameters are never written into `model.txt`. |
| `pandas_categorical:` | [`model.txt#L246`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/models/app/baseline/APP_B_v1/model.txt#L246) | JSON list of vocab arrays | **No** (Fixed `CATEGORICAL_VOCABS` schema). | Required by LightGBM for categorical feature decoding. | **Retain unchanged** from incoming `footer_block`. |

---

### 3.2 Channel 2: Flower Sample Count (`FitRes.num_examples`)

| Field Name | Source in Code | Data Type | Depends on Private Client Data? | Used by Server Aggregation? | Privacy Leak Vector & Required DP Treatment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `FitRes.num_examples` | [`app_fl_client.py#L108`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L108): `num_examples = int(train_meta["final_train_rows"])` | `int` | **YES**: Equals `base_train_rows - dedup_overlap + 8 * confirmed_feedback_rows`. Adding 1 feedback record changes `num_examples` by $+7$ or $+8$; adding 1 base record changes it by $+1$. | **Yes**: Server uses `fit_res.num_examples` as `client_weights` ($\gamma_k$) for fallback leaf weighting and residual tree scaling ([`strategy.py#L793-L794`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L793-L794)), and logs `total_samples`. | **SUPPRESS / CONSTANT OR NOISY COUNT**: Under Add/Remove Record-Level DP, exact dataset size $|D_k|$ cannot be released unprivatized. Under DP mode, client must return a fixed public constant `num_examples = 1` (equal client weight $\gamma_k = 1/K$, since primary leaf aggregation already uses privatized Hessian weights $\widetilde{H}_{k,t,\ell}$) or a Laplace/Gaussian-privatized count clipped to $\ge 1$. Returning public constant `1` wastes zero privacy budget. |

---

### 3.3 Channel 3: Client Fit Metrics Dictionary (`FitRes.metrics`)

Constructed in [`local_trainer.py#L341-L361`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/local_trainer.py#L341-L361) and [`app_fl_client.py#L110-L125`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L110-L125), then logged into `metadata.json` by the server at [`strategy.py#L799`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L799):

| Metric Key | Source in Code | Data Type | Depends on Private Client Data? | Used by Server Aggregation? | Privacy Leak Vector & Required DP Treatment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `"site_id"` | `self.site_id` | `str` | **No** (Public client identifier `"client_1"`, etc.) | Telemetry only | **Safe to retain**. |
| `"server_round"` | `config["server_round"]` | `int` | **No** (Public round index) | Telemetry only | **Safe to retain**. |
| `"train_samples"` | `train_meta["final_train_rows"]` | `int` | **YES (Exact Row Count)** | Telemetry only | **SUPPRESS (`0` or omit)** in DP mode. |
| `"train_positives"` | `train_meta["final_pos_count"]` | `int` | **YES (Direct Label Leak!)**: Reveals whether a single added/removed transaction is fraudulent (`is_fraud = 1`) with 100% certainty! | Summed into `total_positives` for registry metadata ([`strategy.py#L795-L796`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L795-L796)). | **CRITICAL LEAK — MUST SUPPRESS (`0`)** in DP mode. Releasing exact positive counts completely breaks record-level label privacy. |
| `"confirmed_feedback_rows"` | `train_meta["confirmed_feedback_rows"]` | `int` | **YES (Exact Feedback Count)** | Telemetry only | **SUPPRESS (`0`)** in DP mode. |
| `"pre_val_pr_auc"` | Evaluated on `df_val` | `float` | **YES** (Depends on local `df_val`) | Telemetry only | **SUPPRESS (`0.0`)** in strict DP mode (unless local validation metrics are explicitly excluded or privatized). |
| `"post_val_pr_auc"` | Evaluated on `df_val` | `float` | **YES** (Depends on local `df_val` and local model) | Telemetry only | **SUPPRESS (`0.0`)** in strict DP mode. |
| `"post_val_roc_auc"` | Evaluated on `df_val` | `float` | **YES** | Telemetry only | **SUPPRESS (`0.0`)** in strict DP mode. |
| `"post_val_recall_01_fpr"` | Evaluated on `df_val` | `float` | **YES** | Telemetry only | **SUPPRESS (`0.0`)** in strict DP mode. |
| `"post_val_precision_01_fpr"` | Evaluated on `df_val` | `float` | **YES** | Telemetry only | **SUPPRESS (`0.0`)** in strict DP mode. |
| `"post_val_recall_10_fpr"` | Evaluated on `df_val` | `float` | **YES** | Telemetry only | **SUPPRESS (`0.0`)** in strict DP mode. |
| `"training_time_sec"` | `round(elapsed, 4)` | `float` | **Timing side-channel** | Telemetry only | **Coarsen or zero out (`0.0`)** in strict DP mode. |
| `"payload_bytes"` | `len(out_ndarrays[0].tobytes())` | `int` | **No** (Deterministic function of already-privatized payload) | Used by server for `total_comm_bytes` ([`strategy.py#L797`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L797)) | **Safe to retain** (pure post-processing of privatized payload). |
| `"trees_after"` | `updated_booster.num_trees()` | `int` | **No** (Under fixed-topology DP, equals public `num_base_trees`) | Telemetry only | **Safe to retain** (post-processing of public topology). |
| *New DP Telemetry Keys* (`"dp_mode"`, `"dp_epsilon_round"`, `"dp_epsilon_cumulative"`, `"dp_delta"`, `"dp_noise_multiplier"`, `"dp_clip_norm"`) | DP Accountant / Config | `str` / `float` | **No** (Depends ONLY on public DP hyperparameters, tree count $T$, and round index $r$ — strictly data-independent!) | Logged by server into round history & `metadata.json` | **Safe to transmit**: By standard DP theory, privacy parameters $(\varepsilon, \delta, \sigma, C)$ computed from public hyperparameters are data-independent. |

---

### 3.4 Channel 4: Client Evaluation Response (`EvaluateRes`) & Handshake (`get_properties`)

| Channel / Method | Transmitted Fields | Privacy Leak Vector | Required DP Treatment |
| :--- | :--- | :--- | :--- |
| `get_properties()` ([`app_fl_client.py#L61-L68`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L61-L68)) | `confirmed_feedback_rows`, `base_train_rows`, `base_val_rows` | Direct leakage of private local dataset cardinalities. | When `dp_mode != "off"`, return `0` for all three row-count fields; return only `site_id`, `feature_count`, and `dp_mode`. |
| `evaluate()` ([`app_fl_client.py#L130-L151`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/client/app_fl_client.py#L130-L151)) | `loss`, `num_val`, `val_pr_auc`, `val_roc_auc`, `val_recall_01_fpr`, `val_precision_01_fpr`, `val_fpr_01`, `val_recall_10_fpr` | Evaluates the global model on the client's local `df_base_val` and returns exact `num_val` and unprivatized metrics. Note: Server-side validation gate (`validate_candidate_global_model`) does **not** use client `evaluate()` results — it uses the server's own disjoint `df_tune_val` and `df_gate_val` ([`strategy.py#L802-L818`](file:///c:/Users/Harsh/OneDrive/Desktop/BOI_Hackathon/app_fl/server/strategy.py#L802-L818)). | In strict DP mode (`dp_mode in ("record_level", "client_level")`), suppress `num_val` (return `1`) and suppress unprivatized local validation metrics in `evaluate()` (or disable client-side `evaluate` in `LightGBMHybridFedStrategy.configure_evaluate` when DP is enabled). |

---

## 4. Summary of Mandatory Payload Sanitization Rules for DP Mode

When Differential Privacy is enabled (`FL_DP_MODE` $\in \{\text{"record\_level"}, \text{"client\_level"}\}$), the client payload leaving `APPFlowerClient` must satisfy the following **7 invariants**:

1. **No Residual Tree Transmission (`local_trees_per_round = 0`)**: Only the $T$ shared trees from the incoming global booster are returned; no unprivatized C++ `lgb.train` trees are grown or transmitted.
2. **Verbatim Header & Footer Preservation**: `header_lines` (except recomputed `tree_sizes`) and `footer_block` are copied verbatim from the incoming global model string. Neither `feature_infos` (`[min:max]`) nor `parameters` (`[scale_pos_weight]`) nor `feature_importances` are ever recomputed from local client data.
3. **Privatized `leaf_value`**: Computed exclusively from clipped and Gaussian-privatized per-leaf updates.
4. **Privatized `leaf_weight`**: Computed exclusively from clipped, Gaussian-privatized, and non-negatively projected per-leaf Hessian sums $\widetilde{H}_{k,t,\ell} = \max(0, H_{k,t,\ell} + \xi_{H,t,\ell})$ (under Record-Level DP) or public/sanitized weights (under Client-Level DP), with full RDP accounting for both `leaf_value` and `leaf_weight`.
5. **Zeroed `leaf_count`**: Every tree transmitted by the client has `leaf_count = [0, 0, ..., 0]` (all zeros).
6. **Sanitized `FitRes.num_examples`**: Set to constant `1` (data-independent).
7. **Sanitized `FitRes.metrics` & `get_properties` & `evaluate`**: All data-dependent counts (`train_samples`, `train_positives`, `confirmed_feedback_rows`, `base_train_rows`, `base_val_rows`, `num_val`) and unprivatized local validation metrics are suppressed (`0` / `0.0`), leaving only public identifiers, payload byte size, tree count, and data-independent DP accounting metadata.
