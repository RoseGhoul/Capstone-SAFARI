# Implementation Plan (v2) — APP Fraud Preprocessing & Feature Engineering Pipeline

This revises the original plan to fix three structural risks: label leakage in the
synthetic APP-fraud signals, temporal leakage in behavioral aggregates, and gaps in
how this pipeline's output will integrate with teammates' models (e.g. mule-account
detection). Everything else from the original plan (project layout, cleaning checks,
plotting) is kept, with edits called out inline.

---

## 1. Problem Background & Context

PaySim simulates **Account Takeover (ATO)** fraud — a fraudster drains an existing
account. **Authorized Push Payment (APP)** fraud is different: the victim is deceived
into *authorizing* the payment themselves. PaySim has no native APP signal, so we
synthesize one. The core design constraint for this version of the plan:

> **Synthetic APP-fraud features must not be generated as a deterministic or
> near-deterministic function of `isFraud`.** If they are, any label we later derive
> from those features is circular — we'd just be rediscovering the label we used to
> create them. See §4.3.

---

## 2. Project Structure

```
dataset_paysim/
│
├── original/
│   └── dataset_paysim.csv
├── processed/
│   ├── app_fraud_dataset.csv        # full engineered dataset
│   └── schema.json                  # column dictionary — shared with teammates
├── reports/
│   ├── preprocessing_report.md
│   ├── label_validation_report.md   # NEW — sanity-checks the derived label
│   └── pipeline.log
├── outputs/
│   ├── fraud_vs_non_fraud.png
│   ├── transaction_amount_dist.png
│   ├── scam_types_dist.png
│   ├── cop_success_rate.png
│   ├── beneficiary_risk_dist.png
│   ├── customer_behaviour_dist.png
│   └── correlation_heatmap.png
├── config.py
├── utils.py
├── preprocessing.py                  # Phase 1
├── feature_engineering.py            # Phase 2 (behavioral, temporal-safe)
├── synthetic_app_features.py         # Phase 3 (isolated — see §4.3)
├── labeling.py                       # Phase 4 (isolated — see §5)
├── eda.py                            # Phase 5
├── validate.py                       # automated verification
└── README.md
```

Splitting the original `feature_engineering.py` into `feature_engineering.py`,
`synthetic_app_features.py`, and `labeling.py` is deliberate: it keeps "real"
behavioral features, "synthetic scenario" features, and "label derivation" in
separate modules with separate random seeds, so leakage between them is a code
review question, not something buried in one 400-line file.

---

## 3. Global Config & Utilities

**`config.py`**
- Paths, dtype map for the 6.36M-row load (`float32`, `int32`, `category` for `type`).
- `RANDOM_SEED` — but use **three separate seeded `Generator` instances**
  (`rng_behavior`, `rng_synthetic`, `rng_label_noise`), not one global seed, so
  synthetic-feature randomness can't accidentally correlate with anything else.
- `MERCHANT_PREFIX = "M"` — for the merchant balance exception (§4.1).
- Risk-scoring coefficients, salary bands, scam-type category lists.

**`utils.py`**
- Logging (console + `reports/pipeline.log`).
- `time_block` context manager for timing each phase.
- `assert_no_label_leakage(df, feature_cols, label_col, threshold=0.9)` — a small
  helper (see §7) that checks mutual-information / AUC of each synthetic feature
  against the label it's meant to help predict, and raises a warning if any single
  feature alone near-perfectly predicts the label.

---

## 4. Phase 1 — Data Cleaning (`preprocessing.py`)

Same checks as the original plan, with one addition:

1. **Datatype validation & downcasting** (`float32`/`int32`/`category`).
2. **Duplicate removal.**
3. **Missing value handling** (defensive; PaySim is normally complete).
4. **Outlier analysis** — IQR bounds on `amount`, logged not dropped.
5. **Consistency checks:**
   - `amount > 0`.
   - Originator: `oldbalanceOrg - newbalanceOrig ≈ amount`.
   - Destination: `newbalanceDest - oldbalanceDest ≈ amount`.

### 4.1 Merchant exception (NEW)

PaySim never populates balances for destination accounts prefixed `M` (merchants) —
`oldbalanceDest`/`newbalanceDest` are always 0 for `PAYMENT` transactions to
merchants. Before running the destination balance check:

```python
df["is_merchant_dest"] = df["nameDest"].str.startswith("M")
# exclude is_merchant_dest rows from the destination-balance consistency check,
# flag them separately instead of counting them as anomalies
```

This keeps `preprocessing_report.md` honest — the "balance inconsistency" count
should reflect real anomalies, not a known simulator quirk.

6. **Transaction type validation** against `{CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER}`.

Output: `reports/preprocessing_report.md` — counts, outliers, balance stats, and the
merchant-exception count broken out separately.

---

## 5. Phase 2 — Behavioral Feature Engineering (`feature_engineering.py`)

**Key change from v1: every "as of this transaction" aggregate is computed as an
expanding (point-in-time) statistic, sorted by account and `step`, not a global
aggregate joined back onto all rows.** A flat `groupby("nameOrig")["amount"].mean()`
joined onto every row for that customer leaks future transactions into past ones.

### 5.1 Time features (unchanged, already point-in-time by construction)
- `transaction_hour = (step - 1) % 24`
- `transaction_day = ((step - 1) // 24) + 1`
- `is_weekend`

### 5.2 Customer behavior — expanding, not global

```python
df = df.sort_values(["nameOrig", "step"])
g = df.groupby("nameOrig")["amount"]

# shift(1) so the current row's own amount isn't included in its own baseline
df["customer_transaction_count"] = g.cumcount()
df["customer_avg_transaction"]   = g.transform(lambda s: s.shift().expanding().mean())
df["customer_std_transaction"]   = g.transform(lambda s: s.shift().expanding().std())
df["customer_max_transaction"]   = g.transform(lambda s: s.shift().expanding().max())

df["customer_amount_zscore"] = (
    (df["amount"] - df["customer_avg_transaction"])
    / (df["customer_std_transaction"].fillna(0) + 1e-5)
)
df["amount_vs_average_ratio"] = df["amount"] / (df["customer_avg_transaction"].fillna(0) + 1e-5)
```

- First transaction per customer has no prior history → `customer_avg_transaction`
  etc. are `NaN`; fill with a documented sentinel (e.g. 0 count, `amount` itself as
  the "average") rather than silently dropping rows — note this explicitly in
  `preprocessing_report.md` since it affects ~all unique customers once each.
- `days_since_first_transaction = (step - first_step) / 24`, where `first_step` is
  the customer's first observed step (this is safe — it's a fixed reference point,
  not a future-looking one).

**Performance note:** `groupby().transform()` with a Python lambda is the exact
pattern the original plan wanted to avoid, and expanding-window stats are inherently
harder to vectorize with dict-maps. At 6.36M rows this will be the slowest step in
the pipeline. Options, in order of preference:
1. Use `pandas`' built-in `.expanding()` (implemented in Cython) rather than a raw
   Python lambda — much faster than it looks.
2. If still too slow, drop to `numpy` with `np.add.accumulate` per group via
   `groupby.apply` with pre-sorted arrays, or use `polars` for this step specifically
   (its window functions are considerably faster on data this size).
3. As a last resort, downsample customers for the expanding-stats features and
   document the sampling in the report — but try (1)/(2) first.

### 5.3 Beneficiary behavior — same expanding-window treatment

```python
df = df.sort_values(["nameDest", "step"])
g = df.groupby("nameDest")

df["beneficiary_transaction_count"] = g.cumcount()
df["beneficiary_total_received"]    = g["amount"].transform(lambda s: s.shift().expanding().sum())
df["beneficiary_avg_received"]      = g["amount"].transform(lambda s: s.shift().expanding().mean())
df["beneficiary_unique_senders"]    = g["nameOrig"].transform(
    lambda s: s.shift().expanding().apply(lambda x: x.nunique(), raw=False)
)
df["is_new_beneficiary"] = df["beneficiary_transaction_count"] == 0
```

- `beneficiary_unique_senders` via expanding `nunique` is expensive; if it's too
  slow, approximate with a running set stored in a dict keyed by `nameDest`, updated
  in a single forward pass (O(n) instead of O(n²) inside pandas).
- `beneficiary_age_days` — **do not** make this "younger for fraud, older for
  legitimate" as a direct label-conditioned draw (see §4.3's rule). Instead, derive
  it structurally: `beneficiary_age_days = step_at_first_observed_transaction`, i.e.
  an account's "age" in this simulation is genuinely how long we've seen it
  transacting. This is both more defensible and removes one leakage source for free.
- `beneficiary_risk_score` — build this **after** labeling, or exclude `isFraud`
  from its inputs; base it only on the structural features above (age, count,
  unique senders, `is_new_beneficiary`), not on the fraud flag itself.

### 5.4 Transaction-level features (unchanged, all point-in-time safe)
- `balance_change_ratio = (oldbalanceOrg - newbalanceOrig) / (amount + 1e-5)`
- `large_transfer_flag`, `round_amount_flag`, `high_risk_amount_flag`
- `transfer_percentage_of_balance = amount / (oldbalanceOrg + 1e-5)`

### 5.5 Velocity features — rolling window, explicit algorithm

`transaction_velocity_1h` / `_24h`: count of the customer's transactions in the
trailing 1/24-hour window as of `step`. Implementation:

```python
df = df.sort_values(["nameOrig", "step"])
df["transaction_velocity_1h"] = (
    df.groupby("nameOrig")
      .rolling(window="1h", on="step_as_timestamp", closed="left")["amount"]
      .count()
      .reset_index(level=0, drop=True)
)
```
(Convert `step`, which is in hours, to a synthetic timestamp column first, since
`.rolling(window=...)` needs a time-like index.) Document this as the deliberately
slow step and consider caching the intermediate result to disk after computing it
once, since Phase 2 will likely be re-run many times during development.

---

## 6. Phase 3 — Synthetic APP-Specific Features (`synthetic_app_features.py`)

**This is the module that most needs to change from v1.** The goal is to generate
features that are *correlated with* fraud (because that's realistic — real APP fraud
does have a higher CoP-fail rate, more first-time payees, etc.) without being
*deterministic functions of* `isFraud`, which is what causes circularity later.

### 6.1 Design rule
Every synthetic column gets its probability from a **base rate plus a bounded,
noisy adjustment**, not a hard swap between two fixed probabilities:

```python
# v1 (avoid): near-deterministic split
p_fail = 0.75 if row.isFraud else 0.01

# v2: base rate + capped, noisy signal — still correlated, not deterministic
base_fail_rate = 0.03
fraud_lift = rng_synthetic.beta(2, 5) * 0.4          # noisy, bounded [0, ~0.4]
p_fail = base_fail_rate + row.isFraud * fraud_lift
p_fail = np.clip(p_fail + rng_synthetic.normal(0, 0.05), 0, 1)
cop_result = "FAIL" if rng_synthetic.random() < p_fail else "PASS"
```

Apply the same pattern (base rate + noisy, capped lift conditioned on `isFraud`,
plus independent noise) to: `cop_override`, `call_before_transaction`,
`sms_before_transaction`, `first_time_payee`/`beneficiary_known`,
`victim_previous_fraud_count` (Poisson rate itself gets a small random jitter per
row rather than two fixed rates), `victim_risk_score`.

This keeps the realism (fraud rows are still meaningfully more likely to show these
signals) while ensuring no single feature or small combination of features can
reconstruct `isFraud` with near-100% accuracy — which is what made the v1 label
refinement circular.

### 6.2 Scam typing, demographics
- `scam_type` — categorical, conditioned on `amount` band **and** `isFraud==1`,
  unchanged from v1 (this one is fine — it's descriptive metadata for fraud rows
  only, not a signal feeding back into fraud detection).
- `customer_age`, `account_age_days`, `salary_band`, `employment_status` — sampled
  from distributions, fine as-is; these don't feed the circular label step.

### 6.3 Verification gate
After generating this module's output, run
`utils.assert_no_label_leakage(df, synthetic_feature_cols, "isFraud")` and record
the per-feature AUC-against-`isFraud` in `reports/label_validation_report.md`. Set a
threshold (e.g. no single feature should exceed ~0.85 AUC against `isFraud` alone) —
if a feature blows past it, loosen its noise parameters and regenerate.

---

## 7. Phase 4 — APP Fraud Label Refinement (`labeling.py`)

Reframe this phase's deliverable: **`app_fraud_label` is a hypothesis, not ground
truth.**

- Keep `app_fraud_label = 1` wherever `isFraud == 1` (this part is real).
- For `isFraud == 0` rows, compute a **composite APP-risk score** from the Phase 3
  signals (CoP fail + override + call-before-transfer + first-time payee + high
  transfer %), rather than a hard boolean flip to `1`. Store this as
  `app_fraud_risk_score` (continuous, 0–1) alongside a separate boolean
  `app_fraud_suspected` using a documented, tunable threshold.
- Do **not** silently fold `app_fraud_suspected` into `app_fraud_label` for training
  purposes without flagging it. Keep three columns:
  - `isFraud` — original ground truth (ATO).
  - `app_fraud_suspected` — derived, synthetic-signal-based hypothesis.
  - `app_fraud_label` — whichever the downstream model wants to train on, but the
    README must state which of the two feeds it and why.
- `fraud_category` — mapped from `scam_type` + `app_fraud_label`, defaulting to
  `"Normal"`.

`reports/label_validation_report.md` should include: how many rows were flagged
by `app_fraud_suspected`, the distribution of `app_fraud_risk_score`, and the
per-feature AUC check from §6.3, so anyone reading it understands this label was
synthetically derived and by how much margin.

---

## 8. Phase 5 — EDA & Plotting (`eda.py`)

Unchanged from v1, generated from a stratified 100k-row downsample of non-fraud rows
plus all fraud/suspected rows:

- Fraud vs. non-fraud class balance (pie).
- Transaction amount distribution, fraud vs. legitimate (KDE/boxplot).
- Scam type distribution among fraud cases (bar).
- CoP pass/fail rates (grouped bar).
- Beneficiary risk score distribution (histogram).
- Customer transaction velocity vs. amount (scatter).
- Correlation heatmap of engineered numeric features.

Add one new plot: **AUC of each synthetic feature against `isFraud`**, from the
Phase 3 leakage check — a quick bar chart so the leakage-avoidance work is visible
in the deliverable, not just in a log file.

---

## 9. Integration With Teammates' Models (NEW)

Since this pipeline's output will be combined with mule-account and other fraud
models, before writing code:

1. **Agree a shared `schema.json`** (column names, dtypes, ID field conventions,
   whether risk scores are 0–1 or 0–100, whether `step` or wall-clock timestamps
   are the shared time key) — commit this to the repo root so nobody's join breaks
   later.
2. **Document `app_fraud_label` as synthetic** in the top-level README in bold —
   whoever does the ensembling step needs to know this isn't equivalent in
   trustworthiness to a real label.
3. Consider whether **`beneficiary_risk_score`** should be exposed as a standalone,
   reusable function (`compute_beneficiary_risk(df) -> Series`) rather than baked
   into this pipeline only — a "risk of this destination account" signal is likely
   useful to the mule-detection model too, and computing it twice with different
   logic risks inconsistent scores for the same account across the group's models.
4. Class imbalance: this pipeline doesn't resample for training (only for plotting).
   Note in the README that whoever trains on `app_fraud_dataset.csv` needs their own
   strategy (class weights, SMOTE, undersampling) — don't assume it's handled.

---

## 10. Verification Plan

**Automated (`validate.py`):**
- Output row count matches raw input row count.
- No unexpected nulls in engineered/synthetic columns (first-transaction `NaN`s in
  expanding features are expected and documented, not a failure).
- `first_time_payee` is the exact inverse of `beneficiary_known`.
- Z-score handles zero-std customers (no `inf`/`NaN` leakage into downstream stats).
- **No temporal leakage**: for a sample of customers, assert that
  `customer_avg_transaction` at row *i* only reflects rows before *i* in `step`
  order (spot-check by recomputing manually for ~100 random customers).
- **No label leakage**: `assert_no_label_leakage` threshold check from §6.3 passes
  and is logged in `label_validation_report.md`.
- Plots are saved to `outputs/`.

**Manual:**
- Review `preprocessing_report.md` (duplicates, missing values, outlier thresholds,
  balance validation, merchant-exception count).
- Review `label_validation_report.md` (suspected-fraud count, risk score
  distribution, per-feature AUC).
- Visual check of plots in `outputs/`.
- Cross-check `schema.json` against teammates' expected input format before merging.

---

## 11. What Changed vs. the Original Plan (Summary)

| Area | v1 | v2 |
|---|---|---|
| Customer/beneficiary aggregates | Global, joined to all rows | Expanding, point-in-time only |
| Synthetic APP features | Near-deterministic on `isFraud` | Base rate + bounded noisy lift |
| `app_fraud_label` | Hard boolean, treated as ground truth | Split into `app_fraud_suspected` (hypothesis) + risk score, documented as synthetic |
| Merchant destinations | Not addressed — inflates balance-check anomalies | Explicit `is_merchant_dest` exception |
| Leakage checking | None | `assert_no_label_leakage` gate + report + plot |
| Cross-team integration | Not addressed | `schema.json`, reusable risk-score function, README disclaimers, class-imbalance note |
