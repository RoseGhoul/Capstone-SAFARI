## 10. Addendum: Three-Way Evaluation Reporting & Threshold Selection Discipline

This section supplements Section 6 (Business Evaluation Metrics & Thresholds) and
Section 7 (Fairness) with two protocols that must be followed for results to be
reported honestly, given the composite-label circularity documented in
`label_validation_report.md` (Section 5).

### 10.1 Three-way metric reporting (required)

`app_fraud_suspected` (632 cases) is a deterministic function of five raw features
— `cop_result`, `cop_override`, `call_before_transaction`, `first_time_payee`,
`transfer_percentage_of_balance` — all of which remain in `X`. A model trained on
`app_fraud_label` should therefore be expected to achieve near-perfect recall on the
`app_fraud_suspected` subset independent of genuine model quality, since it can
reconstruct the generating rule directly from its inputs. Reporting a single
aggregate metric over all of `app_fraud_label` would blend this expected rule
recovery with real generalization and overstate the model's performance.

**All metrics in Section 6 (Recall@0.1%FPR, Recall@1%FPR, PR-AUC, F1) must be
computed and reported three times per evaluation run:**

| Subset | Rows evaluated | Interpretation |
|---|---|---|
| Overall | All `app_fraud_label == 1` positives | Combined figure — not interpretable alone |
| `isFraud`-only | `isFraud == 1` positives | **Primary generalization metric** — the number to headline |
| `app_fraud_suspected`-only | `app_fraud_suspected == 1` positives | Expected near-perfect; confirms rule recovery, not new signal |

Implementation: compute predictions once on the full test set, then slice the
positive class by these three masks (negatives stay the same across all three) when
computing each metric. Add a `metrics_by_subset.md` table to the training output
alongside the existing `metrics_report.md`.

**Reporting rule:** any presentation, walkthrough, or model card referencing model
performance must cite the `isFraud`-only figure as the headline metric, not the
overall figure. The overall and `app_fraud_suspected`-only figures may be shown for
completeness but must be labeled as expected-inflated / rule-recovery numbers.

### 10.2 Threshold selection discipline (required)

To avoid implicitly overfitting the operating threshold to the test set:

1. Train the model on the **train** split only.
2. Select the decision threshold(s) for the target FPR levels (0.1%, 1.0%) using
   the **validation** split only — this is what the FPR/recall tradeoff curve in
   Section 6 should be built from.
3. Apply the resulting fixed threshold(s) to the **test** split exactly once to
   produce the final reported numbers.
4. Do not re-tune the threshold after seeing test-set results. If test performance
   is unsatisfactory, return to step 2 with the validation split, not the test
   split — the test split is spent once results are reported.

This applies per subset in §10.1 as well: the threshold itself is chosen once
(against validation, using the overall or `isFraud`-only positive class — pick one
and state which), then the same fixed threshold is applied when computing all three
subset breakdowns on test. Do not select different thresholds per subset, or the
comparison in §10.1 becomes uninterpretable.

### 10.3 Full seeding for reproducibility

`random_state=42` at the top level does not guarantee determinism for gradient
boosting libraries, which maintain separate internal RNG streams for row/column
subsampling. Set explicitly, in addition to the top-level seed:

- **LightGBM**: `bagging_seed`, `feature_fraction_seed`, `data_random_seed`
- **XGBoost**: seed is generally propagated by `random_state`/`seed`, but confirm
  `subsample` / `colsample_bytree` sampling is deterministic across reruns by
  running training twice and diffing the saved metrics — do not assume from
  documentation alone.

Add a `assert_reproducible()` check to `validate.py`: train twice with identical
config, assert `metrics_report.md` values match exactly (or within float tolerance)
across the two runs, before treating any reported number as final.
