"""SAFARI Recovery Phase R2.1 — Test-Origin APP Adapter, Authorization-Gated NPA Adapter & Negative Controls.

Guarantees:
  - APPStreamAdapter selects genuine PaySim-derived 39-feature test-origin records
    (step > 650, outside APP_B_v1 training step <= 550 and outside 551..650 tuning/gating),
    splits them into three strictly disjoint chronological experiment cohorts
    (TEST_ORIGIN_FEEDBACK_CANDIDATE, RESERVED_CANDIDATE_VALIDATION, RESERVED_FINAL_EVALUATION),
    distributes TEST_ORIGIN_FEEDBACK_CANDIDATE across client_1/client_2/client_3 with
    reproducible non-IID institutional/demographic skew, preserves exact unmodified feature
    values, and isolates all ground-truth labels and class counts inside VerifierLabelStore.
  - NPAStreamAdapter fails closed on any real Home Credit ingestion attempt while
    owner authorization remains UNCONFIRMED, and supplies clearly marked non-sensitive
    35-feature synthetic contract fixtures distributed across all three banks (with zero
    invented ground truth and feedback_training_eligible=False) for routing/contract testing.
  - NegativeControlBuilder provides all 7 required negative-control fixtures.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .contracts import (
    APP_BOOL_FEATURES,
    NPADatasetAuthorizationError,
    PROJECT_ROOT,
    audit_historical_app_fl_feedback,
    get_npa_dataset_authorization_status,
    load_app_feature_contract,
    load_npa_feature_contract,
    require_npa_dataset_authorization,
    validate_app_features,
    validate_npa_features,
)
from .schemas import (
    APP_FEATURE_SCHEMA_VERSION,
    BANK_IDS,
    DataProvenance,
    EventDomain,
    ExperimentPartitionRole,
    NPA_FEATURE_SCHEMA_VERSION,
    PartitionRole,
    VerificationStatus,
    VerifierLabelRecord,
)

APP_TARGET_SEMANTICS = (
    "PaySim mobile-money fraud + synthetic APP social-engineering scam target "
    "(app_fraud_label = isFraud OR app_fraud_suspected)."
)
NPA_TARGET_SEMANTICS = (
    "Home Credit Cash-loan origination binary repayment difficulty indicator (TARGET=1)."
)


def _sha256_id_list(ids: List[str]) -> str:
    joined = "|".join(sorted(ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _allocate_counts_by_weights(total: int, weights: Tuple[float, float, float]) -> List[int]:
    """Deterministically allocates integer counts across 3 banks summing exactly to total."""
    if total <= 0:
        return [0, 0, 0]
    w_sum = float(sum(weights))
    if w_sum <= 0.0:
        raise ValueError(f"Bank weights must sum to > 0, got {weights}")
    norm = [float(w) / w_sum for w in weights]
    raw = [total * p for p in norm]
    floors = [int(x) for x in raw]
    remainder = total - sum(floors)
    fracs = sorted(range(len(weights)), key=lambda i: (-(raw[i] - floors[i]), i))
    for i in range(remainder):
        floors[fracs[i]] += 1
    return floors


def assign_non_iid_bank_for_app(sub_df: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """Assigns PaySim APP rows deterministically to client_1/client_2/client_3 using the
    same non-IID demographic/institutional profile skew as app_fl/simulation/bank_partitioner.py:
      - client_1 (Retail & Young Digital Bank): skewed toward age <= 38 / Low-Medium salary
      - client_2 (Affluent & Senior Wealth Bank): skewed toward age >= 50 / High-Very High / Retired
      - client_3 (Commercial & Self-Employed Bank): skewed toward Self-Employed / mid-career
    Uses ONLY input demographics (never ground-truth labels).
    """
    rng = np.random.default_rng(seed)
    n = len(sub_df)
    if n == 0:
        return np.array([], dtype=object)

    age = sub_df["customer_age"].values
    sal = sub_df["salary_band"].astype(str).values
    emp = sub_df["employment_status"].astype(str).values

    probs = np.tile([0.34, 0.33, 0.33], (n, 1))
    mask_c1 = (age <= 38) | np.isin(sal, ["Low", "Medium"])
    probs[mask_c1] = [0.65, 0.15, 0.20]

    mask_c2 = (age >= 50) | np.isin(sal, ["High", "Very High"]) | (emp == "Retired")
    probs[mask_c2] = [0.15, 0.65, 0.20]

    mask_c3 = np.isin(emp, ["Self-Employed", "Unemployed"]) & (age > 30) & (age < 55)
    probs[mask_c3] = [0.15, 0.20, 0.65]

    u = rng.random(n)
    cum_p = np.cumsum(probs, axis=1)
    choices = (u[:, None] > cum_p).sum(axis=1)
    return np.array([f"client_{int(c) + 1}" for c in choices], dtype=object)


def classify_app_record_partition(
    *,
    step: int,
    transaction_id: str,
    source_split_hint: Optional[str] = None,
) -> Tuple[PartitionRole, str, List[str], bool]:
    """Determines original APP dataset partition provenance, disclosure note, permitted uses, and default FL eligibility.

    Never labels historically consumed FL rows or baseline training records as fresh eligible FL feedback.
    """
    fl_audit = audit_historical_app_fl_feedback()
    consumed_ids = set(fl_audit["consumed_transaction_ids"])

    if transaction_id in consumed_ids:
        return (
            PartitionRole.HISTORICALLY_CONSUMED_FL_FEEDBACK,
            "Historically consumed in APP FL Round 2 (app_fl/sites_data/client_*/feedback.db, step <= 550). "
            "Blocked from silent reassignment as new FL feedback.",
            ["HISTORICAL_AUDIT_ONLY"],
            False,
        )

    if step <= 550:
        return (
            PartitionRole.BASELINE_TRAINING_HISTORY,
            "Part of APP_B_v1 centralized baseline training window (step <= 550 per dataset_paysim/train_model.py). "
            "Not eligible as fresh unseen FL feedback.",
            ["HISTORICAL_AUDIT_ONLY"],
            False,
        )

    if 551 <= step <= 600:
        return (
            PartitionRole.PREVIOUSLY_USED_TUNING_CALIBRATION,
            "PaySim post-baseline window (551 <= step <= 600, tune_val). Not used to fit APP_B_v1 tree weights "
            "and never consumed by app_fl feedback.db, but previously used for early-stopping / FL hyperparameter tuning.",
            ["HISTORICAL_EXPOSURE_ONLY"],
            False,
        )

    if 601 <= step <= 650:
        return (
            PartitionRole.PREVIOUSLY_USED_TUNING_CALIBRATION,
            "PaySim validation/gating window (601 <= step <= 650, gate_val). Previously used for APP_B_v1 "
            "threshold selection and APP_FL_v1..v12 promotion gating; excluded from new FL training.",
            ["HISTORICAL_CALIBRATION_AUDIT_ONLY"],
            False,
        )

    # step > 650
    return (
        PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
        "PaySim test-origin retrospective benchmark window (step > 650, global_test.pkl). Outside APP_B_v1 "
        "training (step <= 550) and outside 551..650 tuning/gating, but previously inspected during earlier "
        "development; NEVER a pristine blind holdout.",
        ["RETROSPECTIVE_TEST_ORIGIN_EXPERIMENT_DISJOINT_COHORTS"],
        False,
    )


def _extract_native_app_feature_dict(
    row: pd.Series,
    feature_names: List[str],
    feature_types: Dict[str, str],
) -> Dict[str, Any]:
    """Converts one pre-engineered PaySim APP DataFrame row into a strict 39-feature dict.

    Preserves exact original numeric values without inventing defaults or rounding fractional
    day counts (e.g., beneficiary_age_days, days_since_first_transaction remain exact float64
    values matching APP_B_v1 training data).
    """
    out: Dict[str, Any] = {}
    for feat in feature_names:
        raw_val = row[feat]
        if pd.isna(raw_val):
            out[feat] = None
        elif feat in APP_BOOL_FEATURES:
            out[feat] = bool(raw_val)
        elif feature_types.get(feat) == "int":
            val_f = float(raw_val.item() if hasattr(raw_val, "item") else raw_val)
            out[feat] = int(val_f) if val_f.is_integer() else val_f
        elif hasattr(raw_val, "item"):
            out[feat] = raw_val.item()
        else:
            out[feat] = raw_val
    return out


def _filter_serving_compatible_app_rows(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    """Selects strictly valid 39-feature PaySim APP rows without mutating or inventing any values.

    Excludes only PaySim simulator anomalies where oldbalanceOrg == 0 causes
    transfer_percentage_of_balance = amount / 1e-5 > 1.0 or out-of-range calendar/age values.
    Preserves exact fractional float values (such as beneficiary_age_days and
    days_since_first_transaction) unmodified.
    """
    mask = (
        df[feature_names].notna().all(axis=1)
        & (df["amount"] > 0.0)
        & (df["transfer_percentage_of_balance"] >= 0.0)
        & (df["transfer_percentage_of_balance"] <= 1.0)
        & (df["transaction_day"] >= 1)
        & (df["transaction_day"] <= 31)
        & (df["customer_age"] >= 18)
        & (df["customer_age"] <= 100)
    )
    return df[mask].copy()


class APPStreamAdapter:
    """Loads genuine original PaySim-derived 39-feature APP events and isolated ground-truth records."""

    def __init__(self, sites_data_dir: Optional[Path] = None) -> None:
        self.sites_data_dir = Path(sites_data_dir) if sites_data_dir else (PROJECT_ROOT / "app_fl" / "sites_data")
        self.contract = load_app_feature_contract()
        self.feature_names: List[str] = list(self.contract["features"])
        self.feature_types: Dict[str, str] = dict(self.contract["feature_types"])

    def load_test_origin_feedback_candidates(
        self,
        *,
        count: int,
        seed: int = 42,
        feedback_step_range: Tuple[int, int] = (651, 688),
        candidate_val_step_range: Tuple[int, int] = (689, 700),
        final_eval_step_range: Tuple[int, int] = (701, 743),
        bank_weights: Tuple[float, float, float] = (0.45, 0.30, 0.25),
    ) -> Tuple[List[Dict[str, Any]], List[VerifierLabelRecord], Dict[str, Any], List[Dict[str, Any]]]:
        """R2.1 primary APP test-origin preparation (privileged offline data preparation).

        Partitions genuine PaySim global_test.pkl (step > 650, outside APP_B_v1 training <= 550
        and outside 551..650 tuning/gating) into three strictly disjoint chronological cohorts:
          1. TEST_ORIGIN_FEEDBACK_CANDIDATE (feedback_step_range, default 651..688)
          2. RESERVED_CANDIDATE_VALIDATION  (candidate_val_step_range, default 689..700)
          3. RESERVED_FINAL_EVALUATION      (final_eval_step_range, default 701..743)

        Distributes TEST_ORIGIN_FEEDBACK_CANDIDATE records across client_1, client_2, client_3
        with reproducible non-IID demographic/institutional skew and distinct bank volumes.
        Returns:
          - blueprints (label-free stream event blueprints)
          - verifier_labels (isolated VerifierLabelRecord list)
          - public_partition_summary (strictly label-free cohort sizes/step ranges/disjointness proof)
          - privileged_cohort_summaries (class-level stats for VerifierLabelStore ONLY)
        """
        fb_min, fb_max = feedback_step_range
        val_min, val_max = candidate_val_step_range
        ev_min, ev_max = final_eval_step_range

        if fb_min <= 650 or val_min <= 650 or ev_min <= 650:
            raise ValueError(
                "All R2.1 test-origin APP cohorts MUST use step > 650 (outside baseline <= 550 and tuning/gating 551..650)."
            )
        if not (fb_min <= fb_max < val_min <= val_max < ev_min <= ev_max):
            raise ValueError(
                f"Disjoint chronological step ranges required: got feedback={feedback_step_range}, "
                f"candidate_val={candidate_val_step_range}, final_eval={final_eval_step_range}"
            )

        pkl_path = self.sites_data_dir / "cached_splits" / "global_test.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Missing original APP global_test split: {pkl_path}")

        df_raw = pd.read_pickle(pkl_path)
        df_valid = _filter_serving_compatible_app_rows(df_raw[df_raw["step"] > 650], self.feature_names)
        df_valid = df_valid.sort_values(["step", "transaction_id"], kind="mergesort").reset_index(drop=True)

        # Cross-check against historically consumed FL feedback IDs (must be strictly zero overlap)
        fl_audit = audit_historical_app_fl_feedback()
        consumed_ids = set(fl_audit["consumed_transaction_ids"])

        df_fb_pool = df_valid[(df_valid["step"] >= fb_min) & (df_valid["step"] <= fb_max)].copy().reset_index(drop=True)
        df_val_pool = df_valid[(df_valid["step"] >= val_min) & (df_valid["step"] <= val_max)].copy().reset_index(drop=True)
        df_eval_pool = df_valid[(df_valid["step"] >= ev_min) & (df_valid["step"] <= ev_max)].copy().reset_index(drop=True)

        fb_ids = set(df_fb_pool["transaction_id"].astype(str))
        val_ids = set(df_val_pool["transaction_id"].astype(str))
        eval_ids = set(df_eval_pool["transaction_id"].astype(str))

        if (fb_ids & val_ids) or (fb_ids & eval_ids) or (val_ids & eval_ids):
            raise RuntimeError("Partition integrity failure: overlap detected among R2.1 APP test-origin cohorts.")
        if (fb_ids | val_ids | eval_ids) & consumed_ids:
            raise RuntimeError("Partition integrity failure: overlap with historically consumed APP FL feedback.db.")

        # Assign non-IID banks to the feedback-candidate pool using demographic/institutional skew
        df_fb_pool["assigned_bank"] = assign_non_iid_bank_for_app(df_fb_pool, seed=seed + 101)

        # Privileged cohort audit rows (stored strictly in VerifierLabelStore, NEVER in public API!)
        privileged_cohort_summaries: List[Dict[str, Any]] = [
            {
                "cohort_key": "APP::POOL::TEST_ORIGIN_FEEDBACK_CANDIDATE",
                "model_family": "APP",
                "experiment_partition_role": ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE.value,
                "simulated_bank_id": None,
                "total_count": int(len(df_fb_pool)),
                "positive_count": int((df_fb_pool["app_fraud_label"] == 1).sum()),
                "negative_count": int((df_fb_pool["app_fraud_label"] == 0).sum()),
                "step_min": int(df_fb_pool["step"].min()) if len(df_fb_pool) else None,
                "step_max": int(df_fb_pool["step"].max()) if len(df_fb_pool) else None,
                "record_ids_sha256": _sha256_id_list(list(fb_ids)),
            },
            {
                "cohort_key": "APP::POOL::RESERVED_CANDIDATE_VALIDATION",
                "model_family": "APP",
                "experiment_partition_role": ExperimentPartitionRole.RESERVED_CANDIDATE_VALIDATION.value,
                "simulated_bank_id": None,
                "total_count": int(len(df_val_pool)),
                "positive_count": int((df_val_pool["app_fraud_label"] == 1).sum()),
                "negative_count": int((df_val_pool["app_fraud_label"] == 0).sum()),
                "step_min": int(df_val_pool["step"].min()) if len(df_val_pool) else None,
                "step_max": int(df_val_pool["step"].max()) if len(df_val_pool) else None,
                "record_ids_sha256": _sha256_id_list(list(val_ids)),
            },
            {
                "cohort_key": "APP::POOL::RESERVED_FINAL_EVALUATION",
                "model_family": "APP",
                "experiment_partition_role": ExperimentPartitionRole.RESERVED_FINAL_EVALUATION.value,
                "simulated_bank_id": None,
                "total_count": int(len(df_eval_pool)),
                "positive_count": int((df_eval_pool["app_fraud_label"] == 1).sum()),
                "negative_count": int((df_eval_pool["app_fraud_label"] == 0).sum()),
                "step_min": int(df_eval_pool["step"].min()) if len(df_eval_pool) else None,
                "step_max": int(df_eval_pool["step"].max()) if len(df_eval_pool) else None,
                "record_ids_sha256": _sha256_id_list(list(eval_ids)),
            },
        ]

        # Non-IID bank quotas and distinct bank-level positive proportions (offline privileged prep ONLY!)
        bank_quotas = _allocate_counts_by_weights(count, bank_weights)
        # Distinct per-bank target positive fractions so banks are non-IID in both demographics & fraud prevalence
        bank_pos_fractions = {"client_1": 0.14, "client_2": 0.22, "client_3": 0.30}

        rng = random.Random(seed)
        blueprints: List[Dict[str, Any]] = []
        labels: List[VerifierLabelRecord] = []
        selected_ids_by_bank: Dict[str, List[str]] = {}

        for bank_idx, bank_id in enumerate(BANK_IDS):
            quota = bank_quotas[bank_idx]
            sub = df_fb_pool[df_fb_pool["assigned_bank"] == bank_id].sort_values(
                ["step", "transaction_id"], kind="mergesort"
            ).reset_index(drop=True)
            selected_ids_by_bank[bank_id] = []
            if quota <= 0:
                continue
            if len(sub) < quota:
                raise ValueError(
                    f"Bank {bank_id} test-origin pool has only {len(sub)} valid rows, fewer than requested quota={quota}."
                )

            pos_idx = sub.index[sub["app_fraud_label"] == 1].tolist()
            neg_idx = sub.index[sub["app_fraud_label"] == 0].tolist()

            target_pos = min(len(pos_idx), max(1, int(round(quota * bank_pos_fractions[bank_id]))))
            target_neg = min(len(neg_idx), quota - target_pos)
            # Fill any remainder if positives were capped
            if target_pos + target_neg < quota:
                target_neg = min(len(neg_idx), quota - target_pos)

            chosen_pos = rng.sample(pos_idx, target_pos) if target_pos > 0 else []
            chosen_neg = rng.sample(neg_idx, target_neg) if target_neg > 0 else []
            chosen = sorted(chosen_pos + chosen_neg)

            bank_pos_selected = 0
            bank_neg_selected = 0
            bank_steps: List[int] = []

            for idx in chosen:
                row = sub.iloc[idx]
                txn_id = str(row["transaction_id"])
                step_val = int(row["step"])
                bank_steps.append(step_val)
                selected_ids_by_bank[bank_id].append(txn_id)

                feat_dict = _extract_native_app_feature_dict(row, self.feature_names, self.feature_types)
                val_status, val_errors = validate_app_features(feat_dict)
                if val_status != "VALID_COMPLETE":
                    raise ValueError(
                        f"Selected APP test-origin record {txn_id} failed 39-feature contract validation: {val_errors}"
                    )

                orig_role, _, _, _ = classify_app_record_partition(
                    step=step_val,
                    transaction_id=txn_id,
                    source_split_hint="global_test_step_gt_650",
                )
                assert orig_role == PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION

                source_ref = f"paysim_app_test_origin::{bank_id}::{txn_id}"
                prov = DataProvenance(
                    dataset_name="PaySim-derived Original APP Dataset (Test-Origin Slice, 39 Ablated Features)",
                    source_file="app_fl/sites_data/cached_splits/global_test.pkl",
                    authorization_status="AUTHORIZED_ACADEMIC_SYNTHETIC",
                    original_split_name=f"global_test_step_{fb_min}_{fb_max}",
                    original_partition_role=PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
                    experiment_partition_role=ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE,
                    historical_exposure_status="RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST",
                    prior_evaluation_role_retired=True,
                    prior_exposure_note=(
                        f"PaySim test-origin record (step={step_val} > 650, outside APP_B_v1 training <= 550 and "
                        f"outside 551..650 tuning/gating). Explicitly reassigned from previously inspected global_test.pkl "
                        f"to TEST_ORIGIN_FEEDBACK_CANDIDATE for {bank_id}; permanently retired from independent final evaluation. "
                        f"Disjoint from RESERVED_CANDIDATE_VALIDATION ({val_min}..{val_max}) and RESERVED_FINAL_EVALUATION ({ev_min}..{ev_max})."
                    ),
                    permitted_future_use=[
                        "R3_ROUTING_AND_GENUINE_APP_INFERENCE",
                        "R4_CONTROLLED_DELAYED_VERIFICATION",
                        "R5_RETROSPECTIVE_FL_FEEDBACK_CANDIDATE",
                    ],
                    eligible_for_new_fl_feedback=True,
                    is_synthetic_fixture=False,
                    is_negative_control=False,
                )
                blueprints.append(
                    {
                        "event_domain": EventDomain.PAYMENT_TRANSACTION,
                        "original_event_time_or_step": step_val,
                        "source_namespace": "paysim_app_test_origin",
                        "source_record_reference": source_ref,
                        "partition_role": PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
                        "original_partition_role": PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
                        "experiment_partition_role": ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE,
                        "historical_exposure_status": "RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST",
                        "feedback_training_eligible": True,
                        "feature_schema_version": APP_FEATURE_SCHEMA_VERSION,
                        "features": feat_dict,
                        "extra_fields": {},
                        "schema_validation_status": val_status,
                        "schema_validation_errors": val_errors,
                        "verification_status": VerificationStatus.PENDING_VERIFICATION,
                        "simulated_bank_id": bank_id,
                        "data_provenance": prov,
                        "_sort_key": (step_val, bank_id, txn_id),
                    }
                )
                y_val = int(row["app_fraud_label"])
                if y_val == 1:
                    bank_pos_selected += 1
                else:
                    bank_neg_selected += 1

                labels.append(
                    VerifierLabelRecord(
                        source_record_reference=source_ref,
                        event_id="PENDING_ASSIGNMENT",
                        model_family="APP",
                        target_name="app_fraud_label",
                        target_semantics=APP_TARGET_SEMANTICS,
                        ground_truth_label=y_val,
                        aux_target_components={
                            "isFraud": int(row["isFraud"]),
                            "app_fraud_suspected": int(row["app_fraud_suspected"]),
                        },
                        original_event_time_or_step=step_val,
                        partition_role=PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
                        original_partition_role=PartitionRole.PREVIOUSLY_INSPECTED_EVALUATION,
                        experiment_partition_role=ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE,
                        historical_exposure_status="RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST",
                        simulated_bank_id=bank_id,
                        eligible_for_new_fl_feedback=True,
                        verification_provenance="ORIGINAL_PAYSIM_TEST_ORIGIN_APP_LABEL_ISOLATED_VERIFIER",
                    )
                )

            privileged_cohort_summaries.append(
                {
                    "cohort_key": f"APP::STREAM_SELECTED::{bank_id}",
                    "model_family": "APP",
                    "experiment_partition_role": ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE.value,
                    "simulated_bank_id": bank_id,
                    "total_count": len(selected_ids_by_bank[bank_id]),
                    "positive_count": bank_pos_selected,
                    "negative_count": bank_neg_selected,
                    "step_min": min(bank_steps) if bank_steps else None,
                    "step_max": max(bank_steps) if bank_steps else None,
                    "record_ids_sha256": _sha256_id_list(selected_ids_by_bank[bank_id]),
                }
            )

        # Verify strict zero cross-bank overlap among selected IDs
        all_selected = [tid for tids in selected_ids_by_bank.values() for tid in tids]
        if len(all_selected) != len(set(all_selected)):
            raise RuntimeError("Cross-bank duplication detected in APP test-origin selection.")

        # Chronological presentation ordering preserving precomputed temporal feature integrity
        paired = sorted(zip(blueprints, labels), key=lambda pair: pair[0]["_sort_key"])
        ordered_bp = [p[0] for p in paired]
        ordered_lbl = [p[1] for p in paired]

        # Strictly label-free public partition allocation manifest (zero class counts!)
        public_partition_summary = {
            "source_file": "app_fl/sites_data/cached_splits/global_test.pkl",
            "baseline_training_boundary_step_max": 550,
            "historical_tuning_gating_step_range": [551, 650],
            "global_test_raw_rows": int(len(df_raw)),
            "global_test_valid_39f_rows": int(len(df_valid)),
            "disjoint_cohorts_verified": True,
            "overlap_with_baseline_or_tuning_or_consumed_fl": 0,
            "overlap_between_feedback_val_eval": 0,
            "cross_bank_overlap": 0,
            "cohorts": {
                ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE.value: {
                    "step_range": [fb_min, fb_max],
                    "eligible_pool_rows": int(len(df_fb_pool)),
                    "selected_into_stream_rows": len(all_selected),
                    "selected_by_bank": {b: len(selected_ids_by_bank.get(b, [])) for b in BANK_IDS},
                    "pool_ids_sha256": _sha256_id_list(list(fb_ids)),
                    "selected_ids_sha256": _sha256_id_list(all_selected),
                    "prior_evaluation_role_retired": True,
                    "eligible_for_new_fl_feedback": True,
                    "historical_exposure_disclosure": (
                        "Reassigned from previously inspected global_test.pkl (step > 650). "
                        "Outside APP_B_v1 training (<= 550), permanently retired from future independent final evaluation."
                    ),
                },
                ExperimentPartitionRole.RESERVED_CANDIDATE_VALIDATION.value: {
                    "step_range": [val_min, val_max],
                    "reserved_pool_rows": int(len(df_val_pool)),
                    "selected_into_stream_rows": 0,
                    "pool_ids_sha256": _sha256_id_list(list(val_ids)),
                    "eligible_for_new_fl_feedback": False,
                    "permitted_use": "Future FL candidate validation and threshold calibration ONLY (never local FL updates).",
                },
                ExperimentPartitionRole.RESERVED_FINAL_EVALUATION.value: {
                    "step_range": [ev_min, ev_max],
                    "reserved_pool_rows": int(len(df_eval_pool)),
                    "selected_into_stream_rows": 0,
                    "pool_ids_sha256": _sha256_id_list(list(eval_ids)),
                    "eligible_for_new_fl_feedback": False,
                    "permitted_use": (
                        "Retrospective final performance comparison ONLY (never local FL updates or threshold tuning). "
                        "Disclosure: step > 650 was inspected during earlier development and is NOT a pristine blind holdout."
                    ),
                },
                ExperimentPartitionRole.HISTORICAL_EXPOSURE_ONLY.value: {
                    "step_range": [1, 650],
                    "selected_into_stream_rows": 0,
                    "eligible_for_new_fl_feedback": False,
                    "note": "Includes APP_B_v1 training (<= 550), 361 historically consumed feedback.db rows, tune_val (551..600), and gate_val (601..650).",
                },
            },
        }
        return ordered_bp, ordered_lbl, public_partition_summary, privileged_cohort_summaries

    def load_post_baseline_events(
        self,
        *,
        count: int,
        seed: int = 42,
        step_min: int = 551,
        step_max: int = 600,
    ) -> Tuple[List[Dict[str, Any]], List[VerifierLabelRecord]]:
        """Legacy R2 loader (retained for backward compatibility if explicitly configured)."""
        if count <= 0:
            return [], []
        if step_min <= 550:
            raise ValueError(
                f"Baseline training window (step <= 550) cannot be selected as post-baseline stream (got step_min={step_min})."
            )
        if step_max > 650:
            raise ValueError(
                f"Retrospective evaluation window (step > 650) must be loaded via load_test_origin_feedback_candidates() "
                f"or load_historical_eval_events() (got step_max={step_max})."
            )

        rng = random.Random(seed)
        per_bank_quota = [count // 3 + (1 if i < count % 3 else 0) for i in range(3)]

        blueprints: List[Dict[str, Any]] = []
        labels: List[VerifierLabelRecord] = []

        for bank_idx, bank_id in enumerate(BANK_IDS):
            quota = per_bank_quota[bank_idx]
            if quota <= 0:
                continue
            pkl_path = self.sites_data_dir / bank_id / "local_val.pkl"
            if not pkl_path.is_file():
                raise FileNotFoundError(f"Missing original APP bank split: {pkl_path}")

            df = pd.read_pickle(pkl_path)
            sub = df[(df["step"] >= step_min) & (df["step"] <= step_max)].copy()
            sub = _filter_serving_compatible_app_rows(sub, self.feature_names)
            sub = sub.sort_values(["step", "transaction_id"], kind="mergesort").reset_index(drop=True)

            pos_idx = sub.index[sub["app_fraud_label"] == 1].tolist()
            neg_idx = sub.index[sub["app_fraud_label"] == 0].tolist()

            target_pos = min(len(pos_idx), max(1, quota // 5))
            target_neg = min(len(neg_idx), quota - target_pos)
            chosen_pos = rng.sample(pos_idx, target_pos) if target_pos > 0 else []
            chosen_neg = rng.sample(neg_idx, target_neg) if target_neg > 0 else []
            chosen = sorted(chosen_pos + chosen_neg)

            for idx in chosen:
                row = sub.iloc[idx]
                txn_id = str(row["transaction_id"])
                step_val = int(row["step"])
                feat_dict = _extract_native_app_feature_dict(row, self.feature_names, self.feature_types)
                val_status, val_errors = validate_app_features(feat_dict)
                if val_status != "VALID_COMPLETE":
                    raise ValueError(
                        f"Selected APP record {txn_id} failed 39-feature contract validation: {val_errors}"
                    )

                role, exposure_note, permitted_uses, fl_elig = classify_app_record_partition(
                    step=step_val,
                    transaction_id=txn_id,
                    source_split_hint=f"val_step_{step_min}_{step_max}",
                )
                source_ref = f"paysim_app::{bank_id}::{txn_id}"

                prov = DataProvenance(
                    dataset_name="PaySim-derived Original APP Dataset (39 Ablated Features)",
                    source_file=f"app_fl/sites_data/{bank_id}/local_val.pkl",
                    authorization_status="AUTHORIZED_ACADEMIC_SYNTHETIC",
                    original_split_name=f"val_tune_step_{step_min}_{step_max}" if step_max <= 600 else "val_gate_step_601_650",
                    original_partition_role=role,
                    experiment_partition_role=ExperimentPartitionRole.HISTORICAL_EXPOSURE_ONLY,
                    historical_exposure_status="BASELINE_OR_TUNING_EXPOSED",
                    prior_evaluation_role_retired=False,
                    prior_exposure_note=exposure_note,
                    permitted_future_use=permitted_uses,
                    eligible_for_new_fl_feedback=fl_elig,
                    is_synthetic_fixture=False,
                    is_negative_control=False,
                )
                blueprints.append(
                    {
                        "event_domain": EventDomain.PAYMENT_TRANSACTION,
                        "original_event_time_or_step": step_val,
                        "source_namespace": "paysim_app_original",
                        "source_record_reference": source_ref,
                        "partition_role": role,
                        "original_partition_role": role,
                        "experiment_partition_role": ExperimentPartitionRole.HISTORICAL_EXPOSURE_ONLY,
                        "historical_exposure_status": "BASELINE_OR_TUNING_EXPOSED",
                        "feedback_training_eligible": fl_elig,
                        "feature_schema_version": APP_FEATURE_SCHEMA_VERSION,
                        "features": feat_dict,
                        "extra_fields": {},
                        "schema_validation_status": val_status,
                        "schema_validation_errors": val_errors,
                        "verification_status": VerificationStatus.PENDING_VERIFICATION,
                        "simulated_bank_id": bank_id,
                        "data_provenance": prov,
                        "_sort_key": (step_val, bank_id, txn_id),
                    }
                )
                labels.append(
                    VerifierLabelRecord(
                        source_record_reference=source_ref,
                        event_id="PENDING_ASSIGNMENT",
                        model_family="APP",
                        target_name="app_fraud_label",
                        target_semantics=APP_TARGET_SEMANTICS,
                        ground_truth_label=int(row["app_fraud_label"]),
                        aux_target_components={
                            "isFraud": int(row["isFraud"]),
                            "app_fraud_suspected": int(row["app_fraud_suspected"]),
                        },
                        original_event_time_or_step=step_val,
                        partition_role=role,
                        original_partition_role=role,
                        experiment_partition_role=ExperimentPartitionRole.HISTORICAL_EXPOSURE_ONLY,
                        historical_exposure_status="BASELINE_OR_TUNING_EXPOSED",
                        simulated_bank_id=bank_id,
                        eligible_for_new_fl_feedback=fl_elig,
                        verification_provenance="ORIGINAL_PAYSIM_APP_LABEL_ISOLATED_VERIFIER",
                    )
                )

        paired = sorted(zip(blueprints, labels), key=lambda pair: pair[0]["_sort_key"])
        return [p[0] for p in paired], [p[1] for p in paired]

    def load_historical_eval_events(
        self,
        *,
        count: int,
        seed: int = 42,
    ) -> Tuple[List[Dict[str, Any]], List[VerifierLabelRecord]]:
        """Loads a bounded PREVIOUSLY_INSPECTED_EVALUATION sample from global_test.pkl (legacy R2 mode)."""
        if count <= 0:
            return [], []
        pkl_path = self.sites_data_dir / "cached_splits" / "global_test.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"Missing original APP global_test split: {pkl_path}")

        df = pd.read_pickle(pkl_path)
        df = _filter_serving_compatible_app_rows(df[df["step"] > 650], self.feature_names)
        df = df.sort_values(["step", "transaction_id"], kind="mergesort").reset_index(drop=True)

        rng = random.Random(seed + 10007)
        pos_idx = df.index[df["app_fraud_label"] == 1].tolist()
        neg_idx = df.index[df["app_fraud_label"] == 0].tolist()
        target_pos = min(len(pos_idx), max(1, count // 3))
        target_neg = min(len(neg_idx), count - target_pos)
        chosen = sorted(rng.sample(pos_idx, target_pos) + rng.sample(neg_idx, target_neg))

        blueprints: List[Dict[str, Any]] = []
        labels: List[VerifierLabelRecord] = []

        for idx in chosen:
            row = df.iloc[idx]
            txn_id = str(row["transaction_id"])
            step_val = int(row["step"])
            feat_dict = _extract_native_app_feature_dict(row, self.feature_names, self.feature_types)
            val_status, val_errors = validate_app_features(feat_dict)
            if val_status != "VALID_COMPLETE":
                raise ValueError(f"Historical eval APP record {txn_id} failed 39-feature contract: {val_errors}")

            role, exposure_note, permitted_uses, fl_elig = classify_app_record_partition(
                step=step_val,
                transaction_id=txn_id,
                source_split_hint="global_test_step_gt_650",
            )
            source_ref = f"paysim_app::global_test::{txn_id}"
            prov = DataProvenance(
                dataset_name="PaySim-derived Original APP Dataset (Retrospective Benchmark Split)",
                source_file="app_fl/sites_data/cached_splits/global_test.pkl",
                authorization_status="AUTHORIZED_ACADEMIC_SYNTHETIC",
                original_split_name="global_test_step_651_743",
                original_partition_role=role,
                experiment_partition_role=ExperimentPartitionRole.HISTORICAL_EXPOSURE_ONLY,
                historical_exposure_status="RETROSPECTIVE_GLOBAL_TEST_RESERVED",
                prior_evaluation_role_retired=False,
                prior_exposure_note=exposure_note,
                permitted_future_use=["HISTORICAL_BENCHMARK_DEMO_ONLY_NO_NEW_FL"],
                eligible_for_new_fl_feedback=False,
                is_synthetic_fixture=False,
                is_negative_control=False,
            )
            blueprints.append(
                {
                    "event_domain": EventDomain.PAYMENT_TRANSACTION,
                    "original_event_time_or_step": step_val,
                    "source_namespace": "paysim_app_historical_eval",
                    "source_record_reference": source_ref,
                    "partition_role": role,
                    "original_partition_role": role,
                    "experiment_partition_role": ExperimentPartitionRole.HISTORICAL_EXPOSURE_ONLY,
                    "historical_exposure_status": "RETROSPECTIVE_GLOBAL_TEST_RESERVED",
                    "feedback_training_eligible": False,
                    "feature_schema_version": APP_FEATURE_SCHEMA_VERSION,
                    "features": feat_dict,
                    "extra_fields": {},
                    "schema_validation_status": val_status,
                    "schema_validation_errors": val_errors,
                    "verification_status": VerificationStatus.PENDING_VERIFICATION,
                    "simulated_bank_id": None,
                    "data_provenance": prov,
                    "_sort_key": (step_val, "global_test", txn_id),
                }
            )
            labels.append(
                VerifierLabelRecord(
                    source_record_reference=source_ref,
                    event_id="PENDING_ASSIGNMENT",
                    model_family="APP",
                    target_name="app_fraud_label",
                    target_semantics=APP_TARGET_SEMANTICS,
                    ground_truth_label=int(row["app_fraud_label"]),
                    aux_target_components={
                        "isFraud": int(row["isFraud"]),
                        "app_fraud_suspected": int(row["app_fraud_suspected"]),
                    },
                    original_event_time_or_step=step_val,
                    partition_role=role,
                    original_partition_role=role,
                    experiment_partition_role=ExperimentPartitionRole.HISTORICAL_EXPOSURE_ONLY,
                    historical_exposure_status="RETROSPECTIVE_GLOBAL_TEST_RESERVED",
                    simulated_bank_id=None,
                    eligible_for_new_fl_feedback=False,
                    verification_provenance="ORIGINAL_PAYSIM_APP_RETROSPECTIVE_BENCHMARK_LABEL",
                )
            )

        return blueprints, labels


class NPAStreamAdapter:
    """Fail-closed NPA 35-feature event-schema adapter.

    Blocks any real Home Credit dataset ingestion while owner data-use authorization
    remains UNCONFIRMED. Provides clearly marked permitted, non-sensitive 35-feature
    contract fixtures distributed across all three simulated banks (with zero invented
    ground truth and feedback_training_eligible=False) for routing/contract testing.
    """

    def __init__(self) -> None:
        self.contract = load_npa_feature_contract()
        self.feature_names: List[str] = list(self.contract["features"])

    @staticmethod
    def get_authorization_status() -> Dict[str, Any]:
        return get_npa_dataset_authorization_status()

    def load_authorized_real_npa_events(
        self,
        *,
        count: int,
        seed: int = 42,
    ) -> Tuple[List[Dict[str, Any]], List[VerifierLabelRecord]]:
        """Attempts to ingest real Home Credit NPA records — strictly FAILS CLOSED until authorized."""
        require_npa_dataset_authorization()
        raise NotImplementedError(
            "Owner-authorized Home Credit NPA ingestion pipeline requires explicit partition approval "
            "outside protected PHASE_B_TEST."
        )

    def build_authorized_event_from_record(
        self,
        *,
        record_features: Dict[str, Any],
        source_record_id: str,
        simulated_bank_id: str,
        partition_role: PartitionRole,
        original_split_name: str,
        experiment_partition_role: ExperimentPartitionRole = ExperimentPartitionRole.TEST_ORIGIN_FEEDBACK_CANDIDATE,
    ) -> Dict[str, Any]:
        """Schema adapter contract for an authorized 35-feature Home Credit record (fails closed while unauthorized)."""
        require_npa_dataset_authorization()
        val_status, val_errors = validate_npa_features(record_features)
        if val_status != "VALID_COMPLETE":
            raise ValueError(f"NPA record {source_record_id} failed 35-feature contract: {val_errors}")
        return {
            "event_domain": EventDomain.CREDIT_RISK_APPLICATION,
            "original_event_time_or_step": "STATIC_ORIGINATION_SNAPSHOT",
            "source_namespace": "home_credit_npa_original",
            "source_record_reference": f"home_credit_npa::{simulated_bank_id}::{source_record_id}",
            "partition_role": partition_role,
            "original_partition_role": partition_role,
            "experiment_partition_role": experiment_partition_role,
            "historical_exposure_status": "RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST",
            "feedback_training_eligible": False,
            "feature_schema_version": NPA_FEATURE_SCHEMA_VERSION,
            "features": dict(record_features),
            "extra_fields": {},
            "schema_validation_status": val_status,
            "schema_validation_errors": val_errors,
            "verification_status": VerificationStatus.PENDING_VERIFICATION,
            "simulated_bank_id": simulated_bank_id,
            "data_provenance": DataProvenance(
                dataset_name="Home Credit Default Risk (35-Feature NPA Contract)",
                source_file="AUTHORIZED_HOME_CREDIT_SPLIT",
                authorization_status="AUTHORIZED_OWNER_APPROVED",
                original_split_name=original_split_name,
                original_partition_role=partition_role,
                experiment_partition_role=experiment_partition_role,
                historical_exposure_status="RETROSPECTIVE_REASSIGNED_FROM_GLOBAL_TEST",
                prior_exposure_note="Authorized Home Credit origination snapshot (no observed calendar timestamps).",
                permitted_future_use=["ROUTING_AND_INFERENCE_DEMO"],
                eligible_for_new_fl_feedback=False,
                is_synthetic_fixture=False,
                is_negative_control=False,
            ),
        }

    def build_permitted_contract_fixtures(
        self,
        *,
        count: int,
        seed: int = 42,
        bank_weights: Tuple[float, float, float] = (0.20, 0.27, 0.53),
    ) -> List[Dict[str, Any]]:
        """Generates deterministic, strictly non-sensitive 35-feature NPA contract fixtures
        distributed across all three simulated banks with non-IID volume and credit profiles.

        Uses ONLY public metadata vocabularies from serving/npa_model/reference_preprocessor.json.
        Contains ZERO real Home Credit applicant rows, ZERO invented ground-truth labels, and
        strictly sets feedback_training_eligible=False.
        """
        if count <= 0:
            return []
        rng = random.Random(seed + 2026)

        org_choices = ["Business Entity Type 3", "Government", "Self-employed", "Trade: type 7", "School"]
        edu_choices = ["Higher education", "Secondary / secondary special", "Incomplete higher"]
        inc_choices = ["Working", "Commercial associate", "State servant", "Pensioner"]
        house_choices = ["House / apartment", "Rented apartment", "With parents", "Municipal apartment"]
        occ_choices = ["Core staff", "Managers", "Laborers", "Sales staff", "Accountants"]
        gender_choices = ["F", "M"]

        # Non-IID bank volume sequence mirroring c2_1_split_manifest.json (client_3 lending-heavier)
        bank_quotas = _allocate_counts_by_weights(count, bank_weights)
        bank_sequence: List[str] = []
        remaining = list(bank_quotas)
        while sum(remaining) > 0:
            for b_idx, b_id in enumerate(BANK_IDS):
                if remaining[b_idx] > 0:
                    bank_sequence.append(b_id)
                    remaining[b_idx] -= 1

        fixtures: List[Dict[str, Any]] = []
        for idx, bank_id in enumerate(bank_sequence):
            if bank_id == "client_1":
                income = round(rng.uniform(180000.0, 320000.0), 2)
                lti = round(rng.uniform(1.6, 2.8), 4)
                ext2 = round(rng.uniform(0.50, 0.78), 4)
                ext3 = round(rng.uniform(0.45, 0.75), 4)
            elif bank_id == "client_2":
                income = round(rng.uniform(110000.0, 200000.0), 2)
                lti = round(rng.uniform(2.0, 3.6), 4)
                ext2 = round(rng.uniform(0.32, 0.62), 4)
                ext3 = round(rng.uniform(0.30, 0.60), 4)
            else:
                income = round(rng.uniform(95000.0, 185000.0), 2)
                lti = round(rng.uniform(3.8, 6.8), 4)
                ext2 = round(rng.uniform(0.15, 0.45), 4)
                ext3 = round(rng.uniform(0.15, 0.48), 4)

            amt_credit = round(income * lti, 2)
            amt_goods = round(amt_credit * rng.uniform(0.85, 0.98), 2)
            amt_annuity = round(amt_credit * rng.uniform(0.045, 0.065), 2)
            active_loans = float(rng.randint(0, 4))
            closed_loans = float(rng.randint(1, 6))
            total_loans = active_loans + closed_loans
            b_total_credit = round(rng.uniform(120000.0, 950000.0), 2)
            b_debt_ratio = round(rng.uniform(0.05, 0.65), 4)
            b_total_debt = round(b_total_credit * b_debt_ratio, 2)

            features: Dict[str, Any] = {
                "EXT_SOURCE_2": ext2,
                "EXT_SOURCE_3": ext3,
                "AGE_YEARS": round(rng.uniform(24.0, 63.0), 2),
                "EMPLOYMENT_YEARS": round(rng.uniform(0.5, 22.0), 2),
                "REGISTRATION_YEARS": round(rng.uniform(1.0, 25.0), 2),
                "PHONE_CHANGE_YEARS": round(rng.uniform(0.1, 8.0), 2),
                "AMT_CREDIT": amt_credit,
                "AMT_ANNUITY": amt_annuity,
                "AMT_GOODS_PRICE": amt_goods,
                "AMT_INCOME_TOTAL": income,
                "LOAN_TO_INCOME_RATIO": round(amt_credit / income, 4),
                "EMI_TO_INCOME_RATIO": round(amt_annuity / income, 4),
                "CREDIT_TO_GOODS_RATIO": round(amt_credit / amt_goods, 4),
                "BUREAU_LAST_CREDIT_DAYS": float(-rng.randint(30, 900)),
                "BUREAU_DEBT_TO_CREDIT_RATIO": b_debt_ratio,
                "BUREAU_TOTAL_CREDIT": b_total_credit,
                "BUREAU_TOTAL_DEBT": b_total_debt,
                "BUREAU_AVG_CREDIT": round(b_total_credit / max(total_loans, 1.0), 2),
                "BUREAU_AVG_DEBT": round(b_total_debt / max(total_loans, 1.0), 2),
                "BUREAU_ACTIVE_LOANS": active_loans,
                "BUREAU_CLOSED_LOANS": closed_loans,
                "ORGANIZATION_TYPE": rng.choice(org_choices),
                "NAME_EDUCATION_TYPE": rng.choice(edu_choices),
                "NAME_INCOME_TYPE": rng.choice(inc_choices),
                "NAME_HOUSING_TYPE": rng.choice(house_choices),
                "BUREAU_TOTAL_LOANS": total_loans,
                "OCCUPATION_TYPE": rng.choice(occ_choices),
                "BUREAU_CONSUMER_CREDIT_COUNT": float(max(1, int(total_loans) - 1)),
                "AMT_REQ_CREDIT_BUREAU_YEAR": float(rng.randint(0, 5)),
                "OBS_30_CNT_SOCIAL_CIRCLE": float(rng.randint(0, 3)),
                "OBS_60_CNT_SOCIAL_CIRCLE": float(rng.randint(0, 3)),
                "BUREAU_CREDIT_CARD_COUNT": float(rng.randint(0, 3)),
                "REGION_RATING_CLIENT_W_CITY": float(rng.choice([1, 2, 3])),
                "REGION_RATING_CLIENT": float(rng.choice([1, 2, 3])),
                "CODE_GENDER": rng.choice(gender_choices),
            }

            val_status, val_errors = validate_npa_features(features)
            if val_status != "VALID_COMPLETE":
                raise RuntimeError(f"Generated NPA contract fixture #{idx} failed contract check: {val_errors}")

            source_ref = f"npa_contract_fixture::{bank_id}::SYN_NPA_FIXTURE_{idx + 1:04d}"
            prov = DataProvenance(
                dataset_name="SAFARI Permitted Non-Sensitive NPA 35-Feature Contract Fixture (Synthetic)",
                source_file="serving/stream/adapters.py (built from serving/npa_model/reference_preprocessor.json metadata only)",
                authorization_status="PERMITTED_NON_SENSITIVE_CONTRACT_FIXTURE",
                original_split_name="synthetic_npa_contract_fixture",
                original_partition_role=PartitionRole.SYNTHETIC_CONTRACT_FIXTURE,
                experiment_partition_role=ExperimentPartitionRole.SYNTHETIC_CONTRACT_FIXTURE,
                historical_exposure_status="SYNTHETIC_NO_REAL_DATA",
                prior_evaluation_role_retired=False,
                prior_exposure_note=(
                    "Real Home Credit NPA ingestion is BLOCKED pending owner data-use authorization. "
                    "This non-sensitive synthetic 35-feature contract fixture tests schema/routing compatibility "
                    "across all three banks without reading Home Credit applicant rows, without fabricating "
                    "ground-truth labels, and is strictly excluded from FL feedback."
                ),
                permitted_future_use=["SCHEMA_CONTRACT_TESTING", "R3_ROUTING_INTERFACE_VERIFICATION"],
                eligible_for_new_fl_feedback=False,
                is_synthetic_fixture=True,
                is_negative_control=False,
            )
            fixtures.append(
                {
                    "event_domain": EventDomain.CREDIT_RISK_APPLICATION,
                    "original_event_time_or_step": "STATIC_ORIGINATION_SNAPSHOT",
                    "source_namespace": "npa_synthetic_contract_fixture",
                    "source_record_reference": source_ref,
                    "partition_role": PartitionRole.SYNTHETIC_CONTRACT_FIXTURE,
                    "original_partition_role": PartitionRole.SYNTHETIC_CONTRACT_FIXTURE,
                    "experiment_partition_role": ExperimentPartitionRole.SYNTHETIC_CONTRACT_FIXTURE,
                    "historical_exposure_status": "SYNTHETIC_NO_REAL_DATA",
                    "feedback_training_eligible": False,
                    "feature_schema_version": NPA_FEATURE_SCHEMA_VERSION,
                    "features": features,
                    "extra_fields": {},
                    "schema_validation_status": val_status,
                    "schema_validation_errors": val_errors,
                    "verification_status": VerificationStatus.NOT_APPLICABLE_CONTRACT_FIXTURE,
                    "simulated_bank_id": bank_id,
                    "data_provenance": prov,
                }
            )
        return fixtures


class NegativeControlBuilder:
    """Builds the 7 required negative-control fixtures for R3 abstention & validation testing.

    Strictly contains ZERO fabricated model predictions and ZERO fake ground-truth labels.
    """

    @staticmethod
    def build_all(
        *,
        valid_app_reference_features: Dict[str, Any],
        valid_npa_reference_features: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        controls: List[Dict[str, Any]] = []

        def _make_prov(kind: str, note: str) -> DataProvenance:
            return DataProvenance(
                dataset_name="SAFARI R2.1 Negative Control Fixture Suite",
                source_file="serving/stream/adapters.py::NegativeControlBuilder",
                authorization_status="PERMITTED_NON_SENSITIVE_CONTRACT_FIXTURE",
                original_split_name="negative_control_suite",
                original_partition_role=PartitionRole.NEGATIVE_CONTROL_FIXTURE,
                experiment_partition_role=ExperimentPartitionRole.NEGATIVE_CONTROL_FIXTURE,
                historical_exposure_status="NEGATIVE_CONTROL_SYNTHETIC",
                prior_evaluation_role_retired=False,
                prior_exposure_note=note,
                permitted_future_use=["R3_ABSTENTION_AND_VALIDATION_TESTING"],
                eligible_for_new_fl_feedback=False,
                is_synthetic_fixture=True,
                is_negative_control=True,
                negative_control_kind=kind,
            )

        def _base_meta() -> Dict[str, Any]:
            return {
                "partition_role": PartitionRole.NEGATIVE_CONTROL_FIXTURE,
                "original_partition_role": PartitionRole.NEGATIVE_CONTROL_FIXTURE,
                "experiment_partition_role": ExperimentPartitionRole.NEGATIVE_CONTROL_FIXTURE,
                "historical_exposure_status": "NEGATIVE_CONTROL_SYNTHETIC",
                "feedback_training_eligible": False,
                "verification_status": VerificationStatus.NOT_APPLICABLE_NEGATIVE_CONTROL,
            }

        # 1. Missing mandatory APP feature (cop_result and type removed)
        nc1_feats = dict(valid_app_reference_features)
        nc1_feats.pop("cop_result", None)
        nc1_feats.pop("type", None)
        st1, err1 = validate_app_features(nc1_feats)
        controls.append(
            {
                **_base_meta(),
                "event_domain": EventDomain.PAYMENT_TRANSACTION,
                "original_event_time_or_step": 660,
                "source_namespace": "safari_negative_control",
                "source_record_reference": "neg_ctrl::NC_MISSING_MANDATORY_APP_001",
                "feature_schema_version": APP_FEATURE_SCHEMA_VERSION,
                "features": nc1_feats,
                "extra_fields": {},
                "schema_validation_status": st1,
                "schema_validation_errors": err1,
                "simulated_bank_id": "client_1",
                "data_provenance": _make_prov(
                    "MISSING_MANDATORY_APP_FEATURE",
                    "Negative control: APP payment missing mandatory features (type, cop_result). Must trigger Gate C abstention in R3.",
                ),
            }
        )

        # 2. Missing mandatory NPA feature (EXT_SOURCE_2 and AMT_CREDIT removed)
        nc2_feats = dict(valid_npa_reference_features)
        nc2_feats.pop("EXT_SOURCE_2", None)
        nc2_feats.pop("AMT_CREDIT", None)
        st2, err2 = validate_npa_features(nc2_feats)
        controls.append(
            {
                **_base_meta(),
                "event_domain": EventDomain.CREDIT_RISK_APPLICATION,
                "original_event_time_or_step": "STATIC_ORIGINATION_SNAPSHOT",
                "source_namespace": "safari_negative_control",
                "source_record_reference": "neg_ctrl::NC_MISSING_MANDATORY_NPA_002",
                "feature_schema_version": NPA_FEATURE_SCHEMA_VERSION,
                "features": nc2_feats,
                "extra_fields": {},
                "schema_validation_status": st2,
                "schema_validation_errors": err2,
                "simulated_bank_id": "client_2",
                "data_provenance": _make_prov(
                    "MISSING_MANDATORY_NPA_FEATURE",
                    "Negative control: NPA application missing mandatory features (EXT_SOURCE_2, AMT_CREDIT). Must abstain in R3.",
                ),
            }
        )

        # 3. Invalid categorical feature (out-of-vocabulary APP type & cop_result)
        nc3_feats = dict(valid_app_reference_features)
        nc3_feats["type"] = "CRYPTO_BRIDGE"
        nc3_feats["cop_result"] = "MAYBE"
        st3, err3 = validate_app_features(nc3_feats)
        controls.append(
            {
                **_base_meta(),
                "event_domain": EventDomain.PAYMENT_TRANSACTION,
                "original_event_time_or_step": 665,
                "source_namespace": "safari_negative_control",
                "source_record_reference": "neg_ctrl::NC_INVALID_CATEGORICAL_003",
                "feature_schema_version": APP_FEATURE_SCHEMA_VERSION,
                "features": nc3_feats,
                "extra_fields": {},
                "schema_validation_status": st3,
                "schema_validation_errors": err3,
                "simulated_bank_id": "client_3",
                "data_provenance": _make_prov(
                    "INVALID_CATEGORICAL_FEATURE",
                    "Negative control: invalid categorical values (type='CRYPTO_BRIDGE', cop_result='MAYBE'). Must fail Gate B semantics.",
                ),
            }
        )

        # 4. Unsupported event domain (offline ATO/Mule unintegrated)
        controls.append(
            {
                **_base_meta(),
                "event_domain": EventDomain.UNSUPPORTED_DOMAIN,
                "original_event_time_or_step": "2026-11-01T10:15:00Z",
                "source_namespace": "safari_negative_control",
                "source_record_reference": "neg_ctrl::NC_UNSUPPORTED_DOMAIN_004",
                "feature_schema_version": "ato_offline_unintegrated_v0",
                "features": {"login_velocity_10m": 9, "device_fingerprint_changed": True},
                "extra_fields": {"requested_domain": "ATO_SESSION_UNINTEGRATED"},
                "schema_validation_status": "UNSUPPORTED_DOMAIN",
                "schema_validation_errors": [
                    "Event domain UNSUPPORTED_DOMAIN is not supported by active APP/NPA serving models."
                ],
                "simulated_bank_id": "client_1",
                "data_provenance": _make_prov(
                    "UNSUPPORTED_EVENT_DOMAIN",
                    "Negative control: unsupported/unintegrated event domain. Must return NO_RELEVANT_MODEL / abstain.",
                ),
            }
        )

        # 5. Unknown or incomplete feature schema
        controls.append(
            {
                **_base_meta(),
                "event_domain": EventDomain.PAYMENT_TRANSACTION,
                "original_event_time_or_step": 670,
                "source_namespace": "safari_negative_control",
                "source_record_reference": "neg_ctrl::NC_UNKNOWN_INCOMPLETE_SCHEMA_005",
                "feature_schema_version": "legacy_core_unknown_v0",
                "features": {"amount": 4200.0, "legacy_channel_code": "CH_99", "branch_batch_flag": 1},
                "extra_fields": {},
                "schema_validation_status": "UNKNOWN_SCHEMA",
                "schema_validation_errors": [
                    "Unknown/incomplete feature_schema_version 'legacy_core_unknown_v0' (only 3 fields supplied; missing APP 39-feature contract)."
                ],
                "simulated_bank_id": "client_2",
                "data_provenance": _make_prov(
                    "UNKNOWN_OR_INCOMPLETE_SCHEMA",
                    "Negative control: unrecognized schema version and sparse legacy fields. Must trigger NEEDS_ENRICHMENT / abstention.",
                ),
            }
        )

        # 6. Malformed event (negative amount + wrong boolean type)
        nc6_feats = dict(valid_app_reference_features)
        nc6_feats["amount"] = -500.0
        nc6_feats["cop_override"] = "NOT_A_BOOL"
        st6, err6 = validate_app_features(nc6_feats)
        controls.append(
            {
                **_base_meta(),
                "event_domain": EventDomain.PAYMENT_TRANSACTION,
                "original_event_time_or_step": 675,
                "source_namespace": "safari_negative_control",
                "source_record_reference": "neg_ctrl::NC_MALFORMED_EVENT_006",
                "feature_schema_version": APP_FEATURE_SCHEMA_VERSION,
                "features": nc6_feats,
                "extra_fields": {},
                "schema_validation_status": st6,
                "schema_validation_errors": err6,
                "simulated_bank_id": "client_3",
                "data_provenance": _make_prov(
                    "MALFORMED_EVENT",
                    "Negative control: malformed financial values (amount=-500.0, cop_override='NOT_A_BOOL'). Must be rejected.",
                ),
            }
        )

        # 7. Record containing irrelevant extra fields alongside valid 39 APP features
        nc7_feats = dict(valid_app_reference_features)
        st7, err7 = validate_app_features(nc7_feats)
        controls.append(
            {
                **_base_meta(),
                "event_domain": EventDomain.PAYMENT_TRANSACTION,
                "original_event_time_or_step": 680,
                "source_namespace": "safari_negative_control",
                "source_record_reference": "neg_ctrl::NC_IRRELEVANT_EXTRA_FIELDS_007",
                "feature_schema_version": APP_FEATURE_SCHEMA_VERSION,
                "features": nc7_feats,
                "extra_fields": {
                    "loyalty_tier": "PLATINUM",
                    "branch_wall_color": "BLUE",
                    "marketing_opt_in": True,
                    "preferred_theme": "DARK",
                    "newsletter_frequency": "WEEKLY",
                    "parking_validation_code": "PK-882",
                    "statement_paper_weight_gsm": 90,
                    "welcome_banner_seen": True,
                },
                "schema_validation_status": st7,
                "schema_validation_errors": err7,
                "simulated_bank_id": "client_1",
                "data_provenance": _make_prov(
                    "IRRELEVANT_EXTRA_FIELDS",
                    "Negative/denominator control: valid 39 APP features plus 8 irrelevant bank columns in extra_fields. "
                    "Irrelevant fields must be ignored by Policy V2 banking-entry coverage denominator in R3.",
                ),
            }
        )

        return controls
