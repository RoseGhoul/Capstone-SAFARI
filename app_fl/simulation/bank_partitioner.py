import json
import os
from typing import Any, Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd

from app_fl.client.feedback_loader import FeedbackDatabase
from app_fl.client.model_manager import load_baseline_booster
from app_fl.client.validation import align_and_validate_features
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    PROCESSED_DATA_PATH,
    SITES_DATA_DIR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.logging import get_fl_logger
from app_fl.common.schemas import (
    GroundTruthLabel,
    HumanFeedbackSubmission,
    ReviewStatus,
)

logger = get_fl_logger("BankPartitioner")


def load_or_create_bank_partitions(
    force_rebuild: bool = False,
) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Phase 7: Partitions the APP dataset across 3 independent simulated banks
    (client_1, client_2, client_3) with realistic non-IID institutional distributions:
      - client_1 (Retail & Young Digital Bank): Skewed toward younger customers (age <= 40)
        and Low/Medium salary bands.
      - client_2 (Affluent & Senior Wealth Bank): Skewed toward older/retired customers (age > 48)
        and High/Very High salary bands.
      - client_3 (Commercial & Self-Employed Bank): Skewed toward Self-Employed, mid-career
        customers and high-velocity accounts.
    Strictly preserves temporal boundaries:
      - Local Train: step <= 550
      - Validation: 550 < step <= 650 (115,765 rows)
      - Untouched Test: step > 650 (80,826 rows)
    """
    cache_dir = os.path.join(SITES_DATA_DIR, "cached_splits")
    os.makedirs(cache_dir, exist_ok=True)
    summary_path = os.path.join(cache_dir, "partition_summary.json")
    global_val_path = os.path.join(cache_dir, "global_val.pkl")
    global_test_path = os.path.join(cache_dir, "global_test.pkl")

    site_ids = ["client_1", "client_2", "client_3"]

    if (
        not force_rebuild
        and os.path.exists(summary_path)
        and os.path.exists(global_val_path)
        and os.path.exists(global_test_path)
        and all(
            os.path.exists(os.path.join(SITES_DATA_DIR, sid, "local_train.pkl"))
            and os.path.exists(os.path.join(SITES_DATA_DIR, sid, "local_val.pkl"))
            for sid in site_ids
        )
    ):
        logger.info("Loading cached non-IID bank partitions from app_fl/sites_data/...")
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        df_global_val = pd.read_pickle(global_val_path)
        df_global_test = pd.read_pickle(global_test_path)
        site_splits = {}
        for sid in site_ids:
            site_splits[sid] = {
                "train": pd.read_pickle(os.path.join(SITES_DATA_DIR, sid, "local_train.pkl")),
                "val": pd.read_pickle(os.path.join(SITES_DATA_DIR, sid, "local_val.pkl")),
            }
        return site_splits, df_global_val, df_global_test, summary

    logger.info(f"Building non-IID 3-bank partitions from {PROCESSED_DATA_PATH}...")
    cols_to_load = APP_MODEL_B_FEATURES + [
        "step",
        "app_fraud_label",
        "isFraud",
        "app_fraud_suspected",
    ]
    df = pd.read_csv(PROCESSED_DATA_PATH, usecols=cols_to_load)

    # Separate temporal windows
    train_full = df[df["step"] <= 550].copy()
    df_global_val = df[(df["step"] > 550) & (df["step"] <= 650)].copy().reset_index(drop=True)
    df_global_test = df[df["step"] > 650].copy().reset_index(drop=True)

    # Retain 100% of positive fraud cases in train_full (6,674 positives) + representative
    # stratified negative sample (150,000 negatives) for fast, high-fidelity local bank training
    train_pos = train_full[train_full["app_fraud_label"] == 1]
    train_neg = train_full[train_full["app_fraud_label"] == 0].sample(
        n=min(150000, int((train_full["app_fraud_label"] == 0).sum())),
        random_state=42,
    )
    train_sampled = (
        pd.concat([train_pos, train_neg], ignore_index=True)
        .sort_values("step", kind="mergesort")
        .reset_index(drop=True)
    )
    train_sampled["transaction_id"] = [f"TXN_TR_{i:07d}" for i in range(len(train_sampled))]
    df_global_val["transaction_id"] = [f"TXN_VAL_{i:07d}" for i in range(len(df_global_val))]
    df_global_test["transaction_id"] = [f"TXN_TEST_{i:07d}" for i in range(len(df_global_test))]

    def assign_non_iid_bank(sub_df: pd.DataFrame, seed: int = 42) -> np.ndarray:
        """Assigns each row deterministically to one of 3 non-IID bank profiles."""
        rng = np.random.default_rng(seed)
        n = len(sub_df)
        age = sub_df["customer_age"].values
        sal = sub_df["salary_band"].astype(str).values
        emp = sub_df["employment_status"].astype(str).values

        # Base probabilities [client_1, client_2, client_3]
        probs = np.tile([0.34, 0.33, 0.33], (n, 1))

        # Retail/Young skew -> client_1
        mask_c1 = (age <= 38) | np.isin(sal, ["Low", "Medium"])
        probs[mask_c1] = [0.65, 0.15, 0.20]

        # Senior/Affluent skew -> client_2
        mask_c2 = (age >= 50) | np.isin(sal, ["High", "Very High"]) | (emp == "Retired")
        probs[mask_c2] = [0.15, 0.65, 0.20]

        # Self-Employed / Commercial skew -> client_3
        mask_c3 = np.isin(emp, ["Self-Employed", "Unemployed"]) & (age > 30) & (age < 55)
        probs[mask_c3] = [0.15, 0.20, 0.65]

        # Sample bank assignment per row
        u = rng.random(n)
        cum_p = np.cumsum(probs, axis=1)
        choices = (u[:, None] > cum_p).sum(axis=1)
        return np.array([f"client_{c + 1}" for c in choices])

    train_assignments = assign_non_iid_bank(train_sampled, seed=42)
    val_assignments = assign_non_iid_bank(df_global_val, seed=43)

    site_splits: Dict[str, Dict[str, pd.DataFrame]] = {}
    summary_sites: Dict[str, Any] = {}

    for sid in site_ids:
        s_dir = os.path.join(SITES_DATA_DIR, sid)
        os.makedirs(s_dir, exist_ok=True)

        s_train = train_sampled[train_assignments == sid].copy().reset_index(drop=True)
        s_val = df_global_val[val_assignments == sid].copy().reset_index(drop=True)

        s_train.to_pickle(os.path.join(s_dir, "local_train.pkl"))
        s_val.to_pickle(os.path.join(s_dir, "local_val.pkl"))

        site_splits[sid] = {"train": s_train, "val": s_val}
        summary_sites[sid] = {
            "train_rows": int(len(s_train)),
            "train_positives": int((s_train["app_fraud_label"] == 1).sum()),
            "train_fraud_rate": round(float(s_train["app_fraud_label"].mean()), 6),
            "mean_customer_age": round(float(s_train["customer_age"].mean()), 2),
            "val_rows": int(len(s_val)),
            "val_positives": int((s_val["app_fraud_label"] == 1).sum()),
        }

    df_global_val.to_pickle(global_val_path)
    df_global_test.to_pickle(global_test_path)

    summary = {
        "partition_strategy": "Non-IID Demographic & Institutional Skew (Retail vs Affluent/Senior vs Commercial/Self-Employed)",
        "sites": summary_sites,
        "global_val_rows": int(len(df_global_val)),
        "global_val_positives": int((df_global_val["app_fraud_label"] == 1).sum()),
        "global_test_rows": int(len(df_global_test)),
        "global_test_positives": int((df_global_test["app_fraud_label"] == 1).sum()),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return site_splits, df_global_val, df_global_test, summary


def seed_realistic_human_feedback_for_sites(
    site_splits: Dict[str, Dict[str, pd.DataFrame]],
    model_version: str = "APP_B_v1",
) -> Dict[str, Dict[str, Any]]:
    """
    Simulates realistic human analyst review queues at each bank site:
    1. Identifies actual False Negatives (missed frauds where baseline probability < 0.998786)
       and True Positives in the local training window, submitting them as CONFIRMED_FRAUD.
    2. Identifies actual False Positives (legitimate transactions where baseline probability >= 0.998786
       or elevated risk) and True Negatives, submitting them as LEGITIMATE.
    3. Adds UNCERTAIN analyst reviews to verify they are strictly excluded from training.
    """
    baseline_booster = load_baseline_booster()
    feedback_reports: Dict[str, Dict[str, Any]] = {}

    for idx, (sid, splits) in enumerate(site_splits.items()):
        fb_db = FeedbackDatabase(site_id=sid)
        df_tr = splits["train"]
        X_tr = align_and_validate_features(df_tr)
        y_tr = df_tr["app_fraud_label"].values
        probs = np.asarray(baseline_booster.predict(X_tr), dtype=np.float64)
        preds = (probs >= THRESHOLD_STRICT_01_FPR).astype(int)

        # Find hard False Negatives (y == 1 and pred == 0)
        fn_indices = np.where((y_tr == 1) & (preds == 0))[0]
        # Find False Positives / high-scoring negatives (y == 0 and prob >= 0.50)
        fp_indices = np.where((y_tr == 0) & (probs >= 0.50))[0]
        # Find True Positives (y == 1 and pred == 1)
        tp_indices = np.where((y_tr == 1) & (preds == 1))[0]
        # Find True Negatives (y == 0 and prob < 0.05)
        tn_indices = np.where((y_tr == 0) & (probs < 0.05))[0]

        rng = np.random.default_rng(100 + idx)
        selected_fn = fn_indices[: min(35, len(fn_indices))]
        selected_fp = fp_indices[: min(35, len(fp_indices))]
        selected_tp = rng.choice(tp_indices, size=min(25, len(tp_indices)), replace=False) if len(tp_indices) > 0 else []
        selected_tn = rng.choice(tn_indices, size=min(25, len(tn_indices)), replace=False) if len(tn_indices) > 0 else []
        # Also pick 10 rows for UNCERTAIN reviews
        uncertain_pool = tn_indices[30:40] if len(tn_indices) >= 40 else tn_indices[:5]

        submissions: List[HumanFeedbackSubmission] = []

        def make_sub(row_idx: int, gt: GroundTruthLabel, note: str) -> HumanFeedbackSubmission:
            row = df_tr.iloc[row_idx]
            feat_dict = {f: row[f] for f in APP_MODEL_B_FEATURES}
            # Convert numpy types to native python for JSON serialization
            clean_feat = {
                k: (v.item() if hasattr(v, "item") else v) for k, v in feat_dict.items()
            }
            p_val = float(probs[row_idx])
            pred_val = int(preds[row_idx])
            return HumanFeedbackSubmission(
                transaction_id=f"{sid}_REV_{int(row_idx):06d}",
                model_name="APP_MODEL_B_ABLATED",
                model_version=model_version,
                prediction=pred_val,
                fraud_probability=round(p_val, 6),
                risk_level="CRITICAL_FRAUD" if pred_val == 1 else "ELEVATED_RISK",
                review_status=ReviewStatus.REVIEWED,
                ground_truth=gt,
                fraud_type="APP",
                reviewer_id=f"ANALYST_{sid.upper()}",
                reviewer_notes=note,
                step=int(row["step"]),
                features=clean_feat,
            )

        for i in selected_fn:
            submissions.append(make_sub(int(i), GroundTruthLabel.CONFIRMED_FRAUD, "Investigator confirmed APP scam missed by strict threshold"))
        for i in selected_tp:
            submissions.append(make_sub(int(i), GroundTruthLabel.CONFIRMED_FRAUD, "Investigator confirmed blocked APP scam"))
        for i in selected_fp:
            submissions.append(make_sub(int(i), GroundTruthLabel.LEGITIMATE, "Customer verified legitimate high-value transfer (False Positive)"))
        for i in selected_tn:
            submissions.append(make_sub(int(i), GroundTruthLabel.LEGITIMATE, "Routine audit confirmed legitimate payment"))
        for i in uncertain_pool:
            submissions.append(make_sub(int(i), GroundTruthLabel.UNCERTAIN, "Awaiting customer callback verification; mark UNCERTAIN"))

        fb_db.add_reviews_batch(submissions)
        feedback_reports[sid] = fb_db.get_feedback_summary()
        logger.info(
            f"[{sid}] Seeded {len(submissions)} analyst reviews: "
            f"Confirmed={feedback_reports[sid]['confirmed_total']} "
            f"(FN={feedback_reports[sid]['false_negatives']}, FP={feedback_reports[sid]['false_positives']}), "
            f"Uncertain(Excluded)={feedback_reports[sid]['uncertain_excluded']}"
        )

    return feedback_reports
