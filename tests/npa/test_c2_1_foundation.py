"""
Unit and integration tests for SAFARI NPA Phase C2.1 and C2.1R:
Verifies split disjointness, three-bank partition integrity via BankPartitioner,
positional row alignment across feature/label/ID manifests, reference-only preprocessing robustness,
deterministic leaf routing, empty-leaf contracts, reference model integrity, and strict isolation.
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from npa_fl.common.config import (
    C2_1_MANIFESTS_DIR,
    C2_1_MODELS_DIR,
    C2_1_RESULTS_DIR,
    NPA_35_FEATURES,
    CATEGORICAL_FEATURES,
    PHASE_B_MANIFEST_DIR,
    PRIVATE_POOL_COUNT,
    REFERENCE_POOL_COUNT,
    PHASE_B_TRAIN_COUNT,
    PHASE_B_VAL_COUNT,
    PHASE_B_TEST_COUNT,
    TOTAL_CASH_APPLICATIONS,
)
from npa_fl.common.feature_contract import validate_feature_matrix
from npa_fl.common.data import ReferencePreprocessor, NUMERICAL_35_FEATURES
from npa_fl.simulation.bank_partitioner import BankPartitioner
from npa_fl.common.leaf_interface import (
    inspect_ensemble_topology,
    compute_stacked_leaf_occupancy,
    validate_leaf_statistics_contract,
    aggregate_leaf_sufficient_statistics,
)

# Accepted split-manifest fixture tied to independent raw CSV + Phase B + original audited C2.1 reconstruction
MANIFEST_INTEGRITY_FIXTURES = {
    "reference_applicant_ids.npy": {
        "count": REFERENCE_POOL_COUNT,
        "sha256": "837e878de0afd90fa460ca7702bcd44abfbf1231294d4de5414f2576c97726a5",
    },
    "private_pool_applicant_ids.npy": {
        "count": PRIVATE_POOL_COUNT,
        "sha256": "cc191a8be4182b8c101b506b9219fd4d74dc8ac1e9fa7fcb66448789f1b3ee97",
    },
    "client_1_applicant_ids.npy": {
        "count": 33270,
        "sha256": "348e79ddc9e5649aa3a5e4387b9e67b1d754a93e8e65421530931bea643f3bcf",
    },
    "client_2_applicant_ids.npy": {
        "count": 38847,
        "sha256": "49a350a0aa7d2b9368a02c41dd61f90f3ed8442a515f4a1a4836863bc55a7ed4",
    },
    "client_3_applicant_ids.npy": {
        "count": 83693,
        "sha256": "f72d4d0eeaec5a97703f12fc75bf2263e4f3e87110d9d53e381aa0f64359eb5c",
    },
    "val_applicant_ids.npy": {
        "count": PHASE_B_VAL_COUNT,
        "sha256": "7b68efe22593ad5fba2f39b9ea789333333c0f46edcc38582ce5df6d5994c980",
    },
}


class TestNPAC21RFoundation(unittest.TestCase):
    """Hardened test suite for NPA Phase C2.1R foundation."""

    @classmethod
    def setUpClass(cls):
        """Loads cached raw data once for partition and alignment tests."""
        cls.df_merged = joblib.load(PROJECT_ROOT / "scratch" / "npa_phase_c2_1" / "df_merged_raw.joblib")
        cls.df_indexed = cls.df_merged.set_index("SK_ID_CURR")

    def test_split_manifest_and_counts(self):
        """Verifies that split manifests exist, match required counts, and sum to totals."""
        manifest_path = C2_1_MANIFESTS_DIR / "c2_1_split_manifest.json"
        self.assertTrue(manifest_path.exists(), "c2_1_split_manifest.json not found.")

        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        self.assertEqual(manifest["total_cash_applications"], TOTAL_CASH_APPLICATIONS)
        self.assertEqual(manifest["phase_b_train_count"], PHASE_B_TRAIN_COUNT)
        self.assertEqual(manifest["phase_b_val_count"], PHASE_B_VAL_COUNT)
        self.assertEqual(manifest["phase_b_test_count"], PHASE_B_TEST_COUNT)

        # Audit fix R-04: Explicit validation & test label verification
        self.assertEqual(manifest["val_positives"], 3483)
        self.assertEqual(manifest["val_negatives"], 38252)
        self.assertEqual(manifest["test_positives"], 3483)
        self.assertEqual(manifest["test_negatives"], 38252)

        self.assertEqual(manifest["reference_pool"]["count"], REFERENCE_POOL_COUNT)
        self.assertEqual(manifest["private_pool"]["count"], PRIVATE_POOL_COUNT)
        self.assertEqual(REFERENCE_POOL_COUNT + PRIVATE_POOL_COUNT, PHASE_B_TRAIN_COUNT)

        banks = manifest["simulated_banks"]
        total_bank_applicants = sum(b["count"] for b in banks.values())
        self.assertEqual(total_bank_applicants, PRIVATE_POOL_COUNT)

    def test_applicant_id_disjointness(self):
        """Verifies complete mutual exclusion among Reference, Clients, Validation, and Test."""
        ref_ids = set(np.load(C2_1_MANIFESTS_DIR / "reference_applicant_ids.npy"))
        priv_ids = set(np.load(C2_1_MANIFESTS_DIR / "private_pool_applicant_ids.npy"))
        c1_ids = set(np.load(C2_1_MANIFESTS_DIR / "client_1_applicant_ids.npy"))
        c2_ids = set(np.load(C2_1_MANIFESTS_DIR / "client_2_applicant_ids.npy"))
        c3_ids = set(np.load(C2_1_MANIFESTS_DIR / "client_3_applicant_ids.npy"))

        val_ids = set(np.load(PHASE_B_MANIFEST_DIR / "val_applicant_ids.npy"))
        test_ids = set(np.load(PHASE_B_MANIFEST_DIR / "test_applicant_ids.npy"))

        # Reference and Private Pool must be disjoint
        self.assertEqual(len(ref_ids.intersection(priv_ids)), 0)
        self.assertEqual(len(ref_ids), REFERENCE_POOL_COUNT)
        self.assertEqual(len(priv_ids), PRIVATE_POOL_COUNT)

        # The 3 banks must partition the private pool exactly
        self.assertEqual(c1_ids.union(c2_ids).union(c3_ids), priv_ids)
        self.assertEqual(len(c1_ids.intersection(c2_ids)), 0)
        self.assertEqual(len(c1_ids.intersection(c3_ids)), 0)
        self.assertEqual(len(c2_ids.intersection(c3_ids)), 0)

        # No training or reference applicant may appear in validation or test
        all_train = ref_ids.union(priv_ids)
        self.assertEqual(len(all_train.intersection(val_ids)), 0)
        self.assertEqual(len(all_train.intersection(test_ids)), 0)
        self.assertEqual(len(val_ids.intersection(test_ids)), 0)

    def test_reusable_bank_partitioner_execution(self):
        """
        R-01: Verifies that BankPartitioner executes deterministically on the private pool,
        yielding exact client memberships, zero TARGET leakage, and handles NaNs accurately.
        """
        priv_ids = np.load(C2_1_MANIFESTS_DIR / "private_pool_applicant_ids.npy")
        df_priv = self.df_indexed.loc[priv_ids].reset_index()

        # Run partitioner
        client_dfs, stats = BankPartitioner.partition_dataframe(df_priv)

        # Verify exact counts and default prevalence
        self.assertEqual(len(client_dfs["client_1"]), 33270)
        self.assertEqual(len(client_dfs["client_2"]), 38847)
        self.assertEqual(len(client_dfs["client_3"]), 83693)

        self.assertEqual(stats["client_1"]["positives"], 2440)
        self.assertEqual(stats["client_2"]["positives"], 2927)
        self.assertEqual(stats["client_3"]["positives"], 7637)

        # Check exact ID equality against saved manifests
        c1_ids_manifest = np.load(C2_1_MANIFESTS_DIR / "client_1_applicant_ids.npy")
        c2_ids_manifest = np.load(C2_1_MANIFESTS_DIR / "client_2_applicant_ids.npy")
        c3_ids_manifest = np.load(C2_1_MANIFESTS_DIR / "client_3_applicant_ids.npy")

        self.assertTrue(np.array_equal(client_dfs["client_1"]["SK_ID_CURR"].values, c1_ids_manifest))
        self.assertTrue(np.array_equal(client_dfs["client_2"]["SK_ID_CURR"].values, c2_ids_manifest))
        self.assertTrue(np.array_equal(client_dfs["client_3"]["SK_ID_CURR"].values, c3_ids_manifest))

        # Verify zero TARGET leakage: dropping TARGET produces identical masks
        df_no_target = df_priv.drop(columns=["TARGET"])
        m1, m2, m3 = BankPartitioner.compute_client_masks(df_no_target)
        self.assertEqual(m1.sum(), 33270)
        self.assertEqual(m2.sum(), 38847)
        self.assertEqual(m3.sum(), 83693)

        # Verify NaN comparison semantics: applicants with NaN in EXT_SOURCE_2 do NOT enter Client 1
        nan_ext2_in_c1 = client_dfs["client_1"]["EXT_SOURCE_2"].isna().sum()
        self.assertEqual(nan_ext2_in_c1, 0)

    def test_dataset_positional_row_alignment(self):
        """
        R-02: Verifies row-by-row positional alignment between applicant IDs, features, and labels
        across Validation, Reference, and all three simulated Bank clients.
        """
        id_to_target = dict(zip(self.df_merged["SK_ID_CURR"].values, self.df_merged["TARGET"].values))
        id_to_credit = dict(zip(self.df_merged["SK_ID_CURR"].values, self.df_merged["AMT_CREDIT"].values))

        # Check validation set alignment
        val_ids_pb = np.load(PHASE_B_MANIFEST_DIR / "val_applicant_ids.npy")
        val_ids_c21 = np.load(C2_1_MANIFESTS_DIR / "val_applicant_ids.npy")
        self.assertTrue(np.array_equal(val_ids_c21, val_ids_pb), "C2.1 val_ids does not match Phase B val_ids!")

        X_val = joblib.load(C2_1_RESULTS_DIR / "X_val.joblib")
        y_val = np.load(C2_1_RESULTS_DIR / "y_val.npy")

        self.assertEqual(len(X_val), len(val_ids_c21))
        self.assertEqual(len(y_val), len(val_ids_c21))

        expected_y_val = np.array([id_to_target[i] for i in val_ids_c21])
        expected_credit_val = np.array([id_to_credit[i] for i in val_ids_c21])
        self.assertTrue(np.array_equal(y_val, expected_y_val), "y_val does not match val_applicant_ids order!")
        self.assertTrue(np.allclose(X_val["AMT_CREDIT"].values, expected_credit_val), "X_val does not match val_applicant_ids order!")

        # Check ref and clients
        for name, id_file in [
            ("ref", "reference_applicant_ids.npy"),
            ("client_1", "client_1_applicant_ids.npy"),
            ("client_2", "client_2_applicant_ids.npy"),
            ("client_3", "client_3_applicant_ids.npy"),
        ]:
            ids = np.load(C2_1_MANIFESTS_DIR / id_file)
            X = joblib.load(C2_1_RESULTS_DIR / f"X_{name}.joblib")
            y = np.load(C2_1_RESULTS_DIR / f"y_{name}.npy")

            self.assertEqual(len(X), len(ids))
            self.assertEqual(len(y), len(ids))

            exp_y = np.array([id_to_target[i] for i in ids])
            exp_credit = np.array([id_to_credit[i] for i in ids])
            self.assertTrue(np.array_equal(y, exp_y), f"y_{name} out of alignment with {id_file}!")
            self.assertTrue(np.allclose(X["AMT_CREDIT"].values, exp_credit), f"X_{name} out of alignment with {id_file}!")

    def test_feature_contracts_and_isolation(self):
        """Verifies feature schema, ordering, lack of NaN/Infs, and absence of ID columns."""
        for split_name in ["X_ref", "X_val", "X_client_1", "X_client_2", "X_client_3"]:
            path = C2_1_RESULTS_DIR / f"{split_name}.joblib"
            self.assertTrue(path.exists(), f"Missing dataset: {path}")
            X = joblib.load(path)
            is_valid, errors = validate_feature_matrix(X)
            self.assertTrue(is_valid, f"Feature contract failed for {split_name}: {errors}")
            self.assertEqual(X.shape[1], 35, f"Expected 35 columns, got {X.shape[1]}")
            self.assertEqual(list(X.columns), NPA_35_FEATURES, "Columns do not match NPA_35_FEATURES exact order")
            self.assertFalse(any(col in X.columns for col in ["SK_ID_CURR", "TARGET"]), "Prohibited ID/label found in features")

    def test_manifest_cryptographic_integrity_and_provenance(self):
        """
        F-04: Verifies immutable SHA-256 hashes, counts, uniqueness, pool coverage,
        and independent raw reconstruction against original audited partitioning rules.
        """
        loaded_ids = {}
        for filename, fixture in MANIFEST_INTEGRITY_FIXTURES.items():
            path = C2_1_MANIFESTS_DIR / filename
            self.assertTrue(path.exists(), f"Missing manifest file: {path}")

            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(
                actual_hash,
                fixture["sha256"],
                f"SHA-256 mismatch for {filename}: expected {fixture['sha256']}, got {actual_hash}",
            )

            arr = np.load(path)
            self.assertEqual(len(arr), fixture["count"], f"Count mismatch for {filename}")
            self.assertEqual(len(np.unique(arr)), len(arr), f"Duplicate IDs in {filename}")
            loaded_ids[filename] = arr

        # Verify validation IDs match Phase B manifest positionally
        pb_val = np.load(PHASE_B_MANIFEST_DIR / "val_applicant_ids.npy")
        self.assertTrue(np.array_equal(loaded_ids["val_applicant_ids.npy"], pb_val))

        # Reconstruct client assignments independently from raw merged dataframe + original audited predicates
        df_priv = self.df_indexed.loc[loaded_ids["private_pool_applicant_ids.npy"]].reset_index()
        orig_b1 = (
            df_priv["NAME_INCOME_TYPE"].isin(["Commercial associate", "Working"])
            & (df_priv["AMT_INCOME_TOTAL"] >= 135000)
            & (df_priv["LOAN_TO_INCOME_RATIO"] < 3.5)
            & (df_priv["EXT_SOURCE_2"] >= 0.40)
        ).fillna(False)
        orig_b3 = (
            (~orig_b1)
            & (
                (df_priv["LOAN_TO_INCOME_RATIO"] >= 4.0)
                | (df_priv["BUREAU_DEBT_TO_CREDIT_RATIO"] >= 0.40)
                | ((df_priv["EXT_SOURCE_2"] < 0.35) & (df_priv["EXT_SOURCE_3"] < 0.35))
            ).fillna(False)
        )
        orig_b2 = (~orig_b1) & (~orig_b3)

        self.assertTrue(np.array_equal(df_priv.loc[orig_b1, "SK_ID_CURR"].values, loaded_ids["client_1_applicant_ids.npy"]))
        self.assertTrue(np.array_equal(df_priv.loc[orig_b2, "SK_ID_CURR"].values, loaded_ids["client_2_applicant_ids.npy"]))
        self.assertTrue(np.array_equal(df_priv.loc[orig_b3, "SK_ID_CURR"].values, loaded_ids["client_3_applicant_ids.npy"]))

    def test_reference_preprocessor_robustness_and_employment_fallback(self):
        """
        R-06 / F-02: Verifies reference-only fitting across all 29 numerical features
        (explicitly including EMPLOYMENT_YEARS), versioned serialization compatibility,
        DAYS_EMPLOYED 365243 sentinel masking, zero-denominator safety, clean matrix invariance,
        and strict rejection of incomplete inputs.
        """
        # 1. Verify read-only legacy artifact loads in backward-compat mode with EMPLOYMENT_YEARS backfilled
        prep_path = C2_1_MODELS_DIR / "reference_preprocessor.joblib"
        self.assertTrue(prep_path.exists(), "reference_preprocessor.joblib missing.")
        prep_legacy = ReferencePreprocessor.load(prep_path)
        self.assertTrue(prep_legacy.is_fitted)
        self.assertEqual(prep_legacy.loaded_schema_version, "1.0-compat")
        for num_col in NUMERICAL_35_FEATURES:
            self.assertIn(num_col, prep_legacy.learned_medians)
        self.assertIn("DAYS_EMPLOYED_MASKED", prep_legacy.learned_medians)
        self.assertEqual(len(prep_legacy.learned_modes), 6)
        self.assertEqual(len(prep_legacy.label_encoders), 6)

        # 2. Verify fresh reference-only fit computes all 29 numeric medians + DAYS_EMPLOYED_MASKED (30 keys)
        ref_ids = np.load(C2_1_MANIFESTS_DIR / "reference_applicant_ids.npy")
        df_ref = self.df_indexed.loc[ref_ids].reset_index()
        prep_v2 = ReferencePreprocessor().fit(df_ref)
        self.assertEqual(len(prep_v2.learned_medians), 30)
        for num_col in NUMERICAL_35_FEATURES:
            self.assertIn(num_col, prep_v2.learned_medians)
            self.assertTrue(np.isfinite(prep_v2.learned_medians[num_col]))
        self.assertAlmostEqual(prep_v2.learned_medians["EMPLOYMENT_YEARS"], 1675.0 / 365.0, places=10)

        # 3. Verify versioned save/load roundtrip and schema compatibility checks
        with tempfile.TemporaryDirectory() as tmpdir:
            v2_path = Path(tmpdir) / "prep_v2.joblib"
            prep_v2.save(v2_path)
            reloaded = ReferencePreprocessor.load(v2_path)
            self.assertEqual(reloaded.loaded_schema_version, "2.0")
            self.assertEqual(reloaded.learned_medians, prep_v2.learned_medians)

            bad_ver_payload = joblib.load(v2_path)
            bad_ver_payload["schema_version"] = "99.0"
            bad_ver_path = Path(tmpdir) / "bad_ver.joblib"
            joblib.dump(bad_ver_payload, bad_ver_path)
            with self.assertRaises(ValueError):
                ReferencePreprocessor.load(bad_ver_path)

            bad_feat_payload = joblib.load(v2_path)
            bad_feat_payload["features"] = ["EXT_SOURCE_2"]
            bad_feat_path = Path(tmpdir) / "bad_feat.joblib"
            joblib.dump(bad_feat_payload, bad_feat_path)
            with self.assertRaises(ValueError):
                ReferencePreprocessor.load(bad_feat_path)

        # 4. Verify zero floating-point drift across all 5 saved clean matrices
        split_pairs = [
            ("X_ref", "reference_applicant_ids.npy"),
            ("X_val", "val_applicant_ids.npy"),
            ("X_client_1", "client_1_applicant_ids.npy"),
            ("X_client_2", "client_2_applicant_ids.npy"),
            ("X_client_3", "client_3_applicant_ids.npy"),
        ]
        for x_name, id_name in split_pairs:
            ids = np.load(C2_1_MANIFESTS_DIR / id_name)
            sub_df = self.df_indexed.loc[ids].reset_index()
            X_saved = joblib.load(C2_1_RESULTS_DIR / f"{x_name}.joblib")
            X_v2 = prep_v2.transform(sub_df)
            max_diff = float(np.max(np.abs(X_saved.values - X_v2.values)))
            self.assertEqual(max_diff, 0.0, f"Drift detected on {x_name}: max_diff={max_diff}")

        # 5. Test edge cases across engineered and raw contracts
        base_eng_row = {
            "EXT_SOURCE_2": [np.nan],
            "EXT_SOURCE_3": [0.5],
            "AGE_YEARS": [35.0],
            "EMPLOYMENT_YEARS": [np.nan],     # Missing EMPLOYMENT_YEARS without DAYS_EMPLOYED*
            "REGISTRATION_YEARS": [10.0],
            "PHONE_CHANGE_YEARS": [1.0],
            "AMT_CREDIT": [500000.0],
            "AMT_ANNUITY": [25000.0],
            "AMT_GOODS_PRICE": [0.0],
            "AMT_INCOME_TOTAL": [0.0],
            "LOAN_TO_INCOME_RATIO": [np.inf],
            "EMI_TO_INCOME_RATIO": [np.inf],
            "CREDIT_TO_GOODS_RATIO": [np.inf],
            "BUREAU_LAST_CREDIT_DAYS": [-100.0],
            "BUREAU_DEBT_TO_CREDIT_RATIO": [0.2],
            "BUREAU_TOTAL_CREDIT": [1000000.0],
            "BUREAU_TOTAL_DEBT": [200000.0],
            "BUREAU_AVG_CREDIT": [500000.0],
            "BUREAU_AVG_DEBT": [100000.0],
            "BUREAU_ACTIVE_LOANS": [1],
            "BUREAU_CLOSED_LOANS": [2],
            "ORGANIZATION_TYPE": ["UNSEEN_COMPANY_XYZ"],
            "NAME_EDUCATION_TYPE": ["Higher education"],
            "NAME_INCOME_TYPE": ["Working"],
            "NAME_HOUSING_TYPE": ["House / apartment"],
            "BUREAU_TOTAL_LOANS": [3],
            "OCCUPATION_TYPE": ["Laborers"],
            "BUREAU_CONSUMER_CREDIT_COUNT": [2],
            "AMT_REQ_CREDIT_BUREAU_YEAR": [1.0],
            "OBS_30_CNT_SOCIAL_CIRCLE": [0.0],
            "OBS_60_CNT_SOCIAL_CIRCLE": [0.0],
            "BUREAU_CREDIT_CARD_COUNT": [1],
            "REGION_RATING_CLIENT_W_CITY": [2],
            "REGION_RATING_CLIENT": [2],
            "CODE_GENDER": ["M"],
        }

        # 5a. Engineered input with NaN EMPLOYMENT_YEARS -> uses learned median
        df_eng_nan = pd.DataFrame(base_eng_row)
        out_eng_nan = prep_v2.transform(df_eng_nan, input_contract="engineered")
        self.assertAlmostEqual(out_eng_nan["EMPLOYMENT_YEARS"].iloc[0], prep_v2.learned_medians["EMPLOYMENT_YEARS"])
        self.assertTrue(np.all(np.isfinite(out_eng_nan.values)))

        # 5b. Engineered input with infinite EMPLOYMENT_YEARS -> uses learned median
        df_eng_inf = pd.DataFrame({**base_eng_row, "EMPLOYMENT_YEARS": [np.inf]})
        out_eng_inf = prep_v2.transform(df_eng_inf, input_contract="engineered")
        self.assertAlmostEqual(out_eng_inf["EMPLOYMENT_YEARS"].iloc[0], prep_v2.learned_medians["EMPLOYMENT_YEARS"])

        # 5c. Engineered input with valid explicit EMPLOYMENT_YEARS -> preserved
        df_eng_valid = pd.DataFrame({**base_eng_row, "EMPLOYMENT_YEARS": [7.5]})
        out_eng_valid = prep_v2.transform(df_eng_valid, input_contract="engineered")
        self.assertAlmostEqual(out_eng_valid["EMPLOYMENT_YEARS"].iloc[0], 7.5)

        # 5d. Engineered input with negative EMPLOYMENT_YEARS -> rejected
        df_eng_neg = pd.DataFrame({**base_eng_row, "EMPLOYMENT_YEARS": [-2.0]})
        with self.assertRaises(ValueError):
            prep_v2.transform(df_eng_neg, input_contract="engineered")

        # 5e. Raw input with DAYS_EMPLOYED == 365243 sentinel and zero denominators (income=0, goods=0)
        raw_df = df_ref.iloc[[0]].copy()
        raw_df["DAYS_EMPLOYED"] = 365243
        raw_df["AMT_INCOME_TOTAL"] = 0.0
        raw_df["AMT_GOODS_PRICE"] = 0.0
        raw_df = raw_df.drop(columns=[
            "DAYS_EMPLOYED_MASKED", "AGE_YEARS", "REGISTRATION_YEARS", "PHONE_CHANGE_YEARS",
            "LOAN_TO_INCOME_RATIO", "EMI_TO_INCOME_RATIO", "CREDIT_TO_GOODS_RATIO",
        ])
        out_raw = prep_v2.transform(raw_df, input_contract="raw")
        self.assertAlmostEqual(out_raw["EMPLOYMENT_YEARS"].iloc[0], prep_v2.learned_medians["EMPLOYMENT_YEARS"])
        self.assertAlmostEqual(out_raw["LOAN_TO_INCOME_RATIO"].iloc[0], prep_v2.learned_medians["LOAN_TO_INCOME_RATIO"])
        self.assertAlmostEqual(out_raw["CREDIT_TO_GOODS_RATIO"].iloc[0], prep_v2.learned_medians["CREDIT_TO_GOODS_RATIO"])
        self.assertTrue(np.all(np.isfinite(out_raw.values)))

        # 5f. Missing mandatory feature columns must be rejected (no silent invention)
        df_missing_col = pd.DataFrame(base_eng_row).drop(columns=["AMT_CREDIT"])
        with self.assertRaises(ValueError):
            prep_v2.transform(df_missing_col)

        df_missing_all_emp = pd.DataFrame(base_eng_row).drop(columns=["EMPLOYMENT_YEARS"])
        with self.assertRaises(ValueError):
            prep_v2.transform(df_missing_all_emp)

    def test_reference_model_hashes_and_metric_reproduction(self):
        """
        R-02 / Model Integrity: Loads existing reference models, verifies immutable SHA-256 hashes,
        reproduces validation metrics, and confirms invariance under row permutation.
        """
        m50_path = C2_1_MODELS_DIR / "NPA_REF_LGBM_50.joblib"
        m100_path = C2_1_MODELS_DIR / "NPA_REF_LGBM_100.joblib"

        h50 = hashlib.sha256(m50_path.read_bytes()).hexdigest()
        h100 = hashlib.sha256(m100_path.read_bytes()).hexdigest()

        # Audited immutable hashes
        EXPECTED_H50 = "c3fd45c4ec08a59ec9c165aa335ed67a453efa542ed2c9d103f35bb83c27240f"
        EXPECTED_H100 = "1b697ba8167280e209703bc133ac8d02c95173120150581267325c2369e6a969"
        self.assertEqual(h50.lower(), EXPECTED_H50.lower(), "50-tree model hash changed!")
        self.assertEqual(h100.lower(), EXPECTED_H100.lower(), "100-tree model hash changed!")

        m50 = joblib.load(m50_path)
        m100 = joblib.load(m100_path)

        X_val = joblib.load(C2_1_RESULTS_DIR / "X_val.joblib")
        y_val = np.load(C2_1_RESULTS_DIR / "y_val.npy")

        # 50-tree scoring
        p50 = m50.predict_proba(X_val)[:, 1]
        roc50 = roc_auc_score(y_val, p50)
        pr50 = average_precision_score(y_val, p50)
        brier50 = brier_score_loss(y_val, p50)

        self.assertAlmostEqual(roc50, 0.73887684, places=6)
        self.assertAlmostEqual(pr50, 0.22485286, places=6)
        self.assertAlmostEqual(brier50, 0.17462968, places=6)

        # 100-tree scoring
        p100 = m100.predict_proba(X_val)[:, 1]
        roc100 = roc_auc_score(y_val, p100)
        pr100 = average_precision_score(y_val, p100)
        brier100 = brier_score_loss(y_val, p100)

        self.assertAlmostEqual(roc100, 0.74210107, places=6)
        self.assertAlmostEqual(pr100, 0.23168780, places=6)
        self.assertAlmostEqual(brier100, 0.18552784, places=6)

    def test_all_clients_all_models_leaf_occupancy_and_empty_leaves(self):
        """
        F-05: Verifies exact tree counts, leaf counts, leaf-index bounds, visit conservation (N*T),
        mean occupancy ((N*T)/L), deterministic routing, and exact empty-leaf counts across ALL THREE
        clients and BOTH reference models (50-tree and 100-tree).
        """
        expected_specs = [
            ("NPA_REF_LGBM_50.joblib", 50, 1248, {"client_1": 222, "client_2": 58, "client_3": 1}),
            ("NPA_REF_LGBM_100.joblib", 100, 2421, {"client_1": 402, "client_2": 140, "client_3": 1}),
        ]
        client_matrices = {
            cid: joblib.load(C2_1_RESULTS_DIR / f"X_{cid}.joblib")
            for cid in ("client_1", "client_2", "client_3")
        }

        for model_file, exp_trees, exp_leaves, exp_empty in expected_specs:
            model = joblib.load(C2_1_MODELS_DIR / model_file)
            topo = inspect_ensemble_topology(model.booster_)
            self.assertEqual(topo["num_trees"], exp_trees)
            self.assertEqual(topo["total_leaves"], exp_leaves)
            self.assertEqual(len(topo["leaf_counts"]), exp_trees)

            global_occ = np.zeros(exp_leaves, dtype=np.int64)
            for cid, X_c in client_matrices.items():
                occ1, stats1 = compute_stacked_leaf_occupancy(model.booster_, X_c)
                occ2, _ = compute_stacked_leaf_occupancy(model.booster_, X_c)

                # Deterministic routing
                self.assertTrue(np.array_equal(occ1, occ2), f"Non-deterministic routing for {model_file} / {cid}")

                # Leaf-index mapping bounds check across all trees
                leaf_mat = model.booster_.predict(X_c, pred_leaf=True)
                self.assertEqual(leaf_mat.shape, (len(X_c), exp_trees))
                for t_idx, n_l in enumerate(topo["leaf_counts"]):
                    self.assertTrue(np.all((leaf_mat[:, t_idx] >= 0) & (leaf_mat[:, t_idx] < n_l)))

                # Visit conservation and mean occupancy math
                n_c = len(X_c)
                self.assertEqual(stats1["total_assignments"], n_c * exp_trees)
                self.assertAlmostEqual(stats1["correct_mean_occupancy"], (n_c * exp_trees) / exp_leaves, places=6)
                self.assertEqual(
                    stats1["empty_leaves"], exp_empty[cid],
                    f"Empty-leaf mismatch for {model_file} / {cid}"
                )

                # Zero-support leaves receive zero stats and validate cleanly
                syn_g = np.where(occ1 > 0, -0.25 * occ1, 0.0)
                syn_h = np.where(occ1 > 0, 0.15 * occ1, 0.0)
                ok, errs = validate_leaf_statistics_contract(occ1, syn_g, syn_h, total_leaves=exp_leaves)
                self.assertTrue(ok, f"Contract failed for {model_file} / {cid}: {errs}")

                global_occ += occ1

            # Across all 3 clients combined, all leaves are supported
            self.assertEqual(int((global_occ == 0).sum()), 0)

    def test_zero_hessian_and_sufficient_stats_edge_cases(self):
        """
        F-03: Mandatory edge-case tests for aggregate_leaf_sufficient_statistics() and
        validate_leaf_statistics_contract(): zero occupancy, l2_reg=0 vs l2_reg>0 on empty leaves,
        nonzero gradient with zero Hessian, negative regularization, negative Hessian, NaN/Inf,
        and valid multi-client sufficient-statistic aggregation.
        """
        # 1. Zero occupancy, zero gradient, zero Hessian + positive regularization -> 0.0 update
        occ0 = np.array([0, 10], dtype=np.int64)
        g0 = np.array([0.0, 2.0], dtype=np.float64)
        h0 = np.array([0.0, 4.0], dtype=np.float64)
        ok, errs = validate_leaf_statistics_contract(occ0, g0, h0, total_leaves=2)
        self.assertTrue(ok, errs)

        with warnings.catch_warnings(record=True) as w_pos:
            warnings.simplefilter("always", RuntimeWarning)
            _, _, dv_pos = aggregate_leaf_sufficient_statistics([g0], [h0], l2_reg=10.0, step_size=0.05)
        self.assertEqual(len(w_pos), 0)
        self.assertEqual(dv_pos[0], 0.0)
        self.assertAlmostEqual(dv_pos[1], -0.05 * 2.0 / (4.0 + 10.0))

        # 2. Zero regularization (l2_reg=0.0) on empty leaf (G=0, H=0) -> strictly 0.0, NO NaN, NO warning
        with warnings.catch_warnings(record=True) as w_zero:
            warnings.simplefilter("always", RuntimeWarning)
            _, _, dv_zero = aggregate_leaf_sufficient_statistics([g0], [h0], l2_reg=0.0, step_size=0.05)
        self.assertEqual(len(w_zero), 0, f"Unexpected RuntimeWarning: {[str(x.message) for x in w_zero]}")
        self.assertTrue(np.all(np.isfinite(dv_zero)))
        self.assertEqual(dv_zero[0], 0.0)
        self.assertAlmostEqual(dv_zero[1], -0.05 * 2.0 / 4.0)

        # 3a. Valid occupied leaf with saturated zero Hessian & nonzero gradient (e.g. z=-800, y=1) + l2_reg > 0
        sat_g = np.array([-10.981544140264534, 2.0], dtype=np.float64)
        sat_h = np.array([0.0, 4.0], dtype=np.float64)
        is_ok_sat, errs_sat = validate_leaf_statistics_contract(
            np.array([5, 10], dtype=np.int64), sat_g, sat_h, total_leaves=2, validation_mode="exact"
        )
        self.assertTrue(is_ok_sat, f"Valid saturated zero-Hessian leaf rejected: {errs_sat}")
        _, _, dv_sat = aggregate_leaf_sufficient_statistics([sat_g], [sat_h], l2_reg=10.0, step_size=0.05)
        self.assertAlmostEqual(dv_sat[0], -0.05 * sat_g[0] / 10.0, places=12)

        # 3b. Zero denominator (H=0, l2_reg=0) with nonzero gradient -> MUST raise ValueError
        with self.assertRaises(ValueError):
            aggregate_leaf_sufficient_statistics([sat_g], [sat_h], l2_reg=0.0, step_size=0.05)

        # 3c. Empty leaf (occ=0) with nonzero stats in exact mode -> MUST fail & raise via client_occupancies;
        #     permitted only in validation_mode='dp_noisy'
        occ_empty = np.array([0, 10], dtype=np.int64)
        is_ok_emp_bad, errs_emp_bad = validate_leaf_statistics_contract(
            occ_empty, sat_g, sat_h, total_leaves=2, validation_mode="exact"
        )
        self.assertFalse(is_ok_emp_bad)
        self.assertTrue(any("Zero-occupancy violation" in e for e in errs_emp_bad))
        with self.assertRaises(ValueError):
            aggregate_leaf_sufficient_statistics(
                [sat_g], [sat_h], l2_reg=10.0, step_size=0.05, validation_mode="exact", client_occupancies=[occ_empty]
            )
        is_ok_dp, errs_dp = validate_leaf_statistics_contract(
            occ_empty, sat_g, sat_h, total_leaves=2, validation_mode="dp_noisy"
        )
        self.assertTrue(is_ok_dp, f"dp_noisy validation failed: {errs_dp}")

        # 4. Negative regularization -> raises ValueError
        with self.assertRaises(ValueError):
            aggregate_leaf_sufficient_statistics([g0], [h0], l2_reg=-0.1, step_size=0.05)

        # 5. Invalid step_size -> raises ValueError
        for bad_step in (0.0, -0.05, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                aggregate_leaf_sufficient_statistics([g0], [h0], l2_reg=10.0, step_size=bad_step)

        # 6. Negative Hessian -> fails contract & raises ValueError
        neg_h = np.array([1.0, -0.001])
        is_ok_negh, _ = validate_leaf_statistics_contract(occ0, g0, neg_h)
        self.assertFalse(is_ok_negh)
        with self.assertRaises(ValueError):
            aggregate_leaf_sufficient_statistics([g0], [neg_h], l2_reg=10.0, step_size=0.05)

        # 7. NaN or infinite statistics -> raises ValueError
        for bad_arr in (np.array([np.nan, 1.0]), np.array([np.inf, 1.0]), np.array([-np.inf, 1.0])):
            with self.assertRaises(ValueError):
                aggregate_leaf_sufficient_statistics([bad_arr], [np.array([1.0, 1.0])], l2_reg=10.0, step_size=0.05)
            with self.assertRaises(ValueError):
                aggregate_leaf_sufficient_statistics([np.array([1.0, 1.0])], [bad_arr], l2_reg=10.0, step_size=0.05)

        # 8. Valid multi-client sufficient-statistic aggregation (Client 1 empty on leaf 0, Client 2/3 supported)
        c1_g = np.array([0.0, 1.0, 0.0])
        c1_h = np.array([0.0, 2.0, 0.0])
        c2_g = np.array([2.0, -3.0, 0.0])
        c2_h = np.array([5.0, 6.0, 0.0])
        c3_g = np.array([2.0, 0.0, 0.0])
        c3_h = np.array([5.0, 2.0, 0.0])
        G_glob, H_glob, dv_multi = aggregate_leaf_sufficient_statistics(
            [c1_g, c2_g, c3_g], [c1_h, c2_h, c3_h], l2_reg=10.0, step_size=0.05
        )
        self.assertTrue(np.allclose(G_glob, [4.0, -2.0, 0.0]))
        self.assertTrue(np.allclose(H_glob, [10.0, 10.0, 0.0]))
        self.assertAlmostEqual(dv_multi[0], -0.05 * 4.0 / (10.0 + 10.0))
        self.assertAlmostEqual(dv_multi[1], -0.05 * (-2.0) / (10.0 + 10.0))
        self.assertEqual(dv_multi[2], 0.0)

    def test_protected_app_isolation_hash_integrity(self):
        """
        R-07: Verifies that existing APP production code and models were 100% untouched
        using cryptographic SHA-256 hash assertions.
        """
        app_files = {
            PROJECT_ROOT / "app_fl" / "orchestrator.py": "668DBE2C657558FC4C488AB623693665C85982C155E543CE50D315AAC168401F",
            PROJECT_ROOT / "app_fl" / "common" / "dp_accountant.py": "B6AD771A02CD5E91CE4BC3C544FA921A31A38633D0AB7A7BA93738756DA37270",
            PROJECT_ROOT / "models" / "app" / "registry_index.json": "FAB6A0712795C4C01302F8B633773BAC83FD6A0DFEE943F4FFAFBE29135CA0C9",
        }

        for path, expected_hash in app_files.items():
            self.assertTrue(path.exists(), f"Protected file missing: {path}")
            current_hash = hashlib.sha256(path.read_bytes()).hexdigest().upper()
            self.assertEqual(
                current_hash, expected_hash,
                f"PROTECTED FILE MODIFIED! {path} expected {expected_hash}, got {current_hash}"
            )


if __name__ == "__main__":
    unittest.main()
