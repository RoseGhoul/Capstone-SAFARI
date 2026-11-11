"""
PHASE 1 (TASK 1) — Comprehensive Unit, Mathematical, Compatibility, and Multi-Round
Regression Tests for SAFARI APP Federated Learning Tree Pruning & Maximum Tree Cap.

All tests execute in strict isolation using tempfile.TemporaryDirectory and
NEVER modify production registry indices, baseline artifacts, or feedback databases.
"""

import hashlib
import os
import re
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import lightgbm as lgb
import numpy as np
import pandas as pd

from app_fl.client.model_manager import (
    BoosterWrapperClassifier,
    assemble_lgbm_booster,
    booster_to_ndarray,
    extract_tree_topology_signature,
    load_baseline_booster,
    ndarray_to_booster,
    parse_lgbm_model_string,
    save_booster_artifacts,
    verify_shared_tree_topology,
)
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    CATEGORICAL_VOCABS,
    FL_MAX_TOTAL_TREES,
    FL_PROTECTED_BASE_TREES,
    MODELS_ROOT,
)
from app_fl.server.flower_server import run_flower_federated_rounds
from app_fl.server.model_registry import APPModelRegistry
from app_fl.server.strategy import (
    LightGBMHybridFedStrategy,
    aggregate_boosters_hybrid,
    extract_tree_structural_scores,
    prune_candidate_trees,
)


def make_synthetic_app_df(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Builds a synthetic 39-feature DataFrame matching exact APP Model B schema and vocabs."""
    rng = np.random.default_rng(seed)
    data = {}
    for col in APP_MODEL_B_FEATURES:
        if col in CATEGORICAL_VOCABS:
            vocab = CATEGORICAL_VOCABS[col]
            data[col] = pd.Categorical(rng.choice(vocab, size=n_rows), categories=vocab)
        elif col in (
            "isFlaggedFraud",
            "is_weekend",
            "is_new_beneficiary",
            "large_transfer_flag",
            "round_amount_flag",
            "high_risk_amount_flag",
            "cop_override",
            "call_before_transaction",
            "sms_before_transaction",
            "beneficiary_known",
            "first_time_payee",
        ):
            data[col] = rng.integers(0, 2, size=n_rows).astype(np.int64)
        else:
            data[col] = np.abs(rng.standard_normal(n_rows) * 100.0 + 10.0)

    df = pd.DataFrame(data)
    # Create informative fraud signal correlated with transfer_percentage_of_balance and call_before_transaction
    logits = (
        0.02 * df["transfer_percentage_of_balance"].values
        + 1.5 * df["call_before_transaction"].values
        + 0.01 * df["beneficiary_risk_score"].values
        - 2.5
    )
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
    y = (probs >= np.quantile(probs, 0.85)).astype(np.int32)
    if y.sum() == 0:
        y[: max(2, n_rows // 10)] = 1
    df["app_fraud_label"] = y
    df["step"] = np.linspace(551, 650, n_rows).astype(int)
    return df


def expand_booster_with_synthetic_trees(
    base_booster: lgb.Booster,
    num_extra_trees: int,
    df_train: pd.DataFrame,
    seed: int = 42,
) -> lgb.Booster:
    """Grows num_extra_trees on top of base_booster using LightGBM continued boosting."""
    if num_extra_trees <= 0:
        return base_booster
    X = df_train[APP_MODEL_B_FEATURES].copy()
    y = df_train["app_fraud_label"].values
    lgb_ds = lgb.Dataset(
        X,
        label=y,
        categorical_feature=["type", "salary_band", "employment_status", "cop_result"],
        free_raw_data=False,
    )
    params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "num_leaves": 7,
        "learning_rate": 0.05,
        "min_data_in_leaf": 5,
        "seed": seed,
        "verbose": -1,
        "n_jobs": 1,
    }
    return lgb.train(params, lgb_ds, num_boost_round=num_extra_trees, init_model=base_booster)


class TestTreePruningAndCap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline_booster = load_baseline_booster()
        cls.df_synth = make_synthetic_app_df(n_rows=320, seed=101)
        cls.df_tune = cls.df_synth[cls.df_synth["step"] <= 600].copy().reset_index(drop=True)
        cls.df_gate = cls.df_synth[cls.df_synth["step"] > 600].copy().reset_index(drop=True)

        # Record production registry hash before any test runs
        cls.prod_index_path = os.path.join(MODELS_ROOT, "registry_index.json")
        with open(cls.prod_index_path, "rb") as f:
            cls.prod_index_sha256_before = hashlib.sha256(f.read()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        # Verify production registry index was never modified
        with open(cls.prod_index_path, "rb") as f:
            sha_after = hashlib.sha256(f.read()).hexdigest()
        assert sha_after == cls.prod_index_sha256_before, (
            "CRITICAL: Production registry_index.json was modified during unit tests!"
        )

    def test_01_model_below_cap_unmodified(self):
        """Models below FL_MAX_TOTAL_TREES (e.g. 10 < 30) must not be pruned."""
        c1 = expand_booster_with_synthetic_trees(self.baseline_booster, 2, self.df_tune, seed=11)
        c2 = expand_booster_with_synthetic_trees(self.baseline_booster, 2, self.df_tune, seed=12)
        c3 = expand_booster_with_synthetic_trees(self.baseline_booster, 2, self.df_tune, seed=13)

        agg_booster, meta = aggregate_boosters_hybrid(
            base_booster=self.baseline_booster,
            client_boosters=[c1, c2, c3],
            client_weights=[100.0, 150.0, 120.0],
            df_val=self.df_tune,
            max_total_trees=30,
            protected_base_trees=4,
            pruning_strategy="combined",
        )
        self.assertEqual(agg_booster.num_trees(), 10)
        self.assertFalse(meta["pruning_applied"])
        self.assertEqual(meta["trees_pruned_count"], 0)
        self.assertEqual(meta["pre_prune_trees_count"], 10)
        self.assertEqual(meta["final_trees_count"], 10)

    def test_02_model_exactly_at_cap_boundary(self):
        """Models with exactly 30 trees (24 base + 6 residual = 30) must retain all 30 trees."""
        base_24 = expand_booster_with_synthetic_trees(self.baseline_booster, 20, self.df_tune, seed=20)
        self.assertEqual(base_24.num_trees(), 24)

        c1 = expand_booster_with_synthetic_trees(base_24, 2, self.df_tune, seed=21)
        c2 = expand_booster_with_synthetic_trees(base_24, 2, self.df_tune, seed=22)
        c3 = expand_booster_with_synthetic_trees(base_24, 2, self.df_tune, seed=23)

        agg_booster, meta = aggregate_boosters_hybrid(
            base_booster=base_24,
            client_boosters=[c1, c2, c3],
            client_weights=[100.0, 100.0, 100.0],
            df_val=self.df_tune,
            max_total_trees=30,
            protected_base_trees=4,
            pruning_strategy="combined",
        )
        self.assertEqual(agg_booster.num_trees(), 30)
        self.assertFalse(meta["pruning_applied"])
        self.assertEqual(meta["trees_pruned_count"], 0)
        self.assertEqual(len(meta["kept_tree_indices"]), 30)

    def test_03_model_exceeding_cap_pruned_to_exact_limit(self):
        """Models exceeding the cap (28 base + 6 residual = 34 > 30) must be pruned to 30 trees."""
        base_28 = expand_booster_with_synthetic_trees(self.baseline_booster, 24, self.df_tune, seed=30)
        self.assertEqual(base_28.num_trees(), 28)

        c1 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=31)
        c2 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=32)
        c3 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=33)

        for strat in ("gain", "val_contribution", "combined"):
            with self.subTest(strategy=strat):
                agg_booster, meta = aggregate_boosters_hybrid(
                    base_booster=base_28,
                    client_boosters=[c1, c2, c3],
                    client_weights=[120.0, 140.0, 110.0],
                    df_val=self.df_tune,
                    max_total_trees=30,
                    protected_base_trees=4,
                    pruning_strategy=strat,
                )
                self.assertEqual(agg_booster.num_trees(), 30)
                self.assertTrue(meta["pruning_applied"])
                self.assertEqual(meta["pre_prune_trees_count"], 34)
                self.assertEqual(meta["trees_pruned_count"], 4)
                self.assertEqual(meta["final_trees_count"], 30)
                self.assertEqual(len(meta["kept_tree_indices"]), 30)
                self.assertEqual(len(meta["pruned_tree_indices"]), 4)
                # First 4 baseline trees must always be preserved at indices 0, 1, 2, 3
                self.assertEqual(meta["kept_tree_indices"][:4], [0, 1, 2, 3])
                for p_idx in meta["pruned_tree_indices"]:
                    self.assertGreaterEqual(p_idx, 4)

    def test_04_preservation_of_four_baseline_trees(self):
        """The 4 original APP_B_v1 baseline trees must never be pruned or structurally altered."""
        base_30 = expand_booster_with_synthetic_trees(self.baseline_booster, 26, self.df_tune, seed=40)
        c1 = expand_booster_with_synthetic_trees(base_30, 3, self.df_tune, seed=41)
        c2 = expand_booster_with_synthetic_trees(base_30, 3, self.df_tune, seed=42)

        # Even if we set a tight cap of 6 trees (only 2 residual slots for 32 candidates),
        # trees 0, 1, 2, 3 must match APP_B_v1 topology 100%.
        agg_booster, meta = aggregate_boosters_hybrid(
            base_booster=base_30,
            client_boosters=[c1, c2],
            client_weights=[100.0, 100.0],
            df_val=self.df_tune,
            max_total_trees=6,
            protected_base_trees=4,
            pruning_strategy="combined",
        )
        self.assertEqual(agg_booster.num_trees(), 6)
        self.assertEqual(meta["kept_tree_indices"][:4], [0, 1, 2, 3])

        topo_ok, mismatches = verify_shared_tree_topology(
            self.baseline_booster, agg_booster, num_shared_trees=4
        )
        self.assertTrue(topo_ok, f"Baseline 4 trees topology altered: {mismatches}")

        # Verify invalid cap < protected_base_trees raises ValueError
        with self.assertRaises(ValueError):
            aggregate_boosters_hybrid(
                base_booster=base_30,
                client_boosters=[c1, c2],
                client_weights=[100.0, 100.0],
                df_val=self.df_tune,
                max_total_trees=3,
                protected_base_trees=4,
            )

    def test_05_repeated_federated_rounds_after_reaching_cap(self):
        """Simulates consecutive rounds reaching and staying at the cap without error or drift."""
        current_booster = expand_booster_with_synthetic_trees(
            self.baseline_booster, 20, self.df_tune, seed=50
        )  # Starts at 24 trees (Round 4 equivalent)

        expected_counts = [30, 30, 30]  # Round 5 (24+6=30), Round 6 (30+6->30), Round 7 (30+6->30)
        for r_idx, exp_cnt in enumerate(expected_counts, start=5):
            c1 = expand_booster_with_synthetic_trees(current_booster, 2, self.df_tune, seed=r_idx * 10 + 1)
            c2 = expand_booster_with_synthetic_trees(current_booster, 2, self.df_tune, seed=r_idx * 10 + 2)
            c3 = expand_booster_with_synthetic_trees(current_booster, 2, self.df_tune, seed=r_idx * 10 + 3)

            current_booster, meta = aggregate_boosters_hybrid(
                base_booster=current_booster,
                client_boosters=[c1, c2, c3],
                client_weights=[150.0, 200.0, 150.0],
                df_val=self.df_tune,
                max_total_trees=30,
                protected_base_trees=4,
                pruning_strategy="combined",
            )
            self.assertEqual(current_booster.num_trees(), exp_cnt)
            topo_ok, mismatches = verify_shared_tree_topology(
                self.baseline_booster, current_booster, num_shared_trees=4
            )
            self.assertTrue(topo_ok, f"Round {r_idx} baseline topology check failed: {mismatches}")

            if r_idx >= 6:
                self.assertTrue(meta["pruning_applied"])
                self.assertEqual(meta["pre_prune_trees_count"], 36)
                self.assertEqual(meta["trees_pruned_count"], 6)

    def test_06_lgbm_serialization_and_prediction_consistency_after_pruning(self):
        """Verifies contiguous Tree=0..N-1, valid tree_sizes, finite predictions, and wrapper parity."""
        base_28 = expand_booster_with_synthetic_trees(self.baseline_booster, 24, self.df_tune, seed=60)
        c1 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=61)
        c2 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=62)
        c3 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=63)

        pruned_booster, meta = aggregate_boosters_hybrid(
            base_booster=base_28,
            client_boosters=[c1, c2, c3],
            client_weights=[100.0, 100.0, 100.0],
            df_val=self.df_tune,
            max_total_trees=30,
            protected_base_trees=4,
            pruning_strategy="combined",
        )

        model_str = pruned_booster.model_to_string()
        # 1. Check tree_sizes line has exactly 30 positive integers
        tree_sizes_lines = [l for l in model_str.split("\n") if l.startswith("tree_sizes=")]
        self.assertEqual(len(tree_sizes_lines), 1)
        sizes = [int(x) for x in tree_sizes_lines[0].split("=", 1)[1].strip().split()]
        self.assertEqual(len(sizes), 30)
        self.assertTrue(all(s > 0 for s in sizes))

        # 2. Check Tree=0 .. Tree=29 are contiguous
        tree_headers = re.findall(r"\nTree=(\d+)\n", model_str)
        self.assertEqual([int(x) for x in tree_headers], list(range(30)))

        # 3. Check round-trip ndarray and file persistence
        X_eval = self.df_gate[APP_MODEL_B_FEATURES]
        preds_direct = pruned_booster.predict(X_eval)
        self.assertEqual(len(preds_direct), len(X_eval))
        self.assertTrue(np.all(np.isfinite(preds_direct)))
        self.assertTrue(np.all((preds_direct >= 0.0) & (preds_direct <= 1.0)))

        nd_roundtrip = ndarray_to_booster(booster_to_ndarray(pruned_booster))
        preds_nd = nd_roundtrip.predict(X_eval)
        np.testing.assert_allclose(preds_direct, preds_nd, rtol=1e-12, atol=1e-12)

        with tempfile.TemporaryDirectory() as tmp_dir:
            txt_p, pkl_p = save_booster_artifacts(pruned_booster, tmp_dir)
            reloaded_b = lgb.Booster(model_file=txt_p)
            np.testing.assert_allclose(preds_direct, reloaded_b.predict(X_eval), rtol=1e-12, atol=1e-12)

            wrapper = BoosterWrapperClassifier(booster_model_str=model_str)
            proba = wrapper.predict_proba(X_eval)[:, 1]
            np.testing.assert_allclose(preds_direct, proba, rtol=1e-12, atol=1e-12)

    def test_07_reproducibility_with_fixed_seeds(self):
        """Identical inputs must produce bit-for-bit identical pruned boosters and predictions."""
        base_28 = expand_booster_with_synthetic_trees(self.baseline_booster, 24, self.df_tune, seed=70)
        c1 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=71)
        c2 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=72)
        c3 = expand_booster_with_synthetic_trees(base_28, 2, self.df_tune, seed=73)

        b_run1, m_run1 = aggregate_boosters_hybrid(
            base_booster=base_28,
            client_boosters=[c1, c2, c3],
            client_weights=[110.0, 130.0, 120.0],
            df_val=self.df_tune,
            max_total_trees=30,
            protected_base_trees=4,
            pruning_strategy="combined",
        )
        b_run2, m_run2 = aggregate_boosters_hybrid(
            base_booster=base_28,
            client_boosters=[c1, c2, c3],
            client_weights=[110.0, 130.0, 120.0],
            df_val=self.df_tune,
            max_total_trees=30,
            protected_base_trees=4,
            pruning_strategy="combined",
        )

        self.assertEqual(m_run1["kept_tree_indices"], m_run2["kept_tree_indices"])
        self.assertEqual(b_run1.model_to_string(), b_run2.model_to_string())


if __name__ == "__main__":
    unittest.main()
