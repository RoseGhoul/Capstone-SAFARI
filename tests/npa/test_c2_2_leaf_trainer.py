"""
Unit and mathematical validation tests for SAFARI NPA Phase C2.2:
Covers derivative finite-difference verification, frozen-margin invariance, flattened tree/leaf
indexing, empty-leaf contracts, aggregated-vs-pooled equivalence, multi-tree Newton stability,
Booster serialization & topology invariance, and protected APP/ATO/manifest isolation.
"""

import hashlib
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from npa_fl.client.local_trainer import (
    LocalLeafStatistics,
    NPALocalLeafTrainer,
    NPALocalTrainerConfig,
    compute_weighted_logistic_derivatives,
    stable_sigmoid,
    weighted_logistic_loss,
)
from npa_fl.common.config import (
    C2_1_MANIFESTS_DIR,
    C2_1_MODELS_DIR,
    C2_1_RESULTS_DIR,
    C2_2_MODELS_DIR,
    DEFAULT_MAX_ABS_LEAF_DELTA,
    NPA_35_FEATURES,
    NPA_FEATURE_CONTRACT_ID,
    NPA_LEGACY_PAYLOAD_CONTRACT_VERSION,
    NPA_PAYLOAD_CONTRACT_VERSION,
    PHASE_B_MANIFEST_DIR,
    REFERENCE_SCALE_POS_WEIGHT,
)
from npa_fl.common.leaf_interface import (
    NPABoosterWrapper,
    aggregate_leaf_sufficient_statistics,
    apply_leaf_delta_to_booster_copy,
    compute_booster_topology_fingerprint,
    compute_model_version,
    compute_stacked_leaf_occupancy,
    extract_booster,
    extract_stacked_leaf_values,
    flat_to_tree_leaf_index,
    flatten_leaf_matrix,
    inspect_ensemble_topology,
    tree_leaf_to_flat_index,
    validate_leaf_statistics_contract,
    verify_booster_topology_invariance,
)
from npa_fl.common.optimization import (
    CandidateStepConfig,
    apply_and_verify_one_step_update,
    apply_leaf_delta_trust_region,
    compute_margin_shifts_from_leaf_deltas,
    diagnose_candidate_step,
    evaluate_and_accept_candidate_step,
)
from npa_fl.common.payload_validator import (
    build_expected_payload_spec,
    validate_client_payload,
    validate_round_payload_batch,
)

IMMUTABLE_MODEL_HASHES = {
    "NPA_REF_LGBM_50.joblib": "c3fd45c4ec08a59ec9c165aa335ed67a453efa542ed2c9d103f35bb83c27240f",
    "NPA_REF_LGBM_50.txt": "629801708f451c677c0d24daf1c33be2d515feb7520772f790777577ec7b82b0",
    "NPA_REF_LGBM_100.joblib": "1b697ba8167280e209703bc133ac8d02c95173120150581267325c2369e6a969",
    "NPA_REF_LGBM_100.txt": "b91cbac8764bbc2f37833e0948bf5c75b99199d946caf2da7036ca4c91b73863",
    "reference_preprocessor.joblib": "7486796ccf038557e3a027fe320d03038d6f0fdd61db6db4a4ebd85f1d8c6709",
}

IMMUTABLE_MANIFEST_HASHES = {
    "reference_applicant_ids.npy": "837e878de0afd90fa460ca7702bcd44abfbf1231294d4de5414f2576c97726a5",
    "private_pool_applicant_ids.npy": "cc191a8be4182b8c101b506b9219fd4d74dc8ac1e9fa7fcb66448789f1b3ee97",
    "client_1_applicant_ids.npy": "348e79ddc9e5649aa3a5e4387b9e67b1d754a93e8e65421530931bea643f3bcf",
    "client_2_applicant_ids.npy": "49a350a0aa7d2b9368a02c41dd61f90f3ed8442a515f4a1a4836863bc55a7ed4",
    "client_3_applicant_ids.npy": "f72d4d0eeaec5a97703f12fc75bf2263e4f3e87110d9d53e381aa0f64359eb5c",
    "val_applicant_ids.npy": "7b68efe22593ad5fba2f39b9ea789333333c0f46edcc38582ce5df6d5994c980",
}

IMMUTABLE_APP_HASHES = {
    "app_fl/orchestrator.py": "668dbe2c657558fc4c488ab623693665c85982c155e543ce50d315aac168401f",
    "app_fl/common/dp_accountant.py": "b6ad771a02cd5e91ce4bc3c544fa921a31a38633d0ab7a7ba93738756da37270",
    "models/app/registry_index.json": "fab6a0712795c4c01302f8b633773bac83fd6a0dfee943f4ffafbe29135ca0c9",
}


class TestNPAC22LeafTrainer(unittest.TestCase):
    @staticmethod
    def _make_synthetic_partition(
        b50: lgb.Booster,
        b100: lgb.Booster,
        seed: int,
        n_rows: int,
        *,
        shift: float = 0.0,
        scale: float = 1.0,
    ):
        rng = np.random.Generator(np.random.PCG64(seed))
        X_arr = rng.normal(shift, scale, size=(n_rows, len(NPA_35_FEATURES))).astype(np.float64)
        X_df = pd.DataFrame(X_arr, columns=list(NPA_35_FEATURES))
        z50 = np.asarray(b50.predict(X_df, raw_score=True), dtype=np.float64)
        z100 = np.asarray(b100.predict(X_df, raw_score=True), dtype=np.float64)
        logits = np.clip(0.95 * z50 + 0.95 * z100 + 0.35, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        y_arr = rng.binomial(1, probs).astype(np.float64)
        if n_rows >= 2:
            y_arr[0] = 0.0
            y_arr[1] = 1.0
        return X_df, y_arr

    @classmethod
    def setUpClass(cls) -> None:
        cls.model_50 = joblib.load(C2_1_MODELS_DIR / "NPA_REF_LGBM_50.joblib")
        cls.model_100 = joblib.load(C2_1_MODELS_DIR / "NPA_REF_LGBM_100.joblib")
        b50 = extract_booster(cls.model_50)
        b100 = extract_booster(cls.model_100)
        # Deterministic synthetic three-bank & validation splits (never reads protected NPA bank partitions)
        cls.X_c1, cls.y_c1 = cls._make_synthetic_partition(b50, b100, 22001, 1000, shift=-0.8, scale=0.4)
        cls.X_c2, cls.y_c2 = cls._make_synthetic_partition(b50, b100, 22002, 2500, shift=0.0, scale=1.0)
        cls.X_c3, cls.y_c3 = cls._make_synthetic_partition(b50, b100, 22003, 3500, shift=0.6, scale=1.1)
        cls.X_val, cls.y_val = cls._make_synthetic_partition(b50, b100, 22004, 2500, shift=0.1, scale=1.0)

    def test_01_derivative_finite_difference_and_stability(self) -> None:
        """
        Verifies weighted logistic gradient and Hessian against central finite differences,
        confirms single application of scale_pos_weight, and tests extreme margin stability.
        """
        rng = np.random.default_rng(42)
        margins = rng.uniform(-6.0, 6.0, size=200)
        y = np.concatenate([np.zeros(100), np.ones(100)])
        spw = REFERENCE_SCALE_POS_WEIGHT

        probs, grads, hess = compute_weighted_logistic_derivatives(margins, y, scale_pos_weight=spw)

        eps = 1e-6
        loss_plus = weighted_logistic_loss(margins + eps, y, scale_pos_weight=spw)
        loss_minus = weighted_logistic_loss(margins - eps, y, scale_pos_weight=spw)
        fd_grad = (loss_plus - loss_minus) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(grads - fd_grad))), 1e-8)

        _, g_plus, _ = compute_weighted_logistic_derivatives(margins + eps, y, scale_pos_weight=spw)
        _, g_minus, _ = compute_weighted_logistic_derivatives(margins - eps, y, scale_pos_weight=spw)
        fd_hess = (g_plus - g_minus) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(hess - fd_hess))), 1e-8)

        # Positive weight must scale only y==1 rows, exactly once
        _, grads_w1, hess_w1 = compute_weighted_logistic_derivatives(margins, y, scale_pos_weight=1.0)
        self.assertTrue(np.allclose(grads[y == 0], grads_w1[y == 0], atol=1e-14))
        self.assertTrue(np.allclose(hess[y == 0], hess_w1[y == 0], atol=1e-14))
        self.assertTrue(np.allclose(grads[y == 1], spw * grads_w1[y == 1], atol=1e-12))
        self.assertTrue(np.allclose(hess[y == 1], spw * hess_w1[y == 1], atol=1e-12))

        # Extreme margins must stay finite with zero overflow warnings
        extreme_z = np.array([-1000.0, -50.0, -30.0, 0.0, 30.0, 50.0, 1000.0, -1000.0, 1000.0])
        extreme_y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1], dtype=np.float64)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            p_ext = stable_sigmoid(extreme_z)
            l_ext = weighted_logistic_loss(extreme_z, extreme_y, scale_pos_weight=spw)
            _, g_ext, h_ext = compute_weighted_logistic_derivatives(extreme_z, extreme_y, scale_pos_weight=spw)
            runtime_warns = [x for x in w if issubclass(x.category, RuntimeWarning)]
        self.assertEqual(len(runtime_warns), 0, f"Unexpected RuntimeWarnings: {runtime_warns}")
        self.assertTrue(np.all(np.isfinite(p_ext)))
        self.assertTrue(np.all(np.isfinite(l_ext)))
        self.assertTrue(np.all(np.isfinite(g_ext)))
        self.assertTrue(np.all(np.isfinite(h_ext)))
        self.assertTrue(np.all(h_ext >= 0.0))

    def test_02_leaf_indexing_routing_and_determinism(self) -> None:
        """
        Verifies flattened leaf index mapping, exact 1,248 / 2,421 vector dimensions
        (handling variable leaf counts across trees), N*T occupancy, and determinism.
        """
        trainer = NPALocalLeafTrainer(NPALocalTrainerConfig(scale_pos_weight=REFERENCE_SCALE_POS_WEIGHT))

        for model, expected_T, expected_L in [(self.model_50, 50, 1248), (self.model_100, 100, 2421)]:
            booster = extract_booster(model)
            topo = inspect_ensemble_topology(booster)
            self.assertEqual(topo["num_trees"], expected_T)
            self.assertEqual(topo["total_leaves"], expected_L)

            # Check flat <-> (tree, leaf) bijection over EVERY coordinate in [0, L)
            seen = set()
            for flat_idx in range(expected_L):
                t_idx, l_idx = flat_to_tree_leaf_index(flat_idx, topo)
                self.assertEqual(tree_leaf_to_flat_index(t_idx, l_idx, topo), flat_idx)
                seen.add((t_idx, l_idx))
            self.assertEqual(len(seen), expected_L)

            # Deterministic client run on Client 1
            X_sub = self.X_c1.iloc[:2000]
            y_sub = self.y_c1[:2000]
            s1 = trainer.compute_sufficient_statistics(model, X_sub, y_sub, client_id="c1_sub")
            s2 = trainer.compute_sufficient_statistics(model, X_sub, y_sub, client_id="c1_sub")
            self.assertEqual(len(s1.grad_sums), expected_L)
            self.assertEqual(len(s1.hess_sums), expected_L)
            self.assertEqual(len(s1.occupancy), expected_L)
            self.assertEqual(int(s1.occupancy.sum()), len(X_sub) * expected_T)
            self.assertTrue(np.array_equal(s1.grad_sums, s2.grad_sums))
            self.assertTrue(np.array_equal(s1.hess_sums, s2.hess_sums))
            self.assertTrue(np.array_equal(s1.occupancy, s2.occupancy))

            ref_occ, _ = compute_stacked_leaf_occupancy(booster, X_sub)
            self.assertTrue(np.array_equal(s1.occupancy, ref_occ))

    def test_03_frozen_margin_and_config_guards(self) -> None:
        """
        Ensures frozen_margins=False, dp_enabled=True, missing/extra/ID features,
        and non-binary labels are strictly rejected, and weight is never recomputed from y_client.
        """
        with self.assertRaises(ValueError):
            NPALocalTrainerConfig(frozen_margins=False).validate()
        with self.assertRaises(ValueError):
            NPALocalTrainerConfig(dp_enabled=True).validate()

        trainer = NPALocalLeafTrainer()
        X_bad = self.X_c1.iloc[:50].copy()
        X_bad["SK_ID_CURR"] = np.arange(50)
        with self.assertRaises(ValueError):
            trainer.compute_sufficient_statistics(self.model_50, X_bad, self.y_c1[:50])

        with self.assertRaises(ValueError):
            trainer.compute_sufficient_statistics(
                self.model_50, self.X_c1.iloc[:50], np.full(50, 2)
            )

        # Positive weight must remain fixed even on an all-positive batch
        all_pos = trainer.compute_sufficient_statistics(
            self.model_50, self.X_c1.iloc[:100], np.ones(100), client_id="all_pos"
        )
        self.assertAlmostEqual(all_pos.scale_pos_weight, REFERENCE_SCALE_POS_WEIGHT, places=12)

    def test_04_aggregated_vs_pooled_equivalence_and_empty_leaves(self) -> None:
        """
        Verifies aggregated client sufficient statistics match in-memory pooled statistics,
        confirms exact empty-leaf counts and zero sums, and proves global L2 regularization
        is NOT naive client-leaf FedAvg.
        """
        trainer = NPALocalLeafTrainer()
        X_pool = pd.concat([self.X_c1, self.X_c2, self.X_c3], axis=0, ignore_index=True)
        y_pool = np.concatenate([self.y_c1, self.y_c2, self.y_c3], axis=0)

        for model, T in [(self.model_50, 50), (self.model_100, 100)]:
            stats_list = [
                trainer.compute_sufficient_statistics(model, self.X_c1, self.y_c1, client_id="client_1"),
                trainer.compute_sufficient_statistics(model, self.X_c2, self.y_c2, client_id="client_2"),
                trainer.compute_sufficient_statistics(model, self.X_c3, self.y_c3, client_id="client_3"),
            ]
            self.assertGreater(stats_list[0].empty_leaf_count, 0)
            for cs in stats_list:
                self.assertEqual(cs.empty_leaf_count, int(np.sum(cs.occupancy == 0)))
                empty_mask = cs.occupancy == 0
                self.assertTrue(np.all(cs.grad_sums[empty_mask] == 0.0))
                self.assertTrue(np.all(cs.hess_sums[empty_mask] == 0.0))

            pooled = trainer.compute_sufficient_statistics(model, X_pool, y_pool, client_id="pooled")
            G_agg, H_agg, dv_agg = aggregate_leaf_sufficient_statistics(
                [cs.grad_sums for cs in stats_list],
                [cs.hess_sums for cs in stats_list],
                l2_reg=10.0,
                step_size=0.5 / T,
            )
            G_pool, H_pool, dv_pool = aggregate_leaf_sufficient_statistics(
                [pooled.grad_sums],
                [pooled.hess_sums],
                l2_reg=10.0,
                step_size=0.5 / T,
            )
            self.assertLess(float(np.max(np.abs(G_agg - G_pool))), 1e-8)
            self.assertLess(float(np.max(np.abs(H_agg - H_pool))), 1e-8)
            self.assertLess(float(np.max(np.abs(dv_agg - dv_pool))), 1e-12)

            # Confirm global regularization != naive average of locally regularized client updates
            local_dvs = [
                aggregate_leaf_sufficient_statistics([cs.grad_sums], [cs.hess_sums], l2_reg=10.0, step_size=0.5 / T)[2]
                for cs in stats_list
            ]
            naive_fedavg_dv = np.mean(local_dvs, axis=0)
            self.assertGreater(float(np.max(np.abs(dv_agg - naive_fedavg_dv))), 1e-3)

            # Negative/nonfinite Hessian rejection
            bad_h = stats_list[0].hess_sums.copy()
            bad_h[0] = -1e-4
            with self.assertRaises(ValueError):
                aggregate_leaf_sufficient_statistics([stats_list[0].grad_sums], [bad_h])

    def test_05_multi_tree_damping_and_one_step_update_integrity(self) -> None:
        """
        Validates multi-tree step-size stability (unnormalized eta=1.0 overshoots, whereas
        conservative eta=0.5/T decreases training loss), verifies exact leaf/margin reconstruction,
        topology invariance, round-trip serialization, and zero NaN/Inf.
        """
        trainer = NPALocalLeafTrainer()
        X_pool = pd.concat([self.X_c1, self.X_c2, self.X_c3], axis=0, ignore_index=True)
        y_pool = np.concatenate([self.y_c1, self.y_c2, self.y_c3], axis=0)

        for model, T in [(self.model_50, 50), (self.model_100, 100)]:
            ref_booster = extract_booster(model)
            ref_raw_before = np.asarray(ref_booster.predict(self.X_val.iloc[:500], raw_score=True), dtype=np.float64)

            topo = inspect_ensemble_topology(ref_booster)
            stats_list = [
                trainer.compute_sufficient_statistics(model, self.X_c1, self.y_c1, client_id="client_1"),
                trainer.compute_sufficient_statistics(model, self.X_c2, self.y_c2, client_id="client_2"),
                trainer.compute_sufficient_statistics(model, self.X_c3, self.y_c3, client_id="client_3"),
            ]

            raw_pool = np.asarray(ref_booster.predict(X_pool, raw_score=True), dtype=np.float64)
            flat_pool = flatten_leaf_matrix(np.asarray(ref_booster.predict(X_pool, pred_leaf=True), dtype=np.int64), topo)

            # Unnormalized eta=1.0 must clearly overshoot on multi-tree ensemble
            _, _, _, diag_unnorm = diagnose_candidate_step(
                stats_list, raw_pool, y_pool, flat_pool, topo, base_eta=1.0, l2_reg=10.0, normalize_by_trees=False
            )
            self.assertFalse(diag_unnorm.weighted_loss_improved)
            self.assertGreater(diag_unnorm.cross_tree_hessian_ratio, 10.0)

            # Conservative 0.5/T must strictly decrease training loss with finite shifts
            _, _, dv_safe, diag_safe = diagnose_candidate_step(
                stats_list, raw_pool, y_pool, flat_pool, topo, base_eta=0.5, l2_reg=10.0, normalize_by_trees=True
            )
            self.assertTrue(diag_safe.weighted_loss_improved)
            self.assertEqual(diag_safe.nonfinite_count, 0)
            self.assertLess(diag_safe.directional_derivative, 0.0)

            # Apply update to in-memory copy and verify leaf & validation margin reconstruction
            updated_booster, summary = apply_and_verify_one_step_update(
                reference_model=model,
                client_stats=stats_list,
                X_val=self.X_val,
                y_val=self.y_val,
                effective_step_size=0.5 / T,
                l2_reg=10.0,
            )
            self.assertLess(summary["max_val_margin_reconstruction_error"], 1e-12)
            self.assertLess(summary["leaf_audit"]["max_leaf_roundtrip_error"], 1e-12)
            self.assertTrue(summary["leaf_audit"]["topology_invariant"])
            self.assertEqual(summary["updated_val_metrics"]["nonfinite_outputs"], 0)

            # Verify original in-memory reference model was NOT mutated
            ref_raw_after = np.asarray(ref_booster.predict(self.X_val.iloc[:500], raw_score=True), dtype=np.float64)
            self.assertEqual(float(np.max(np.abs(ref_raw_after - ref_raw_before))), 0.0)

            # Verify exact per-leaf value delta and save/reload invariance
            old_leaves = extract_stacked_leaf_values(ref_booster)
            new_leaves = extract_stacked_leaf_values(updated_booster)
            self.assertLess(float(np.max(np.abs((new_leaves - old_leaves) - dv_safe))), 1e-12)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_txt = Path(tmpdir) / f"tmp_{T}.txt"
                tmp_txt.write_text(updated_booster.model_to_string(), encoding="utf-8", newline="\n")
                reloaded = lgb.Booster(model_file=str(tmp_txt))
                ok_topo, errs_topo = verify_booster_topology_invariance(ref_booster, reloaded)
                self.assertTrue(ok_topo, f"Topology mismatch after reload: {errs_topo}")
                pred_mem = np.asarray(updated_booster.predict(self.X_val.iloc[:200], raw_score=True))
                pred_rel = np.asarray(reloaded.predict(self.X_val.iloc[:200], raw_score=True))
                self.assertEqual(float(np.max(np.abs(pred_mem - pred_rel))), 0.0)

    def test_06_experimental_artifacts_and_security_isolation(self) -> None:
        """
        Confirms all reference models, manifests, and protected APP files remain immutable,
        client payloads contain zero IDs/raw features, and any saved C2.2 experimental models
        reload cleanly with exact topology preservation.
        """
        for fname, expected_sha in IMMUTABLE_MODEL_HASHES.items():
            actual = hashlib.sha256((C2_1_MODELS_DIR / fname).read_bytes()).hexdigest()
            self.assertEqual(actual, expected_sha, f"Reference artifact modified: {fname}")

        for fname, expected_sha in IMMUTABLE_MANIFEST_HASHES.items():
            actual = hashlib.sha256((C2_1_MANIFESTS_DIR / fname).read_bytes()).hexdigest()
            self.assertEqual(actual, expected_sha, f"Manifest modified: {fname}")

        for rel_path, expected_sha in IMMUTABLE_APP_HASHES.items():
            actual = hashlib.sha256((PROJECT_ROOT / rel_path).read_bytes()).hexdigest()
            self.assertEqual(actual, expected_sha, f"Protected APP artifact modified: {rel_path}")

        # Verify client payload serialization exposes no IDs or raw financial attributes
        trainer = NPALocalLeafTrainer()
        cs = trainer.compute_sufficient_statistics(
            self.model_50, self.X_c1.iloc[:500], self.y_c1[:500], client_id="client_1"
        )
        payload = cs.to_payload_dict(include_occupancy=True)
        payload_keys_str = json.dumps(list(payload.keys()))
        self.assertNotIn("SK_ID_CURR", payload_keys_str)
        self.assertNotIn("TARGET", payload_keys_str)
        self.assertNotIn("AMT_INCOME", payload_keys_str)
        self.assertEqual(len(payload["grad_sums"]), 1248)
        self.assertEqual(len(payload["hess_sums"]), 1248)

        # If experimental models were saved under scratch/npa_phase_c2_2/models/, verify reload safety
        for exp_tag, ref_model in [
            ("NPA_LEAFSTEP_50_EXPERIMENTAL", self.model_50),
            ("NPA_LEAFSTEP_100_EXPERIMENTAL", self.model_100),
        ]:
            txt_p = C2_2_MODELS_DIR / f"{exp_tag}.txt"
            jb_p = C2_2_MODELS_DIR / f"{exp_tag}.joblib"
            if txt_p.exists() and jb_p.exists():
                b_txt = lgb.Booster(model_file=str(txt_p))
                w_jb = joblib.load(jb_p)
                ok_t, errs_t = verify_booster_topology_invariance(ref_model, b_txt)
                self.assertTrue(ok_t, f"Saved txt topology error: {errs_t}")
                p_txt = b_txt.predict(self.X_val.iloc[:100], raw_score=True)
                p_jb = w_jb.booster_.predict(self.X_val.iloc[:100], raw_score=True)
                self.assertEqual(float(np.max(np.abs(p_txt - p_jb))), 0.0)

    def _make_one_tree_synthetic_booster(self, X_fit: pd.DataFrame, leaf0_val: float, leaf1_val: float) -> lgb.Booster:
        """Creates a valid 1-tree, 2-leaf LightGBM Booster matching NPA_35_FEATURES with exact leaf values."""
        y_fit = np.array(([0, 1] * (len(X_fit) // 2 + 1))[: len(X_fit)], dtype=np.int64)
        clf = lgb.LGBMClassifier(
            n_estimators=1,
            num_leaves=2,
            max_depth=1,
            min_child_samples=1,
            learning_rate=0.1,
            random_state=42,
            verbose=-1,
        )
        clf.fit(X_fit, y_fit)
        b = lgb.Booster(model_str=clf.booster_.model_to_string())
        topo = inspect_ensemble_topology(b)
        self.assertEqual(topo["num_trees"], 1)
        self.assertEqual(topo["total_leaves"], 2)
        b.set_leaf_output(0, 0, float(leaf0_val))
        b.set_leaf_output(0, 1, float(leaf1_val))
        return lgb.Booster(model_str=b.model_to_string())

    def test_07_zero_hessian_saturated_logits_and_dp_mode(self) -> None:
        """
        FIX M-01: Tests float64 saturated logits (z=-800 y=1, z=+800 y=0) end-to-end through
        NPALocalLeafTrainer -> validate_leaf_statistics_contract -> aggregate_leaf_sufficient_statistics,
        denominator handling for l2_reg>0 vs l2_reg=0, empty/malformed rejection, and dp_noisy mode.
        """
        trainer = NPALocalLeafTrainer()
        X_sub = self.X_c1.iloc[:40].copy().reset_index(drop=True)
        b_sat = self._make_one_tree_synthetic_booster(X_sub, leaf0_val=-800.0, leaf1_val=-800.0)
        raw_m = np.asarray(b_sat.predict(X_sub, raw_score=True), dtype=np.float64)
        self.assertTrue(np.allclose(raw_m, -800.0))

        # z = -800 with y = 1 -> p=0.0, g = -scale_pos_weight, h = 0.0 across occupied leaves
        y_all_pos = np.ones(len(X_sub), dtype=np.int64)
        stats_neg = trainer.compute_sufficient_statistics(
            b_sat, X_sub, y_all_pos, client_id="client_1", round_id=0
        )
        self.assertEqual(stats_neg.total_leaves, 2)
        self.assertTrue(np.all(stats_neg.occupancy > 0))
        self.assertTrue(np.all(stats_neg.hess_sums == 0.0))
        self.assertAlmostEqual(
            float(np.sum(stats_neg.grad_sums)),
            -len(X_sub) * REFERENCE_SCALE_POS_WEIGHT,
            places=8,
        )

        # Aggregator MUST succeed with l2_reg > 0 on saturated H=0, G!=0 leaves
        G_sat, H_sat, dv_sat = aggregate_leaf_sufficient_statistics(
            [stats_neg.grad_sums],
            [stats_neg.hess_sums],
            l2_reg=10.0,
            step_size=0.05,
            validation_mode="exact",
            client_occupancies=[stats_neg.occupancy],
        )
        self.assertTrue(np.all(H_sat == 0.0))
        self.assertTrue(np.allclose(dv_sat, -0.05 * G_sat / 10.0, atol=1e-12))

        # z = +800 with y = 0 -> p=1.0, g = +1.0, h = 0.0
        b_pos = self._make_one_tree_synthetic_booster(X_sub, leaf0_val=800.0, leaf1_val=800.0)
        y_all_neg = np.zeros(len(X_sub), dtype=np.int64)
        stats_pos = trainer.compute_sufficient_statistics(
            b_pos, X_sub, y_all_neg, client_id="client_1", round_id=0
        )
        self.assertTrue(np.all(stats_pos.hess_sums == 0.0))
        self.assertAlmostEqual(float(np.sum(stats_pos.grad_sums)), float(len(X_sub)), places=8)
        _, _, dv_pos = aggregate_leaf_sufficient_statistics(
            [stats_pos.grad_sums], [stats_pos.hess_sums], l2_reg=10.0, step_size=0.05
        )
        self.assertTrue(np.allclose(dv_pos, -0.05 * stats_pos.grad_sums / 10.0, atol=1e-12))

        # Nonzero gradient + zero Hessian + zero L2 regularization -> MUST raise ValueError (not silent 0)
        with self.assertRaises(ValueError):
            aggregate_leaf_sufficient_statistics(
                [stats_neg.grad_sums], [stats_neg.hess_sums], l2_reg=0.0, step_size=0.05
            )

        # Zero gradient + zero Hessian + zero L2 regularization -> returns 0.0 safely with 0 warnings
        zero_vec = np.zeros(2, dtype=np.float64)
        with warnings.catch_warnings(record=True) as w_zero:
            warnings.simplefilter("always", RuntimeWarning)
            _, _, dv_zero = aggregate_leaf_sufficient_statistics(
                [zero_vec], [zero_vec], l2_reg=0.0, step_size=0.05
            )
        self.assertEqual(len(w_zero), 0)
        self.assertTrue(np.all(dv_zero == 0.0))

        # Empty leaf (occ=0) with invalid nonzero exact stats -> rejected in exact mode
        bad_occ = np.array([0, len(X_sub)], dtype=np.int64)
        ok_bad, _ = validate_leaf_statistics_contract(
            bad_occ, np.array([1.0, 2.0]), np.array([0.0, 3.0]), total_leaves=2, validation_mode="exact"
        )
        self.assertFalse(ok_bad)
        with self.assertRaises(ValueError):
            aggregate_leaf_sufficient_statistics(
                [np.array([1.0, 2.0])],
                [np.array([0.0, 3.0])],
                l2_reg=10.0,
                step_size=0.05,
                validation_mode="exact",
                client_occupancies=[bad_occ],
            )

        # NaN, Inf, negative Hessian rejection
        for bad_g, bad_h in [
            (np.array([np.nan, 1.0]), np.array([1.0, 1.0])),
            (np.array([np.inf, 1.0]), np.array([1.0, 1.0])),
            (np.array([1.0, 1.0]), np.array([-1e-6, 1.0])),
        ]:
            with self.assertRaises(ValueError):
                aggregate_leaf_sufficient_statistics([bad_g], [bad_h], l2_reg=10.0, step_size=0.05)

        # Future-compatible dp_noisy mode with synthetic noisy G!=0, H==0 (even on occ==0 or occ=None)
        noisy_g = np.array([-4.5, 2.25], dtype=np.float64)
        noisy_h = np.array([0.0, 0.75], dtype=np.float64)
        ok_dp_none, errs_dp_none = validate_leaf_statistics_contract(
            None, noisy_g, noisy_h, total_leaves=2, validation_mode="dp_noisy"
        )
        self.assertTrue(ok_dp_none, errs_dp_none)
        ok_dp_emp, errs_dp_emp = validate_leaf_statistics_contract(
            np.array([0, 5], dtype=np.int64), noisy_g, noisy_h, total_leaves=2, validation_mode="dp_noisy"
        )
        self.assertTrue(ok_dp_emp, errs_dp_emp)
        _, _, dv_dp = aggregate_leaf_sufficient_statistics(
            [noisy_g], [noisy_h], l2_reg=10.0, step_size=0.05, validation_mode="dp_noisy"
        )
        self.assertAlmostEqual(dv_dp[0], -0.05 * (-4.5) / 10.0, places=12)

    def test_08_audit_counterexample_trust_region_and_rollback(self) -> None:
        """
        FIX M-02: Reproduces the independent audit's 1-tree counterexample (T=1, z0=-8.0,
        50/50 split of y=0 and y=1, l2_reg=10.0) showing eta=1.0/T and eta=0.5/T overshoot
        and increase loss, then verifies trust-region clipping and candidate rollback safety.
        """
        X_syn = self.X_c1.iloc[:1000].copy().reset_index(drop=True)
        y_syn = np.concatenate([np.ones(500, dtype=np.int64), np.zeros(500, dtype=np.int64)])
        b_syn = self._make_one_tree_synthetic_booster(X_syn, leaf0_val=-8.0, leaf1_val=-8.0)
        b_syn_str_orig = b_syn.model_to_string()
        ref_ver_orig = compute_model_version(b_syn)

        trainer = NPALocalLeafTrainer()
        cs = trainer.compute_sufficient_statistics(b_syn, X_syn, y_syn, client_id="client_1", round_id=0)
        topo = inspect_ensemble_topology(b_syn)
        raw_m = np.asarray(b_syn.predict(X_syn, raw_score=True), dtype=np.float64)
        flat_m = flatten_leaf_matrix(np.asarray(b_syn.predict(X_syn, pred_leaf=True), dtype=np.int64), topo)

        # Uncapped eta=1.0/T and eta=0.5/T MUST worsen weighted logistic loss on z0=-8.0
        for b_eta in (1.0, 0.5):
            _, _, _, diag_bad = diagnose_candidate_step(
                [cs], raw_m, y_syn, flat_m, topo, base_eta=b_eta, l2_reg=10.0, normalize_by_trees=True
            )
            self.assertFalse(diag_bad.weighted_loss_improved)
            self.assertGreater(diag_bad.weighted_loss_delta, 0.5)

        # Trust-region cap strictly limits raw step size and logs clipping counts
        clipped_dv, clip_info = apply_leaf_delta_trust_region(np.array([48.3457, -12.0]), 0.05)
        self.assertEqual(clip_info["num_clipped_leaves"], 2)
        self.assertAlmostEqual(clip_info["fraction_clipped_leaves"], 1.0)
        self.assertLessEqual(float(np.max(np.abs(clipped_dv))), 0.05)

        # Candidate evaluation MUST REJECT unstable uncapped eta=0.5/T step and preserve model unchanged
        cfg_reject = CandidateStepConfig(
            base_eta=0.5,
            normalize_by_trees=True,
            l2_reg=10.0,
            max_abs_leaf_delta_cap=None,
            eval_dataset_role="simulation_pooled_train_diagnostic",
            expected_round_id=0,
        )
        res_model_rej, res_rej = evaluate_and_accept_candidate_step(b_syn, [cs], X_syn, y_syn, cfg_reject)
        self.assertFalse(res_rej.accepted)
        self.assertFalse(res_rej.model_changed)
        self.assertFalse(res_rej.is_monotonic_descent_guaranteed)
        self.assertTrue(len(res_rej.rejection_reasons) > 0)
        self.assertEqual(res_rej.resulting_model_version, ref_ver_orig)
        self.assertEqual(
            float(np.max(np.abs(res_model_rej.predict(X_syn, raw_score=True) - raw_m))), 0.0
        )
        # Original caller booster remained untouched
        self.assertEqual(b_syn.model_to_string(), b_syn_str_orig)

        # Even a loose finite cap=120.0 under eta=1.0/T STILL overshoots & increases loss (proving cap alone isn't a guarantee) -> rejected!
        cfg_reject_loose_cap = CandidateStepConfig(
            base_eta=1.0,
            normalize_by_trees=True,
            l2_reg=10.0,
            max_abs_leaf_delta_cap=120.0,
            expected_round_id=0,
        )
        _, res_rej_cap = evaluate_and_accept_candidate_step(b_syn, [cs], X_syn, y_syn, cfg_reject_loose_cap)
        self.assertFalse(res_rej_cap.accepted)
        self.assertFalse(res_rej_cap.model_changed)
        self.assertEqual(res_rej_cap.resulting_model_version, ref_ver_orig)

        # Even when cap=20.0 lowers mean loss at z=+12, max_allowed_abs_margin_shift gate rejects excessive margin jump
        cfg_reject_shift = CandidateStepConfig(
            base_eta=0.5,
            normalize_by_trees=True,
            l2_reg=10.0,
            max_abs_leaf_delta_cap=20.0,
            max_allowed_abs_margin_shift=1.0,
            expected_round_id=0,
        )
        _, res_rej_shift = evaluate_and_accept_candidate_step(b_syn, [cs], X_syn, y_syn, cfg_reject_shift)
        self.assertFalse(res_rej_shift.accepted)
        self.assertFalse(res_rej_shift.model_changed)

        # Tight conservative trust-region cap=0.05 improves objective cleanly on z0=-8.0
        cfg_accept = CandidateStepConfig(
            base_eta=0.5,
            normalize_by_trees=True,
            l2_reg=10.0,
            max_abs_leaf_delta_cap=DEFAULT_MAX_ABS_LEAF_DELTA,
            expected_round_id=0,
        )
        res_model_acc, res_acc = evaluate_and_accept_candidate_step(b_syn, [cs], X_syn, y_syn, cfg_accept)
        self.assertTrue(res_acc.accepted)
        self.assertTrue(res_acc.model_changed)
        self.assertGreater(res_acc.num_clipped_leaves, 0)
        self.assertLessEqual(res_acc.max_abs_leaf_delta, DEFAULT_MAX_ABS_LEAF_DELTA + 1e-15)
        self.assertLess(res_acc.weighted_loss_delta, 0.0)
        self.assertNotEqual(res_acc.resulting_model_version, ref_ver_orig)
        # Original booster STILL unmutated
        self.assertEqual(b_syn.model_to_string(), b_syn_str_orig)

    def test_09_payload_identity_stale_round_and_batch_validator(self) -> None:
        """
        FIX M-03: Comprehensive negative & positive tests for contract_version, round_id,
        full split topology_fingerprint, model_version digest, duplicate client detection,
        prohibited raw keys, malformed shapes/dtypes, and serialization identity preservation.
        """
        trainer = NPALocalLeafTrainer()
        b50 = extract_booster(self.model_50)
        topo_50 = inspect_ensemble_topology(b50)
        topo_fp_50 = compute_booster_topology_fingerprint(b50)
        model_ver_50 = compute_model_version(b50)

        X_sub_1 = self.X_c1.iloc[:200]
        y_sub_1 = self.y_c1[:200]
        X_sub_2 = self.X_c2.iloc[:200]
        y_sub_2 = self.y_c2[:200]
        X_sub_3 = self.X_c3.iloc[:200]
        y_sub_3 = self.y_c3[:200]

        s1 = trainer.compute_sufficient_statistics(b50, X_sub_1, y_sub_1, client_id="client_1", round_id=1)
        s2 = trainer.compute_sufficient_statistics(b50, X_sub_2, y_sub_2, client_id="client_2", round_id=1)
        s3 = trainer.compute_sufficient_statistics(b50, X_sub_3, y_sub_3, client_id="client_3", round_id=1)

        spec_r1 = build_expected_payload_spec(b50, round_id=1)
        self.assertEqual(s1.contract_version, NPA_PAYLOAD_CONTRACT_VERSION)
        self.assertEqual(s1.topology_fingerprint, topo_fp_50)
        self.assertEqual(s1.model_version, model_ver_50)

        # 1. Valid 3-client batch accepted
        batch_ok, batch_errs, validated = validate_round_payload_batch(
            [s1.to_payload_dict(), s2.to_payload_dict(), s3.to_payload_dict()],
            spec=spec_r1,
            require_all_allowed_clients=True,
        )
        self.assertTrue(batch_ok, batch_errs)
        self.assertEqual(len(validated), 3)

        # 2. Previous-round payload rejected & Future-round payload rejected
        p_prev = s1.to_payload_dict()
        p_prev["round_id"] = 0
        self.assertFalse(validate_client_payload(p_prev, spec_r1).is_valid)

        p_fut = s1.to_payload_dict()
        p_fut["round_id"] = 2
        self.assertFalse(validate_client_payload(p_fut, spec_r1).is_valid)

        # 3. Legacy schema version rejected
        p_leg = s1.to_payload_dict()
        p_leg["contract_version"] = NPA_LEGACY_PAYLOAD_CONTRACT_VERSION
        self.assertFalse(validate_client_payload(p_leg, spec_r1).is_valid)

        # 4. Perturbed leaf value -> SAME topology_fingerprint, DIFFERENT model_version -> rejected for r1 spec
        dv_small = np.zeros(topo_50["total_leaves"], dtype=np.float64)
        dv_small[0] = 0.005
        b50_updated, _ = apply_leaf_delta_to_booster_copy(b50, dv_small, topo_50)
        self.assertEqual(compute_booster_topology_fingerprint(b50_updated), topo_fp_50)
        self.assertNotEqual(compute_model_version(b50_updated), model_ver_50)
        s1_new_model = trainer.compute_sufficient_statistics(
            b50_updated, X_sub_1, y_sub_1, client_id="client_1", round_id=1
        )
        self.assertFalse(validate_client_payload(s1_new_model.to_payload_dict(), spec_r1).is_valid)

        # 5. Same leaf counts ([25]*50 exact match!), DIFFERENT split threshold -> DIFFERENT topology_fingerprint!
        model_str_mod = b50.model_to_string()
        # Length-preserving threshold perturbation in Tree=0 so LightGBM tree_sizes offsets remain exact
        lines_mod = model_str_mod.split("\n")
        for idx_l, line_txt in enumerate(lines_mod):
            if line_txt.startswith("threshold="):
                parts = line_txt.split("=", 1)[1].split(" ")
                orig_t0 = parts[0]
                parts[0] = ("1" + orig_t0[1:]) if orig_t0.startswith("0") else ("0" + orig_t0[1:])
                self.assertEqual(len(parts[0]), len(orig_t0))
                lines_mod[idx_l] = "threshold=" + " ".join(parts)
                break
        b50_diff_thresh = lgb.Booster(model_str="\n".join(lines_mod))
        self.assertEqual(inspect_ensemble_topology(b50_diff_thresh)["leaf_counts"], topo_50["leaf_counts"])
        self.assertNotEqual(compute_booster_topology_fingerprint(b50_diff_thresh), topo_fp_50)
        s1_diff_topo = trainer.compute_sufficient_statistics(
            b50_diff_thresh, X_sub_1, y_sub_1, client_id="client_1", round_id=1
        )
        res_diff_topo = validate_client_payload(s1_diff_topo.to_payload_dict(), spec_r1)
        self.assertFalse(res_diff_topo.is_valid)
        self.assertTrue(any("topology_fingerprint" in e for e in res_diff_topo.errors))

        # 6. Duplicate client submission rejected
        dup_ok, dup_errs, _ = validate_round_payload_batch(
            [s1.to_payload_dict(), s1.to_payload_dict()], spec=spec_r1
        )
        self.assertFalse(dup_ok)
        self.assertTrue(any("Duplicate" in e for e in dup_errs))

        # 7. Invalid client_id rejected
        p_bad_cid = s1.to_payload_dict()
        p_bad_cid["client_id"] = "rogue_bank"
        self.assertFalse(validate_client_payload(p_bad_cid, spec_r1).is_valid)

        # 8. Missing field rejected
        p_missing = s1.to_payload_dict()
        del p_missing["model_version"]
        self.assertFalse(validate_client_payload(p_missing, spec_r1).is_valid)

        # 9. Incorrect feature_contract_id rejected
        p_bad_fc = s1.to_payload_dict()
        p_bad_fc["feature_contract_id"] = "wrong-features-v0"
        self.assertFalse(validate_client_payload(p_bad_fc, spec_r1).is_valid)
        self.assertEqual(p_bad_fc["feature_contract_id"] != NPA_FEATURE_CONTRACT_ID, True)

        # 10. Prohibited raw ID key rejected
        p_leak = s1.to_payload_dict()
        p_leak["SK_ID_CURR"] = [100001]
        self.assertFalse(validate_client_payload(p_leak, spec_r1).is_valid)

        # 11. Invalid gradient/Hessian shapes, float32 precision, and NaN rejected
        p_bad_shape = s1.to_payload_dict()
        p_bad_shape["grad_sums"] = np.zeros(10, dtype=np.float64)
        self.assertFalse(validate_client_payload(p_bad_shape, spec_r1).is_valid)

        p_bad_dtype = s1.to_payload_dict()
        p_bad_dtype["grad_sums"] = p_bad_dtype["grad_sums"].astype(np.float32)
        self.assertFalse(validate_client_payload(p_bad_dtype, spec_r1).is_valid)

        p_nan = s1.to_payload_dict()
        p_nan["grad_sums"][0] = np.nan
        self.assertFalse(validate_client_payload(p_nan, spec_r1).is_valid)

        # 12. Round-trip .txt & .joblib serialization preserves EXACT topology_fingerprint and model_version
        with tempfile.TemporaryDirectory() as tmpdir:
            t_path = Path(tmpdir) / "updated_50.txt"
            j_path = Path(tmpdir) / "updated_50.joblib"
            c_str = b50_updated.model_to_string()
            t_path.write_text(c_str, encoding="utf-8", newline="\n")
            joblib.dump(NPABoosterWrapper(c_str), j_path)

            rel_txt = lgb.Booster(model_file=str(t_path))
            rel_jb = joblib.load(j_path)
            self.assertEqual(compute_booster_topology_fingerprint(b50_updated), compute_booster_topology_fingerprint(rel_txt))
            self.assertEqual(compute_booster_topology_fingerprint(b50_updated), compute_booster_topology_fingerprint(rel_jb))
            self.assertEqual(compute_model_version(b50_updated), compute_model_version(rel_txt))
            self.assertEqual(compute_model_version(b50_updated), compute_model_version(rel_jb))

    def test_10_negative_trainer_validation_and_topology_dict_guard(self) -> None:
        """
        Negative tests verifying mismatched topology metadata, invalid scale_pos_weight,
        and strict rejection of legacy dim-only topology_fingerprint dicts.
        """
        from npa_fl.client.local_trainer import compute_topology_fingerprint

        trainer = NPALocalLeafTrainer()
        bad_topo = inspect_ensemble_topology(extract_booster(self.model_50))
        bad_topo["total_leaves"] = 999
        with self.assertRaises(ValueError):
            trainer.compute_sufficient_statistics(
                self.model_50, self.X_c1.iloc[:20], self.y_c1[:20], topology=bad_topo, client_id="client_1"
            )

        for bad_spw in (0.0, -5.0, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                NPALocalTrainerConfig(scale_pos_weight=bad_spw).validate()
            with self.assertRaises(ValueError):
                trainer.compute_sufficient_statistics(
                    self.model_50, self.X_c1.iloc[:20], self.y_c1[:20], scale_pos_weight=bad_spw
                )

        # Passing dimension-only dict to compute_topology_fingerprint must be rejected
        with self.assertRaises(TypeError):
            compute_topology_fingerprint({"num_trees": 50, "total_leaves": 1248, "leaf_counts": [], "tree_offsets": []})


if __name__ == "__main__":
    unittest.main(verbosity=2)
