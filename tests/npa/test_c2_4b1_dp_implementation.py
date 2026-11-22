from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Tuple
import unittest
from unittest.mock import patch

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from flwr.app import Array, ArrayRecord, ConfigRecord, Context, Message, MessageType, MetricRecord, RecordDict, UserConfig
from flwr.common.constant import ErrorCode
from flwr.common.serde import message_from_proto, message_to_proto
from flwr.supercore.task_identity import TaskIdentity

from npa_fl.client.dp_ledger import DPLedgerError, NPAClientPrivacyLedger, build_release_tx_id
from npa_fl.client.flower_client import (
    STATIC_DP_ERROR_CODES,
    BankLocalDatasetStore,
    compute_dataset_fingerprint,
    create_npa_client_app,
    handle_client_train_message,
)
from npa_fl.client.local_trainer import (
    NPALocalLeafTrainer,
    NPALocalTrainerConfig,
    box_muller_from_uint64_pairs,
    compute_local_leaf_statistics,
    sample_dp_gaussian_vector,
)
from npa_fl.common.checkpointing import NPACheckpointManager
from npa_fl.common.config import (
    C2_1_MANIFESTS_DIR,
    C2_1_MODELS_DIR,
    C2_1_RESULTS_DIR,
    CLIENT_DATA_OWNERSHIP_SPEC,
    DEFAULT_DP_BASE_ETA,
    DEFAULT_DP_CLIP_GRAD,
    DEFAULT_DP_CLIP_HESS,
    DEFAULT_DP_DELTA,
    DEFAULT_DP_GRAD_RDP_SHARE,
    DEFAULT_DP_HESS_FLOOR,
    DEFAULT_DP_L2_REG,
    DEFAULT_DP_MAX_ABS_LEAF_DELTA,
    DEFAULT_DP_MECHANISM,
    NPA_35_FEATURES,
    NPA_FEATURE_CONTRACT_ID,
    NPA_PAYLOAD_CONTRACT_VERSION,
    PHASE_B_MANIFEST_DIR,
    PROJECT_ROOT,
    PROTECTED_NPA_COHORT_ID,
    REFERENCE_SCALE_POS_WEIGHT,
    SYNTHETIC_NPA_COHORT_ID,
    atomic_replace_with_retry,
    is_protected_data_location,
    is_transient_atomic_replace_error,
    normalize_dp_mechanism,
    normalize_dp_privacy_adjacency,
)
from npa_fl.common.dp_accountant import (
    DENSE_RDP_ORDERS,
    DPMechanismConfig,
    NPARDPAccountant,
    compute_attempt_rdp_weights,
    compute_mechanism_a_sensitivities,
    derive_component_noise_scales,
    rdp_to_dp,
    solve_effective_noise_multiplier,
)
from npa_fl.common.leaf_interface import (
    aggregate_leaf_sufficient_statistics,
    compute_booster_topology_fingerprint,
    compute_model_version,
    inspect_ensemble_topology,
    validate_leaf_statistics_contract,
)
from npa_fl.common.optimization import CandidateStepConfig, evaluate_and_accept_candidate_step, make_dp_candidate_step_config
from npa_fl.common.payload_validator import build_expected_payload_spec, validate_client_payload
from npa_fl.common.protocol import (
    decode_client_train_reply_content,
    decode_server_train_message_content,
    encode_client_train_reply_content,
    encode_server_train_message_content,
    measure_message_transport_bytes,
)
from npa_fl.server.strategy import NPAServerConfig, NPASufficientStatsStrategy
from npa_fl.simulation.flower_runner import run_npa_flower_simulation


def _make_synthetic_split(seed: int, n_rows: int) -> Tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    X_arr = rng.normal(0.0, 1.0, size=(n_rows, len(NPA_35_FEATURES))).astype(np.float64)
    logits = 0.7 * X_arr[:, 0] - 0.6 * X_arr[:, 1] + 0.4 * X_arr[:, 2] - 1.8
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_arr = rng.binomial(1, probs).astype(np.float64)
    # Guarantee both classes present cleanly
    y_arr[0] = 0.0
    y_arr[1] = 1.0
    return pd.DataFrame(X_arr, columns=list(NPA_35_FEATURES)), y_arr


class TestNPAC24B1DPImplementation(unittest.TestCase):
    """Comprehensive synthetic-only verification suite covering T-DP-01 through T-DP-26."""

    booster_50: lgb.Booster
    topo_50: dict
    syn_clients: dict
    syn_X_val: pd.DataFrame
    syn_y_val: np.ndarray
    syn_models_dir: str

    @classmethod
    def setUpClass(cls) -> None:
        X_ref, y_ref = _make_synthetic_split(202601, 1500)
        cls.syn_X_val, cls.syn_y_val = _make_synthetic_split(202602, 1500)
        cls.syn_clients = {
            "client_1": _make_synthetic_split(202611, 3000),
            "client_2": _make_synthetic_split(202612, 3500),
            "client_3": _make_synthetic_split(202613, 4000),
        }
        weights = np.where(y_ref == 1.0, REFERENCE_SCALE_POS_WEIGHT, 1.0)
        dtrain = lgb.Dataset(X_ref, label=y_ref, weight=weights, free_raw_data=False)
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 16,
            "max_depth": 5,
            "min_data_in_leaf": 15,
            "feature_pre_filter": False,
            "verbose": -1,
            "seed": 42,
        }
        cls.booster_50 = lgb.train(params, dtrain, num_boost_round=50)
        cls.topo_50 = inspect_ensemble_topology(cls.booster_50)

        cls.syn_models_dir = tempfile.mkdtemp(prefix="npa_c24b1_syn_models_")
        cls.model_name = "syn_npa_50trees"
        cls.model_path = Path(cls.syn_models_dir) / f"{cls.model_name}.joblib"
        joblib.dump(cls.booster_50, str(cls.model_path))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.syn_models_dir, ignore_errors=True)

    def _base_dp_cfg(self, **overrides) -> NPAServerConfig:
        kwargs = dict(
            model_name=self.model_name,
            num_rounds=3,
            dp_enabled=True,
            dp_target_epsilon=4.0,
            dp_delta=DEFAULT_DP_DELTA,
            dp_privacy_adjacency="add_remove",
            dp_max_authorized_attempts=3,
            dp_rng_mode="csprng_os",
        )
        kwargs.update(overrides)
        return NPAServerConfig(**kwargs)

    # ------------------------------------------------------------------
    # T-DP-01 .. T-DP-03: Accountant Grid, Sensitivities, Calibration, ULP
    # ------------------------------------------------------------------
    def test_01_t_dp_01_dense_grid_sensitivities_and_worked_calibration_tables(self) -> None:
        self.assertEqual(len(DENSE_RDP_ORDERS), 257)
        self.assertAlmostEqual(float(DENSE_RDP_ORDERS[0]), 1.01, places=12)
        self.assertAlmostEqual(float(DENSE_RDP_ORDERS[-1]), 512.0, places=12)
        self.assertTrue(np.all(np.diff(DENSE_RDP_ORDERS) > 0.0))

        # Exact sensitivities (T=50 and T=100)
        dg_50_add, dh_50_add = compute_mechanism_a_sensitivities(50, DEFAULT_DP_CLIP_GRAD, DEFAULT_DP_CLIP_HESS, "add_remove")
        self.assertAlmostEqual(dg_50_add, math.sqrt(50.0) * 8.0, places=10)
        self.assertAlmostEqual(dh_50_add, math.sqrt(50.0) * DEFAULT_DP_CLIP_HESS, places=10)

        dg_50_rep, dh_50_rep = compute_mechanism_a_sensitivities(50, DEFAULT_DP_CLIP_GRAD, DEFAULT_DP_CLIP_HESS, "intra_replacement")
        self.assertAlmostEqual(dg_50_rep, 2.0 * math.sqrt(50.0) * 8.0, places=10)
        self.assertAlmostEqual(dh_50_rep, math.sqrt(100.0) * DEFAULT_DP_CLIP_HESS, places=10)

        dg_100_rep, dh_100_rep = compute_mechanism_a_sensitivities(100, DEFAULT_DP_CLIP_GRAD, DEFAULT_DP_CLIP_HESS, "intra_replacement")
        self.assertAlmostEqual(dg_100_rep, 160.0, places=10)
        self.assertAlmostEqual(dh_100_rep, math.sqrt(200.0) * DEFAULT_DP_CLIP_HESS, places=10)

        # Match frozen C2.4A-R2 table rows within 1e-6 and strictly certified <= target_epsilon
        expected_rows = [
            (3, 1.0, 7.006812995053, 18.0),
            (3, 2.0, 3.722368275422, 10.2),
            (3, 4.0, 2.004967829153, 6.1),
            (3, 8.0, 1.104477159267, 3.9),
            (4, 2.0, 4.298220651676, 10.2),
            (4, 8.0, 1.275340370433, 3.9),
        ]
        for m_max, eps_t, exp_m, exp_alpha in expected_rows:
            sol = solve_effective_noise_multiplier(eps_t, DEFAULT_DP_DELTA, m_max)
            self.assertAlmostEqual(sol["m_eff"], exp_m, places=9)
            self.assertAlmostEqual(sol["optimal_order"], exp_alpha, places=6)
            self.assertLessEqual(sol["certified_epsilon"], eps_t)

        # Verify T=50 add_remove physical noise scales at (M=3, eps=2.0)
        cal = DPMechanismConfig(target_epsilon=2.0, num_trees=50, max_authorized_attempts=3).calibrate()
        self.assertAlmostEqual(cal["sigma_grad"], 228.3941, places=2)
        self.assertAlmostEqual(cal["sigma_hess"], 186.5786, places=2)

    def test_02_t_dp_02_dual_relation_composition_and_pilot_b_matrix_identities(self) -> None:
        # Pilot-B: T=50 add(eps=2, M=3) + add(eps=4, M=3) + intra_rep(eps=4, M=3)
        c1 = DPMechanismConfig(target_epsilon=2.0, num_trees=50, max_authorized_attempts=3, privacy_adjacency="add_remove").calibrate()
        c2 = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3, privacy_adjacency="add_remove").calibrate()
        c3 = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3, privacy_adjacency="intra_replacement").calibrate()

        # Verify 3.70 and 0.2875 scaling laws from physical noise scales
        self.assertAlmostEqual(c1["rho_attempt_intra_replacement"] / c1["rho_attempt_add_remove"], 3.70, places=10)
        self.assertAlmostEqual(c3["rho_attempt_add_remove"] / c3["rho_attempt_intra_replacement"], 0.2875, places=10)

        s_add_pilot_b = 3 * (c1["rho_attempt_add_remove"] + c2["rho_attempt_add_remove"] + c3["rho_attempt_add_remove"])
        s_rep_pilot_b = 3 * (c1["rho_attempt_intra_replacement"] + c2["rho_attempt_intra_replacement"] + c3["rho_attempt_intra_replacement"])
        eps_add_pb, alpha_add_pb = rdp_to_dp(s_add_pilot_b, DENSE_RDP_ORDERS, DEFAULT_DP_DELTA)
        eps_rep_pb, alpha_rep_pb = rdp_to_dp(s_rep_pilot_b, DENSE_RDP_ORDERS, DEFAULT_DP_DELTA)
        self.assertAlmostEqual(s_add_pilot_b, 0.588679, places=5)
        self.assertAlmostEqual(eps_add_pb, 5.1947, places=3)
        self.assertAlmostEqual(alpha_add_pb, 5.1, places=4)
        self.assertAlmostEqual(s_rep_pilot_b, 2.154324, places=5)
        self.assertAlmostEqual(eps_rep_pb, 11.2236, places=3)
        self.assertAlmostEqual(alpha_rep_pb, 3.2, places=4)

        # 5-replication check (M=3, T=50 add_remove at eps=1,2,4,8)
        for eps_run, exp_5rep in [(1.0, 2.4209), (2.0, 4.9493), (4.0, 10.2823), (8.0, 21.7857)]:
            c = DPMechanismConfig(target_epsilon=eps_run, num_trees=50, max_authorized_attempts=3).calibrate()
            eps5, _ = rdp_to_dp(15 * c["rho_attempt_add_remove"], DENSE_RDP_ORDERS, DEFAULT_DP_DELTA)
            self.assertAlmostEqual(eps5, exp_5rep, places=3)

    def test_03_t_dp_03_iterative_ulp_guard_and_step_limit_fail_closed(self) -> None:
        sol_4_8 = solve_effective_noise_multiplier(8.0, DEFAULT_DP_DELTA, 4, num_trees_verify=50)
        self.assertGreater(sol_4_8["ulp_rounding_steps"], 0)
        self.assertLessEqual(sol_4_8["certified_epsilon"], 8.0)

        with self.assertRaises(RuntimeError) as ctx:
            solve_effective_noise_multiplier(8.0, DEFAULT_DP_DELTA, 4, max_rounding_steps=0)
        self.assertIn("ERR_DP_CALIBRATION_FAILED", str(ctx.exception))

    # ------------------------------------------------------------------
    # T-DP-04 .. T-DP-08: Mechanism A Clipping, Box-Muller, Empty Shard, Wire
    # ------------------------------------------------------------------
    def test_04_t_dp_04_pre_bincount_clipping_and_empirical_l2_sensitivity(self) -> None:
        # Compare noiseless sums (reproducible huge sigma subtracted or verify clip directly on two datasets differing by 1 extreme record)
        X_base, y_base = self.syn_clients["client_1"]
        X_base = X_base.iloc[:200].copy()
        y_base = y_base[:200].copy()

        # Construct extreme outlier record yielding |g_i| > C_g (10.99 > 8.0)
        X_plus = pd.concat([X_base, X_base.iloc[[1]]], ignore_index=True)
        y_plus = np.append(y_base, 1.0)

        # Run deterministic seed=9999 with huge noise scale only to extract noise, OR verify via patching sample_dp_gaussian_vector=zeros ONLY for empirical noiseless sensitivity audit
        T = int(self.topo_50["num_trees"])
        L = int(self.topo_50["total_leaves"])
        trainer = NPALocalLeafTrainer(
            NPALocalTrainerConfig(
                dp_enabled=True,
                privacy_adjacency="add_remove",
                max_grad_clip=DEFAULT_DP_CLIP_GRAD,
                max_hess_clip=DEFAULT_DP_CLIP_HESS,
                dp_mechanism=DEFAULT_DP_MECHANISM,
                dp_sigma_grad=100.0,
                dp_sigma_hess=100.0,
            )
        )
        with patch("npa_fl.client.local_trainer.sample_dp_gaussian_vector", return_value=np.zeros(L, dtype=np.float64)):
            s0 = trainer.compute_sufficient_statistics(self.booster_50, X_base, y_base, client_id="client_1")
            s1 = trainer.compute_sufficient_statistics(self.booster_50, X_plus, y_plus, client_id="client_1")
            # Also replacement inside same shard (swap last row from y=1 extremum to y=0 row)
            X_rep = X_plus.copy()
            X_rep.iloc[-1] = X_base.iloc[0]
            y_rep = y_plus.copy()
            y_rep[-1] = 0.0
            s_rep = trainer.compute_sufficient_statistics(self.booster_50, X_rep, y_rep, client_id="client_1")

        diff_g_add = np.linalg.norm(s1.grad_sums - s0.grad_sums)
        diff_h_add = np.linalg.norm(s1.hess_sums - s0.hess_sums)
        self.assertLessEqual(diff_g_add, math.sqrt(T) * DEFAULT_DP_CLIP_GRAD + 1e-9)
        self.assertLessEqual(diff_h_add, math.sqrt(T) * DEFAULT_DP_CLIP_HESS + 1e-9)

        diff_g_rep = np.linalg.norm(s1.grad_sums - s_rep.grad_sums)
        diff_h_rep = np.linalg.norm(s1.hess_sums - s_rep.hess_sums)
        self.assertLessEqual(diff_g_rep, 2.0 * math.sqrt(T) * DEFAULT_DP_CLIP_GRAD + 1e-9)
        self.assertLessEqual(diff_h_rep, math.sqrt(2.0 * T) * DEFAULT_DP_CLIP_HESS + 1e-9)

    def test_05_t_dp_05_box_muller_csprng_endpoints_and_separate_draws(self) -> None:
        # Exact endpoint checks: (1<<53)-1 << 11 gives U1 = 1.0 -> Z = 0.0; 0 gives U1 = 2^-53
        pairs = np.array(
            [
                [((1 << 53) - 1) << 11, 0],  # U1 == 1.0 -> Z == 0.0
                [0, 0],                        # U1 == 2^-53, U2 == 0 -> Z = sqrt(106 * ln 2)
            ],
            dtype=np.uint64,
        )
        out = box_muller_from_uint64_pairs(pairs, scale=10.0)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertEqual(float(out[0]), 0.0)
        self.assertAlmostEqual(float(out[1]), 10.0 * math.sqrt(106.0 * math.log(2.0)), places=10)

        # Short-read / CSPRNG failure fail-closed check
        with patch("npa_fl.client.local_trainer.os.urandom", return_value=b"\x00" * 5):
            with self.assertRaises(RuntimeError) as ctx:
                sample_dp_gaussian_vector(4, 1.0, rng_mode="csprng_os")
            self.assertIn("ERR_DP_CSPRNG_FAILURE", str(ctx.exception))

        # Two separate os.urandom(16*L) calls per compute_sufficient_statistics invocation
        L = int(self.topo_50["total_leaves"])
        trainer = NPALocalLeafTrainer(
            NPALocalTrainerConfig(
                dp_enabled=True,
                privacy_adjacency="add_remove",
                max_grad_clip=8.0,
                max_hess_clip=DEFAULT_DP_CLIP_HESS,
                dp_mechanism=DEFAULT_DP_MECHANISM,
                dp_sigma_grad=20.0,
                dp_sigma_hess=15.0,
                dp_rng_mode="csprng_os",
            )
        )
        X_s, y_s = self.syn_clients["client_1"]
        real_urandom = os.urandom
        urandom_lengths = []

        def recording_urandom(n: int) -> bytes:
            urandom_lengths.append(int(n))
            return real_urandom(n)

        with patch("npa_fl.client.local_trainer.os.urandom", side_effect=recording_urandom):
            stats = trainer.compute_sufficient_statistics(
                self.booster_50, X_s.iloc[:100], y_s[:100], client_id="client_1"
            )
        self.assertEqual(urandom_lengths, [16 * L, 16 * L])
        self.assertIsNone(stats.occupancy)
        self.assertIsNone(stats.num_samples)

        # Large-vector distribution & zero correlation sanity check
        g_big = sample_dp_gaussian_vector(8000, 5.0, rng_mode="csprng_os")
        h_big = sample_dp_gaussian_vector(8000, 5.0, rng_mode="csprng_os")
        self.assertLess(abs(float(np.mean(g_big))), 0.25)
        self.assertAlmostEqual(float(np.std(g_big)), 5.0, delta=0.25)
        self.assertLess(abs(float(np.corrcoef(g_big, h_big)[0, 1])), 0.05)

    def test_06_t_dp_06_empty_shard_must_inject_full_gaussian_noise(self) -> None:
        X_empty = pd.DataFrame(columns=list(NPA_35_FEATURES)).astype(np.float64)
        y_empty = np.array([], dtype=np.float64)
        trainer = NPALocalLeafTrainer(
            NPALocalTrainerConfig(
                dp_enabled=True,
                privacy_adjacency="add_remove",
                max_grad_clip=8.0,
                max_hess_clip=DEFAULT_DP_CLIP_HESS,
                dp_mechanism=DEFAULT_DP_MECHANISM,
                dp_sigma_grad=50.0,
                dp_sigma_hess=40.0,
                dp_rng_mode="csprng_os",
            )
        )
        st = trainer.compute_sufficient_statistics(self.booster_50, X_empty, y_empty, client_id="client_1")
        self.assertGreater(float(np.linalg.norm(st.grad_sums)), 1.0)
        self.assertGreater(float(np.linalg.norm(st.hess_sums)), 1.0)
        self.assertIsNone(st.occupancy)
        self.assertIsNone(st.num_samples)
        wire_dict = st.to_payload_dict(include_occupancy=True)
        self.assertNotIn("occupancy", wire_dict)
        self.assertNotIn("num_samples", wire_dict)

    def test_07_t_dp_07_dp_noisy_aggregation_hess_floor_and_optimizer_profile(self) -> None:
        # Exact mode rejects negative Hessian; dp_noisy permits finite negative noised Hessian
        g = np.array([10.0, -5.0, 2.0], dtype=np.float64)
        h_neg = np.array([-30.0, 10.0, 50.0], dtype=np.float64)
        ok_exact, _ = validate_leaf_statistics_contract(None, g, h_neg, validation_mode="exact")
        self.assertFalse(ok_exact)
        ok_dp, errs_dp = validate_leaf_statistics_contract(None, g, h_neg, validation_mode="dp_noisy")
        self.assertTrue(ok_dp, errs_dp)

        # Single-step hess_floor clamping BEFORE single l2_reg=100.0 addition
        _, _, dv = aggregate_leaf_sufficient_statistics(
            [g], [h_neg], l2_reg=100.0, step_size=0.35 / 50.0, validation_mode="dp_noisy", hess_floor=25.0
        )
        # Index 0: H=-30 clamped to 25 -> denom = 125; Index 1: H=10 clamped to 25 -> denom = 125; Index 2: H=50 > 25 -> denom = 150
        self.assertAlmostEqual(float(dv[0]), -(0.35 / 50.0) * 10.0 / 125.0, places=12)
        self.assertAlmostEqual(float(dv[1]), -(0.35 / 50.0) * (-5.0) / 125.0, places=12)
        self.assertAlmostEqual(float(dv[2]), -(0.35 / 50.0) * 2.0 / 150.0, places=12)

        # Verify NPAServerConfig(dp_enabled=True) and make_dp_candidate_step_config resolve DP optimizer defaults
        srv_cfg = self._base_dp_cfg()
        self.assertEqual(srv_cfg.dp_hess_floor, DEFAULT_DP_HESS_FLOOR)
        self.assertEqual(srv_cfg.l2_reg, DEFAULT_DP_L2_REG)
        self.assertEqual(srv_cfg.base_eta, DEFAULT_DP_BASE_ETA)
        self.assertEqual(srv_cfg.max_abs_leaf_delta_cap, DEFAULT_DP_MAX_ABS_LEAF_DELTA)
        self.assertEqual(srv_cfg.validation_mode, "dp_noisy")
        self.assertFalse(bool(srv_cfg.include_occupancy))

        cand_dp = make_dp_candidate_step_config()
        self.assertEqual(cand_dp.hess_floor, DEFAULT_DP_HESS_FLOOR)
        self.assertEqual(cand_dp.l2_reg, DEFAULT_DP_L2_REG)
        self.assertEqual(cand_dp.base_eta, DEFAULT_DP_BASE_ETA)
        self.assertEqual(cand_dp.max_abs_leaf_delta_cap, DEFAULT_DP_MAX_ABS_LEAF_DELTA)
        self.assertTrue(cand_dp.dp_enabled)

        # Test bare NPALocalTrainerConfig(dp_enabled=True) STILL fails closed (C2.2 guard preserved)
        with self.assertRaises(ValueError):
            NPALocalTrainerConfig(dp_enabled=True).validate()

    def test_08_t_dp_08_wire_protocol_empty_metrics_and_seed_smuggling_rejection(self) -> None:
        cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
        # Server encode with csprng_os + seed in dp_config must fail closed
        with self.assertRaises(ValueError):
            encode_server_train_message_content(
                self.booster_50,
                round_id=1,
                expected_client_id="client_1",
                include_occupancy=False,
                dp_enabled=True,
                transport_privacy_mode="privacy_minimal",
                dp_config={"dp_rng_mode": "csprng_os", "dp_reproducible_research_seed": 123},
            )

        # Legitimate server encode & tampered seed injection before decode
        rec = encode_server_train_message_content(
            self.booster_50,
            round_id=1,
            expected_client_id="client_1",
            include_occupancy=False,
            dp_enabled=True,
            transport_privacy_mode="privacy_minimal",
            dp_config={
                "dp_mechanism": DEFAULT_DP_MECHANISM,
                "dp_privacy_adjacency": "add_remove",
                "dp_target_epsilon": 4.0,
                "dp_delta": 1e-5,
                "dp_max_authorized_attempts": 3,
                "dp_rng_mode": "csprng_os",
                "dp_sigma_grad": cal["sigma_grad"],
                "dp_sigma_hess": cal["sigma_hess"],
            },
        )
        _, decoded = decode_server_train_message_content(rec)
        self.assertTrue(decoded["dp_enabled"])
        self.assertNotIn("dp_reproducible_research_seed", decoded["dp_config"])

        tampered = RecordDict({"arrays": rec["arrays"], "config": ConfigRecord({**dict(rec["config"]), "seed": 42})})
        with self.assertRaises(ValueError):
            decode_server_train_message_content(tampered)

        # Verify client DP reply MetricRecord is strictly empty and seed in dp_metadata is rejected
        trainer = NPALocalLeafTrainer(
            NPALocalTrainerConfig(
                dp_enabled=True,
                privacy_adjacency="add_remove",
                max_grad_clip=8.0,
                max_hess_clip=DEFAULT_DP_CLIP_HESS,
                dp_mechanism=DEFAULT_DP_MECHANISM,
                dp_sigma_grad=cal["sigma_grad"],
                dp_sigma_hess=cal["sigma_hess"],
            )
        )
        X_s, y_s = self.syn_clients["client_1"]
        st = trainer.compute_sufficient_statistics(self.booster_50, X_s.iloc[:50], y_s[:50], client_id="client_1", round_id=1)
        rep = encode_client_train_reply_content(st, include_occupancy=False, attempt_id=1, attempt_token="tok1")
        self.assertEqual(len(rep["metrics"]), 0)
        self.assertEqual(sorted(rep["arrays"].keys()), ["grad_sums", "hess_sums"])

        bad_st = copy.deepcopy(st)
        bad_st.dp_metadata["dp_research_seed"] = 99
        with self.assertRaises(ValueError):
            encode_client_train_reply_content(bad_st, include_occupancy=False, attempt_id=1, attempt_token="tok2")

    # ------------------------------------------------------------------
    # T-DP-09 .. T-DP-16: Durable Two-Tier Privacy Release Ledger
    # ------------------------------------------------------------------
    def _make_ledger(self, tmp_dir: str, *, fp: str = "fp_synth_1", run_id: str = "run_01", **kw) -> NPAClientPrivacyLedger:
        contract = {
            "mechanism": DEFAULT_DP_MECHANISM,
            "accountant": "rdp_dense_grid_257",
            "privacy_adjacency": "add_remove",
            "target_epsilon": 4.0,
            "delta": 1e-5,
            "num_trees": 50,
            "clip_grad": 8.0,
            "clip_hess": DEFAULT_DP_CLIP_HESS,
            "grad_rdp_share": 0.85,
            "max_authorized_attempts": 3,
            "rng_mode": "csprng_os",
            "hess_floor": 25.0,
            "l2_reg_dp": 100.0,
            "base_eta_dp": 0.35,
            "max_abs_leaf_delta_dp": 0.025,
        }
        contract.update(kw.pop("contract_overrides", {}))
        mode = kw.get("campaign_mode", "capped_campaign")
        if (
            mode == "capped_campaign"
            and "campaign_epsilon_add_remove_cap" not in kw
            and "campaign_epsilon_replacement_cap" not in kw
        ):
            adj = normalize_dp_privacy_adjacency(contract["privacy_adjacency"])
            if adj == "add_remove":
                kw["campaign_epsilon_add_remove_cap"] = 10.0
            else:
                kw["campaign_epsilon_replacement_cap"] = 10.0
        return NPAClientPrivacyLedger(
            client_id="client_1",
            protected_cohort_id=kw.pop("protected_cohort_id", SYNTHETIC_NPA_COHORT_ID),
            run_id=run_id,
            dataset_fingerprint=fp,
            campaign_ledger_dir=Path(tmp_dir) / "campaign",
            run_ledger_dir=Path(tmp_dir) / f"runs_{run_id}",
            contract=contract,
            **kw,
        )

    def test_09_to_16_durable_dual_ledger_locking_crash_tamper_lineage_and_caps(self) -> None:
        cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
        rho_add = float(cal["rho_attempt_add_remove"])
        rho_rep = float(cal["rho_attempt_intra_replacement"])

        tmp = tempfile.mkdtemp(prefix="npa_c24b1_ledger_")
        try:
            # T-DP-09: Layer B path naming & hash chaining
            ledger = self._make_ledger(tmp)
            self.assertEqual(ledger.layer_b_path.name, f"cohort_{SYNTHETIC_NPA_COHORT_ID}_client_1_dp_ledger.json")

            # T-DP-11: Crash AFTER Phase 1 Layer B commit BEFORE Phase 2 Layer A update
            draw_calls = {"n": 0}

            def noisy_fn():
                draw_calls["n"] += 1
                return np.full(10, float(draw_calls["n"])), np.full(10, 2.0 * draw_calls["n"])

            with self.assertRaises(RuntimeError):
                ledger.execute_durable_release(
                    round_id=1,
                    attempt_id=1,
                    attempt_token="tok_r1_a1",
                    num_trees=50,
                    total_leaves=10,
                    sigma_grad=cal["sigma_grad"],
                    sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add,
                    rho_intra_replacement=rho_rep,
                    compute_noisy_fn=noisy_fn,
                    simulate_crash_after_phase1=True,
                )
            b_mid, a_mid = ledger.read_states()
            self.assertEqual(b_mid["total_disclosed_attempts"], 1)
            self.assertEqual(b_mid["release_journal"][0]["run_sync_state"], "PENDING_RUN_SYNC")
            self.assertEqual(a_mid["attempts_spent"], 0)

            # Recovery with identical tx returns exact cached arrays WITHOUT redrawing or double charging
            rec = ledger.execute_durable_release(
                round_id=1,
                attempt_id=1,
                attempt_token="tok_r1_a1",
                num_trees=50,
                total_leaves=10,
                sigma_grad=cal["sigma_grad"],
                sigma_hess=cal["sigma_hess"],
                rho_add_remove=rho_add,
                rho_intra_replacement=rho_rep,
                compute_noisy_fn=noisy_fn,
            )
            self.assertTrue(rec["recovered_from_pending_sync"])
            self.assertEqual(draw_calls["n"], 1)
            self.assertEqual(rec["attempts_spent"], 1)
            self.assertEqual(rec["total_disclosed_attempts"], 1)
            b_after, a_after = ledger.read_states()
            self.assertEqual(b_after["release_journal"][0]["run_sync_state"], "SYNCED")

            # T-DP-12 (F-C24B1-03): Crash-safe idempotent replay BEFORE supersession + block AFTER supersession / forgery
            idem = ledger.execute_durable_release(
                round_id=1,
                attempt_id=1,
                attempt_token="tok_r1_a1",
                num_trees=50,
                total_leaves=10,
                sigma_grad=cal["sigma_grad"],
                sigma_hess=cal["sigma_hess"],
                rho_add_remove=rho_add,
                rho_intra_replacement=rho_rep,
                compute_noisy_fn=noisy_fn,
            )
            self.assertTrue(idem["idempotent_cache_replay"])
            self.assertEqual(draw_calls["n"], 1)
            self.assertEqual(idem["attempts_spent"], 1)
            self.assertTrue(np.array_equal(idem["grad_sums"], rec["grad_sums"]))

            # Forged token or altered parameter on (1, 1) must be blocked
            with self.assertRaises(DPLedgerError) as r_ctx:
                ledger.execute_durable_release(
                    round_id=1,
                    attempt_id=1,
                    attempt_token="tok_forged",
                    num_trees=50,
                    total_leaves=10,
                    sigma_grad=cal["sigma_grad"],
                    sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add,
                    rho_intra_replacement=rho_rep,
                    compute_noisy_fn=noisy_fn,
                )
            self.assertEqual(r_ctx.exception.code, "ERR_DP_REPLAY_BLOCKED")

            # Advance to (1, 2) -> (1, 1) is now superseded -> replay blocked!
            sup = ledger.execute_durable_release(
                round_id=1,
                attempt_id=2,
                attempt_token="tok_r1_a2",
                num_trees=50,
                total_leaves=10,
                sigma_grad=cal["sigma_grad"],
                sigma_hess=cal["sigma_hess"],
                rho_add_remove=rho_add,
                rho_intra_replacement=rho_rep,
                compute_noisy_fn=noisy_fn,
            )
            self.assertEqual(sup["total_disclosed_attempts"], 2)
            with self.assertRaises(DPLedgerError) as sup_ctx:
                ledger.execute_durable_release(
                    round_id=1,
                    attempt_id=1,
                    attempt_token="tok_r1_a1",
                    num_trees=50,
                    total_leaves=10,
                    sigma_grad=cal["sigma_grad"],
                    sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add,
                    rho_intra_replacement=rho_rep,
                    compute_noisy_fn=noisy_fn,
                )
            self.assertEqual(sup_ctx.exception.code, "ERR_DP_REPLAY_BLOCKED")

            # T-DP-14: Immutable contract mutation mid-run rejected
            bad_contract_ledger = self._make_ledger(tmp, contract_overrides={"target_epsilon": 8.0})
            with self.assertRaises(DPLedgerError) as c_ctx:
                bad_contract_ledger.reconcile_on_startup()
            self.assertEqual(c_ctx.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            # T-DP-15: Dataset fingerprint mismatch fails closed unless allow_cohort_lineage_continuation=True
            fp_mismatch = self._make_ledger(tmp, fp="fp_different", run_id="run_02")
            with self.assertRaises(DPLedgerError) as f_ctx:
                fp_mismatch.reconcile_on_startup()
            self.assertEqual(f_ctx.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            fp_cont = self._make_ledger(tmp, fp="fp_different", run_id="run_02", allow_cohort_lineage_continuation=True)
            cont_info = fp_cont.reconcile_on_startup()
            self.assertEqual(cont_info["total_disclosed_attempts"], 2)
            b_lin, _ = fp_cont.read_states()
            self.assertEqual(len(b_lin["dataset_lineage"]), 2)

            # T-DP-16: Campaign cap exhaustion BEFORE noise draw
            eps_one, _ = rdp_to_dp(rho_add, DENSE_RDP_ORDERS, DEFAULT_DP_DELTA)
            capped_ledger = self._make_ledger(
                tmp,
                fp="fp_different",
                run_id="run_03",
                allow_cohort_lineage_continuation=True,
                campaign_mode="capped_campaign",
                campaign_epsilon_add_remove_cap=eps_one * 1.1,
            )
            before_draws = draw_calls["n"]
            with self.assertRaises(DPLedgerError) as cap_ctx:
                capped_ledger.execute_durable_release(
                    round_id=1,
                    attempt_id=1,
                    attempt_token="tok_cap",
                    num_trees=50,
                    total_leaves=10,
                    sigma_grad=cal["sigma_grad"],
                    sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add,
                    rho_intra_replacement=rho_rep,
                    compute_noisy_fn=noisy_fn,
                )
            self.assertEqual(cap_ctx.exception.code, "ERR_DP_BUDGET_EXHAUSTED")
            self.assertEqual(draw_calls["n"], before_draws)

            # T-DP-10: OS lock contention raises ERR_DP_LOCK_TIMEOUT deterministically
            fast_timeout_ledger = self._make_ledger(
                tmp, fp="fp_different", run_id="run_04", allow_cohort_lineage_continuation=True, lock_timeout_sec=0.05
            )
            hold_entered = threading.Event()
            release_hold = threading.Event()

            def holder():
                with fast_timeout_ledger._locked_both():
                    hold_entered.set()
                    release_hold.wait(timeout=2.0)

            th = threading.Thread(target=holder, daemon=True)
            th.start()
            self.assertTrue(hold_entered.wait(timeout=1.0))
            with self.assertRaises(DPLedgerError) as lck_ctx:
                fast_timeout_ledger.reconcile_on_startup()
            self.assertEqual(lck_ctx.exception.code, "ERR_DP_LOCK_TIMEOUT")
            release_hold.set()
            th.join(timeout=1.0)

            # T-DP-13: Hash tamper detection in Layer B fails closed with ERR_DP_LEDGER_CORRUPTED
            tamper_obj = json.loads(ledger.layer_b_path.read_text(encoding="utf-8"))
            tamper_obj["release_journal"][0]["rho_add_remove"] = 0.00001
            ledger.layer_b_path.write_text(json.dumps(tamper_obj), encoding="utf-8")
            with self.assertRaises(DPLedgerError) as tamp_ctx:
                ledger.reconcile_on_startup()
            self.assertEqual(tamp_ctx.exception.code, "ERR_DP_LEDGER_CORRUPTED")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # T-DP-17 .. T-DP-22: Server Accountant, Sanitized Errors, Guards
    # ------------------------------------------------------------------
    def test_17_to_22_server_accountant_error_sanitization_and_protected_guards(self) -> None:
        # T-DP-19 & T-DP-20: Static sanitized ClientApp errors & sigma mismatch
        store = BankLocalDatasetStore(
            data_dir=self.syn_models_dir,
            enforce_ownership_counts=False,
            client_data_overrides=self.syn_clients,
        )
        tmp_err = tempfile.mkdtemp(prefix="npa_c24b1_clierr_")
        prev_tid = (
            getattr(TaskIdentity, "_task_id", None),
            getattr(TaskIdentity, "_run_id", None),
            getattr(TaskIdentity, "_node_id", None),
        )
        TaskIdentity.task_id = 1
        TaskIdentity.run_id = 1
        TaskIdentity.node_id = 0
        try:
            app = create_npa_client_app(
                data_store=store,
                dp_runtime_cfg={
                    "protected_cohort_id": SYNTHETIC_NPA_COHORT_ID,
                    "campaign_ledger_dir": str(Path(tmp_err) / "camp"),
                    "run_ledger_dir": str(Path(tmp_err) / "run"),
                    "run_id": "err_test",
                },
            )
            cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
            ctx = Context(
                run_id=1,
                node_id=1,
                node_config=UserConfig({"client_id": "client_1"}),
                state=RecordDict(),
                run_config=UserConfig(),
            )
            bad_msg_content = encode_server_train_message_content(
                self.booster_50,
                round_id=1,
                expected_client_id="client_1",
                include_occupancy=False,
                dp_enabled=True,
                transport_privacy_mode="privacy_minimal",
                dp_config={
                    "dp_mechanism": DEFAULT_DP_MECHANISM,
                    "dp_privacy_adjacency": "add_remove",
                    "dp_target_epsilon": 4.0,
                    "dp_delta": 1e-5,
                    "dp_max_authorized_attempts": 3,
                    "dp_rng_mode": "csprng_os",
                    "dp_sigma_grad": cal["sigma_grad"] * 0.5,  # Tampered server sigma!
                    "dp_sigma_hess": cal["sigma_hess"],
                },
            )
            reply = app(Message(content=bad_msg_content, dst_node_id=1, message_type=MessageType.TRAIN), ctx)
            self.assertTrue(reply.has_error())
            self.assertEqual(reply.error.reason, "ERR_DP_CONTRACT_MISMATCH")
            self.assertIn(reply.error.reason, STATIC_DP_ERROR_CODES)

            # Unhandled secret-containing exception gets sanitized to ERR_DP_TRAIN_EXCEPTION
            def leaky_fault(cid, rid, msg, c, content):
                raise RuntimeError("SECRET_LOCAL_COUNT=500 path=/private/client_1")

            app_leaky = create_npa_client_app(
                data_store=store,
                fault_injector=leaky_fault,
                dp_runtime_cfg={
                    "protected_cohort_id": SYNTHETIC_NPA_COHORT_ID,
                    "campaign_ledger_dir": str(Path(tmp_err) / "camp"),
                    "run_ledger_dir": str(Path(tmp_err) / "run"),
                    "run_id": "err_test2",
                    "campaign_mode": "capped_campaign",
                    "campaign_epsilon_add_remove_cap": 10.0,
                },
            )
            good_msg = encode_server_train_message_content(
                self.booster_50,
                round_id=1,
                expected_client_id="client_1",
                include_occupancy=False,
                dp_enabled=True,
                transport_privacy_mode="privacy_minimal",
                dp_config={
                    "dp_mechanism": DEFAULT_DP_MECHANISM,
                    "dp_privacy_adjacency": "add_remove",
                    "dp_target_epsilon": 4.0,
                    "dp_delta": 1e-5,
                    "dp_max_authorized_attempts": 3,
                    "dp_rng_mode": "csprng_os",
                    "dp_sigma_grad": cal["sigma_grad"],
                    "dp_sigma_hess": cal["sigma_hess"],
                },
            )
            rep_leaky = app_leaky(Message(content=good_msg, dst_node_id=1, message_type=MessageType.TRAIN), ctx)
            self.assertTrue(rep_leaky.has_error())
            self.assertEqual(rep_leaky.error.reason, "ERR_DP_TRAIN_EXCEPTION")
            self.assertNotIn("SECRET_LOCAL_COUNT", rep_leaky.error.reason)

            # T-DP-21: Protected-Cohort Guard blocks BOTH non-private and C2.4B-1 DP on protected pool
            mock_prot_store = BankLocalDatasetStore(
                data_dir=C2_1_RESULTS_DIR,
                enforce_ownership_counts=False,
                client_data_overrides={"client_1": self.syn_clients["client_1"]},
                protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                allow_protected_pool_dp=False,
            )
            with self.assertRaises(DPLedgerError) as dp_blk:
                handle_client_train_message(
                    Message(content=good_msg, dst_node_id=1, message_type=MessageType.TRAIN),
                    ctx,
                    mock_prot_store,
                    dp_runtime_cfg={"protected_cohort_id": PROTECTED_NPA_COHORT_ID},
                )
            self.assertEqual(dp_blk.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            nonpriv_msg = encode_server_train_message_content(
                self.booster_50, round_id=1, expected_client_id="client_1", include_occupancy=True, dp_enabled=False
            )
            with self.assertRaises(DPLedgerError) as np_blk:
                handle_client_train_message(
                    Message(content=nonpriv_msg, dst_node_id=1, message_type=MessageType.TRAIN),
                    ctx,
                    mock_prot_store,
                    dp_runtime_cfg={"protected_cohort_id": PROTECTED_NPA_COHORT_ID},
                )
            self.assertEqual(np_blk.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

            # Seeded RNG permanently forbidden on protected pool even if allow_protected_pool_dp=True
            seeded_msg = encode_server_train_message_content(
                self.booster_50,
                round_id=1,
                expected_client_id="client_1",
                include_occupancy=False,
                dp_enabled=True,
                transport_privacy_mode="privacy_minimal",
                dp_config={
                    "dp_mechanism": DEFAULT_DP_MECHANISM,
                    "dp_privacy_adjacency": "add_remove",
                    "dp_target_epsilon": 4.0,
                    "dp_delta": 1e-5,
                    "dp_max_authorized_attempts": 3,
                    "dp_rng_mode": "reproducible_research_seed",
                    "dp_reproducible_research_seed": 7,
                    "dp_sigma_grad": cal["sigma_grad"],
                    "dp_sigma_hess": cal["sigma_hess"],
                },
            )
            with self.assertRaises(DPLedgerError) as seed_blk:
                handle_client_train_message(
                    Message(content=seeded_msg, dst_node_id=1, message_type=MessageType.TRAIN),
                    ctx,
                    mock_prot_store,
                    dp_runtime_cfg={"protected_cohort_id": PROTECTED_NPA_COHORT_ID, "allow_protected_pool_dp": True},
                )
            self.assertEqual(seed_blk.exception.code, "ERR_DP_CONTRACT_MISMATCH")
        finally:
            TaskIdentity.task_id, TaskIdentity.run_id, TaskIdentity.node_id = prev_tid
            shutil.rmtree(tmp_err, ignore_errors=True)

        # T-DP-17 & T-DP-18: Checkpoint abandoned reservation reconciliation charges DP accountant
        tmp_ckpt = tempfile.mkdtemp(prefix="npa_c24b1_aband_")
        try:
            ckpt_mgr = NPACheckpointManager(tmp_ckpt)
            ckpt_mgr.save_accepted_checkpoint(
                self.booster_50,
                round_id=0,
                parent_model_version=compute_model_version(self.booster_50),
                optimizer_config={"dp_enabled": True},
                validation_metrics={"weighted_log_loss_mean": 0.5},
                acceptance_reason="init",
            )
            # Simulate server crash right after reserve_round_attempt
            ckpt_mgr.reserve_round_attempt(
                round_id=1,
                incoming_model_version=compute_model_version(self.booster_50),
                expected_client_ids=("client_1", "client_2", "client_3"),
                client_token_digests={"client_1": "a", "client_2": "b", "client_3": "c"},
                optimizer_config={"dp_enabled": True},
            )
            # Recovery strategy with M=2 MUST see 1 abandoned attempt already spent!
            strat = NPASufficientStatsStrategy(
                config=self._base_dp_cfg(dp_max_authorized_attempts=2, num_rounds=2),
                initial_booster=self.booster_50,
                X_val=self.syn_X_val,
                y_val=self.syn_y_val,
                node_to_client_id={1: "client_1", 2: "client_2", 3: "client_3"},
                checkpoint_manager=ckpt_mgr,
            )
            self.assertEqual(strat.dp_accountant.attempts_spent, 1)
            ok, _, _ = strat.dp_accountant.can_authorize_attempt()
            self.assertTrue(ok)
            strat.dp_accountant.record_attempt(1, 2, "ACCEPTED", ("client_1", "client_2", "client_3"))
            ok2, reason2, _ = strat.dp_accountant.can_authorize_attempt()
            self.assertFalse(ok2)
            self.assertIn("ERR_DP_BUDGET_EXHAUSTED", reason2)
        finally:
            shutil.rmtree(tmp_ckpt, ignore_errors=True)

    # ------------------------------------------------------------------
    # T-DP-23 .. T-DP-26: End-to-End Synthetic Three-Bank Flower DP Pilot
    # ------------------------------------------------------------------
    def test_23_to_26_synthetic_pilot_a_seeded_repro_crash_and_multi_run(self) -> None:
        # T-DP-23: CSPRNG 3-bank 3-round DP Flower simulation on synthetic partitions
        tmp_csprng = tempfile.mkdtemp(prefix="npa_c24b1_pilot_csprng_")
        try:
            res = run_npa_flower_simulation(
                server_config=self._base_dp_cfg(num_rounds=3, dp_target_epsilon=4.0, dp_max_authorized_attempts=3),
                checkpoint_dir=tmp_csprng,
                models_dir=self.syn_models_dir,
                client_data_overrides=self.syn_clients,
                val_data_override=(self.syn_X_val, self.syn_y_val),
                enforce_ownership_counts=False,
            )
            self.assertIn("APPLICANT-LEVEL DP", res["notice"])
            self.assertEqual(res["dp_accounting"]["attempts_spent"], 3)
            self.assertLessEqual(res["dp_accounting"]["cumulative_epsilon_add_remove"], 4.0)
            self.assertEqual(len(res["rounds"]), 3)
            for r in res["rounds"]:
                self.assertEqual(r["transport_privacy_mode"], "privacy_minimal")
                self.assertTrue(r["privacy_minimal"])

            # T-DP-22: Check persisted checkpoint notice reflects DP
            meta_r1 = json.loads((Path(tmp_csprng) / "round_01_accepted" / "checkpoint_meta.json").read_text())
            self.assertIn("APPLICANT-LEVEL DP", meta_r1["notice"])

            # Check durable client Layer B ledgers exist for all 3 synthetic clients
            for cid in ("client_1", "client_2", "client_3"):
                lb = Path(tmp_csprng) / "dp_campaign_ledgers" / f"cohort_{SYNTHETIC_NPA_COHORT_ID}_{cid}_dp_ledger.json"
                self.assertTrue(lb.exists())
                lb_data = json.loads(lb.read_text(encoding="utf-8"))
                self.assertEqual(lb_data["total_disclosed_attempts"], 3)
        finally:
            shutil.rmtree(tmp_csprng, ignore_errors=True)

        # T-DP-24: Research-seeded reproducibility (same seed -> identical; diff seed -> differs)
        tmp_s1 = tempfile.mkdtemp(prefix="npa_c24b1_seed1_")
        tmp_s2 = tempfile.mkdtemp(prefix="npa_c24b1_seed2_")
        tmp_s3 = tempfile.mkdtemp(prefix="npa_c24b1_seed3_")
        try:
            cfg_s42 = self._base_dp_cfg(
                num_rounds=2,
                dp_target_epsilon=4.0,
                dp_max_authorized_attempts=2,
                dp_rng_mode="reproducible_research_seed",
                dp_reproducible_research_seed=42,
            )
            cfg_s99 = self._base_dp_cfg(
                num_rounds=2,
                dp_target_epsilon=4.0,
                dp_max_authorized_attempts=2,
                dp_rng_mode="reproducible_research_seed",
                dp_reproducible_research_seed=99,
            )
            r1 = run_npa_flower_simulation(
                server_config=cfg_s42,
                checkpoint_dir=tmp_s1,
                models_dir=self.syn_models_dir,
                client_data_overrides=self.syn_clients,
                val_data_override=(self.syn_X_val, self.syn_y_val),
                enforce_ownership_counts=False,
            )
            r2 = run_npa_flower_simulation(
                server_config=cfg_s42,
                checkpoint_dir=tmp_s2,
                models_dir=self.syn_models_dir,
                client_data_overrides=self.syn_clients,
                val_data_override=(self.syn_X_val, self.syn_y_val),
                enforce_ownership_counts=False,
            )
            r3 = run_npa_flower_simulation(
                server_config=cfg_s99,
                checkpoint_dir=tmp_s3,
                models_dir=self.syn_models_dir,
                client_data_overrides=self.syn_clients,
                val_data_override=(self.syn_X_val, self.syn_y_val),
                enforce_ownership_counts=False,
            )
            self.assertEqual(r1["final_model_version"], r2["final_model_version"])
            self.assertNotEqual(r1["final_model_version"], r3["final_model_version"])
        finally:
            shutil.rmtree(tmp_s1, ignore_errors=True)
            shutil.rmtree(tmp_s2, ignore_errors=True)
            shutil.rmtree(tmp_s3, ignore_errors=True)

        # T-DP-25 & T-DP-26: Rejected/aborted round charges budget, pre-flight halts on budget exhaustion,
        # AND second run on shared campaign ledger accumulates multi-run privacy cost!
        tmp_multi = tempfile.mkdtemp(prefix="npa_c24b1_multi_")
        try:
            def drop_r2_att1(cid, rid, msg, ctx, content):
                if int(rid) == 2 and int(msg.content["config"]["attempt_id"]) == 1 and cid == "client_2":
                    raise RuntimeError("fault on R2 attempt 1")
                return None

            # M_max=3, num_rounds=4 (with R2 attempt 1 failing -> R1(1), R2a1(fail, 2), R2a2(ok, 3) -> HALT before R3!)
            res_retry = run_npa_flower_simulation(
                server_config=self._base_dp_cfg(
                    num_rounds=4,
                    dp_target_epsilon=2.0,
                    dp_max_authorized_attempts=3,
                    dp_run_id="pilot_run_1",
                    loss_increase_tolerance=1.0,
                ),
                checkpoint_dir=str(Path(tmp_multi) / "run1_ckpt"),
                models_dir=self.syn_models_dir,
                fault_injector=drop_r2_att1,
                client_data_overrides=self.syn_clients,
                val_data_override=(self.syn_X_val, self.syn_y_val),
                enforce_ownership_counts=False,
                client_dp_runtime_cfg={
                    "campaign_ledger_dir": str(Path(tmp_multi) / "shared_campaign"),
                    "run_ledger_dir": str(Path(tmp_multi) / "run1_ledgers"),
                    "run_id": "pilot_run_1",
                    "campaign_mode": "capped_campaign",
                    "campaign_epsilon_add_remove_cap": 2.0,
                },
            )
            self.assertEqual([r["status"] for r in res_retry["rounds"]], ["ACCEPTED", "FAILED_ABORTED", "ACCEPTED"])
            self.assertIn("ERR_DP_BUDGET_EXHAUSTED", str(res_retry["halted_reason"]))
            self.assertEqual(res_retry["dp_accounting"]["attempts_spent"], 3)
            self.assertLessEqual(res_retry["dp_accounting"]["cumulative_epsilon_add_remove"], 2.0)

            # Second independent run sharing Layer B campaign ledger accumulates multi-run composition
            res_run2 = run_npa_flower_simulation(
                server_config=self._base_dp_cfg(
                    num_rounds=2,
                    dp_target_epsilon=4.0,
                    dp_max_authorized_attempts=2,
                    dp_run_id="pilot_run_2",
                    loss_increase_tolerance=1.0,
                ),
                checkpoint_dir=str(Path(tmp_multi) / "run2_ckpt"),
                models_dir=self.syn_models_dir,
                client_data_overrides=self.syn_clients,
                val_data_override=(self.syn_X_val, self.syn_y_val),
                enforce_ownership_counts=False,
                client_dp_runtime_cfg={
                    "campaign_ledger_dir": str(Path(tmp_multi) / "shared_campaign"),
                    "run_ledger_dir": str(Path(tmp_multi) / "run2_ledgers"),
                    "run_id": "pilot_run_2",
                    "campaign_mode": "research_benchmark_cumulative",
                },
            )
            self.assertEqual(res_run2["dp_accounting"]["attempts_spent"], 2)
            # Verify client_1 Layer B now holds 3 (run1) + 2 (run2) = 5 total disclosed attempts
            lb1 = json.loads(
                (Path(tmp_multi) / "shared_campaign" / f"cohort_{SYNTHETIC_NPA_COHORT_ID}_client_1_dp_ledger.json").read_text()
            )
            self.assertEqual(lb1["total_disclosed_attempts"], 5)
            self.assertGreater(lb1["cum_epsilon_add_remove"], 2.0)
        finally:
            shutil.rmtree(tmp_multi, ignore_errors=True)

    # ------------------------------------------------------------------
    # F-C24B1-01 .. F-C24B1-08: C2.4B-1R Adversarial Verification Suite (§10B)
    # ------------------------------------------------------------------
    def test_27_fc24b1_01_protected_data_fail_closed_and_bypass_guards(self) -> None:
        from npa_fl.common.protocol import encode_server_train_message_content

        cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
        ctx = Context(
            run_id=9101,
            node_id=1,
            node_config=UserConfig({"client_id": "client_1"}),
            state=RecordDict(),
            run_config=UserConfig({}),
        )
        prev_tid = {}
        for _k in ("task_id", "run_id", "node_id"):
            try:
                prev_tid[_k] = getattr(TaskIdentity, _k)
            except Exception:
                prev_tid[_k] = None
        TaskIdentity.task_id = 1
        TaskIdentity.run_id = 9101
        TaskIdentity.node_id = 1
        tmp_prot = tempfile.mkdtemp(prefix="npa_fc24b1_01_")
        try:
            dp_msg = encode_server_train_message_content(
                self.booster_50,
                round_id=1,
                expected_client_id="client_1",
                include_occupancy=False,
                dp_enabled=True,
                transport_privacy_mode="privacy_minimal",
                dp_config={
                    "dp_mechanism": DEFAULT_DP_MECHANISM,
                    "dp_privacy_adjacency": "add_remove",
                    "dp_target_epsilon": 4.0,
                    "dp_delta": 1e-5,
                    "dp_max_authorized_attempts": 3,
                    "dp_rng_mode": "csprng_os",
                    "dp_sigma_grad": cal["sigma_grad"],
                    "dp_sigma_hess": cal["sigma_hess"],
                    "dp_m_eff": cal["m_eff"],
                },
            )
            nonpriv_msg = encode_server_train_message_content(
                self.booster_50, round_id=1, expected_client_id="client_1", include_occupancy=True, dp_enabled=False
            )

            # Create a dummy directory flagged as protected via split manifest without reading real protected data
            manifest_dir = Path(tmp_prot) / "masked_protected"
            manifest_dir.mkdir(parents=True, exist_ok=True)
            (manifest_dir / "c2_1_split_manifest.json").write_text("{}", encoding="utf-8")

            with patch("npa_fl.client.flower_client.joblib.load") as mock_jb_load:
                # 1. Direct BankLocalDatasetStore on real C2_1_RESULTS_DIR must block BEFORE joblib.load
                default_store = BankLocalDatasetStore(data_dir=C2_1_RESULTS_DIR, enforce_ownership_counts=True)
                with self.assertRaises(DPLedgerError) as exc1:
                    default_store.load_client_dataset("client_1")
                self.assertEqual(exc1.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

                # 2. Manifest-marked path treated as protected location BEFORE joblib.load
                man_store = BankLocalDatasetStore(data_dir=manifest_dir, enforce_ownership_counts=False)
                with self.assertRaises(DPLedgerError) as exc2:
                    man_store.load_client_dataset("client_1")
                self.assertEqual(exc2.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

                # 3. handle_client_train_message non-DP with omitted (None) or False allow_nonprivate_on_protected_pool fails closed
                for allow_val in (None, False):
                    rt_np = {
                        "protected_cohort_id": PROTECTED_NPA_COHORT_ID,
                        **({"allow_nonprivate_on_protected_pool": allow_val} if allow_val is not None else {}),
                    }
                    with self.assertRaises(DPLedgerError) as exc3:
                        handle_client_train_message(
                            Message(content=nonpriv_msg, dst_node_id=1, message_type=MessageType.TRAIN),
                            ctx,
                            default_store,
                            dp_runtime_cfg=rt_np,
                        )
                    self.assertEqual(exc3.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

                # 4. handle_client_train_message DP on protected path without allow_protected_pool_dp=True fails before load
                with self.assertRaises(DPLedgerError) as exc4:
                    handle_client_train_message(
                        Message(content=dp_msg, dst_node_id=1, message_type=MessageType.TRAIN),
                        ctx,
                        default_store,
                        dp_runtime_cfg={
                            "campaign_ledger_dir": str(Path(tmp_prot) / "camp"),
                            "run_ledger_dir": str(Path(tmp_prot) / "run"),
                        },
                    )
                self.assertEqual(exc4.exception.code, "ERR_DP_CONTRACT_MISMATCH")

                # 5. Cohort-ID spoofing & synthetic_mode disguise rejected before load
                spoof_store = BankLocalDatasetStore(
                    data_dir=C2_1_RESULTS_DIR,
                    protected_cohort_id=SYNTHETIC_NPA_COHORT_ID,
                    allow_nonprivate_on_protected_pool=True,
                )
                with self.assertRaises(DPLedgerError) as exc5:
                    spoof_store.load_client_dataset("client_1")
                self.assertEqual(exc5.exception.code, "ERR_DP_CONTRACT_MISMATCH")

                with self.assertRaises(DPLedgerError) as exc5b:
                    handle_client_train_message(
                        Message(content=dp_msg, dst_node_id=1, message_type=MessageType.TRAIN),
                        ctx,
                        default_store,
                        dp_runtime_cfg={
                            "protected_cohort_id": PROTECTED_NPA_COHORT_ID,
                            "synthetic_mode": True,
                            "allow_protected_pool_dp": True,
                            "campaign_ledger_dir": str(Path(tmp_prot) / "camp"),
                            "run_ledger_dir": str(Path(tmp_prot) / "run"),
                        },
                    )
                self.assertEqual(exc5b.exception.code, "ERR_DP_CONTRACT_MISMATCH")

                # 6. run_npa_flower_simulation refuses protected disk data for DP & unapproved non-DP before disk read
                with self.assertRaises(DPLedgerError) as exc6_dp:
                    run_npa_flower_simulation(
                        server_config=self._base_dp_cfg(num_rounds=1),
                        checkpoint_dir=str(Path(tmp_prot) / "sim_dp"),
                        models_dir=self.syn_models_dir,
                        data_dir=str(C2_1_RESULTS_DIR),
                        val_data_override=(self.syn_X_val, self.syn_y_val),
                    )
                self.assertEqual(exc6_dp.exception.code, "ERR_DP_CONTRACT_MISMATCH")

                with self.assertRaises(DPLedgerError) as exc6_np:
                    run_npa_flower_simulation(
                        server_config=NPAServerConfig(model_name="NPA_REF_LGBM_50", num_rounds=1, dp_enabled=False),
                        checkpoint_dir=str(Path(tmp_prot) / "sim_np"),
                        models_dir=self.syn_models_dir,
                        data_dir=str(C2_1_RESULTS_DIR),
                        val_data_override=(self.syn_X_val, self.syn_y_val),
                    )
                self.assertEqual(exc6_np.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

                mock_jb_load.assert_not_called()

            # 7. Direct NPALocalLeafTrainer / compute_local_leaf_statistics bypass guards (attrs, path, and size signature)
            syn_X, syn_y = self.syn_clients["client_1"]
            prot_attr_X = syn_X.iloc[:50].copy()
            prot_attr_X.attrs["protected_cohort_id"] = PROTECTED_NPA_COHORT_ID
            prot_attr_y = syn_y[:50].copy()
            with self.assertRaises(DPLedgerError) as exc7_np:
                compute_local_leaf_statistics(self.booster_50, prot_attr_X, prot_attr_y, client_id="client_1")
            self.assertEqual(exc7_np.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

            # Synthetic DataFrame shaped with client_1 protected row/positive signature (33270, 2440)
            spec1 = CLIENT_DATA_OWNERSHIP_SPEC["client_1"]
            sig_rng = np.random.Generator(np.random.PCG64(777))
            sig_X = pd.DataFrame(
                sig_rng.normal(0.0, 1.0, size=(spec1["n_samples"], len(NPA_35_FEATURES))),
                columns=list(NPA_35_FEATURES),
            )
            sig_y = np.zeros(spec1["n_samples"], dtype=np.float64)
            sig_y[: spec1["n_positives"]] = 1.0
            with self.assertRaises(DPLedgerError) as exc7_sig_np:
                NPALocalLeafTrainer().compute_sufficient_statistics(
                    self.booster_50, sig_X, sig_y, client_id="client_1"
                )
            self.assertEqual(exc7_sig_np.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

            dp_trainer_cfg = NPALocalTrainerConfig(
                dp_enabled=True,
                privacy_adjacency="add_remove",
                max_grad_clip=DEFAULT_DP_CLIP_GRAD,
                max_hess_clip=DEFAULT_DP_CLIP_HESS,
                dp_mechanism=DEFAULT_DP_MECHANISM,
                dp_sigma_grad=cal["sigma_grad"],
                dp_sigma_hess=cal["sigma_hess"],
                dp_rng_mode="csprng_os",
                protected_cohort_id=PROTECTED_NPA_COHORT_ID,
            )
            with self.assertRaises(DPLedgerError) as exc7_dp:
                NPALocalLeafTrainer(dp_trainer_cfg).compute_sufficient_statistics(
                    self.booster_50, prot_attr_X, prot_attr_y, client_id="client_1"
                )
            self.assertEqual(exc7_dp.exception.code, "ERR_DP_CONTRACT_MISMATCH")
        finally:
            for _k, _v in prev_tid.items():
                if _v is not None:
                    setattr(TaskIdentity, _k, _v)
                else:
                    setattr(TaskIdentity, f"_{_k}", None)
            shutil.rmtree(tmp_prot, ignore_errors=True)

    def test_28_fc24b1_02_metadata_and_flower_wire_injection(self) -> None:
        strategy = NPASufficientStatsStrategy(
            config=self._base_dp_cfg(num_rounds=1, dp_target_epsilon=4.0, dp_max_authorized_attempts=3),
            initial_booster=self.booster_50,
            X_val=self.syn_X_val,
            y_val=self.syn_y_val,
            node_to_client_id={1: "client_1", 2: "client_2", 3: "client_3"},
        )
        cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
        self.assertAlmostEqual(strategy.dp_accountant.sigma_grad, cal["sigma_grad"], places=12)
        spec = build_expected_payload_spec(
            self.booster_50,
            round_id=1,
            expected_attempt_id=1,
            expected_attempt_tokens={"client_1": "tok_wire_1"},
            validation_mode="dp_noisy",
            privacy_minimal_mode=True,
            forbid_occupancy=True,
            expected_dp_enabled=True,
            expected_dp_mechanism=DEFAULT_DP_MECHANISM,
            expected_dp_accountant="rdp_dense_grid_257",
            expected_dp_privacy_adjacency="add_remove",
            expected_dp_rng_mode="csprng_os",
            expected_dp_target_epsilon=4.0,
            expected_dp_delta=DEFAULT_DP_DELTA,
            expected_dp_clip_grad=DEFAULT_DP_CLIP_GRAD,
            expected_dp_clip_hess=DEFAULT_DP_CLIP_HESS,
            expected_dp_grad_rdp_share=DEFAULT_DP_GRAD_RDP_SHARE,
            expected_dp_max_authorized_attempts=3,
            expected_dp_sigma_grad=cal["sigma_grad"],
            expected_dp_sigma_hess=cal["sigma_hess"],
            expected_dp_noise_multiplier=cal["m_eff"],
            expected_dp_hess_floor=DEFAULT_DP_HESS_FLOOR,
            expected_dp_l2_reg=DEFAULT_DP_L2_REG,
            expected_dp_base_eta=DEFAULT_DP_BASE_ETA,
            expected_dp_max_abs_leaf_delta=DEFAULT_DP_MAX_ABS_LEAF_DELTA,
        )

        trainer = NPALocalLeafTrainer(
            NPALocalTrainerConfig(
                dp_enabled=True,
                privacy_adjacency="add_remove",
                max_grad_clip=DEFAULT_DP_CLIP_GRAD,
                max_hess_clip=DEFAULT_DP_CLIP_HESS,
                dp_mechanism=DEFAULT_DP_MECHANISM,
                dp_sigma_grad=cal["sigma_grad"],
                dp_sigma_hess=cal["sigma_hess"],
                dp_rng_mode="csprng_os",
            )
        )
        st = trainer.compute_sufficient_statistics(
            self.booster_50, self.syn_clients["client_1"][0], self.syn_clients["client_1"][1],
            client_id="client_1", round_id=1, attempt_id=1,
        )
        st.dp_metadata.update(
            {
                "noise_multiplier": cal["m_eff"],
                "grad_rdp_share": DEFAULT_DP_GRAD_RDP_SHARE,
                "hess_floor": DEFAULT_DP_HESS_FLOOR,
                "l2_reg_dp": DEFAULT_DP_L2_REG,
                "base_eta_dp": DEFAULT_DP_BASE_ETA,
                "max_abs_leaf_delta_dp": DEFAULT_DP_MAX_ABS_LEAF_DELTA,
                "target_epsilon": 4.0,
                "target_delta": DEFAULT_DP_DELTA,
                "max_authorized_attempts": 3,
                "attempts_spent": 1,
                "cumulative_epsilon_run_dp": cal["certified_epsilon"] * 0.5,
                "release_tx_id": "tx_valid_1",
            }
        )
        base_payload = st.to_payload_dict(include_occupancy=False)
        base_payload["attempt_id"] = 1
        base_payload["attempt_token"] = "tok_wire_1"
        base_check = validate_client_payload(base_payload, spec)
        self.assertTrue(base_check.is_valid, base_check.errors)

        prev_tid = {}
        for _k in ("task_id", "run_id", "node_id"):
            try:
                prev_tid[_k] = getattr(TaskIdentity, _k)
            except Exception:
                prev_tid[_k] = None
        TaskIdentity.task_id = 1
        TaskIdentity.run_id = 9102
        TaskIdentity.node_id = 1
        try:
            good_rec = encode_client_train_reply_content(
                st, include_occupancy=False, client_compute_sec=0.0,
                attempt_id=1, attempt_token="tok_wire_1", transport_privacy_mode="privacy_minimal",
            )
            good_rt = message_from_proto(message_to_proto(Message(content=good_rec, dst_node_id=0, message_type=MessageType.TRAIN)))
            good_dec = decode_client_train_reply_content(good_rt.content)
            good_wire_check = validate_client_payload(good_dec, spec)
            self.assertTrue(good_wire_check.is_valid, good_wire_check.errors)

            # Direct missing dp_metadata rejection
            no_meta_payload = copy.deepcopy(base_payload)
            no_meta_payload.pop("dp_metadata")
            self.assertFalse(validate_client_payload(no_meta_payload, spec).is_valid)

            # 14 Flower wire/metadata injection cases round-tripped through encode/protobuf/decode
            wire_mutations = [
                ("1_missing_dp_metadata", lambda d: d.pop("dp_metadata", None), {}),
                ("2_low_sigma_grad", lambda d: d["dp_metadata"].__setitem__("sigma_grad", 0.0001), {}),
                ("3_low_sigma_hess", lambda d: d["dp_metadata"].__setitem__("sigma_hess", 0.0001), {}),
                ("4_spoof_clip_grad", lambda d: d["dp_metadata"].__setitem__("max_grad_clip", 999.0), {}),
                ("5_spoof_clip_hess", lambda d: d["dp_metadata"].__setitem__("max_hess_clip", 999.0), {}),
                ("6_spoof_m_eff", lambda d: d["dp_metadata"].__setitem__("noise_multiplier", 0.01), {}),
                ("7_spoof_mechanism", lambda d: d["dp_metadata"].__setitem__("mechanism", "naive_unclipped"), {}),
                ("8_spoof_accountant", lambda d: d["dp_metadata"].__setitem__("accountant", "basic_comp"), {}),
                ("9_spoof_adjacency", lambda d: d["dp_metadata"].__setitem__("privacy_adjacency", "replacement"), {}),
                ("10_spoof_rng_mode", lambda d: d["dp_metadata"].__setitem__("dp_rng_mode", "reproducible_research_seed"), {}),
                ("11_cum_eps_over_target", lambda d: d["dp_metadata"].__setitem__("cumulative_epsilon_run_dp", 9.9), {}),
                ("12_empty_release_tx_id", lambda d: d["dp_metadata"].__setitem__("release_tx_id", ""), {}),
                ("13_extra_unexpected_key", lambda d: d["dp_metadata"].__setitem__("rogue_raw_leak", 42), {}),
                ("14_nan_sigma_grad", lambda d: d["dp_metadata"].__setitem__("sigma_grad", float("nan")), {}),
            ]
            for label, mutator, _extra in wire_mutations:
                rec = encode_client_train_reply_content(
                    st, include_occupancy=False, client_compute_sec=0.0,
                    attempt_id=1, attempt_token="tok_wire_1", transport_privacy_mode="privacy_minimal",
                )
                if label == "1_missing_dp_metadata":
                    del rec["config"]["dp_metadata_json"]
                else:
                    mut_dict = {"dp_metadata": json.loads(str(rec["config"]["dp_metadata_json"]))}
                    mutator(mut_dict)
                    rec["config"]["dp_metadata_json"] = json.dumps(mut_dict["dp_metadata"])
                msg_rt = message_from_proto(message_to_proto(Message(content=rec, dst_node_id=0, message_type=MessageType.TRAIN)))
                try:
                    dec = decode_client_train_reply_content(msg_rt.content)
                except (ValueError, DPLedgerError):
                    dec = None
                if dec is not None:
                    res_val = validate_client_payload(dec, spec)
                    self.assertFalse(res_val.is_valid, f"Wire injection {label} unexpectedly accepted!")

            # Also verify strategy.config frozen immutability & strategy-level validate_client_payload rejection on spoofed sigma_grad
            with self.assertRaises(FrozenInstanceError):
                strategy.config.base_eta = 0.9  # type: ignore[misc]
            st_spoof = copy.deepcopy(st)
            st_spoof.dp_metadata["sigma_grad"] = 0.0001
            spoof_rec = encode_client_train_reply_content(
                st_spoof, include_occupancy=False, client_compute_sec=0.0,
                attempt_id=1, attempt_token="tok_wire_1", transport_privacy_mode="privacy_minimal",
            )
            spoof_msg = message_from_proto(message_to_proto(Message(content=spoof_rec, dst_node_id=0, message_type=MessageType.TRAIN)))
            spoof_dec = decode_client_train_reply_content(spoof_msg.content)
            self.assertFalse(validate_client_payload(spoof_dec, spec).is_valid)
        finally:
            for _k, _v in prev_tid.items():
                if _v is not None:
                    setattr(TaskIdentity, _k, _v)
                else:
                    setattr(TaskIdentity, f"_{_k}", None)

    def test_29_fc24b1_03_08_checkpoint_replay_cache_and_quarantine(self) -> None:
        cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=4).calibrate()
        rho_add = float(cal["rho_attempt_add_remove"])
        rho_rep = float(cal["rho_attempt_intra_replacement"])
        tmp = tempfile.mkdtemp(prefix="npa_fc24b1_0308_")
        try:
            # CP-01: Pre-reserve crash (compute_noisy_fn raises before Layer B os.replace -> 0 attempts spent)
            ledger = self._make_ledger(tmp)
            draws = {"n": 0}

            def fail_before_reserve():
                raise RuntimeError("crash_cp01_pre_reserve")

            with self.assertRaises(RuntimeError):
                ledger.execute_durable_release(
                    round_id=1, attempt_id=1, attempt_token="tok_cp01", num_trees=50, total_leaves=10,
                    sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                    compute_noisy_fn=fail_before_reserve, model_version="mv_1",
                )
            b0, a0 = ledger.read_states()
            self.assertEqual(b0["total_disclosed_attempts"], 0)
            self.assertEqual(a0["attempts_spent"], 0)

            # Orphan .tx_cache files left before Layer B commit MUST be quarantined while committed cache survives
            def ok_noisy():
                draws["n"] += 1
                return np.full(10, 1.5 * draws["n"]), np.full(10, 2.5 * draws["n"])

            with self.assertRaises(RuntimeError):
                ledger.execute_durable_release(
                    round_id=1, attempt_id=1, attempt_token="tok_orph", num_trees=50, total_leaves=10,
                    sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                    compute_noisy_fn=ok_noisy, model_version="mv_1",
                    simulate_crash_before_layer_b=True,
                )
            self.assertEqual(draws["n"], 1)
            orphan_caches = list(ledger.tx_cache_dir.glob("*.json"))
            self.assertEqual(len(orphan_caches), 1)
            # reconcile_on_startup quarantines the orphan crash cache from before Layer B commit
            ledger.reconcile_on_startup()
            self.assertEqual(len(list(ledger.tx_cache_dir.glob("*.json"))), 0)
            self.assertGreaterEqual(len(list(ledger.tx_quarantine_dir.glob("*"))), 1)

            # CP-05 + CP-06: Commit (1,1) -> reconcile_on_startup -> same-tx idempotent replay succeeds, zero redraw
            r1 = ledger.execute_durable_release(
                round_id=1, attempt_id=1, attempt_token="tok_r1_a1", num_trees=50, total_leaves=10,
                sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                compute_noisy_fn=ok_noisy, model_version="mv_1",
            )
            self.assertEqual(draws["n"], 2)
            # Re-check committed cache survived reconcile_on_startup & allows same-tx replay after SYNCED
            ledger.reconcile_on_startup()
            self.assertEqual(len(list(ledger.tx_cache_dir.glob("*.json"))), 1)
            r1_replay = ledger.execute_durable_release(
                round_id=1, attempt_id=1, attempt_token="tok_r1_a1", num_trees=50, total_leaves=10,
                sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                compute_noisy_fn=ok_noisy, model_version="mv_1",
            )
            self.assertTrue(r1_replay["idempotent_cache_replay"])
            self.assertEqual(draws["n"], 2)
            self.assertTrue(np.array_equal(r1_replay["grad_sums"], r1["grad_sums"]))

            # Parameter mismatch on same tx rejected (even with identical attempt_token)
            with self.assertRaises(DPLedgerError) as mv_ctx:
                ledger.execute_durable_release(
                    round_id=1, attempt_id=1, attempt_token="tok_r1_a1", num_trees=50, total_leaves=10,
                    sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                    compute_noisy_fn=ok_noisy, model_version="mv_DIFFERENT",
                )
            self.assertEqual(mv_ctx.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            # Missing/corrupted cache on same-tx replay fails closed (never redraws)
            tx_file = next(ledger.tx_cache_dir.glob("*.json"))
            tx_file.write_bytes(b"corrupted_json")
            with self.assertRaises(DPLedgerError) as cor_ctx:
                ledger.execute_durable_release(
                    round_id=1, attempt_id=1, attempt_token="tok_r1_a1", num_trees=50, total_leaves=10,
                    sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                    compute_noisy_fn=ok_noisy, model_version="mv_1",
                )
            self.assertEqual(cor_ctx.exception.code, "ERR_DP_LEDGER_CORRUPTED")
            self.assertEqual(draws["n"], 2)

            # CP-07: Supersession via server_last_accepted_round_id >= 1 blocks prior round replay
            ledger_r2 = self._make_ledger(tmp, run_id="run_02", fp="fp_synth_1")
            ledger_r2.execute_durable_release(
                round_id=1, attempt_id=1, attempt_token="tok_sub", num_trees=50, total_leaves=10,
                sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                compute_noisy_fn=ok_noisy, model_version="mv_1",
            )
            with self.assertRaises(DPLedgerError) as s_blk:
                ledger_r2.execute_durable_release(
                    round_id=1, attempt_id=1, attempt_token="tok_sub", num_trees=50, total_leaves=10,
                    sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                    rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                    compute_noisy_fn=ok_noisy, model_version="mv_1",
                    server_last_accepted_round_id=1,
                )
            self.assertEqual(s_blk.exception.code, "ERR_DP_REPLAY_BLOCKED")

            # Client-2 cache in same campaign dir must NOT be touched by client_1 quarantine
            ledger_c2 = NPAClientPrivacyLedger(
                client_id="client_2",
                protected_cohort_id=SYNTHETIC_NPA_COHORT_ID,
                run_id="run_01",
                dataset_fingerprint="fp_c2",
                campaign_ledger_dir=Path(tmp) / "campaign",
                run_ledger_dir=Path(tmp) / "runs_run_01",
                contract=ledger.contract,
                campaign_mode="capped_campaign",
                campaign_epsilon_add_remove_cap=10.0,
            )
            ledger_c2.execute_durable_release(
                round_id=1, attempt_id=1, attempt_token="tok_c2", num_trees=50, total_leaves=10,
                sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                rho_add_remove=rho_add, rho_intra_replacement=rho_rep,
                compute_noisy_fn=ok_noisy,
            )
            self.assertEqual(len(list(ledger_c2.tx_cache_dir.glob("*.json"))), 1)
            ledger.reconcile_on_startup()
            self.assertEqual(len(list(ledger_c2.tx_cache_dir.glob("*.json"))), 1)

            # Checkpoint resume DP contract mutation rejection
            ckpt_dir = Path(tmp) / "ckpt_mut"
            ckpt_mgr = NPACheckpointManager(ckpt_dir)
            ckpt_mgr.save_accepted_checkpoint(
                self.booster_50, round_id=0, parent_model_version=compute_model_version(self.booster_50),
                acceptance_reason="init_baseline",
                optimizer_config={"dp_enabled": True, "dp_target_epsilon": 4.0},
                validation_metrics={"weighted_log_loss_mean": 0.5},
            )
            with self.assertRaises((DPLedgerError, ValueError)):
                NPASufficientStatsStrategy(
                    config=self._base_dp_cfg(num_rounds=1, dp_target_epsilon=8.0),
                    initial_booster=self.booster_50,
                    X_val=self.syn_X_val,
                    y_val=self.syn_y_val,
                    node_to_client_id={1: "client_1", 2: "client_2", 3: "client_3"},
                    checkpoint_manager=ckpt_mgr,
                )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_30_fc24b1_04_05_06_07_overrides_caps_aliases_and_pre_noise(self) -> None:
        # F-C24B1-04: Partial optimizer overrides preserve DP defaults cleanly & unsafe overrides fail
        cfg_partial = NPAServerConfig(model_name="NPA_REF_LGBM_50", dp_enabled=True, dp_target_epsilon=4.0, base_eta=0.2)
        self.assertAlmostEqual(cfg_partial.base_eta, 0.2)
        self.assertAlmostEqual(cfg_partial.dp_hess_floor, DEFAULT_DP_HESS_FLOOR)
        self.assertAlmostEqual(cfg_partial.l2_reg, DEFAULT_DP_L2_REG)
        self.assertAlmostEqual(cfg_partial.max_abs_leaf_delta_cap, DEFAULT_DP_MAX_ABS_LEAF_DELTA)
        self.assertTrue(cfg_partial.normalize_by_trees)

        step_partial = CandidateStepConfig(dp_enabled=True, l2_reg=150.0)
        self.assertAlmostEqual(step_partial.base_eta, DEFAULT_DP_BASE_ETA)
        self.assertAlmostEqual(step_partial.hess_floor, DEFAULT_DP_HESS_FLOOR)
        self.assertAlmostEqual(step_partial.l2_reg, 150.0)
        self.assertAlmostEqual(step_partial.max_abs_leaf_delta_cap, DEFAULT_DP_MAX_ABS_LEAF_DELTA)
        self.assertTrue(step_partial.normalize_by_trees)

        with self.assertRaises(FrozenInstanceError):
            cfg_partial.base_eta = 0.5  # type: ignore[misc]

        for bad_kw in (
            {"dp_hess_floor": 5.0},
            {"l2_reg": 10.0},
            {"max_abs_leaf_delta_cap": 0.05},
            {"normalize_by_trees": False},
            {"base_eta": 1.5},
        ):
            with self.assertRaises(ValueError):
                NPAServerConfig(model_name="NPA_REF_LGBM_50", dp_enabled=True, dp_target_epsilon=4.0, **bad_kw)

        # F-C24B1-05: Fail-closed caps & tampered epsilon verification
        tmp_cap = tempfile.mkdtemp(prefix="npa_fc24b1_05_")
        try:
            for bad_cap in (None, -1.0, 0.0, float("nan"), float("inf")):
                with self.assertRaises(DPLedgerError) as c_err:
                    self._make_ledger(tmp_cap, campaign_mode="capped_campaign", campaign_epsilon_add_remove_cap=bad_cap)
                self.assertEqual(c_err.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            with self.assertRaises(DPLedgerError) as prot_mode_err:
                self._make_ledger(
                    tmp_cap,
                    protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                    campaign_mode="research_benchmark_cumulative",
                )
            self.assertEqual(prot_mode_err.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            # Tamper cum_epsilon_add_remove AND recompute entry/prev hashes -> accountant recompute must catch it!
            l_tamper = self._make_ledger(tmp_cap, run_id="tamper_eps")
            cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
            l_tamper.execute_durable_release(
                round_id=1, attempt_id=1, attempt_token="tok_t1", num_trees=50, total_leaves=10,
                sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                rho_add_remove=float(cal["rho_attempt_add_remove"]),
                rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
                compute_noisy_fn=lambda: (np.zeros(10), np.zeros(10)),
            )
            b_data = json.loads(l_tamper.layer_b_path.read_text(encoding="utf-8"))
            b_data["cum_epsilon_add_remove"] = 0.001
            # Re-sign hash chain so only the accountant check catches the lied epsilon!
            body = copy.deepcopy(b_data)
            body.pop("record_hash", None)
            b_data["record_hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            l_tamper.layer_b_path.write_text(json.dumps(b_data), encoding="utf-8")
            with self.assertRaises(DPLedgerError) as tam_ctx:
                l_tamper.reconcile_on_startup()
            self.assertEqual(tam_ctx.exception.code, "ERR_DP_LEDGER_CORRUPTED")
        finally:
            shutil.rmtree(tmp_cap, ignore_errors=True)

        # Wrong-adjacency cap (only replacement_cap supplied for add_remove contract) fails closed
        with self.assertRaises(DPLedgerError) as wrong_adj_cap:
            self._make_ledger(
                tmp_cap,
                campaign_mode="capped_campaign",
                campaign_epsilon_add_remove_cap=None,
                campaign_epsilon_replacement_cap=8.0,
            )
        self.assertEqual(wrong_adj_cap.exception.code, "ERR_DP_CONTRACT_MISMATCH")

        # F-C24B1-06: Canonical mechanism & adjacency normalization across modules
        self.assertEqual(normalize_dp_mechanism("mechanism_a_gaussian_stats"), "separate_clip_split_gaussian")
        self.assertEqual(normalize_dp_mechanism("separate_clip_split_gaussian"), "separate_clip_split_gaussian")
        self.assertEqual(normalize_dp_privacy_adjacency("intra_replacement"), "replacement")
        self.assertEqual(normalize_dp_privacy_adjacency("replacement"), "replacement")
        m_alias = DPMechanismConfig(mechanism="mechanism_a_gaussian_stats", privacy_adjacency="intra_replacement")
        self.assertEqual(m_alias.mechanism, "separate_clip_split_gaussian")
        self.assertEqual(m_alias.privacy_adjacency, "replacement")
        with self.assertRaises(ValueError):
            normalize_dp_mechanism("unknown_mechanism")
        with self.assertRaises(ValueError):
            normalize_dp_privacy_adjacency("unknown_adjacency")

        # F-C24B1-07: Pre-noise exact validation catches NaN / negative clipped Hessians BEFORE noise draw
        trainer = NPALocalLeafTrainer(
            NPALocalTrainerConfig(
                dp_enabled=True,
                privacy_adjacency="add_remove",
                max_grad_clip=DEFAULT_DP_CLIP_GRAD,
                max_hess_clip=DEFAULT_DP_CLIP_HESS,
                dp_mechanism=DEFAULT_DP_MECHANISM,
                dp_sigma_grad=cal["sigma_grad"],
                dp_sigma_hess=cal["sigma_hess"],
                dp_rng_mode="csprng_os",
            )
        )
        X_sub, y_sub = self.syn_clients["client_1"][0].iloc[:32], self.syn_clients["client_1"][1][:32]
        with patch("npa_fl.client.local_trainer.sample_dp_gaussian_vector") as mock_sample:
            with patch(
                "npa_fl.client.local_trainer.compute_weighted_logistic_derivatives",
                return_value=(np.full(32, 0.5), np.full(32, float("nan")), np.full(32, 1.0)),
            ):
                with self.assertRaises(RuntimeError) as pre_err:
                    trainer.compute_sufficient_statistics(self.booster_50, X_sub, y_sub, client_id="client_1", round_id=1)
                self.assertIn("ERR_DP_CONTRACT_MISMATCH", str(pre_err.exception))
                mock_sample.assert_not_called()

            with patch.object(
                np,
                "bincount",
                side_effect=lambda x, weights=None, minlength=0: np.full(int(minlength), -2.0, dtype=np.float64),
            ):
                with self.assertRaises(RuntimeError) as neg_err:
                    trainer.compute_sufficient_statistics(self.booster_50, X_sub, y_sub, client_id="client_1", round_id=1)
                self.assertIn("ERR_DP_CONTRACT_MISMATCH", str(neg_err.exception))
                mock_sample.assert_not_called()

    def test_31_fc24b1r_02_protected_file_path_classification_and_guards(self) -> None:
        # 1-4. Protected roots and direct per-bank protected file paths
        self.assertTrue(is_protected_data_location(C2_1_RESULTS_DIR))
        self.assertTrue(is_protected_data_location(C2_1_MANIFESTS_DIR))
        self.assertTrue(is_protected_data_location(PHASE_B_MANIFEST_DIR))
        for cid in ("client_1", "client_2", "client_3"):
            self.assertTrue(is_protected_data_location(C2_1_RESULTS_DIR / f"X_{cid}.joblib"))
            self.assertTrue(is_protected_data_location(C2_1_RESULTS_DIR / f"y_{cid}.npy"))
            self.assertTrue(is_protected_data_location(C2_1_RESULTS_DIR, client_id=cid))

        # Reference public model remains usable (not treated as protected bank partition)
        self.assertFalse(is_protected_data_location(C2_1_MODELS_DIR / "NPA_REF_LGBM_50.joblib"))

        # 5-6. Nonexistent nested paths, relative paths (even under temp cwd), and case variations
        self.assertTrue(is_protected_data_location(C2_1_RESULTS_DIR / "nested" / "sub" / "new_split.npz"))
        rel_str = "scratch/npa_phase_c2_1/results/X_client_1.joblib"
        self.assertTrue(is_protected_data_location(rel_str))
        self.assertTrue(is_protected_data_location(str(C2_1_RESULTS_DIR / "X_CLIENT_2.JOBLIB")))

        tmp_dir = Path(tempfile.mkdtemp(prefix="c24b1r2_path_"))
        old_cwd = Path.cwd()
        try:
            os.chdir(tmp_dir)
            self.assertTrue(is_protected_data_location(rel_str))

            # Copied manifest-backed nested dir is detected as protected
            copied_dir = tmp_dir / "copied_c21"
            (copied_dir / "split_manifests").mkdir(parents=True)
            (copied_dir / "split_manifests" / "c2_1_split_manifest.json").write_text("{}", encoding="utf-8")
            (copied_dir / "results" / "nested").mkdir(parents=True)
            self.assertTrue(is_protected_data_location(copied_dir / "results" / "X_client_1.joblib"))
            self.assertTrue(is_protected_data_location(copied_dir / "results" / "nested" / "part.npz"))

            # Symlinked protected file inside a synthetic dir is caught if OS supports symlinks
            link_path = tmp_dir / "alias_bank1.joblib"
            try:
                os.symlink(C2_1_RESULTS_DIR / "X_client_1.joblib", link_path)
                self.assertTrue(is_protected_data_location(link_path))
            except OSError:
                pass

            # 7. Synthetic temp files with protected-like extensions/names remain usable (not extension-based)
            syn_dir = tmp_dir / "synthetic_clean"
            syn_dir.mkdir()
            syn_x_path = syn_dir / "X_client_1.joblib"
            X_s, y_s = self.syn_clients["client_1"][0].iloc[:40], self.syn_clients["client_1"][1][:40]
            joblib.dump(X_s, str(syn_x_path))
            np.save(str(syn_dir / "y_client_1.npy"), y_s)
            self.assertFalse(is_protected_data_location(syn_dir))
            self.assertFalse(is_protected_data_location(syn_x_path))
            self.assertFalse(is_protected_data_location(syn_dir / "part.npz"))

            syn_trainer = NPALocalLeafTrainer(NPALocalTrainerConfig(dp_enabled=False, synthetic_mode=True))
            syn_stats = syn_trainer.compute_sufficient_statistics(
                self.booster_50,
                X_s,
                y_s,
                client_id="client_1",
                round_id=1,
                dataset_source_path=str(syn_x_path),
            )
            self.assertEqual(syn_stats.num_samples, 40)

            # 8-9. Protected file path in dataset_source_path or df.attrs["source_path"] rejected BEFORE disk read,
            # even with synthetic-shaped data and synthetic_mode=True
            X_attr = X_s.copy()
            X_attr.attrs["source_path"] = str(C2_1_RESULTS_DIR / "X_client_2.joblib")
            with patch("npa_fl.client.flower_client.joblib.load") as mock_jload, patch(
                "npa_fl.client.flower_client.np.load"
            ) as mock_nload:
                with self.assertRaises(DPLedgerError) as ctx_src:
                    NPALocalLeafTrainer(
                        NPALocalTrainerConfig(dp_enabled=False, synthetic_mode=True)
                    ).compute_sufficient_statistics(
                        self.booster_50,
                        X_s,
                        y_s,
                        client_id="client_1",
                        round_id=1,
                        synthetic_mode=True,
                        dataset_source_path=str(C2_1_RESULTS_DIR / "X_client_1.joblib"),
                    )
                self.assertEqual(ctx_src.exception.code, "ERR_DP_CONTRACT_MISMATCH")

                with self.assertRaises(DPLedgerError) as ctx_attr:
                    NPALocalLeafTrainer(NPALocalTrainerConfig(dp_enabled=False)).compute_sufficient_statistics(
                        self.booster_50,
                        X_attr,
                        y_s,
                        client_id="client_2",
                        round_id=1,
                    )
                self.assertEqual(ctx_attr.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

                store = BankLocalDatasetStore(data_dir=C2_1_RESULTS_DIR)
                self.assertTrue(store.is_protected_location("client_1"))
                with self.assertRaises(DPLedgerError) as ctx_store:
                    store.load_client_dataset("client_1")
                self.assertEqual(ctx_store.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")
                self.assertEqual(mock_jload.call_count, 0)
                self.assertEqual(mock_nload.call_count, 0)
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_32_fc24b1r_01_transient_atomic_replace_retry_and_crash_matrix(self) -> None:
        # 1. Transient vs non-transient error classification
        self.assertTrue(is_transient_atomic_replace_error(PermissionError("sharing violation")))
        win32_err = OSError(errno.EACCES, "sharing violation")
        win32_err.winerror = 32  # type: ignore[attr-defined]
        self.assertTrue(is_transient_atomic_replace_error(win32_err))
        self.assertFalse(is_transient_atomic_replace_error(PermissionError(errno.EPERM, "perm denied")))
        self.assertFalse(is_transient_atomic_replace_error(OSError(errno.ENOSPC, "no space left")))
        self.assertFalse(is_transient_atomic_replace_error(FileNotFoundError(errno.ENOENT, "missing")))
        self.assertFalse(is_transient_atomic_replace_error(ValueError("bad value")))
        self.assertFalse(is_transient_atomic_replace_error(DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "x")))

        tmp_root = Path(tempfile.mkdtemp(prefix="c24b1r2_retry_"))
        real_replace = os.replace
        try:
            cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()

            # 2a. os.replace fails 1x and 2x then succeeds cleanly
            for fail_count in (1, 2):
                src = tmp_root / f"src_{fail_count}.tmp"
                dst = tmp_root / f"dst_{fail_count}.json"
                payload_bytes = f'{{"ok": {fail_count}}}\n'.encode("utf-8")
                src.write_bytes(payload_bytes)
                digest = hashlib.sha256(payload_bytes).hexdigest()
                calls = {"n": 0}

                def _flaky_replace(s, d, _fc=fail_count, _c=calls):
                    _c["n"] += 1
                    if _c["n"] <= _fc:
                        err = PermissionError(errno.EACCES, "WinError 32 sharing violation")
                        err.winerror = 32  # type: ignore[attr-defined]
                        raise err
                    return real_replace(s, d)

                with patch("npa_fl.common.config.os.replace", side_effect=_flaky_replace), patch(
                    "npa_fl.common.config.time.sleep"
                ):
                    atomic_replace_with_retry(src, dst, expected_sha256=digest)
                self.assertEqual(calls["n"], fail_count + 1)
                self.assertEqual(dst.read_bytes(), payload_bytes)

            # 2b. Ambiguous post-replace state: os.replace moves src->dst, then raises PermissionError
            src_amb = tmp_root / "src_amb.tmp"
            dst_amb = tmp_root / "dst_amb.json"
            amb_bytes = b'{"committed": true}\n'
            src_amb.write_bytes(amb_bytes)
            amb_digest = hashlib.sha256(amb_bytes).hexdigest()

            def _move_then_raise(s, d):
                real_replace(s, d)
                err = PermissionError(errno.EACCES, "post-replace sharing error")
                err.winerror = 5  # type: ignore[attr-defined]
                raise err

            with patch("npa_fl.common.config.os.replace", side_effect=_move_then_raise):
                atomic_replace_with_retry(src_amb, dst_amb, expected_sha256=amb_digest)
            self.assertEqual(dst_amb.read_bytes(), amb_bytes)

            # 2c. Non-transient OS errors are NEVER retried
            src_nt = tmp_root / "src_nt.tmp"
            dst_nt = tmp_root / "dst_nt.json"
            src_nt.write_bytes(b"nt")
            nt_calls = {"n": 0}

            def _enospc_replace(s, d):
                nt_calls["n"] += 1
                raise OSError(errno.ENOSPC, "disk full")

            with patch("npa_fl.common.config.os.replace", side_effect=_enospc_replace):
                with self.assertRaises(OSError):
                    atomic_replace_with_retry(src_nt, dst_nt, expected_sha256="0" * 64)
            self.assertEqual(nt_calls["n"], 1)

            # 3. Full ledger transient Phase-2 failure (1x/2x recover cleanly; persistent failure
            # fails closed while leaving Layer B + cache intact for startup heal & cached replay)
            base_flaky = tmp_root / "ledger_flaky"
            l_flaky = self._make_ledger(base_flaky, run_id="flaky_phase2")
            l_flaky.reconcile_on_startup()
            a_replace_calls = {"n": 0}

            def _flaky_layer_a(s, d):
                if Path(d).name.endswith("_run_ledger.json") and l_flaky.layer_a_path.exists():
                    a_replace_calls["n"] += 1
                    if a_replace_calls["n"] <= 2:
                        err = PermissionError(errno.EACCES, "transient sharing violation")
                        err.winerror = 32  # type: ignore[attr-defined]
                        raise err
                return real_replace(s, d)

            with patch("npa_fl.common.config.os.replace", side_effect=_flaky_layer_a), patch(
                "npa_fl.common.config.time.sleep"
            ):
                res_ok = l_flaky.execute_durable_release(
                    round_id=1,
                    attempt_id=1,
                    attempt_token="tok_flaky_1",
                    num_trees=50,
                    total_leaves=10,
                    sigma_grad=cal["sigma_grad"],
                    sigma_hess=cal["sigma_hess"],
                    rho_add_remove=float(cal["rho_attempt_add_remove"]),
                    rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
                    compute_noisy_fn=lambda: (np.full(10, 1.5), np.full(10, 2.5)),
                )
            self.assertEqual(res_ok["attempts_spent"], 1)
            self.assertEqual(a_replace_calls["n"], 3)

            # Crash BEFORE Layer B commit -> zero budget spent, orphan quarantined, next release cleanly spends 1
            base_before_b = tmp_root / "ledger_before_b"
            l_before_b = self._make_ledger(base_before_b, run_id="before_b")
            with self.assertRaises(RuntimeError):
                l_before_b.execute_durable_release(
                    round_id=1,
                    attempt_id=1,
                    attempt_token="tok_bb_1",
                    num_trees=50,
                    total_leaves=10,
                    sigma_grad=cal["sigma_grad"],
                    sigma_hess=cal["sigma_hess"],
                    rho_add_remove=float(cal["rho_attempt_add_remove"]),
                    rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
                    compute_noisy_fn=lambda: (np.full(10, 2.0), np.full(10, 3.0)),
                    simulate_crash_before_layer_b=True,
                )
            l_bb_restart = self._make_ledger(base_before_b, run_id="before_b")
            bb_rec = l_bb_restart.reconcile_on_startup()
            self.assertEqual(bb_rec["pruned_orphan_cache_count"], 1)
            self.assertEqual(bb_rec["attempts_spent"], 0)
            self.assertEqual(bb_rec["cum_epsilon_add_remove"], 0.0)
            bb_ok = l_bb_restart.execute_durable_release(
                round_id=1,
                attempt_id=1,
                attempt_token="tok_bb_1",
                num_trees=50,
                total_leaves=10,
                sigma_grad=cal["sigma_grad"],
                sigma_hess=cal["sigma_hess"],
                rho_add_remove=float(cal["rho_attempt_add_remove"]),
                rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
                compute_noisy_fn=lambda: (np.full(10, 2.0), np.full(10, 3.0)),
            )
            self.assertEqual(bb_ok["attempts_spent"], 1)
            self.assertFalse(bb_ok["idempotent_cache_replay"])

            # Exhausted Layer A retries -> fails closed AFTER Layer B commit, leaving exact recovery
            base_exhaust = tmp_root / "ledger_exhaust"
            l_exhaust = self._make_ledger(base_exhaust, run_id="exhaust_phase2")
            draw_calls = {"n": 0}

            def _always_fail_run_a(s, d):
                if Path(d).name.endswith("_run_ledger.json") and l_exhaust.layer_a_path.exists():
                    err = PermissionError(errno.EACCES, "persistent sharing lock")
                    err.winerror = 32  # type: ignore[attr-defined]
                    raise err
                return real_replace(s, d)

            def _noise_fn():
                draw_calls["n"] += 1
                return np.full(10, 3.25), np.full(10, 4.75)

            with patch("npa_fl.common.config.os.replace", side_effect=_always_fail_run_a), patch(
                "npa_fl.common.config.time.sleep"
            ):
                with self.assertRaises(PermissionError):
                    l_exhaust.execute_durable_release(
                        round_id=1,
                        attempt_id=1,
                        attempt_token="tok_exh_1",
                        num_trees=50,
                        total_leaves=10,
                        sigma_grad=cal["sigma_grad"],
                        sigma_hess=cal["sigma_hess"],
                        rho_add_remove=float(cal["rho_attempt_add_remove"]),
                        rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
                        compute_noisy_fn=_noise_fn,
                    )
            self.assertEqual(draw_calls["n"], 1)
            b_mid, a_mid = l_exhaust.read_states()
            self.assertEqual(b_mid["total_disclosed_attempts"], 1)
            self.assertEqual(b_mid["release_journal"][0]["run_sync_state"], "PENDING_RUN_SYNC")
            self.assertEqual(a_mid["attempts_spent"], 0)

            # Process restart: new ledger instance reconciles + replays exact cached arrays with 0 new noise
            l_restart = self._make_ledger(base_exhaust, run_id="exhaust_phase2")
            reconcile_info = l_restart.reconcile_on_startup()
            self.assertEqual(reconcile_info["healed_pending_count"], 1)
            self.assertEqual(reconcile_info["attempts_spent"], 1)
            replay_res = l_restart.execute_durable_release(
                round_id=1,
                attempt_id=1,
                attempt_token="tok_exh_1",
                num_trees=50,
                total_leaves=10,
                sigma_grad=cal["sigma_grad"],
                sigma_hess=cal["sigma_hess"],
                rho_add_remove=float(cal["rho_attempt_add_remove"]),
                rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
                compute_noisy_fn=_noise_fn,
            )
            self.assertEqual(draw_calls["n"], 1)
            self.assertTrue(replay_res["idempotent_cache_replay"])
            self.assertTrue(np.allclose(replay_res["grad_sums"], 3.25))

            # Crash immediately AFTER Layer A commit (before Phase 2 flips Layer B SYNCED)
            base_after_a = tmp_root / "ledger_after_a"
            l_after_a = self._make_ledger(base_after_a, run_id="after_a")
            b_writes = {"n": 0}

            def _fail_second_layer_b(s, d):
                if Path(d).name == l_after_a.layer_b_path.name:
                    b_writes["n"] += 1
                    # Init write (#1) and Phase 1 write (#2) succeed; Phase 2 SYNCED write (#3) fails
                    if b_writes["n"] >= 3:
                        err = PermissionError(errno.EACCES, "crash after layer A")
                        err.winerror = 32  # type: ignore[attr-defined]
                        raise err
                return real_replace(s, d)

            with patch("npa_fl.common.config.os.replace", side_effect=_fail_second_layer_b), patch(
                "npa_fl.common.config.time.sleep"
            ):
                with self.assertRaises(PermissionError):
                    l_after_a.execute_durable_release(
                        round_id=1,
                        attempt_id=1,
                        attempt_token="tok_aa_1",
                        num_trees=50,
                        total_leaves=10,
                        sigma_grad=cal["sigma_grad"],
                        sigma_hess=cal["sigma_hess"],
                        rho_add_remove=float(cal["rho_attempt_add_remove"]),
                        rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
                        compute_noisy_fn=_noise_fn,
                    )
            self.assertEqual(draw_calls["n"], 2)
            b_aa, a_aa = l_after_a.read_states()
            self.assertEqual(a_aa["attempts_spent"], 1)
            self.assertEqual(b_aa["release_journal"][0]["run_sync_state"], "PENDING_RUN_SYNC")

            l_aa_restart = self._make_ledger(base_after_a, run_id="after_a")
            rec_aa = l_aa_restart.reconcile_on_startup()
            self.assertEqual(rec_aa["healed_pending_count"], 1)
            self.assertEqual(rec_aa["attempts_spent"], 1)
            self.assertAlmostEqual(rec_aa["cum_epsilon_add_remove"], float(l_aa_restart.read_states()[0]["cum_epsilon_add_remove"]), places=12)
            # New attempt (round 1, attempt 2) after aborted attempt charges 2 attempts total (never refunded)
            res_next = l_aa_restart.execute_durable_release(
                round_id=1,
                attempt_id=2,
                attempt_token="tok_aa_2",
                num_trees=50,
                total_leaves=10,
                sigma_grad=cal["sigma_grad"],
                sigma_hess=cal["sigma_hess"],
                rho_add_remove=float(cal["rho_attempt_add_remove"]),
                rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
                compute_noisy_fn=_noise_fn,
            )
            self.assertEqual(res_next["attempts_spent"], 2)
            self.assertEqual(res_next["total_disclosed_attempts"], 2)

            # 4. CheckpointManager atomic write retries cleanly on transient sharing violations
            ckpt_dir = tmp_root / "ckpt_flaky"
            mgr = NPACheckpointManager(ckpt_dir)
            ckpt_calls = {"n": 0}

            def _flaky_ckpt_replace(s, d):
                ckpt_calls["n"] += 1
                if ckpt_calls["n"] in (2, 4):
                    err = PermissionError(errno.EACCES, "checkpoint transient lock")
                    err.winerror = 32  # type: ignore[attr-defined]
                    raise err
                return real_replace(s, d)

            with patch("npa_fl.common.config.os.replace", side_effect=_flaky_ckpt_replace), patch(
                "npa_fl.common.config.time.sleep"
            ):
                mgr.save_accepted_checkpoint(
                    self.booster_50,
                    round_id=0,
                    parent_model_version=compute_model_version(self.booster_50),
                    optimizer_config={"dp_enabled": True},
                    validation_metrics={"weighted_log_loss_mean": 0.55},
                    acceptance_reason="baseline",
                )
            self.assertTrue((ckpt_dir / "round_00_accepted" / "commit_marker.json").is_file())

            # 5. Box-Muller (+ 1.0) * 2^-53 exact IEEE-754 endpoint verification
            z_end = box_muller_from_uint64_pairs(
                np.array([[0, 0], [np.uint64(((1 << 53) - 1) << 11), 0]], dtype=np.uint64),
                1.0,
            )
            self.assertAlmostEqual(float(z_end[0]), math.sqrt(106.0 * math.log(2.0)), places=12)
            self.assertEqual(float(z_end[1]), 0.0)

            # 6. Transient WinError 5 mkdir retry + fail-closed FileExistsError on regular file
            from npa_fl.common.config import ensure_dir_with_retry
            from npa_fl.client.dp_ledger import _acquire_os_lock
            from concurrent.futures import ThreadPoolExecutor

            mkdir_target = tmp_root / "retry_mkdir_parent" / "campaign"
            real_mkdir = Path.mkdir
            mkdir_calls = {"injected": 0}

            def _flaky_mkdir(self_p, mode=0o777, parents=False, exist_ok=False):
                if Path(self_p) == mkdir_target and mkdir_calls["injected"] < 2:
                    mkdir_calls["injected"] += 1
                    err = PermissionError(errno.EACCES, "Access is denied during concurrent mkdir")
                    err.winerror = 5  # type: ignore[attr-defined]
                    raise err
                return real_mkdir(self_p, mode=mode, parents=parents, exist_ok=exist_ok)

            with patch.object(Path, "mkdir", autospec=True, side_effect=_flaky_mkdir), patch(
                "npa_fl.common.config.time.sleep"
            ):
                ensure_dir_with_retry(mkdir_target, max_attempts=6, base_delay_sec=0.001)
            self.assertEqual(mkdir_calls["injected"], 2)
            self.assertTrue(mkdir_target.is_dir())

            blocking_file = tmp_root / "not_a_directory"
            blocking_file.write_text("file", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ensure_dir_with_retry(blocking_file, max_attempts=4, base_delay_sec=0.001)

            shared_parent = tmp_root / "concurrent_shared_dir" / "campaign"
            def _lock_worker(cid: str) -> None:
                with _acquire_os_lock(shared_parent / f".{cid}.lock", timeout_sec=5.0):
                    return None

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(_lock_worker, [f"c_{i}" for i in range(6)]))
            self.assertTrue(shared_parent.is_dir())
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
