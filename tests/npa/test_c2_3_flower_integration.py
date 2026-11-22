"""
SAFARI — NPA Phase C2.3 Flower Integration, Fault-Injection, Recovery & Isolation Tests.

Covers:
  - End-to-end 3-client Flower ServerApp/ClientApp simulation & exact multi-round progression.
  - Strict client ownership and server-side architectural isolation (no access to X_client_*).
  - All 17 Section 14 fault-injection and recovery tests over real Flower Message transport.
  - Protection of immutable reference models, split manifests, and APP/ATO systems.
"""

import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flwr.app import Array, ArrayRecord, ConfigRecord, Message, RecordDict

from npa_fl.client.flower_client import BankLocalDatasetStore
from npa_fl.common.checkpointing import NPACheckpointManager
from npa_fl.common.config import (
    C2_1_MANIFESTS_DIR,
    C2_1_MODELS_DIR,
    NPA_35_FEATURES,
    NPA_PAYLOAD_CONTRACT_VERSION,
)
from npa_fl.common.leaf_interface import (
    compute_booster_topology_fingerprint,
    compute_model_version,
)
from npa_fl.common.protocol import decode_client_train_reply_content
from npa_fl.server.flower_server import load_reference_booster
from npa_fl.server.strategy import NPAServerConfig
from npa_fl.simulation.flower_runner import run_npa_flower_simulation


def _make_synthetic_partition(booster, seed: int, n_rows: int, *, shift: float = 0.0):
    rng = np.random.Generator(np.random.PCG64(seed))
    X_arr = rng.normal(shift, 1.0, size=(n_rows, len(NPA_35_FEATURES))).astype(np.float64)
    X_df = pd.DataFrame(X_arr, columns=list(NPA_35_FEATURES))
    z = 1.5 * np.asarray(booster.predict(X_df, raw_score=True), dtype=np.float64) + 0.25
    probs = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    y_arr = rng.binomial(1, probs).astype(np.float64)
    y_arr[0] = 0.0
    y_arr[1] = 1.0
    return X_df, y_arr


class TestNPAC23FlowerIntegration(unittest.TestCase):
    """Comprehensive C2.3 integration, isolation, fault-injection, and recovery tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._ref50_booster, _ = load_reference_booster("NPA_REF_LGBM_50", C2_1_MODELS_DIR)
        cls._ref50_fp = compute_booster_topology_fingerprint(cls._ref50_booster)
        cls._ref50_mv = compute_model_version(cls._ref50_booster)
        # Deterministic synthetic three-bank & validation slices (zero access to protected NPA partitions)
        cls._small_clients = {
            "client_1": _make_synthetic_partition(cls._ref50_booster, 23001, 3000, shift=-0.2),
            "client_2": _make_synthetic_partition(cls._ref50_booster, 23002, 3500, shift=0.0),
            "client_3": _make_synthetic_partition(cls._ref50_booster, 23003, 4000, shift=0.2),
        }
        cls._small_val = _make_synthetic_partition(cls._ref50_booster, 23004, 2500, shift=0.0)

    def _base_cfg(self, num_rounds: int = 1, **overrides) -> NPAServerConfig:
        params = dict(
            model_name="NPA_REF_LGBM_50",
            num_rounds=num_rounds,
            base_eta=0.5,
            normalize_by_trees=True,
            l2_reg=10.0,
            max_abs_leaf_delta_cap=0.05,
            loss_increase_tolerance=0.0,
            max_consecutive_rejections=2,
            round_timeout_sec=10.0,
            include_occupancy=True,
        )
        params.update(overrides)
        return NPAServerConfig(**params)

    def _run_small(self, cfg=None, checkpoint_dir=None, resume=False, fault_injector=None, transport_interceptor=None):
        return run_npa_flower_simulation(
            server_config=cfg or self._base_cfg(),
            checkpoint_dir=checkpoint_dir,
            resume_from_checkpoint=resume,
            fault_injector=fault_injector,
            transport_interceptor=transport_interceptor,
            client_data_overrides=self._small_clients,
            val_data_override=self._small_val,
            enforce_ownership_counts=False,
        )

    def test_01_server_architectural_isolation_no_client_data_imports(self) -> None:
        """Section 13: Verifies server modules never import BankLocalDatasetStore or load client/pool data."""
        server_files = [
            PROJECT_ROOT / "npa_fl" / "server" / "strategy.py",
            PROJECT_ROOT / "npa_fl" / "server" / "flower_server.py",
        ]
        forbidden_tokens = (
            "X_client_",
            "y_client_",
            "X_pool",
            "BankLocalDatasetStore",
            "load_client_dataset",
        )
        for sf in server_files:
            src = sf.read_text(encoding="utf-8")
            tree = ast.parse(src)
            # Strip module/class/function docstring Expr nodes before checking executable AST
            docstring_ids = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if (
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    ):
                        docstring_ids.add(id(node.body[0].value))

            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith("npa_fl.client.flower_client"),
                        f"{sf.name} must not import flower_client",
                    )
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("flower_client", alias.name)
                if isinstance(node, ast.Name):
                    for tok in forbidden_tokens:
                        self.assertNotEqual(node.id, tok, f"Forbidden symbol '{tok}' in {sf.name}")
                if isinstance(node, ast.Attribute):
                    for tok in forbidden_tokens:
                        self.assertNotEqual(node.attr, tok, f"Forbidden attr '{tok}' in {sf.name}")
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_ids:
                    for tok in forbidden_tokens:
                        self.assertNotIn(tok, node.value, f"Forbidden string '{tok}' in {sf.name}")

    def test_02_client_data_ownership_isolation_and_whitelist(self) -> None:
        """Section 4: Each bank loads only its assigned matrix/labels; unauthorized bank ID is rejected."""
        tmp = tempfile.mkdtemp(prefix="npa_c23_syn_store_")
        try:
            X_syn, y_syn = self._small_clients["client_1"]
            joblib.dump(X_syn.iloc[:400].copy(), Path(tmp) / "X_client_1.joblib")
            np.save(Path(tmp) / "y_client_1.npy", y_syn[:400].copy())
            joblib.dump(self._small_clients["client_2"][0].iloc[:400].copy(), Path(tmp) / "X_client_2.joblib")
            np.save(Path(tmp) / "y_client_2.npy", self._small_clients["client_2"][1][:400].copy())

            store = BankLocalDatasetStore(data_dir=tmp, enforce_ownership_counts=False)
            X1, y1 = store.load_client_dataset("client_1")
            self.assertEqual((len(X1), int(y1.sum())), (400, int(y_syn[:400].sum())))
            self.assertEqual(store.loaded_client_ids(), ("client_1",))
            with self.assertRaises(ValueError):
                store.load_client_dataset("client_999")

            # Strict ownership count check still catches count mismatch without reading protected data
            strict_store = BankLocalDatasetStore(data_dir=tmp, enforce_ownership_counts=True)
            with self.assertRaises(ValueError):
                strict_store.load_client_dataset("client_1")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_03_fault_missing_client_2_and_client_timeout(self) -> None:
        """Section 14: Simulates Missing Client 2 / timeout via Flower transport drop."""
        tmp = tempfile.mkdtemp(prefix="npa_c23_miss2_")
        try:
            def drop_client_2(msg, ctx, invoke):
                if ctx.node_config.get("client_id") == "client_2":
                    return None
                return invoke(msg, ctx)

            res = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                transport_interceptor=drop_client_2,
            )
            r1 = res["rounds"][0]
            self.assertFalse(r1["accepted"])
            self.assertFalse(r1["model_changed"])
            self.assertEqual(r1["resulting_model_version"], self._ref50_mv)
            self.assertTrue(any("client_2" in e or "Error" in e or "TimeoutError" in e for e in r1["errors"]))

            mgr = NPACheckpointManager(tmp)
            restored, meta, _ = mgr.load_latest_accepted_checkpoint()
            self.assertEqual(meta["round_id"], 0)
            self.assertEqual(compute_model_version(restored), self._ref50_mv)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_04_fault_duplicate_client_1_response(self) -> None:
        """Section 14: Client 2 spoofed to emit client_1 triggers duplicate rejection."""
        def spoof_c1(cid, rid, msg, ctx, content):
            if cid == "client_2":
                cfg = ConfigRecord(dict(content["config"]))
                cfg["client_id"] = "client_1"
                return Message(RecordDict({"arrays": content["arrays"], "config": cfg, "metrics": content["metrics"]}), reply_to=msg)
            return None

        res = self._run_small(fault_injector=spoof_c1)
        r1 = res["rounds"][0]
        self.assertFalse(r1["accepted"])
        self.assertFalse(r1["model_changed"])
        self.assertTrue(any("Duplicate" in e or "Missing required" in e for e in r1["errors"]))

    def test_05_fault_wrong_round_id_version_topology_leaves_contract(self) -> None:
        """
        Section 14: Tests wrong round ID, wrong model version, wrong topology fingerprint,
        wrong number of leaves, unsupported contract version, and incompatible feature contract.
        """
        mutations = [
            ("wrong_round_id", lambda cfg, arr: cfg.__setitem__("round_id", 99)),
            ("wrong_model_version", lambda cfg, arr: cfg.__setitem__("model_version", "deadbeef" * 8)),
            ("wrong_topology_fp", lambda cfg, arr: cfg.__setitem__("topology_fingerprint", "cafe" * 16)),
            ("wrong_num_leaves", lambda cfg, arr: (
                arr.__setitem__("grad_sums", Array(np.zeros(10, dtype=np.float64))),
                arr.__setitem__("hess_sums", Array(np.ones(10, dtype=np.float64))),
            )),
            ("unsupported_contract", lambda cfg, arr: cfg.__setitem__("contract_version", "npa-leaf-stats-v99")),
            ("incompatible_feature_contract", lambda cfg, arr: cfg.__setitem__("feature_contract_id", "wrong-features-v0")),
        ]
        for label, mutator in mutations:
            with self.subTest(case=label):
                def _inj(cid, rid, msg, ctx, content, m=mutator):
                    if cid == "client_1":
                        cfg = ConfigRecord(dict(content["config"]))
                        arr = ArrayRecord(dict(content["arrays"]))
                        m(cfg, arr)
                        return Message(RecordDict({"arrays": arr, "config": cfg, "metrics": content["metrics"]}), reply_to=msg)
                    return None

                res = self._run_small(fault_injector=_inj)
                r1 = res["rounds"][0]
                self.assertFalse(r1["accepted"], f"{label} should be rejected")
                self.assertFalse(r1["model_changed"], f"{label} must not mutate model")
                self.assertEqual(r1["resulting_model_version"], self._ref50_mv)

    def test_06_fault_corrupted_booster_broadcast_nonfinite_grad_neg_hess(self) -> None:
        """
        Section 14: Tests corrupted Booster broadcast (detected by client SHA-256/parser),
        nonfinite gradient array, and negative exact Hessian.
        """
        # 1. Corrupted Booster broadcast over wire
        def corrupt_bcast(msg, ctx, invoke):
            if ctx.node_config.get("client_id") == "client_3":
                bad_arr = ArrayRecord({"booster_bytes": Array(np.frombuffer(b"CORRUPT_LGBM", dtype=np.uint8))})
                bad_msg = Message(
                    RecordDict({"arrays": bad_arr, "config": msg.content["config"]}),
                    message_type=msg.metadata.message_type,
                    dst_node_id=msg.metadata.dst_node_id,
                    group_id=msg.metadata.group_id,
                )
                return invoke(bad_msg, ctx)
            return invoke(msg, ctx)

        res_bcast = self._run_small(transport_interceptor=corrupt_bcast)
        self.assertFalse(res_bcast["rounds"][0]["accepted"])
        self.assertEqual(res_bcast["final_model_version"], self._ref50_mv)

        # 2. Nonfinite gradient array
        def nonfinite_grad(cid, rid, msg, ctx, content):
            if cid == "client_1":
                arr = ArrayRecord(dict(content["arrays"]))
                g = arr["grad_sums"].numpy().copy()
                g[0] = np.nan
                arr["grad_sums"] = Array(g)
                return Message(RecordDict({"arrays": arr, "config": content["config"], "metrics": content["metrics"]}), reply_to=msg)
            return None

        res_nan = self._run_small(fault_injector=nonfinite_grad)
        self.assertFalse(res_nan["rounds"][0]["accepted"])
        self.assertFalse(res_nan["rounds"][0]["model_changed"])

        # 3. Negative exact Hessian
        def neg_hess(cid, rid, msg, ctx, content):
            if cid == "client_2":
                arr = ArrayRecord(dict(content["arrays"]))
                h = arr["hess_sums"].numpy().copy()
                h[0] = -1e-4
                arr["hess_sums"] = Array(h)
                return Message(RecordDict({"arrays": arr, "config": content["config"], "metrics": content["metrics"]}), reply_to=msg)
            return None

        res_neg = self._run_small(fault_injector=neg_hess)
        self.assertFalse(res_neg["rounds"][0]["accepted"])
        self.assertFalse(res_neg["rounds"][0]["model_changed"])

    def test_07_fault_aggregation_exception_and_rejected_candidate_rollback(self) -> None:
        """
        Section 14: Tests server aggregation exception handling and candidate rollback when
        validation objective worsens or margin-shift safety cap is violated.
        """
        tmp = tempfile.mkdtemp(prefix="npa_c23_rb_")
        try:
            # Inverted labels on validation monitor reliably trigger objective deterioration -> rollback
            X_v, y_v = self._small_val
            inverted_val = (X_v, 1 - y_v)
            res = self._run_small(
                cfg=self._base_cfg(num_rounds=3, max_consecutive_rejections=2, loss_increase_tolerance=0.0),
                checkpoint_dir=tmp,
            )
            r1_mv = res["final_model_version"]
            self.assertNotEqual(r1_mv, self._ref50_mv)

            # Now run a second simulation configured with strict margin-shift limit -> rejected + rolled back
            tmp2 = tempfile.mkdtemp(prefix="npa_c23_rb2_")
            try:
                res_rb = run_npa_flower_simulation(
                    server_config=self._base_cfg(
                        num_rounds=3,
                        max_consecutive_rejections=2,
                        max_allowed_abs_margin_shift=1e-6,
                    ),
                    checkpoint_dir=tmp2,
                    client_data_overrides=self._small_clients,
                    val_data_override=inverted_val,
                    enforce_ownership_counts=False,
                )
                self.assertEqual(len(res_rb["rounds"]), 2)
                for rr in res_rb["rounds"]:
                    self.assertFalse(rr["accepted"])
                    self.assertFalse(rr["model_changed"])
                    self.assertEqual(rr["status"], "REJECTED_ROLLED_BACK")
                self.assertEqual(res_rb["final_model_version"], self._ref50_mv)
                self.assertIsNotNone(res_rb["halted_reason"])
            finally:
                shutil.rmtree(tmp2, ignore_errors=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        # Unexpected model-version / aggregation exception guard
        import npa_fl.server.strategy as strat_mod

        orig_eval = strat_mod.evaluate_and_accept_candidate_step
        try:
            def _boom(*args, **kwargs):
                raise RuntimeError("Injected aggregation exception")

            strat_mod.evaluate_and_accept_candidate_step = _boom
            res_ex = self._run_small(cfg=self._base_cfg(num_rounds=1))
            r1 = res_ex["rounds"][0]
            self.assertFalse(r1["accepted"])
            self.assertEqual(r1["status"], "FAILED_EXCEPTION")
            self.assertEqual(res_ex["final_model_version"], self._ref50_mv)
        finally:
            strat_mod.evaluate_and_accept_candidate_step = orig_eval

    def test_08_checkpoint_restart_recovery_and_stale_replay_rejection(self) -> None:
        """
        Section 12 & 14: Verifies checkpoint persistence after Round 1, recovery on restart
        for Round 2, stale Round 1 reply replay rejection after restart, and unexpected
        tampered checkpoint SHA-256 detection.
        """
        tmp = tempfile.mkdtemp(prefix="npa_c23_ckpt_")
        try:
            captured_round1_c1 = {}

            def capture_c1(cid, rid, msg, ctx, content):
                if cid == "client_1" and rid == 1:
                    captured_round1_c1["arrays"] = ArrayRecord(dict(content["arrays"]))
                    captured_round1_c1["config"] = ConfigRecord(dict(content["config"]))
                    captured_round1_c1["metrics"] = MetricRecord_copy(content["metrics"])
                return None

            from flwr.app import MetricRecord

            def MetricRecord_copy(m):
                return MetricRecord(dict(m))

            res1 = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                fault_injector=capture_c1,
            )
            self.assertTrue(res1["rounds"][0]["accepted"])
            mv_r1 = res1["final_model_version"]
            self.assertNotEqual(mv_r1, self._ref50_mv)

            # Replay stale Round 1 response on resumed server expecting Round 2 & mv_r1
            def replay_stale(cid, rid, msg, ctx, content):
                if cid == "client_1":
                    return Message(
                        RecordDict(
                            {
                                "arrays": captured_round1_c1["arrays"],
                                "config": captured_round1_c1["config"],
                                "metrics": captured_round1_c1["metrics"],
                            }
                        ),
                        reply_to=msg,
                    )
                return None

            res_stale = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                resume=True,
                fault_injector=replay_stale,
            )
            r_stale = res_stale["rounds"][0]
            self.assertEqual(r_stale["round_id"], 2)
            self.assertEqual(r_stale["attempt_id"], 1)
            self.assertFalse(r_stale["accepted"])
            self.assertEqual(res_stale["final_model_version"], mv_r1)

            # Accepted checkpoint remains uncorrupted and next_expected_round_id stays 2 ->
            # resume cleanly and retry Round 2 (attempt 2), without skipping Round 2!
            res_resumed = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                resume=True,
            )
            r_ok = res_resumed["rounds"][0]
            self.assertEqual(r_ok["round_id"], 2)
            self.assertEqual(r_ok["attempt_id"], 2)
            self.assertTrue(r_ok["accepted"])
            self.assertNotEqual(res_resumed["final_model_version"], mv_r1)

            # Unexpected model version / corrupted artifact guard on checkpoint load
            r2_model = Path(tmp) / "round_02_accepted" / "model.txt"
            r2_model.write_text(r2_model.read_text(encoding="utf-8") + "\n# tamper", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                NPACheckpointManager(tmp).load_latest_accepted_checkpoint()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_09_verify_real_c2_3_simulation_artifacts_and_protected_hashes(self) -> None:
        """
        Verifies Stage A/B/C/D saved summaries and guarantees all frozen
        C2.1 models, manifests, and protected APP/ATO files remain unmodified.
        """
        expected_summaries = {
            "stage_a_smoke_lgbm50_r1_summary.json": 1,
            "stage_b_primary_lgbm50_r3_summary.json": 3,
            "stage_c_secondary_lgbm100_r3_summary.json": 3,
            "stage_d_ext_lgbm50_r5_summary.json": 5,
            "stage_d_ext_lgbm100_r5_summary.json": 5,
        }
        results_dir = PROJECT_ROOT / "scratch" / "npa_phase_c2_3" / "results"
        for fname, n_rounds in expected_summaries.items():
            spath = results_dir / fname
            self.assertTrue(spath.exists(), f"Missing C2.3 experiment output {spath}")
            data = json.loads(spath.read_text(encoding="utf-8"))
            self.assertEqual(data.get("notice"), "NON-PRIVATE EXPERIMENTAL")
            self.assertEqual(len(data["rounds"]), n_rounds)
            for r in data["rounds"]:
                self.assertTrue(r["accepted"], f"{fname} round {r['round_id']} was not accepted")

        protected = [
            C2_1_MODELS_DIR / "NPA_REF_LGBM_50.joblib",
            C2_1_MODELS_DIR / "NPA_REF_LGBM_100.joblib",
            C2_1_MANIFESTS_DIR / "c2_1_split_manifest.json",
            PROJECT_ROOT / "app_fl" / "orchestrator.py",
            PROJECT_ROOT / "models" / "app" / "registry_index.json",
        ]
        for p in protected:
            self.assertTrue(p.exists(), f"Missing protected file {p}")
        self.assertEqual(
            hashlib.sha256((C2_1_MODELS_DIR / "NPA_REF_LGBM_50.joblib").read_bytes()).hexdigest(),
            "c3fd45c4ec08a59ec9c165aa335ed67a453efa542ed2c9d103f35bb83c27240f",
        )
        self.assertEqual(
            hashlib.sha256((C2_1_MODELS_DIR / "NPA_REF_LGBM_100.joblib").read_bytes()).hexdigest(),
            "1b697ba8167280e209703bc133ac8d02c95173120150581267325c2369e6a969",
        )
        self.assertEqual(
            hashlib.sha256((PROJECT_ROOT / "app_fl" / "orchestrator.py").read_bytes()).hexdigest(),
            "668dbe2c657558fc4c488ab623693665c85982c155e543ce50d315aac168401f",
        )
