"""
SAFARI — NPA Phase C2.3R Targeted Remediation, Crash-Recovery, Concurrency, and
Privacy-Minimal Transport Regression Tests.

Covers all five C2.3 independent audit findings:
  - F-C23-01: Round failure before Round 1 commit & Round 2 retry progression without gaps.
  - F-C23-02: Per-attempt attempt_id + attempt_token replay protection across in-process retries and restarts.
  - F-C23-03: Thread-safe serialization of run_npa_flower_simulation & TaskIdentity preservation.
  - F-C23-04: Server-authoritative privacy-minimal transport enforcement & dp_enabled=True guards.
  - F-C23-05: Strict decode-time dtype enforcement & atomic staged checkpoint persistence rollback.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common.serde import message_from_proto, message_to_proto
from flwr.supercore.task_identity import TaskIdentity

from npa_fl.client.local_trainer import compute_local_leaf_statistics
from npa_fl.common.checkpointing import NPACheckpointManager
from npa_fl.common.config import (
    C2_1_MODELS_DIR,
    NPA_35_FEATURES,
    NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE,
    NPA_TRANSPORT_MODE_PRIVACY_MINIMAL,
)
from npa_fl.common.leaf_interface import (
    compute_booster_topology_fingerprint,
    compute_model_version,
)
from npa_fl.common.payload_validator import PRIVACY_MINIMAL_FORBIDDEN_FIELDS
from npa_fl.common.protocol import (
    decode_client_train_reply_content,
    encode_client_train_reply_content,
)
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


class TestNPAC23RRemediation(unittest.TestCase):
    """Comprehensive C2.3R regression and fault-injection test suite."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._ref50_booster, _ = load_reference_booster("NPA_REF_LGBM_50", C2_1_MODELS_DIR)
        cls._ref50_mv = compute_model_version(cls._ref50_booster)
        cls._ref50_fp = compute_booster_topology_fingerprint(cls._ref50_booster)
        # Deterministic synthetic three-bank & validation slices (zero access to protected NPA partitions)
        cls._small_clients = {
            "client_1": _make_synthetic_partition(cls._ref50_booster, 23101, 3000, shift=-0.2),
            "client_2": _make_synthetic_partition(cls._ref50_booster, 23102, 3500, shift=0.0),
            "client_3": _make_synthetic_partition(cls._ref50_booster, 23103, 4000, shift=0.2),
        }
        cls._small_val = _make_synthetic_partition(cls._ref50_booster, 23104, 2500, shift=0.0)

    def _base_cfg(self, num_rounds: int = 1, **overrides) -> NPAServerConfig:
        params = dict(
            model_name="NPA_REF_LGBM_50",
            num_rounds=num_rounds,
            base_eta=0.5,
            normalize_by_trees=True,
            l2_reg=10.0,
            max_abs_leaf_delta_cap=0.05,
            loss_increase_tolerance=0.0,
            max_consecutive_rejections=3,
            round_timeout_sec=10.0,
            include_occupancy=True,
        )
        params.update(overrides)
        return NPAServerConfig(**params)

    def _run_small(
        self,
        cfg=None,
        checkpoint_dir=None,
        resume=False,
        fault_injector=None,
        transport_interceptor=None,
        lock_timeout_sec=None,
    ):
        return run_npa_flower_simulation(
            server_config=cfg or self._base_cfg(),
            checkpoint_dir=checkpoint_dir,
            resume_from_checkpoint=resume,
            fault_injector=fault_injector,
            transport_interceptor=transport_interceptor,
            client_data_overrides=self._small_clients,
            val_data_override=self._small_val,
            enforce_ownership_counts=False,
            lock_timeout_sec=lock_timeout_sec,
        )

    def test_01_round1_prefail_preserves_round0_and_restarts_cleanly(self) -> None:
        """F-C23-01: Round 1 abort before R0->R1 commit must preserve next_expected_round_id=1 and retry cleanly."""
        tmp = tempfile.mkdtemp(prefix="npa_c23r_r1fail_")
        try:
            def drop_c2_once(msg, ctx, invoke_fn):
                if ctx.node_config.get("client_id") == "client_2":
                    return None
                return invoke_fn(msg, ctx)

            res_fail = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                transport_interceptor=drop_c2_once,
            )
            self.assertEqual(res_fail["rounds"][0]["round_id"], 1)
            self.assertEqual(res_fail["rounds"][0]["attempt_id"], 1)
            self.assertFalse(res_fail["rounds"][0]["accepted"])
            self.assertEqual(res_fail["final_model_version"], self._ref50_mv)

            ckpt = NPACheckpointManager(tmp)
            state = ckpt.read_state()
            self.assertEqual(state["last_accepted_round"], 0)
            self.assertEqual(state["next_expected_round_id"], 1)
            self.assertTrue((Path(tmp) / "round_01_attempt_01_rejected" / "rejection_record.json").exists())

            res_retry = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                resume=True,
            )
            r_ok = res_retry["rounds"][0]
            self.assertEqual(r_ok["round_id"], 1)
            self.assertEqual(r_ok["attempt_id"], 2)
            self.assertTrue(r_ok["accepted"])
            self.assertNotEqual(res_retry["final_model_version"], self._ref50_mv)
            self.assertTrue((Path(tmp) / "round_01_accepted" / "commit_marker.json").exists())
            self.assertEqual(ckpt.read_state()["next_expected_round_id"], 2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_02_same_round_stale_attempt_token_replay_and_contiguous_lineage(self) -> None:
        """F-C23-02 & F-C23-01: Reject same-round/same-model_version replay from attempt 1 on attempt 2, then succeed on attempt 3."""
        tmp = tempfile.mkdtemp(prefix="npa_c23r_replay_")
        try:
            # Step A: Run Round 1 cleanly -> mv_r1 committed
            res1 = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp)
            self.assertTrue(res1["rounds"][0]["accepted"])
            mv_r1 = res1["final_model_version"]

            # Step B: Attempt 1 of Round 2 builds valid replies for (round=2, model_version=mv_r1), capture c1 then abort c3
            captured_attempt1_c1 = {}

            def capture_and_fail_r2_a1(cid, rid, msg, ctx, content):
                if cid == "client_1":
                    captured_attempt1_c1["arrays"] = ArrayRecord(dict(content["arrays"]))
                    captured_attempt1_c1["config"] = ConfigRecord(dict(content["config"]))
                    captured_attempt1_c1["metrics"] = MetricRecord(dict(content["metrics"]))
                if cid == "client_3":
                    cfg = ConfigRecord(dict(content["config"]))
                    cfg["round_id"] = 99
                    return Message(
                        RecordDict({"arrays": content["arrays"], "config": cfg, "metrics": content["metrics"]}),
                        reply_to=msg,
                    )
                return None

            res_a1 = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                resume=True,
                fault_injector=capture_and_fail_r2_a1,
            )
            self.assertFalse(res_a1["rounds"][0]["accepted"])
            self.assertEqual(res_a1["rounds"][0]["round_id"], 2)
            self.assertEqual(res_a1["rounds"][0]["attempt_id"], 1)

            # Verify captured attempt 1 reply genuinely matches Round 2 and mv_r1
            self.assertEqual(int(captured_attempt1_c1["config"]["round_id"]), 2)
            self.assertEqual(str(captured_attempt1_c1["config"]["model_version"]), mv_r1)
            self.assertEqual(int(captured_attempt1_c1["config"]["attempt_id"]), 1)

            # Step C: Resume for Round 2 Attempt 2, replay c1's exact attempt 1 message (same round=2 & mv_r1, stale token!)
            def replay_same_round_stale_token(cid, rid, msg, ctx, content):
                if cid == "client_1":
                    return Message(
                        RecordDict(
                            {
                                "arrays": captured_attempt1_c1["arrays"],
                                "config": captured_attempt1_c1["config"],
                                "metrics": captured_attempt1_c1["metrics"],
                            }
                        ),
                        reply_to=msg,
                    )
                return None

            res_a2 = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                resume=True,
                fault_injector=replay_same_round_stale_token,
            )
            r_a2 = res_a2["rounds"][0]
            self.assertFalse(r_a2["accepted"])
            self.assertEqual(r_a2["round_id"], 2)
            self.assertEqual(r_a2["attempt_id"], 2)
            self.assertIn("attempt", " ".join(r_a2["errors"]).lower())
            self.assertTrue((Path(tmp) / "round_02_attempt_02_rejected" / "rejection_record.json").exists())

            # Step D: Resume for Round 2 Attempt 3 cleanly, verify Round 2 + Round 3 succeed with contiguous lineage 0->1->2->3
            res_a3 = self._run_small(
                cfg=self._base_cfg(num_rounds=2),
                checkpoint_dir=tmp,
                resume=True,
            )
            self.assertEqual(len(res_a3["rounds"]), 2)
            self.assertEqual(res_a3["rounds"][0]["round_id"], 2)
            self.assertEqual(res_a3["rounds"][0]["attempt_id"], 3)
            self.assertTrue(res_a3["rounds"][0]["accepted"])
            self.assertEqual(res_a3["rounds"][1]["round_id"], 3)
            self.assertEqual(res_a3["rounds"][1]["attempt_id"], 1)
            self.assertTrue(res_a3["rounds"][1]["accepted"])

            ckpt = NPACheckpointManager(tmp)
            state = ckpt.read_state()
            self.assertEqual(state["last_accepted_round"], 3)
            self.assertEqual(state["next_expected_round_id"], 4)
            accepted_rounds = [r["round_id"] for r in state["round_records"] if r["status"] == "ACCEPTED"]
            self.assertEqual(accepted_rounds, [0, 1, 2, 3])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_03_in_process_same_round_retry_completes_contiguous_rounds(self) -> None:
        """F-C23-01: Single run(num_rounds=3) where R2 attempt 1 aborts should retry R2 as attempt 2, yielding rounds [1, 2, 2, 3]."""
        attempt_counter = {"r2_c2": 0}

        def abort_r2_first_attempt(cid, rid, msg, ctx, content):
            if rid == 2 and cid == "client_2":
                attempt_counter["r2_c2"] += 1
                if attempt_counter["r2_c2"] == 1:
                    cfg = ConfigRecord(dict(content["config"]))
                    cfg["model_version"] = "bad_mv_once"
                    return Message(
                        RecordDict({"arrays": content["arrays"], "config": cfg, "metrics": content["metrics"]}),
                        reply_to=msg,
                    )
            return None

        res = self._run_small(
            cfg=self._base_cfg(num_rounds=4, max_consecutive_rejections=2),
            fault_injector=abort_r2_first_attempt,
        )
        rounds = res["rounds"]
        self.assertEqual(len(rounds), 4)
        self.assertEqual([r["round_id"] for r in rounds], [1, 2, 2, 3])
        self.assertEqual([r["attempt_id"] for r in rounds], [1, 1, 2, 1])
        self.assertEqual([r["accepted"] for r in rounds], [True, False, True, True])
        self.assertIsNone(res["halted_reason"])

    def test_04_privacy_minimal_wire_inspection_and_client_tamper_rejection(self) -> None:
        """F-C23-04: Verify privacy_minimal strips diagnostics on wire Protobuf and rejects client flag spoofing/smuggling."""
        captured_wire_protos = []

        def inspect_wire(msg, ctx, invoke_fn):
            reply = invoke_fn(msg, ctx)
            proto = message_to_proto(reply)
            captured_wire_protos.append((str(ctx.node_config.get("client_id")), reply, proto))
            return reply

        cfg_min = self._base_cfg(
            num_rounds=1,
            include_occupancy=False,
            transport_privacy_mode=NPA_TRANSPORT_MODE_PRIVACY_MINIMAL,
        )
        res = self._run_small(cfg=cfg_min, transport_interceptor=inspect_wire)
        self.assertTrue(res["rounds"][0]["accepted"])
        self.assertEqual(len(captured_wire_protos), 3)

        # Inspect both RecordDict and serialized Protobuf wire bytes/fields
        for cid, reply, proto in captured_wire_protos:
            rd = reply.content
            self.assertEqual(sorted(rd["arrays"].keys()), ["grad_sums", "hess_sums"])
            self.assertEqual(len(rd["metrics"]), 0, f"{cid} MetricRecord must be empty in privacy_minimal mode")
            cfg_keys = set(rd["config"].keys())
            self.assertFalse(
                cfg_keys & PRIVACY_MINIMAL_FORBIDDEN_FIELDS,
                f"{cid} ConfigRecord leaked forbidden fields: {cfg_keys & PRIVACY_MINIMAL_FORBIDDEN_FIELDS}",
            )
            rt_proto = message_from_proto(proto)
            rt_rd = rt_proto.content
            self.assertEqual(sorted(rt_rd["arrays"].keys()), ["grad_sums", "hess_sums"])
            self.assertEqual(len(rt_rd["metrics"]), 0)
            wire_cfg_keys = set(rt_rd["config"].keys())
            wire_dp_keys = set(json.loads(str(rt_rd["config"].get("dp_metadata_json", "{}"))).keys())
            self.assertFalse(bool(rd["config"]["include_occupancy"]))
            for forbidden in PRIVACY_MINIMAL_FORBIDDEN_FIELDS:
                self.assertNotIn(forbidden, rt_rd["arrays"].keys(), f"{cid} proto ArrayRecord leaked '{forbidden}'")
                self.assertNotIn(forbidden, rt_rd["metrics"].keys(), f"{cid} proto MetricRecord leaked '{forbidden}'")
                self.assertNotIn(forbidden, wire_cfg_keys, f"{cid} proto ConfigRecord leaked '{forbidden}'")
                self.assertNotIn(forbidden, wire_dp_keys, f"{cid} proto dp_metadata leaked '{forbidden}'")

        # Client attempts to override/spoof include_occupancy=True and smuggle MetricRecord -> server must reject
        def spoof_and_smuggle(cid, rid, msg, ctx, content):
            if cid == "client_1":
                cfg = ConfigRecord(dict(content["config"]))
                cfg["include_occupancy"] = True
                cfg["transport_privacy_mode"] = NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE
                smuggled_metrics = MetricRecord({"grad_l2_norm": 42.0, "num_samples": 5000})
                return Message(
                    RecordDict({"arrays": content["arrays"], "config": cfg, "metrics": smuggled_metrics}),
                    reply_to=msg,
                )
            return None

        res_spoof = self._run_small(cfg=cfg_min, fault_injector=spoof_and_smuggle)
        self.assertFalse(res_spoof["rounds"][0]["accepted"])
        self.assertEqual(res_spoof["final_model_version"], self._ref50_mv)

        # Client attempts to smuggle disallowed keys in dp_metadata_json -> server must reject
        def smuggle_dp_meta(cid, rid, msg, ctx, content):
            if cid == "client_2":
                cfg = ConfigRecord(dict(content["config"]))
                cfg["dp_metadata_json"] = json.dumps({"num_samples": 5000, "grad_mean": 0.1})
                return Message(
                    RecordDict({"arrays": content["arrays"], "config": cfg, "metrics": content["metrics"]}),
                    reply_to=msg,
                )
            return None

        res_dp_meta = self._run_small(cfg=cfg_min, fault_injector=smuggle_dp_meta)
        self.assertFalse(res_dp_meta["rounds"][0]["accepted"])

        # dp_enabled=True with include_occupancy=True or legacy mode MUST fail closed
        with self.assertRaises(ValueError):
            self._base_cfg(include_occupancy=True, dp_enabled=True)
        with self.assertRaises(ValueError):
            self._base_cfg(
                include_occupancy=False,
                dp_enabled=True,
                transport_privacy_mode=NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE,
            )

    def test_05_concurrency_lock_failfast_timeout_and_taskidentity_restore(self) -> None:
        """F-C23-03: Two concurrent calls serialize cleanly; lock_timeout_sec=0 fails fast while busy; TaskIdentity is restored."""
        sentinel_tid, sentinel_rid, sentinel_nid = 1111, 2222, 3333
        TaskIdentity.task_id = sentinel_tid
        TaskIdentity.run_id = sentinel_rid
        TaskIdentity.node_id = sentinel_nid

        entered = threading.Event()
        release_blocker = threading.Event()

        def slow_interceptor(msg, ctx, invoke_fn):
            if ctx.node_config.get("client_id") == "client_1":
                entered.set()
                release_blocker.wait(timeout=5.0)
            return invoke_fn(msg, ctx)

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut1 = pool.submit(
                self._run_small,
                self._base_cfg(num_rounds=1),
                None,
                False,
                None,
                slow_interceptor,
                None,
            )
            self.assertTrue(entered.wait(timeout=5.0))
            with self.assertRaises(TimeoutError):
                self._run_small(cfg=self._base_cfg(num_rounds=1), lock_timeout_sec=0.0)
            fut2 = pool.submit(
                self._run_small,
                self._base_cfg(num_rounds=1),
                None,
                False,
                None,
                None,
                15.0,
            )
            time.sleep(0.05)
            release_blocker.set()
            r1 = fut1.result(timeout=15.0)
            r2 = fut2.result(timeout=15.0)

        self.assertTrue(r1["rounds"][0]["accepted"])
        self.assertTrue(r2["rounds"][0]["accepted"])
        self.assertEqual(TaskIdentity.task_id, sentinel_tid)
        self.assertEqual(TaskIdentity.run_id, sentinel_rid)
        self.assertEqual(TaskIdentity.node_id, sentinel_nid)

    def test_06_strict_wire_decoder_rejects_float32_int32_uint64_after_proto_roundtrip(self) -> None:
        """F-C23-05: Strict decode-time dtype enforcement after real Flower Protobuf serialization round-trip."""
        X_c1, y_c1 = self._small_clients["client_1"]
        stats = compute_local_leaf_statistics(
            model_or_booster=self._ref50_booster,
            X_client=X_c1,
            y_client=y_c1,
            client_id="client_1",
            round_id=1,
        )
        valid_rd = encode_client_train_reply_content(
            stats=stats,
            include_occupancy=True,
            attempt_id=1,
            attempt_token="tok_dtype_test",
        )

        def _roundtrip(rd: RecordDict) -> RecordDict:
            TaskIdentity.task_id = 1
            TaskIdentity.run_id = 1
            TaskIdentity.node_id = 1
            try:
                return message_from_proto(
                    message_to_proto(Message(rd, dst_node_id=1, message_type="train"))
                ).content
            finally:
                TaskIdentity.task_id = None
                TaskIdentity.run_id = None
                TaskIdentity.node_id = None

        # Float32 grad_sums after proto round-trip
        rd_f32 = RecordDict(
            {
                "arrays": ArrayRecord(
                    {
                        "grad_sums": Array(stats.grad_sums.astype(np.float32)),
                        "hess_sums": Array(stats.hess_sums.astype(np.float64)),
                        "occupancy": Array(stats.occupancy.astype(np.int64)),
                    }
                ),
                "config": ConfigRecord(dict(valid_rd["config"])),
                "metrics": MetricRecord(dict(valid_rd["metrics"])),
            }
        )
        rt_f32 = _roundtrip(rd_f32)
        with self.assertRaises(ValueError) as ctx_f32:
            decode_client_train_reply_content(rt_f32)
        self.assertIn("float64", str(ctx_f32.exception))

        # Int32 occupancy after proto round-trip
        rd_i32 = RecordDict(
            {
                "arrays": ArrayRecord(
                    {
                        "grad_sums": Array(stats.grad_sums.astype(np.float64)),
                        "hess_sums": Array(stats.hess_sums.astype(np.float64)),
                        "occupancy": Array(stats.occupancy.astype(np.int32)),
                    }
                ),
                "config": ConfigRecord(dict(valid_rd["config"])),
                "metrics": MetricRecord(dict(valid_rd["metrics"])),
            }
        )
        rt_i32 = _roundtrip(rd_i32)
        with self.assertRaises(ValueError) as ctx_i32:
            decode_client_train_reply_content(rt_i32)
        self.assertIn("int64", str(ctx_i32.exception))

        # Uint64 occupancy after proto round-trip
        rd_u64 = RecordDict(
            {
                "arrays": ArrayRecord(
                    {
                        "grad_sums": Array(stats.grad_sums.astype(np.float64)),
                        "hess_sums": Array(stats.hess_sums.astype(np.float64)),
                        "occupancy": Array(stats.occupancy.astype(np.uint64)),
                    }
                ),
                "config": ConfigRecord(dict(valid_rd["config"])),
                "metrics": MetricRecord(dict(valid_rd["metrics"])),
            }
        )
        rt_u64 = _roundtrip(rd_u64)
        with self.assertRaises(ValueError) as ctx_u64:
            decode_client_train_reply_content(rt_u64)
        self.assertIn("int64", str(ctx_u64.exception))

    def test_07_checkpoint_write_failure_and_staging_crash_recovery(self) -> None:
        """F-C23-05: Checkpoint write failure prevents in-memory promotion; partial staging/uncommitted dirs never corrupt recovery."""
        tmp = tempfile.mkdtemp(prefix="npa_c23r_ckpt_fail_")
        try:
            orig_save = NPACheckpointManager.save_accepted_checkpoint

            def fail_on_round2(self_mgr, booster_or_model, round_id, *args, **kwargs):
                if int(round_id) == 2:
                    raise OSError("Simulated disk write failure before commit")
                return orig_save(self_mgr, booster_or_model, round_id, *args, **kwargs)

            with patch.object(NPACheckpointManager, "save_accepted_checkpoint", new=fail_on_round2):
                res = self._run_small(
                    cfg=self._base_cfg(num_rounds=2, max_consecutive_rejections=3),
                    checkpoint_dir=tmp,
                )

            self.assertEqual(len(res["rounds"]), 2)
            self.assertTrue(res["rounds"][0]["accepted"])
            self.assertFalse(res["rounds"][1]["accepted"])
            self.assertEqual(res["rounds"][1]["status"], "FAILED_CHECKPOINT_PERSISTENCE")
            # In-memory model must remain at Round 1 model version, NOT the rejected Round 2 candidate
            mv_r1 = res["rounds"][0]["resulting_model_version"]
            self.assertEqual(res["final_model_version"], mv_r1)

            ckpt = NPACheckpointManager(tmp)
            self.assertEqual(ckpt.read_state()["last_accepted_round"], 1)
            self.assertEqual(ckpt.read_state()["next_expected_round_id"], 2)

            # Simulate interrupted staging dir and partial round_02_accepted without commit_marker.json
            (Path(tmp) / ".staging_round_02_accepted_deadbeef").mkdir(parents=True, exist_ok=True)
            partial_r2 = Path(tmp) / "round_02_accepted"
            partial_r2.mkdir(parents=True, exist_ok=True)
            (partial_r2 / "model.txt").write_text("corrupt_partial", encoding="utf-8")

            booster_restored, meta_restored, state_restored = ckpt.load_latest_accepted_checkpoint()
            self.assertEqual(int(meta_restored["round_id"]), 1)
            self.assertEqual(compute_model_version(booster_restored), mv_r1)
            self.assertEqual(int(state_restored["next_expected_round_id"]), 2)

            # Clean resume overwrites uncommitted partial dir and completes Round 2 atomically
            res_recover = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                resume=True,
            )
            self.assertTrue(res_recover["rounds"][0]["accepted"])
            self.assertEqual(res_recover["rounds"][0]["round_id"], 2)
            self.assertTrue((Path(tmp) / "round_02_accepted" / "commit_marker.json").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_08_round2_validation_loss_rejection_restarts_and_recovers(self) -> None:
        """Section 9: Round 2 rejected on validation-loss increase preserves Round 1 and recovers on restart as Round 2 Attempt 2."""
        tmp = tempfile.mkdtemp(prefix="npa_c23r_val_rej_")
        try:
            res1 = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp)
            self.assertTrue(res1["rounds"][0]["accepted"])
            mv_r1 = res1["final_model_version"]

            res_rej = self._run_small(
                cfg=self._base_cfg(
                    num_rounds=1,
                    base_eta=15.0,
                    max_abs_leaf_delta_cap=1.0,
                    loss_increase_tolerance=0.0,
                ),
                checkpoint_dir=tmp,
                resume=True,
            )
            r_rej = res_rej["rounds"][0]
            self.assertEqual(r_rej["round_id"], 2)
            self.assertEqual(r_rej["attempt_id"], 1)
            self.assertEqual(r_rej["status"], "REJECTED_ROLLED_BACK")
            self.assertFalse(r_rej["accepted"])
            self.assertEqual(res_rej["final_model_version"], mv_r1)

            ckpt = NPACheckpointManager(tmp)
            state = ckpt.read_state()
            self.assertEqual(state["last_accepted_round"], 1)
            self.assertEqual(state["next_expected_round_id"], 2)

            res_ok = self._run_small(
                cfg=self._base_cfg(num_rounds=1),
                checkpoint_dir=tmp,
                resume=True,
            )
            r_ok = res_ok["rounds"][0]
            self.assertEqual(r_ok["round_id"], 2)
            self.assertEqual(r_ok["attempt_id"], 2)
            self.assertTrue(r_ok["accepted"])
            self.assertNotEqual(res_ok["final_model_version"], mv_r1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_09_concurrency_lock_releases_after_exception(self) -> None:
        """F-C23-03: Exception inside simulation runner must release _SIMULATION_RUNTIME_LOCK cleanly."""
        with patch(
            "npa_fl.simulation.flower_runner.load_reference_booster",
            side_effect=RuntimeError("Injected runner setup failure"),
        ):
            with self.assertRaises(RuntimeError):
                run_npa_flower_simulation(
                    server_config=self._base_cfg(num_rounds=1),
                    client_data_overrides=self._small_clients,
                    val_data_override=self._small_val,
                    enforce_ownership_counts=False,
                )

        # Immediate non-blocking acquisition proves the lock was released
        res_after = self._run_small(cfg=self._base_cfg(num_rounds=1), lock_timeout_sec=0.0)
        self.assertTrue(res_after["rounds"][0]["accepted"])

    def test_10_live_flower_transport_rejects_float32_and_int32_arrays(self) -> None:
        """F-C23-04: End-to-end Flower ServerApp rejects float32 grad_sums and int32 occupancy on wire."""
        def f32_inj(cid, rid, msg, ctx, content):
            if cid == "client_1":
                arr = ArrayRecord(dict(content["arrays"]))
                arr["grad_sums"] = Array(content["arrays"]["grad_sums"].numpy().astype(np.float32))
                return Message(
                    RecordDict({"arrays": arr, "config": content["config"], "metrics": content["metrics"]}),
                    reply_to=msg,
                )
            return None

        res_f32 = self._run_small(cfg=self._base_cfg(num_rounds=1), fault_injector=f32_inj)
        self.assertFalse(res_f32["rounds"][0]["accepted"])
        self.assertEqual(res_f32["final_model_version"], self._ref50_mv)
        self.assertTrue(any("float64" in e for e in res_f32["rounds"][0]["errors"]))

        def i32_occ_inj(cid, rid, msg, ctx, content):
            if cid == "client_2":
                arr = ArrayRecord(dict(content["arrays"]))
                arr["occupancy"] = Array(content["arrays"]["occupancy"].numpy().astype(np.int32))
                return Message(
                    RecordDict({"arrays": arr, "config": content["config"], "metrics": content["metrics"]}),
                    reply_to=msg,
                )
            return None

        res_i32 = self._run_small(cfg=self._base_cfg(num_rounds=1), fault_injector=i32_occ_inj)
        self.assertFalse(res_i32["rounds"][0]["accepted"])
        self.assertEqual(res_i32["final_model_version"], self._ref50_mv)
        self.assertTrue(any("int64" in e for e in res_i32["rounds"][0]["errors"]))


if __name__ == "__main__":
    unittest.main()
