"""
SAFARI — NPA Phase C2.3R-2 Targeted Remediation Test Suite.

Covers all four C2.3R independent audit findings:
  - F-C23R-01: Transactional checkpoint recovery & 12-case crash-injection matrix (A-L).
  - F-C23R-02: Durable pre-broadcast attempt reservations & non-reuse after mid-attempt crash.
  - F-C23R-03: Strict dp_metadata scalar cross-validation & legacy/direct schema whitelists.
  - F-C23R-04: Per-client attempt_token isolation & Flower src_node_id <-> client_id binding (11 cases).
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Tuple
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.common.serde import message_from_proto, message_to_proto
from flwr.supercore.task_identity import TaskIdentity

from npa_fl.client.local_trainer import compute_local_leaf_statistics
from npa_fl.common import checkpointing as ckpt_mod
from npa_fl.common.checkpointing import NPACheckpointManager
from npa_fl.common.config import (
    C2_1_MODELS_DIR,
    NPA_35_FEATURES,
    NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE,
    NPA_TRANSPORT_MODE_PRIVACY_MINIMAL,
    REFERENCE_SCALE_POS_WEIGHT,
)
from npa_fl.common.leaf_interface import (
    compute_booster_topology_fingerprint,
    compute_model_version,
)
from npa_fl.common.payload_validator import (
    build_expected_payload_spec,
    validate_client_payload,
)
from npa_fl.common.protocol import (
    decode_client_train_reply_content,
    encode_client_train_reply_content,
)
from npa_fl.server.flower_server import load_reference_booster
from npa_fl.server.strategy import NPAServerConfig, NPASufficientStatsStrategy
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


class _SimulatedCrash(RuntimeError):
    """Sentinel exception representing sudden process crash at an exact crash point."""


class _DummyGrid:
    """Lightweight Grid stub exposing registered SuperNode IDs for unit strategy testing."""

    def __init__(self, node_ids):
        self._node_ids = list(node_ids)

    def get_node_ids(self):
        return list(self._node_ids)


class TestNPAC23R2Remediation(unittest.TestCase):
    """Comprehensive C2.3R-2 transactional recovery, reservation, schema, and identity test suite."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._ref50_booster, _ = load_reference_booster("NPA_REF_LGBM_50", C2_1_MODELS_DIR)
        cls._ref50_mv = compute_model_version(cls._ref50_booster)
        cls._ref50_fp = compute_booster_topology_fingerprint(cls._ref50_booster)
        # Deterministic synthetic three-bank & validation slices (zero access to protected NPA partitions)
        cls._clients = {
            "client_1": _make_synthetic_partition(cls._ref50_booster, 23201, 3500, shift=-0.2),
            "client_2": _make_synthetic_partition(cls._ref50_booster, 23202, 4000, shift=0.0),
            "client_3": _make_synthetic_partition(cls._ref50_booster, 23203, 4500, shift=0.2),
        }
        cls._val = _make_synthetic_partition(cls._ref50_booster, 23204, 3000, shift=0.0)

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
    ):
        return run_npa_flower_simulation(
            server_config=cfg or self._base_cfg(),
            checkpoint_dir=checkpoint_dir,
            resume_from_checkpoint=resume,
            client_data_overrides=self._clients,
            val_data_override=self._val,
            enforce_ownership_counts=False,
            fault_injector=fault_injector,
            transport_interceptor=transport_interceptor,
        )

    def _make_valid_reply_content(
        self,
        client_id: str = "client_1",
        round_id: int = 1,
        attempt_id: int = 1,
        attempt_token: str = "tok_test_c1",
        include_occupancy: bool = False,
        transport_privacy_mode: str = NPA_TRANSPORT_MODE_PRIVACY_MINIMAL,
    ) -> Tuple[Any, RecordDict]:
        X_c, y_c = self._clients[client_id]
        stats = compute_local_leaf_statistics(
            model_or_booster=self._ref50_booster,
            X_client=X_c,
            y_client=y_c,
            client_id=client_id,
            round_id=round_id,
            scale_pos_weight=REFERENCE_SCALE_POS_WEIGHT,
        )
        rd = encode_client_train_reply_content(
            stats=stats,
            include_occupancy=include_occupancy,
            client_compute_sec=0.01,
            attempt_id=attempt_id,
            attempt_token=attempt_token,
            transport_privacy_mode=transport_privacy_mode,
        )
        return stats, rd

    @staticmethod
    def _save_task_identity() -> dict:
        prev = {}
        for k in ("task_id", "run_id", "node_id"):
            try:
                prev[k] = getattr(TaskIdentity, k)
            except Exception:
                prev[k] = None
        return prev

    @staticmethod
    def _restore_task_identity(prev: dict) -> None:
        for k, v in prev.items():
            if v is not None:
                setattr(TaskIdentity, k, v)
            else:
                setattr(TaskIdentity, f"_{k}", None)

    @classmethod
    def _proto_roundtrip(cls, content: RecordDict, src_node_id: int = 1001, dst_node_id: int = 1) -> Message:
        """Serializes RecordDict through Flower Protobuf Message wire format with TaskIdentity guard."""
        prev = cls._save_task_identity()
        try:
            TaskIdentity.task_id = 1
            TaskIdentity.run_id = 1
            TaskIdentity.node_id = dst_node_id
            req = Message(RecordDict(), message_type=MessageType.TRAIN, dst_node_id=src_node_id)
            TaskIdentity.node_id = src_node_id
            rep = Message(content=content, reply_to=req)
            rt = message_from_proto(message_to_proto(rep))
            return rt
        finally:
            cls._restore_task_identity(prev)

    # =========================================================================
    # F-C23R-01: 12-Case Transactional Crash-Injection Matrix (Cases A - L)
    # =========================================================================

    def test_01_f_c23r_01_crash_matrix_cases_a_through_f_staging_and_roll_forward(self) -> None:
        """F-C23R-01 Cases A-F: Crash before/during staging, at os.replace, and after os.replace before state update."""
        # --- Case A: Crash before staging begins ---
        tmp_a = tempfile.mkdtemp(prefix="npa_c23r2_caseA_")
        try:
            res1 = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_a)
            self.assertTrue(res1["rounds"][0]["accepted"])
            mv_r1 = res1["final_model_version"]

            orig_save = NPACheckpointManager.save_accepted_checkpoint

            def crash_before_staging(mgr, *args, **kwargs):
                if int(args[1] if len(args) > 1 else kwargs["round_id"]) == 2:
                    raise _SimulatedCrash("Case A: crash before staging")
                return orig_save(mgr, *args, **kwargs)

            with patch.object(NPACheckpointManager, "save_accepted_checkpoint", new=crash_before_staging):
                res_crash = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_a, resume=True)
                self.assertEqual(res_crash["rounds"][0]["status"], "FAILED_CHECKPOINT_PERSISTENCE")

            ckpt = NPACheckpointManager(tmp_a)
            b, meta, state = ckpt.load_latest_accepted_checkpoint()
            self.assertEqual(int(meta["round_id"]), 1)
            self.assertEqual(int(state["next_expected_round_id"]), 2)
            self.assertEqual(compute_model_version(b), mv_r1)
            res_ok = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_a, resume=True)
            self.assertEqual(int(res_ok["rounds"][0]["round_id"]), 2)
            self.assertTrue(res_ok["rounds"][0]["accepted"])
        finally:
            shutil.rmtree(tmp_a, ignore_errors=True)

        # --- Cases B, C, D: Partial .staging_round_02_accepted_* artifacts ignored ---
        for case_label, create_files in (
            ("B_empty_staging", lambda sdir: None),
            (
                "C_staging_before_commit_marker",
                lambda sdir: (
                    (sdir / "model.txt").write_text("partial", encoding="utf-8"),
                    (sdir / "checkpoint_meta.json").write_text("{}", encoding="utf-8"),
                ),
            ),
            (
                "D_staging_with_commit_marker_before_replace",
                lambda sdir: (
                    (sdir / "model.txt").write_text("partial", encoding="utf-8"),
                    (sdir / "checkpoint_meta.json").write_text("{}", encoding="utf-8"),
                    (sdir / "commit_marker.json").write_text('{"status":"COMMITTED"}', encoding="utf-8"),
                ),
            ),
        ):
            tmp_bcd = tempfile.mkdtemp(prefix=f"npa_c23r2_case{case_label}_")
            try:
                res1 = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_bcd)
                mv_r1 = res1["final_model_version"]
                staging = Path(tmp_bcd) / ".staging_round_02_accepted_deadbeef"
                staging.mkdir(parents=True, exist_ok=True)
                create_files(staging)

                ckpt = NPACheckpointManager(tmp_bcd)
                b, meta, state = ckpt.load_latest_accepted_checkpoint()
                self.assertEqual(int(meta["round_id"]), 1, msg=case_label)
                self.assertEqual(int(state["next_expected_round_id"]), 2, msg=case_label)
                self.assertEqual(compute_model_version(b), mv_r1, msg=case_label)

                res2 = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_bcd, resume=True)
                self.assertEqual(int(res2["rounds"][0]["round_id"]), 2, msg=case_label)
                self.assertTrue(res2["rounds"][0]["accepted"], msg=case_label)
            finally:
                shutil.rmtree(tmp_bcd, ignore_errors=True)

        # --- Case E: Simulated failure at os.replace ---
        tmp_e = tempfile.mkdtemp(prefix="npa_c23r2_caseE_")
        try:
            res1 = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_e)
            mv_r1 = res1["final_model_version"]
            orig_replace = os.replace

            def fail_replace_r2(src, dst, *args, **kwargs):
                if "round_02_accepted" in str(dst):
                    raise OSError("Case E: simulated failure during os.replace")
                return orig_replace(src, dst, *args, **kwargs)

            with patch.object(ckpt_mod.os, "replace", side_effect=fail_replace_r2):
                res_e = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_e, resume=True)
                self.assertFalse(res_e["rounds"][0]["accepted"])
                self.assertEqual(res_e["rounds"][0]["status"], "FAILED_CHECKPOINT_PERSISTENCE")

            self.assertFalse((Path(tmp_e) / "round_02_accepted").exists())
            ckpt = NPACheckpointManager(tmp_e)
            b, meta, state = ckpt.load_latest_accepted_checkpoint()
            self.assertEqual(int(meta["round_id"]), 1)
            self.assertEqual(compute_model_version(b), mv_r1)
            res2 = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_e, resume=True)
            self.assertTrue(res2["rounds"][0]["accepted"])
            self.assertEqual(int(res2["rounds"][0]["round_id"]), 2)
        finally:
            shutil.rmtree(tmp_e, ignore_errors=True)

        # --- Case F: CRITICAL Exact F-C23R-01 Reproduction ---
        # Crash AFTER os.replace(staging_dir, round_02_accepted) succeeds and BEFORE checkpoint_state.json advances!
        orig_write_json = ckpt_mod._atomic_write_json
        tmp_f2 = tempfile.mkdtemp(prefix="npa_c23r2_caseF_real_")
        try:
            # First get real Round 1 state + real valid Round 2 booster using a throwaway run
            tmp_donor = tempfile.mkdtemp(prefix="npa_c23r2_donor_")
            try:
                res_donor = self._run_small(cfg=self._base_cfg(num_rounds=2), checkpoint_dir=tmp_donor)
                self.assertTrue(res_donor["rounds"][0]["accepted"] and res_donor["rounds"][1]["accepted"])
                b_r2, meta_r2, _ = NPACheckpointManager(tmp_donor).load_latest_accepted_checkpoint()
            finally:
                shutil.rmtree(tmp_donor, ignore_errors=True)

            r1_res = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_f2)
            self.assertTrue(r1_res["rounds"][0]["accepted"])
            mv_f2_r1 = r1_res["final_model_version"]
            ckpt_f2 = NPACheckpointManager(tmp_f2)
            resv_r2 = ckpt_f2.reserve_round_attempt(round_id=2, incoming_model_version=mv_f2_r1)

            def crash_real_r2_state(target_path, obj):
                if (
                    Path(target_path).name == NPACheckpointManager.STATE_FILENAME
                    and obj.get("last_accepted_round") == 2
                ):
                    raise _SimulatedCrash("Case F: simulated power loss after os.replace(round_02_accepted)")
                return orig_write_json(target_path, obj)

            with patch.object(ckpt_mod, "_atomic_write_json", side_effect=crash_real_r2_state):
                with self.assertRaises(_SimulatedCrash):
                    ckpt_f2.save_accepted_checkpoint(
                        booster_or_model=b_r2,
                        round_id=2,
                        parent_model_version=mv_f2_r1,
                        optimizer_config=meta_r2["optimizer_config"],
                        validation_metrics=meta_r2["validation_metrics"],
                        acceptance_reason="Case F real R2 commit crash test",
                        attempt_id=int(resv_r2["attempt_id"]),
                        reservation_id=str(resv_r2["reservation_id"]),
                    )

            # Confirm exact Case F pre-recovery disk state:
            # 1) round_02_accepted + commit_marker.json EXIST on disk
            # 2) checkpoint_state.json STILL points to last_accepted_round == 1 with active RESERVED_IN_FLIGHT!
            self.assertTrue((Path(tmp_f2) / "round_02_accepted" / "commit_marker.json").exists())
            raw_stale = json.loads((Path(tmp_f2) / "checkpoint_state.json").read_text(encoding="utf-8"))
            self.assertEqual(raw_stale["last_accepted_round"], 1)
            self.assertEqual(raw_stale["last_accepted_model_version"], mv_f2_r1)
            self.assertIsNotNone(raw_stale.get("active_reservation"))

            b_rec, meta_rec, state_rec = NPACheckpointManager(tmp_f2).load_latest_accepted_checkpoint()
            self.assertEqual(int(meta_rec["round_id"]), 2)
            self.assertEqual(int(state_rec["last_accepted_round"]), 2)
            self.assertEqual(int(state_rec["next_expected_round_id"]), 3)
            self.assertEqual(state_rec["last_accepted_model_version"], meta_rec["model_version"])
            self.assertIsNone(state_rec.get("active_reservation"))
            self.assertTrue(len(state_rec.get("reconciled_rounds", [])) >= 1)

            # Resuming must now run Round 3 (NOT fail on Round 2 or double-apply Round 2!)
            res_r3 = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp_f2, resume=True)
            self.assertTrue(res_r3["rounds"][0]["accepted"])
            self.assertEqual(int(res_r3["rounds"][0]["round_id"]), 3)
            self.assertEqual(int(res_r3["rounds"][0]["attempt_id"]), 1)
        finally:
            shutil.rmtree(tmp_f2, ignore_errors=True)

    def test_02_f_c23r_01_crash_matrix_cases_g_through_l(self) -> None:
        """F-C23R-01 Cases G-L: Conflicts/gaps, idempotent save, missing/corrupt state, missing commit marker, post-commit tamper."""
        # --- Build valid 2-round checkpoint directory as shared golden fixture ---
        tmp_base = tempfile.mkdtemp(prefix="npa_c23r2_g_l_")
        try:
            res2 = self._run_small(cfg=self._base_cfg(num_rounds=2), checkpoint_dir=tmp_base)
            self.assertTrue(res2["rounds"][0]["accepted"] and res2["rounds"][1]["accepted"])

            # --- Case H: Idempotent save_accepted_checkpoint on already-committed round 2 ---
            tmp_h = Path(tempfile.mkdtemp(prefix="npa_c23r2_caseH_"))
            shutil.copytree(tmp_base, tmp_h, dirs_exist_ok=True)
            ckpt_h = NPACheckpointManager(tmp_h)
            b2, meta2, _ = ckpt_h.load_latest_accepted_checkpoint()
            idem_meta = ckpt_h.save_accepted_checkpoint(
                booster_or_model=b2,
                round_id=2,
                parent_model_version=meta2["parent_model_version"],
                optimizer_config=meta2["optimizer_config"],
                validation_metrics=meta2["validation_metrics"],
                acceptance_reason=meta2["acceptance_reason"],
                attempt_id=int(meta2["attempt_id"]),
            )
            self.assertEqual(idem_meta["model_version"], meta2["model_version"])

            # --- Case G1: Conflicting candidate passed for already-committed round 2 fails closed ---
            b0, meta0, _ = NPACheckpointManager(tmp_h)._validate_committed_round_dir(tmp_h / "round_00_accepted", return_booster=True)["booster"], None, None
            with self.assertRaises(RuntimeError):
                ckpt_h.save_accepted_checkpoint(
                    booster_or_model=self._ref50_booster,
                    round_id=2,
                    parent_model_version=meta2["parent_model_version"],
                    optimizer_config=meta2["optimizer_config"],
                    validation_metrics=meta2["validation_metrics"],
                    acceptance_reason="Conflicting R0 model masquerading as R2",
                )

            # --- Case G2: Sequence gap (delete round_01_accepted leaving 0 and 2) fails closed ---
            tmp_g2 = Path(tempfile.mkdtemp(prefix="npa_c23r2_caseG2_"))
            shutil.copytree(tmp_base, tmp_g2, dirs_exist_ok=True)
            shutil.rmtree(tmp_g2 / "round_01_accepted")
            with self.assertRaises(RuntimeError):
                NPACheckpointManager(tmp_g2).load_latest_accepted_checkpoint()
            shutil.rmtree(tmp_g2, ignore_errors=True)

            # --- Case G3: Broken parent_model_version lineage fails closed ---
            tmp_g3 = Path(tempfile.mkdtemp(prefix="npa_c23r2_caseG3_"))
            shutil.copytree(tmp_base, tmp_g3, dirs_exist_ok=True)
            # Clear state so we test committed dir chain directly (also tamper state if needed)
            (tmp_g3 / "checkpoint_state.json").unlink()
            r2_meta_path = tmp_g3 / "round_02_accepted" / "checkpoint_meta.json"
            r2_meta_obj = json.loads(r2_meta_path.read_text(encoding="utf-8"))
            r2_meta_obj["parent_model_version"] = "0" * 64
            r2_meta_bytes = json.dumps(r2_meta_obj, indent=2).encode("utf-8")
            r2_meta_path.write_bytes(r2_meta_bytes)
            r2_commit_path = tmp_g3 / "round_02_accepted" / "commit_marker.json"
            r2_c_obj = json.loads(r2_commit_path.read_text(encoding="utf-8"))
            r2_c_obj["parent_model_version"] = "0" * 64
            r2_c_obj["meta_sha256"] = hashlib.sha256(r2_meta_bytes).hexdigest()
            r2_commit_path.write_text(json.dumps(r2_c_obj, indent=2), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                NPACheckpointManager(tmp_g3).load_latest_accepted_checkpoint()
            shutil.rmtree(tmp_g3, ignore_errors=True)

            # --- Case I: Missing checkpoint_state.json with valid round_00, 01, 02 committed dirs reconstructs state cleanly ---
            tmp_i = Path(tempfile.mkdtemp(prefix="npa_c23r2_caseI_"))
            shutil.copytree(tmp_base, tmp_i, dirs_exist_ok=True)
            (tmp_i / "checkpoint_state.json").unlink()
            ckpt_i = NPACheckpointManager(tmp_i)
            b_rec, meta_rec, state_rec = ckpt_i.load_latest_accepted_checkpoint()
            self.assertEqual(int(meta_rec["round_id"]), 2)
            self.assertEqual(int(state_rec["last_accepted_round"]), 2)
            self.assertEqual(int(state_rec["next_expected_round_id"]), 3)
            self.assertTrue((tmp_i / "checkpoint_state.json").exists())
            shutil.rmtree(tmp_i, ignore_errors=True)

            # --- Case J: Corrupted / truncated checkpoint_state.json fails closed ---
            tmp_j = Path(tempfile.mkdtemp(prefix="npa_c23r2_caseJ_"))
            shutil.copytree(tmp_base, tmp_j, dirs_exist_ok=True)
            (tmp_j / "checkpoint_state.json").write_text("{corrupt_truncated_json", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                NPACheckpointManager(tmp_j).load_latest_accepted_checkpoint()
            shutil.rmtree(tmp_j, ignore_errors=True)

            # --- Case K: Missing or invalid commit_marker.json on committed directory fails closed ---
            tmp_k = Path(tempfile.mkdtemp(prefix="npa_c23r2_caseK_"))
            shutil.copytree(tmp_base, tmp_k, dirs_exist_ok=True)
            (tmp_k / "round_02_accepted" / "commit_marker.json").unlink()
            with self.assertRaises(RuntimeError):
                NPACheckpointManager(tmp_k).load_latest_accepted_checkpoint()
            # Also invalid status
            (tmp_k / "round_02_accepted" / "commit_marker.json").write_text('{"status":"ABORTED"}', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                NPACheckpointManager(tmp_k).load_latest_accepted_checkpoint()
            shutil.rmtree(tmp_k, ignore_errors=True)

            # --- Case L: Post-commit corruption of model.txt or checkpoint_meta.json fails closed ---
            tmp_l = Path(tempfile.mkdtemp(prefix="npa_c23r2_caseL_"))
            shutil.copytree(tmp_base, tmp_l, dirs_exist_ok=True)
            (tmp_l / "round_02_accepted" / "checkpoint_meta.json").write_text('{"round_id":2,"tampered":true}', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                NPACheckpointManager(tmp_l).load_latest_accepted_checkpoint()
            shutil.rmtree(tmp_l, ignore_errors=True)
            shutil.rmtree(tmp_h, ignore_errors=True)
        finally:
            shutil.rmtree(tmp_base, ignore_errors=True)

    # =========================================================================
    # F-C23R-02: Durable Pre-Broadcast Attempt Reservations
    # =========================================================================

    def test_03_f_c23r_02_durable_attempt_reservation_and_crash_non_reuse(self) -> None:
        """F-C23R-02: Crash after configure_train() never reuses attempt_id=1 on restart."""
        tmp = tempfile.mkdtemp(prefix="npa_c23r2_attempt_res_")
        try:
            ckpt = NPACheckpointManager(tmp)
            # Save baseline Round 0 cleanly first
            ckpt.save_accepted_checkpoint(
                booster_or_model=self._ref50_booster,
                round_id=0,
                parent_model_version=self._ref50_mv,
                optimizer_config={"base_eta": 0.5},
                validation_metrics={"roc_auc": 0.73},
                acceptance_reason="Initial R0",
            )

            # Simulate Process 1 starting strategy and executing configure_train(1) -> CRASH before aggregate_train!
            cfg = self._base_cfg(num_rounds=1)
            node_to_cid = {1001: "client_1", 1002: "client_2", 1003: "client_3"}
            strat1 = NPASufficientStatsStrategy(
                config=cfg,
                initial_booster=self._ref50_booster,
                X_val=self._val[0],
                y_val=self._val[1],
                node_to_client_id=node_to_cid,
                checkpoint_manager=ckpt,
            )
            prev_id = self._save_task_identity()
            try:
                TaskIdentity.task_id = 1
                TaskIdentity.run_id = 1
                TaskIdentity.node_id = 1
                msgs1 = list(
                    strat1.configure_train(
                        1,
                        ArrayRecord(),
                        ConfigRecord(),
                        _DummyGrid(node_to_cid.keys()),
                    )
                )
            finally:
                self._restore_task_identity(prev_id)

            self.assertEqual(len(msgs1), 3)
            self.assertEqual(int(msgs1[0].content["config"]["attempt_id"]), 1)

            # Verify durable disk reservation BEFORE any aggregate_train runs
            state_mid = NPACheckpointManager(tmp).read_state()
            self.assertEqual(state_mid["last_accepted_round"], 0)
            self.assertEqual(state_mid["next_expected_round_id"], 1)
            self.assertEqual(state_mid["round_attempt_counts"].get("1"), 1)
            self.assertIsNotNone(state_mid["active_reservation"])
            self.assertEqual(state_mid["active_reservation"]["status"], "RESERVED_IN_FLIGHT")
            self.assertEqual(int(state_mid["active_reservation"]["attempt_id"]), 1)
            # Check attempt_journal persisted RESERVED_IN_FLIGHT
            self.assertTrue(any(j.get("status") == "RESERVED_IN_FLIGHT" for j in state_mid["attempt_journal"]))

            # Simulated Process 2 restarts from checkpoint after crash -> must allocate attempt_id == 2!
            res_restart = self._run_small(cfg=self._base_cfg(num_rounds=1), checkpoint_dir=tmp, resume=True)
            r1_ok = res_restart["rounds"][0]
            self.assertEqual(int(r1_ok["round_id"]), 1)
            self.assertEqual(int(r1_ok["attempt_id"]), 2)
            self.assertTrue(r1_ok["accepted"])

            state_after = NPACheckpointManager(tmp).read_state()
            self.assertIsNone(state_after["active_reservation"])
            statuses = [j.get("status") for j in state_after["attempt_journal"]]
            self.assertIn("ABANDONED_UNRESOLVED", statuses)
            self.assertIn("ACCEPTED_COMMITTED", statuses)
            self.assertTrue(
                any(
                    r.get("status") == "ABANDONED_UNRESOLVED" and int(r.get("attempt_id", 0)) == 1
                    for r in state_after["rejected_attempts"]
                )
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # =========================================================================
    # F-C23R-03: Strict dp_metadata & Schema Whitelisting Negative Tests
    # =========================================================================

    def test_04_f_c23r_03_strict_dp_metadata_and_legacy_wire_schema_rejection(self) -> None:
        """F-C23R-03: Rejects mismatched dp_metadata scalars, nested containers, diagnostic/top-level smuggling, and legacy extra arrays."""
        tok = "tok_c1_f_c23r_03"
        spec_priv = build_expected_payload_spec(
            model_or_booster=self._ref50_booster,
            round_id=1,
            scale_pos_weight=REFERENCE_SCALE_POS_WEIGHT,
            allowed_client_ids=("client_1", "client_2", "client_3"),
            expected_dp_enabled=False,
            forbid_occupancy=True,
            privacy_minimal_mode=True,
            expected_attempt_id=1,
            expected_attempt_tokens={"client_1": tok},
        )
        stats, valid_rd = self._make_valid_reply_content(
            client_id="client_1",
            round_id=1,
            attempt_id=1,
            attempt_token=tok,
            include_occupancy=False,
            transport_privacy_mode=NPA_TRANSPORT_MODE_PRIVACY_MINIMAL,
        )
        base_payload = decode_client_train_reply_content(valid_rd, strict_privacy_minimal=True)
        self.assertTrue(validate_client_payload(base_payload, spec_priv).is_valid)

        # 1-7: dp_metadata tampering (both direct validator and over wire ConfigRecord)
        bad_dp_metas = [
            ("num_trees_mismatch", {"dp_enabled": False, "num_trees": 999, "scale_pos_weight": REFERENCE_SCALE_POS_WEIGHT, "frozen_margins": True}),
            ("scale_pos_weight_mismatch", {"dp_enabled": False, "num_trees": 50, "scale_pos_weight": 0.5, "frozen_margins": True}),
            ("dp_enabled_mismatch", {"dp_enabled": True, "num_trees": 50, "scale_pos_weight": REFERENCE_SCALE_POS_WEIGHT, "frozen_margins": True}),
            ("frozen_margins_false", {"dp_enabled": False, "num_trees": 50, "scale_pos_weight": REFERENCE_SCALE_POS_WEIGHT, "frozen_margins": False}),
            ("unknown_key", {"dp_enabled": False, "num_trees": 50, "scale_pos_weight": REFERENCE_SCALE_POS_WEIGHT, "frozen_margins": True, "custom_diag": 123}),
            ("nested_container", {"dp_enabled": False, "num_trees": 50, "scale_pos_weight": REFERENCE_SCALE_POS_WEIGHT, "frozen_margins": True, "dp_contract": {"nested": 1}}),
            ("sample_count_smuggle", {"dp_enabled": False, "num_trees": 50, "scale_pos_weight": REFERENCE_SCALE_POS_WEIGHT, "frozen_margins": True, "num_samples": 10000}),
        ]
        for label, bad_meta in bad_dp_metas:
            tampered = dict(base_payload)
            tampered["dp_metadata"] = dict(bad_meta)
            res = validate_client_payload(tampered, spec_priv)
            self.assertFalse(res.is_valid, msg=f"Expected rejection for dp_metadata case '{label}'")

            # Also verify over real Flower Protobuf ConfigRecord wire path
            cfg_tampered = ConfigRecord(dict(valid_rd["config"]))
            cfg_tampered["dp_metadata_json"] = json.dumps(bad_meta)
            rt = self._proto_roundtrip(RecordDict({"arrays": valid_rd["arrays"], "config": cfg_tampered, "metrics": MetricRecord()}))
            if label in ("unknown_key", "nested_container", "sample_count_smuggle"):
                with self.assertRaises(ValueError, msg=f"Wire decoder should reject '{label}'"):
                    decode_client_train_reply_content(rt.content, strict_privacy_minimal=True)
            else:
                decoded = decode_client_train_reply_content(rt.content, strict_privacy_minimal=True)
                self.assertFalse(validate_client_payload(decoded, spec_priv).is_valid, msg=f"Validator should reject '{label}'")

        # 8: Direct dict payload with unknown top-level key rejected in privacy_minimal & legacy modes
        smuggled_dict = dict(base_payload)
        smuggled_dict.pop("_wire_array_keys", None)
        smuggled_dict.pop("_wire_config_keys", None)
        smuggled_dict.pop("_wire_metrics_keys", None)
        smuggled_dict["extra_smuggled_scalar"] = 42.0
        self.assertFalse(validate_client_payload(smuggled_dict, spec_priv).is_valid)

        # 9-10: Legacy mode unexpected ArrayRecord / MetricRecord / ConfigRecord keys rejected
        _, legacy_rd = self._make_valid_reply_content(
            client_id="client_1",
            round_id=1,
            attempt_id=1,
            attempt_token=tok,
            include_occupancy=True,
            transport_privacy_mode=NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE,
        )
        # Extra array in legacy mode ("extra_vec")
        bad_arr_rd = RecordDict(
            {
                "arrays": ArrayRecord(
                    {
                        "grad_sums": legacy_rd["arrays"]["grad_sums"],
                        "hess_sums": legacy_rd["arrays"]["hess_sums"],
                        "occupancy": legacy_rd["arrays"]["occupancy"],
                        "extra_vec": Array(np.zeros(5, dtype=np.float64)),
                    }
                ),
                "config": ConfigRecord(dict(legacy_rd["config"])),
                "metrics": MetricRecord(dict(legacy_rd["metrics"])),
            }
        )
        rt_bad_arr = self._proto_roundtrip(bad_arr_rd)
        with self.assertRaises(ValueError):
            decode_client_train_reply_content(rt_bad_arr.content, strict_privacy_minimal=False)
        with self.assertRaises(ValueError):
            decode_client_train_reply_content(rt_bad_arr.content, strict_privacy_minimal=None)

        # Extra MetricRecord key in legacy mode
        bad_met = MetricRecord({**dict(legacy_rd["metrics"]), "extra_metric": 1.0})
        rt_bad_met = self._proto_roundtrip(
            RecordDict({"arrays": legacy_rd["arrays"], "config": legacy_rd["config"], "metrics": bad_met})
        )
        with self.assertRaises(ValueError):
            decode_client_train_reply_content(rt_bad_met.content, strict_privacy_minimal=False)

        # Extra ConfigRecord key in legacy mode
        bad_cfg = ConfigRecord({**dict(legacy_rd["config"]), "extra_cfg": "abc"})
        rt_bad_cfg = self._proto_roundtrip(
            RecordDict({"arrays": legacy_rd["arrays"], "config": bad_cfg, "metrics": legacy_rd["metrics"]})
        )
        with self.assertRaises(ValueError):
            decode_client_train_reply_content(rt_bad_cfg.content, strict_privacy_minimal=False)

    # =========================================================================
    # F-C23R-04: Per-Client Attempt Tokens & src_node_id Binding (11 Cases)
    # =========================================================================

    def _build_real_flower_strategy_and_replies(self, cfg=None):
        node_to_cid = {1001: "client_1", 1002: "client_2", 1003: "client_3"}
        strategy = NPASufficientStatsStrategy(
            config=cfg or self._base_cfg(num_rounds=1, include_occupancy=False, transport_privacy_mode=NPA_TRANSPORT_MODE_PRIVACY_MINIMAL),
            initial_booster=self._ref50_booster,
            X_val=self._val[0],
            y_val=self._val[1],
            node_to_client_id=node_to_cid,
            checkpoint_manager=None,
        )
        prev = self._save_task_identity()
        try:
            TaskIdentity.task_id = 1
            TaskIdentity.run_id = 1
            TaskIdentity.node_id = 1
            out_msgs = list(strategy.configure_train(1, ArrayRecord(), ConfigRecord(), _DummyGrid(node_to_cid.keys())))
        finally:
            self._restore_task_identity(prev)
        return strategy, node_to_cid, out_msgs

    def _make_flower_reply_for_msg(self, out_msg: Message, cid_override: str = None, token_override: str = None, src_node_override: int = None) -> Message:
        bcast_cfg = out_msg.content["config"]
        cid = str(cid_override or bcast_cfg["expected_client_id"])
        tok = str(token_override if token_override is not None else bcast_cfg["attempt_token"])
        eff_mode = str(bcast_cfg["transport_privacy_mode"])
        inc_occ = bool(bcast_cfg["include_occupancy"])
        _, rd = self._make_valid_reply_content(
            client_id=cid,
            round_id=int(bcast_cfg["round_id"]),
            attempt_id=int(bcast_cfg["attempt_id"]),
            attempt_token=tok,
            include_occupancy=inc_occ,
            transport_privacy_mode=eff_mode,
        )
        src_nid = int(src_node_override if src_node_override is not None else out_msg.metadata.dst_node_id)
        prev = self._save_task_identity()
        try:
            TaskIdentity.task_id = 1
            TaskIdentity.run_id = 1
            TaskIdentity.node_id = 1
            reply_target = out_msg
            if src_node_override is not None:
                reply_target = Message(
                    content=out_msg.content,
                    message_type=MessageType.TRAIN,
                    dst_node_id=src_nid,
                    group_id=out_msg.metadata.group_id,
                )
            TaskIdentity.node_id = src_nid
            rep = Message(content=rd, reply_to=reply_target)
            return message_from_proto(message_to_proto(rep))
        finally:
            self._restore_task_identity(prev)

    def test_05_f_c23r_04_per_client_tokens_and_source_node_binding_all_cases(self) -> None:
        """F-C23R-04: Exercises all 11 per-client attempt_token and Flower src_node_id binding cases."""
        # Case 1: Distinct per-client tokens issued by configure_train()
        strat, _, msgs = self._build_real_flower_strategy_and_replies()
        tokens = {str(m.content["config"]["expected_client_id"]): str(m.content["config"]["attempt_token"]) for m in msgs}
        self.assertEqual(len(set(tokens.values())), 3, "Each bank must receive a distinct attempt_token.")
        msg_by_cid = {str(m.content["config"]["expected_client_id"]): m for m in msgs}

        # Case 11: Clean 3-bank replies with distinct tokens succeed
        clean_replies = [self._make_flower_reply_for_msg(msg_by_cid[c]) for c in ("client_1", "client_2", "client_3")]
        new_arr, met = strat.aggregate_train(1, clean_replies)
        self.assertIsNotNone(new_arr)
        self.assertEqual(int(met["accepted"]), 1)

        # Case 4: Cross-client token substitution (client_2 keeps client_id="client_2", uses client_1's token)
        strat4, _, msgs4 = self._build_real_flower_strategy_and_replies()
        m4 = {str(m.content["config"]["expected_client_id"]): m for m in msgs4}
        t1_only = str(m4["client_1"].content["config"]["attempt_token"])
        replies4 = [
            self._make_flower_reply_for_msg(m4["client_1"]),
            self._make_flower_reply_for_msg(m4["client_2"], token_override=t1_only),
            self._make_flower_reply_for_msg(m4["client_3"]),
        ]
        arr4, met4 = strat4.aggregate_train(1, replies4)
        self.assertIsNone(arr4)
        self.assertEqual(int(met4["accepted"]), 0)
        self.assertIn("per-client attempt_token", " ".join(strat4.round_history[-1]["errors"]))

        # Case 5: client_2 node spoofs client_id="client_1" with client_2's own token
        strat5, _, msgs5 = self._build_real_flower_strategy_and_replies()
        m5 = {str(m.content["config"]["expected_client_id"]): m for m in msgs5}
        replies5 = [
            self._make_flower_reply_for_msg(m5["client_1"]),
            self._make_flower_reply_for_msg(m5["client_2"], cid_override="client_1"),
            self._make_flower_reply_for_msg(m5["client_3"]),
        ]
        arr5, met5 = strat5.aggregate_train(1, replies5)
        self.assertIsNone(arr5)
        self.assertEqual(int(met5["accepted"]), 0)
        self.assertIn("Source-node identity mismatch", " ".join(strat5.round_history[-1]["errors"]))

        # Case 6: client_2 node spoofs BOTH client_id="client_1" AND client_1's token
        strat6, _, msgs6 = self._build_real_flower_strategy_and_replies()
        m6 = {str(m.content["config"]["expected_client_id"]): m for m in msgs6}
        replies6 = [
            self._make_flower_reply_for_msg(m6["client_1"]),
            self._make_flower_reply_for_msg(
                m6["client_2"],
                cid_override="client_1",
                token_override=str(m6["client_1"].content["config"]["attempt_token"]),
            ),
            self._make_flower_reply_for_msg(m6["client_3"]),
        ]
        arr6, _ = strat6.aggregate_train(1, replies6)
        self.assertIsNone(arr6)
        self.assertIn("Source-node identity mismatch", " ".join(strat6.round_history[-1]["errors"]))

        # Case 7: Unknown/unauthorized src_node_id reply rejected
        strat7, _, msgs7 = self._build_real_flower_strategy_and_replies()
        m7 = {str(m.content["config"]["expected_client_id"]): m for m in msgs7}
        replies7 = [
            self._make_flower_reply_for_msg(m7["client_1"]),
            self._make_flower_reply_for_msg(m7["client_2"]),
            self._make_flower_reply_for_msg(m7["client_3"], src_node_override=999999),
        ]
        arr7, _ = strat7.aggregate_train(1, replies7)
        self.assertIsNone(arr7)
        self.assertIn("Unauthorized/unknown Flower src_node_id", " ".join(strat7.round_history[-1]["errors"]))

        # Case 8: Duplicate src_node_id reply rejected
        strat8, _, msgs8 = self._build_real_flower_strategy_and_replies()
        m8 = {str(m.content["config"]["expected_client_id"]): m for m in msgs8}
        replies8 = [
            self._make_flower_reply_for_msg(m8["client_1"]),
            self._make_flower_reply_for_msg(m8["client_1"]),
            self._make_flower_reply_for_msg(m8["client_2"]),
        ]
        arr8, _ = strat8.aggregate_train(1, replies8)
        self.assertIsNone(arr8)
        self.assertIn("Duplicate Flower reply from src_node_id", " ".join(strat8.round_history[-1]["errors"]))

        # Case 9: Forged or empty attempt_token rejected
        strat9, _, msgs9 = self._build_real_flower_strategy_and_replies()
        m9 = {str(m.content["config"]["expected_client_id"]): m for m in msgs9}
        replies9 = [
            self._make_flower_reply_for_msg(m9["client_1"], token_override=""),
            self._make_flower_reply_for_msg(m9["client_2"]),
            self._make_flower_reply_for_msg(m9["client_3"]),
        ]
        arr9, _ = strat9.aggregate_train(1, replies9)
        self.assertIsNone(arr9)
        self.assertEqual(strat9.round_history[-1]["status"], "FAILED_ABORTED")

        # Case 10: Legitimate stats with mismatched client_id vs src_node_id rejected
        strat10, _, msgs10 = self._build_real_flower_strategy_and_replies()
        m10 = {str(m.content["config"]["expected_client_id"]): m for m in msgs10}
        replies10 = [
            self._make_flower_reply_for_msg(m10["client_1"], cid_override="client_3", token_override=str(m10["client_3"].content["config"]["attempt_token"])),
            self._make_flower_reply_for_msg(m10["client_2"]),
            self._make_flower_reply_for_msg(m10["client_3"]),
        ]
        arr10, _ = strat10.aggregate_train(1, replies10)
        self.assertIsNone(arr10)
        self.assertIn("Source-node identity mismatch", " ".join(strat10.round_history[-1]["errors"]))

        # Cases 2 & 3: Same-client replay across attempts & across rounds through live Flower simulation
        captured = {"r1_c1": None, "observed_tokens": []}

        def cross_attempt_and_round_fault(cid, rid, msg, ctx, content):
            if int(rid) == 1 and cid == "client_1" and captured["r1_c1"] is None:
                captured["r1_c1"] = (
                    ArrayRecord(dict(content["arrays"])),
                    ConfigRecord(dict(content["config"])),
                    MetricRecord(dict(content["metrics"])),
                )
            captured["observed_tokens"].append((int(rid), int(msg.content["config"]["attempt_id"]), cid, str(msg.content["config"]["attempt_token"])))
            # Force Round 2 Attempt 1 replay of Round 1 Attempt 1 (Case 3: cross-round token replay!)
            if int(rid) == 2 and cid == "client_1" and int(msg.content["config"]["attempt_id"]) == 1:
                arr, cfg_old, met_old = captured["r1_c1"]
                return Message(RecordDict({"arrays": arr, "config": cfg_old, "metrics": met_old}), reply_to=msg)
            return None

        tmp_live = tempfile.mkdtemp(prefix="npa_c23r2_live_tok_")
        try:
            res_live = self._run_small(
                cfg=self._base_cfg(num_rounds=3),
                checkpoint_dir=tmp_live,
                fault_injector=cross_attempt_and_round_fault,
            )
            # Round 1 accepted, Round 2 attempt 1 rejected (cross-round replay), Round 2 attempt 2 accepted!
            self.assertEqual([r["round_id"] for r in res_live["rounds"]], [1, 2, 2])
            self.assertEqual([r["attempt_id"] for r in res_live["rounds"]], [1, 1, 2])
            self.assertTrue(res_live["rounds"][0]["accepted"])
            self.assertFalse(res_live["rounds"][1]["accepted"])
            self.assertTrue(res_live["rounds"][2]["accepted"])
            # Confirm distinct tokens were issued per client AND across attempts
            r1_toks = [t for r, a, c, t in captured["observed_tokens"] if r == 1 and a == 1]
            r2a1_toks = [t for r, a, c, t in captured["observed_tokens"] if r == 2 and a == 1]
            r2a2_toks = [t for r, a, c, t in captured["observed_tokens"] if r == 2 and a == 2]
            self.assertEqual(len(set(r1_toks)), 3)
            self.assertEqual(len(set(r2a1_toks)), 3)
            self.assertEqual(len(set(r2a2_toks)), 3)
            self.assertTrue(set(r2a1_toks).isdisjoint(set(r2a2_toks)))
        finally:
            shutil.rmtree(tmp_live, ignore_errors=True)

        # Case 2: Same-round cross-attempt token replay (Attempt 1's own client_1 token replayed on Attempt 2)
        cap_same_round = {}

        def same_round_replay_fault(cid, rid, msg, ctx, content):
            att = int(msg.content["config"]["attempt_id"])
            if int(rid) == 1 and att == 1:
                if cid == "client_1":
                    cap_same_round["c1_a1"] = (
                        ArrayRecord(dict(content["arrays"])),
                        ConfigRecord(dict(content["config"])),
                        MetricRecord(dict(content["metrics"])),
                    )
                if cid == "client_3":
                    bad_cfg = ConfigRecord(dict(content["config"]))
                    bad_cfg["attempt_token"] = "forged"
                    return Message(RecordDict({"arrays": content["arrays"], "config": bad_cfg, "metrics": content["metrics"]}), reply_to=msg)
            if int(rid) == 1 and att == 2 and cid == "client_1":
                arr, cfg_a1, met_a1 = cap_same_round["c1_a1"]
                return Message(RecordDict({"arrays": arr, "config": cfg_a1, "metrics": met_a1}), reply_to=msg)
            return None

        tmp_sr = tempfile.mkdtemp(prefix="npa_c23r2_same_round_tok_")
        try:
            res_sr = self._run_small(
                cfg=self._base_cfg(num_rounds=2),
                checkpoint_dir=tmp_sr,
                fault_injector=same_round_replay_fault,
            )
            self.assertEqual([(r["round_id"], r["attempt_id"], r["accepted"]) for r in res_sr["rounds"]], [(1, 1, False), (1, 2, False)])
            self.assertIn("per-client attempt_token", " ".join(res_sr["rounds"][1]["errors"]))
        finally:
            shutil.rmtree(tmp_sr, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
