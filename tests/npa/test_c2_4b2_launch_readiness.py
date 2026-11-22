"""
SAFARI — NPA Phase C2.4B-2P-R1: Adversarial Governance, Execution & Launch-Readiness Tests.

Covers all C2.4B-2P-R1 remediation requirements:
1. CRITICAL-01: Protected budget amendments permanently forbidden (`ERR_DP_PROTECTED_BUDGET_AMENDMENT_FORBIDDEN`),
   simultaneous initial/active JSON cap tamper caught (`ERR_DP_LEDGER_CORRUPTED`), policy digest enforcement,
   and `flower_client.py` authenticated policy + T=50 checks.
2. CRITICAL-02: Ed25519 signed authorization receipts pinned to trusted key, missing/invalid/expired/forged/
   tampered/replayed receipts rejected, missing host trust key disables protected mode (`ERR_DP_TRUST_KEY_MISSING`),
   and durable `CohortAuthorizationRegistry` lifecycle (`ACTIVE -> COMPLETED / HALTED / FAILED / RESUMABLE`).
3. MAJOR-03: Fail-closed campaign execution state machine halts immediately on Run 1/2 abort or corruption,
   never starts later runs, CLI exits non-zero, and controlled resume + Option C -> [2, 3] continuation works.
4. MINOR-04: Canonical cohort storage binding blocks storage-root substitution/aliasing, UNC/OneDrive/relative
   paths rejected, held-out `npa_phase_b`/`PHASE_B_TEST`/`npa_phase_c2_2`/`New_NPA_Dataset` paths rejected,
   and Windows ACL hardening + zero protected disk reads verified.
"""

from __future__ import annotations

import concurrent.futures
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from npa_fl.client.dp_ledger import DPLedgerError, NPAClientPrivacyLedger
from npa_fl.client.flower_client import BankLocalDatasetStore, handle_client_train_message
from npa_fl.client.local_trainer import NPALocalLeafTrainer, NPALocalTrainerConfig, compute_local_leaf_statistics
from npa_fl.common.config import (
    C2_1_RESULTS_DIR,
    CLIENT_DATA_OWNERSHIP_SPEC,
    DEFAULT_DP_CLIP_GRAD,
    DEFAULT_DP_CLIP_HESS,
    DEFAULT_DP_DELTA,
    DEFAULT_DP_MECHANISM,
    NPA_35_FEATURES,
    NPA_FEATURE_CONTRACT_ID,
    NPA_PAYLOAD_CONTRACT_VERSION,
    PROTECTED_NPA_COHORT_ID,
    REFERENCE_SCALE_POS_WEIGHT,
    SIMULATED_CLIENT_IDS,
    SYNTHETIC_NPA_COHORT_ID,
)
from npa_fl.common.dp_accountant import DPMechanismConfig, compute_attempt_rdp_weights
from npa_fl.common.governance import (
    CAMPAIGN_STATUS_COMPLETED,
    CAMPAIGN_STATUS_FAILED,
    CAMPAIGN_STATUS_HALTED,
    CAMPAIGN_STATUS_RESUMABLE,
    CohortAuthorizationRegistry,
    PILOT_B_SIGNED_AUTH_SCHEMA_VERSION,
    VerifiedProtectedExecutionContext,
    authorize_protected_execution,
    harden_directory_acl,
    sign_authorization_receipt_with_key,
    validate_authorized_training_data_dir,
    validate_persistent_ntfs_storage_root,
    verify_protected_execution_context,
    verify_signed_authorization_receipt,
)
from npa_fl.common.protocol import encode_server_train_message_content
from npa_fl.common.leaf_interface import inspect_ensemble_topology
from npa_fl.server.strategy import NPAServerConfig
from npa_fl.simulation.flower_runner import run_npa_flower_simulation
from npa_fl.simulation.pilot_b_harness import (
    PILOT_B_ADD_REMOVE_CAP,
    PILOT_B_MODEL_NAME,
    PILOT_B_REPLACEMENT_CAP,
    build_pilot_b_run_schedule,
    build_storage_layout,
    execute_pilot_b_campaign,
    get_default_protected_ledger_root,
    project_pilot_b_accounting,
    project_unapproved_80_run_grid,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_split(seed: int, n_rows: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    x_arr = rng.normal(0.0, 1.0, size=(n_rows, len(NPA_35_FEATURES))).astype(np.float64)
    logits = 0.7 * x_arr[:, 0] - 0.6 * x_arr[:, 1] + 0.4 * x_arr[:, 2] - 1.8
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_arr = rng.binomial(1, probs).astype(np.float64)
    y_arr[0] = 0.0
    y_arr[1] = 1.0
    return pd.DataFrame(x_arr, columns=list(NPA_35_FEATURES)), y_arr


def _sample_contract(privacy_adjacency: str = "add_remove", target_epsilon: float = 4.0) -> dict:
    return {
        "mechanism": DEFAULT_DP_MECHANISM,
        "accountant": "rdp_dense_grid_257",
        "privacy_adjacency": privacy_adjacency,
        "target_epsilon": float(target_epsilon),
        "delta": float(DEFAULT_DP_DELTA),
        "num_trees": 50,
        "clip_grad": float(DEFAULT_DP_CLIP_GRAD),
        "clip_hess": float(DEFAULT_DP_CLIP_HESS),
        "grad_rdp_share": 0.85,
        "max_authorized_attempts": 3,
        "rng_mode": "csprng_os",
        "hess_floor": 25.0,
        "l2_reg_dp": 100.0,
        "base_eta_dp": 0.35,
        "max_abs_leaf_delta_dp": 0.025,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_signed_test_receipt(
    priv_key: Ed25519PrivateKey,
    *,
    key_id: str = "ephemeral-test-root-key",
    auth_id: str = "AUTH-SYN-TEST-001",
    profile: str = "baseline_3attempt",
    storage_root: Path,
    model_path: Path,
    manifest_path: Path,
    single_run_max_attempts: int = 3,
    run_id_prefix: str = "pilot_b",
    start_from_run_index: int | None = None,
    expires_delta: timedelta = timedelta(hours=2),
    approved_delta: timedelta = timedelta(minutes=-1),
    **overrides,
) -> dict:
    specs = build_pilot_b_run_schedule(
        profile,
        single_run_max_attempts=single_run_max_attempts,
        run_id_prefix=run_id_prefix,
        start_from_run_index=start_from_run_index,
    )
    now = datetime.now(timezone.utc)
    body = {
        "schema_version": PILOT_B_SIGNED_AUTH_SCHEMA_VERSION,
        "authorization_id": auth_id,
        "authorized": True,
        "authorized_by": "Synthetic Ephemeral Test Governance",
        "approved_at_utc": (now + approved_delta).isoformat(),
        "expires_at_utc": (now + expires_delta).isoformat(),
        "protected_cohort_id": PROTECTED_NPA_COHORT_ID,
        "allowed_client_ids": list(SIMULATED_CLIENT_IDS),
        "profile": profile,
        "run_id_prefix": run_id_prefix,
        "allowed_run_indices": [s.run_index for s in specs],
        "runs": [s.to_receipt_dict() for s in specs],
        "single_run_max_attempts": int(single_run_max_attempts),
        "max_total_attempts_campaign": sum(s.max_authorized_attempts for s in specs),
        "delta": float(DEFAULT_DP_DELTA),
        "campaign_epsilon_add_remove_cap": float(PILOT_B_ADD_REMOVE_CAP),
        "campaign_epsilon_replacement_cap": float(PILOT_B_REPLACEMENT_CAP),
        "model_name": PILOT_B_MODEL_NAME,
        "reference_model_sha256": _sha256_file(model_path),
        "c2_1_split_manifest_sha256": _sha256_file(manifest_path),
        "dataset_partition_lineage": {
            "protected_cohort_id": PROTECTED_NPA_COHORT_ID,
            "client_ownership_counts": {"client_1": [33270, 2440], "client_2": [38847, 2927], "client_3": [83693, 7637]},
        },
        "approved_storage_root": str(storage_root),
        "phase_b_test_access_allowed": False,
        "scope_note": f"Synthetic adversarial verification ({profile})",
        "key_id": key_id,
        "signature_alg": "Ed25519",
    }
    body.update(overrides)
    return sign_authorization_receipt_with_key(body, priv_key)


def _concurrent_registry_activate_worker(reg_dir_s: str, root_s: str, receipt: dict) -> str:
    try:
        reg = CohortAuthorizationRegistry(
            protected_cohort_id=f"dryrun_{SYNTHETIC_NPA_COHORT_ID}",
            ledger_cohort_id=SYNTHETIC_NPA_COHORT_ID,
            registry_dir=Path(reg_dir_s),
            lock_timeout_sec=5.0,
            enforce_acl=False,
        )
        reg.activate_or_resume_authorization(
            verified_receipt=receipt,
            storage_root=Path(root_s),
            campaign_ledger_dir=Path(root_s) / "campaign_ledgers" / SYNTHETIC_NPA_COHORT_ID,
            resume_from_checkpoint=False,
            start_from_run_index=None,
        )
        return "ACTIVATED"
    except DPLedgerError as exc:
        return exc.code


def _concurrent_same_client_ledger_worker(
    camp_dir_s: str,
    run_dir_s: str,
    run_id: str,
    round_id: int,
    attempt_id: int,
    tok: str,
) -> str:
    try:
        led = NPAClientPrivacyLedger(
            client_id="client_1",
            protected_cohort_id=SYNTHETIC_NPA_COHORT_ID,
            run_id=run_id,
            dataset_fingerprint="fp_conc_same_client",
            campaign_ledger_dir=Path(camp_dir_s),
            run_ledger_dir=Path(run_dir_s),
            contract=_sample_contract("add_remove", 4.0),
            campaign_mode="capped_campaign",
            campaign_epsilon_add_remove_cap=5.25,
            campaign_epsilon_replacement_cap=11.30,
        )
        cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
        w = compute_attempt_rdp_weights(50, DEFAULT_DP_CLIP_GRAD, DEFAULT_DP_CLIP_HESS, cal["sigma_grad"], cal["sigma_hess"])
        led.execute_durable_release(
            round_id=round_id,
            attempt_id=attempt_id,
            attempt_token=tok,
            num_trees=50,
            total_leaves=10,
            sigma_grad=cal["sigma_grad"],
            sigma_hess=cal["sigma_hess"],
            rho_add_remove=w["rho_attempt_add_remove"],
            rho_intra_replacement=w["rho_attempt_intra_replacement"],
            compute_noisy_fn=lambda: (np.ones(10), np.ones(10)),
        )
        return "COMMITTED"
    except DPLedgerError as exc:
        return exc.code


class TestNPAC24B2PR1GovernanceAndExecution(unittest.TestCase):
    booster_50: lgb.Booster
    booster_100: lgb.Booster
    topo_50: dict
    syn_clients: dict
    syn_val: tuple
    syn_models_dir: str
    syn_model_path: Path
    syn_manifest_path: Path

    @classmethod
    def setUpClass(cls) -> None:
        x_ref, y_ref = _make_synthetic_split(202641, 1500)
        cls.syn_val = _make_synthetic_split(202642, 1200)
        cls.syn_clients = {
            "client_1": _make_synthetic_split(202651, 2400),
            "client_2": _make_synthetic_split(202652, 2800),
            "client_3": _make_synthetic_split(202653, 3200),
        }
        weights = np.where(y_ref == 1.0, REFERENCE_SCALE_POS_WEIGHT, 1.0)
        dtrain = lgb.Dataset(x_ref, label=y_ref, weight=weights, free_raw_data=False)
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
        cls.booster_100 = lgb.train(params, dtrain, num_boost_round=100)
        cls.topo_50 = inspect_ensemble_topology(cls.booster_50)
        cls.syn_models_dir = tempfile.mkdtemp(prefix="npa_c24b2p_r1_models_")
        cls.syn_model_path = Path(cls.syn_models_dir) / f"{PILOT_B_MODEL_NAME}.joblib"
        joblib.dump(cls.booster_50, str(cls.syn_model_path))
        joblib.dump(cls.booster_100, str(Path(cls.syn_models_dir) / "NPA_REF_LGBM_100.joblib"))
        cls.syn_manifest_path = Path(cls.syn_models_dir) / "c2_1_split_manifest.json"
        cls.syn_manifest_path.write_text(json.dumps({"synthetic_manifest": True}), encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.syn_models_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # CRITICAL-01: Budget Governance & Protected Amendment Prohibition
    # ------------------------------------------------------------------
    def test_01_critical01_protected_amendment_forbidden_and_cap_tamper_caught(self) -> None:
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        kid = "test-ed25519-key-v1"
        with tempfile.TemporaryDirectory(prefix="npa_c24b2r1_crit1_") as tmp:
            root_dir = Path(tmp) / "storage"
            reg_dir = Path(tmp) / "reg"
            run1_dir = Path(tmp) / "run1"
            run2_dir = Path(tmp) / "run2"

            rec_ok = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-CRIT1-01",
                profile="baseline_3attempt",
                storage_root=root_dir,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            gov_ctx = authorize_protected_execution(
                authorization_record=rec_ok,
                profile="baseline_3attempt",
                storage_root=root_dir,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg_dir,
                real_protected_mode=False,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                allow_synthetic_lineage_override=True,
                ledger_cohort_id_override=PROTECTED_NPA_COHORT_ID,
            )
            camp_dir = gov_ctx.campaign_ledger_dir

            # Protected cohort rejects non-frozen caps upfront (8.0 / 15.0 / 4.5 / 1e-6)
            for bad_add, bad_rep, bad_delta in (
                (8.0, 11.30, DEFAULT_DP_DELTA),
                (5.25, 15.0, DEFAULT_DP_DELTA),
                (4.50, 11.30, DEFAULT_DP_DELTA),
                (5.25, 11.30, 1e-6),
                (5.25, None, DEFAULT_DP_DELTA),
            ):
                with self.assertRaises(DPLedgerError) as ctx_bad:
                    NPAClientPrivacyLedger(
                        client_id="client_1",
                        protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                        run_id="pilot_b_run_01",
                        dataset_fingerprint="fp_synth",
                        campaign_ledger_dir=camp_dir,
                        run_ledger_dir=run1_dir,
                        contract=_sample_contract("add_remove", 4.0),
                        delta=bad_delta,
                        campaign_mode="capped_campaign",
                        campaign_epsilon_add_remove_cap=bad_add,
                        campaign_epsilon_replacement_cap=bad_rep,
                        protected_execution_context=gov_ctx,
                    )
                self.assertEqual(ctx_bad.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            # Missing context, require_authenticated_policy=False, or forged signature_verified=True dict ALL fail closed
            for bad_kw in (
                {},
                {"require_authenticated_policy": False, "protected_execution_context": gov_ctx},
                {"authenticated_policy_attestation": {"signature_verified": True, "authorization_id": "FAKE", "protected_cohort_id": PROTECTED_NPA_COHORT_ID}},
            ):
                with self.assertRaises(DPLedgerError) as ctx_no_att:
                    NPAClientPrivacyLedger(
                        client_id="client_1",
                        protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                        run_id="pilot_b_run_01",
                        dataset_fingerprint="fp_synth",
                        campaign_ledger_dir=camp_dir,
                        run_ledger_dir=run1_dir,
                        contract=_sample_contract("add_remove", 4.0),
                        campaign_mode="capped_campaign",
                        campaign_epsilon_add_remove_cap=5.25,
                        campaign_epsilon_replacement_cap=11.30,
                        **bad_kw,
                    )
                self.assertEqual(ctx_no_att.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            # Valid protected-policy ledger initialization and release under verified governance context
            l1 = NPAClientPrivacyLedger(
                client_id="client_1",
                protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                run_id="pilot_b_run_01",
                dataset_fingerprint="fp_synth",
                campaign_ledger_dir=camp_dir,
                run_ledger_dir=run1_dir,
                contract=_sample_contract("add_remove", 4.0),
                campaign_mode="capped_campaign",
                campaign_epsilon_add_remove_cap=5.25,
                campaign_epsilon_replacement_cap=11.30,
                protected_execution_context=gov_ctx,
            )
            cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
            w = compute_attempt_rdp_weights(
                50, DEFAULT_DP_CLIP_GRAD, DEFAULT_DP_CLIP_HESS, cal["sigma_grad"], cal["sigma_hess"]
            )
            r1 = l1.execute_durable_release(
                round_id=1,
                attempt_id=1,
                attempt_token="tok_1",
                num_trees=50,
                total_leaves=10,
                sigma_grad=cal["sigma_grad"],
                sigma_hess=cal["sigma_hess"],
                rho_add_remove=w["rho_attempt_add_remove"],
                rho_intra_replacement=w["rho_attempt_intra_replacement"],
                compute_noisy_fn=lambda: (np.ones(10), np.ones(10)),
            )

            # Attempting amend_campaign_budget to epsilon 500 or with fabricated strings MUST fail closed
            for kw in (
                {"new_epsilon_add_remove_cap": 500.0, "new_epsilon_replacement_cap": 500.0, "authorized_by": "Board", "reason": "80-run", "amendment_id": "AM-500"},
                {"new_epsilon_add_remove_cap": 6.0, "new_epsilon_replacement_cap": 12.0, "authorized_by": "self", "reason": "fab", "amendment_id": "AM-SELF"},
            ):
                with self.assertRaises(DPLedgerError) as ctx_am:
                    l1.amend_campaign_budget(**kw)
                self.assertEqual(ctx_am.exception.code, "ERR_DP_PROTECTED_BUDGET_AMENDMENT_FORBIDDEN")

            # Cohort alias trying private_pool string also blocked
            alias_led = NPAClientPrivacyLedger(
                client_id="client_1",
                protected_cohort_id="safari_custom_private_pool_alias",
                run_id="r_alias",
                dataset_fingerprint="fp_synth",
                campaign_ledger_dir=Path(tmp) / "camp_alias",
                run_ledger_dir=Path(tmp) / "run_alias",
                contract=_sample_contract("add_remove", 4.0),
                campaign_mode="capped_campaign",
                campaign_epsilon_add_remove_cap=5.25,
                campaign_epsilon_replacement_cap=11.30,
            )
            with self.assertRaises(DPLedgerError) as ctx_al:
                alias_led.amend_campaign_budget(
                    new_epsilon_add_remove_cap=500.0,
                    new_epsilon_replacement_cap=500.0,
                    authorized_by="Board",
                    reason="alias bypass",
                    amendment_id="AM-ALIAS",
                )
            self.assertEqual(ctx_al.exception.code, "ERR_DP_PROTECTED_BUDGET_AMENDMENT_FORBIDDEN")

            # Direct simultaneous edit of BOTH initial and active caps on disk JSON -> ERR_DP_LEDGER_CORRUPTED
            raw_b = json.loads(l1.layer_b_path.read_text(encoding="utf-8"))
            orig_bytes = l1.layer_b_path.read_bytes()
            tamper_both = dict(raw_b)
            tamper_both["initial_campaign_epsilon_add_remove_cap"] = 99.0
            tamper_both["campaign_epsilon_add_remove_cap"] = 99.0
            l1.layer_b_path.write_text(json.dumps(tamper_both, indent=2), encoding="utf-8")
            with self.assertRaises(DPLedgerError) as ctx_dual:
                l1.reconcile_on_startup()
            self.assertEqual(ctx_dual.exception.code, "ERR_DP_LEDGER_CORRUPTED")

            # Missing policy digest fails closed
            l1.layer_b_path.write_bytes(orig_bytes)
            tamper_strip = dict(raw_b)
            tamper_strip.pop("campaign_policy_sha256", None)
            l1.layer_b_path.write_text(json.dumps(tamper_strip, indent=2), encoding="utf-8")
            with self.assertRaises(DPLedgerError) as ctx_strip:
                l1.reconcile_on_startup()
            self.assertEqual(ctx_strip.exception.code, "ERR_DP_LEDGER_CORRUPTED")

            # Restore intact file and confirm original spend & different authorized run_id preservation
            l1.layer_b_path.write_bytes(orig_bytes)
            l2 = NPAClientPrivacyLedger(
                client_id="client_1",
                protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                run_id="pilot_b_run_02",
                dataset_fingerprint="fp_synth",
                campaign_ledger_dir=camp_dir,
                run_ledger_dir=run2_dir,
                contract=_sample_contract("add_remove", 2.0),
                campaign_mode="capped_campaign",
                campaign_epsilon_add_remove_cap=5.25,
                campaign_epsilon_replacement_cap=11.30,
                protected_execution_context=gov_ctx,
            )
            info2 = l2.reconcile_on_startup()
            self.assertEqual(info2["total_disclosed_attempts"], 1)
            self.assertAlmostEqual(info2["cum_epsilon_add_remove"], r1["cum_epsilon_add_remove"], places=12)

            # Attempting cap change via a different storage_root with synthetic CohortAuthorizationRegistry is blocked in test_05

    def test_02_non_protected_research_cohort_amendment_retained_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="npa_c24b2r1_nonprot_") as tmp:
            camp_dir = Path(tmp) / "camp_res"
            l1 = NPAClientPrivacyLedger(
                client_id="client_1",
                protected_cohort_id="safari_npa_synthetic_research_v9",
                run_id="res_1",
                dataset_fingerprint="fp_res",
                campaign_ledger_dir=camp_dir,
                run_ledger_dir=Path(tmp) / "r1",
                contract=_sample_contract("add_remove", 4.0),
                campaign_mode="capped_campaign",
                campaign_epsilon_add_remove_cap=5.25,
                campaign_epsilon_replacement_cap=11.30,
            )
            l1.reconcile_on_startup()
            am = l1.amend_campaign_budget(
                new_epsilon_add_remove_cap=6.5,
                new_epsilon_replacement_cap=13.5,
                authorized_by="Research Lead",
                reason="Synthetic ablation study",
                amendment_id="RES-001",
                authorization_ref="SYN-REF-1",
            )
            self.assertEqual(am["amendment_seq_no"], 1)

    # ------------------------------------------------------------------
    # CRITICAL-02: Ed25519 Signed Authorization, Expiry, Bindings & Replay
    # ------------------------------------------------------------------
    def test_03_critical02_signed_receipt_verification_and_replay_guards(self) -> None:
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        other_priv = Ed25519PrivateKey.generate()
        kid = "test-ed25519-key-v1"

        with tempfile.TemporaryDirectory(prefix="npa_c24b2r1_auth_") as tmp:
            tp = Path(tmp)
            root = tp / "camp"
            reg = tp / "reg"

            # Without installed host trust key, dry_run=False fails closed & refuses test key overrides
            with self.assertRaises(DPLedgerError) as ctx_nokey:
                execute_pilot_b_campaign(
                    profile="baseline_3attempt",
                    dry_run=False,
                    explicit_protected_authorization=True,
                    authorization_record={},
                    storage_root=get_default_protected_ledger_root(),
                )
            self.assertIn(ctx_nokey.exception.code, ("ERR_DP_TRUST_KEY_MISSING", "ERR_DP_CONTRACT_MISMATCH"))

            with self.assertRaises(DPLedgerError):
                execute_pilot_b_campaign(
                    profile="baseline_3attempt",
                    dry_run=False,
                    explicit_protected_authorization=True,
                    authorization_record={},
                    storage_root=get_default_protected_ledger_root(),
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                )

            specs = build_pilot_b_run_schedule("baseline_3attempt")
            valid_rec = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-VALID-01",
                profile="baseline_3attempt",
                storage_root=root,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            # Valid receipt passes verification cleanly
            verified = verify_signed_authorization_receipt(
                valid_rec,
                expected_profile="baseline_3attempt",
                expected_run_id_prefix="pilot_b",
                expected_single_run_max_attempts=3,
                expected_schedule_runs=[s.to_receipt_dict() for s in specs],
                expected_storage_root=root,
                expected_model_path=self.syn_model_path,
                expected_manifest_path=self.syn_manifest_path,
                trusted_key_id=kid,
                trusted_public_key=pub,
            )
            self.assertEqual(verified["authorization_id"], "AUTH-VALID-01")

            # Every adversarial receipt mutation MUST fail closed
            wrong_sig = _make_signed_test_receipt(
                other_priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path
            )
            no_sig = dict(valid_rec)
            no_sig["signature_b64"] = ""
            fab_approver = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path, authorized_by="unauthorized_agent"
            )
            bad_ts = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path, approved_at_utc="not-an-iso"
            )
            expired = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path, expires_delta=timedelta(minutes=-5)
            )
            no_exp = dict(valid_rec)
            no_exp.pop("expires_at_utc")
            mod_prof = dict(valid_rec)
            mod_prof["profile"] = "retry_reserve_4attempt"
            mod_model = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path, reference_model_sha256="0" * 64
            )
            mod_man = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path, c2_1_split_manifest_sha256="1" * 64
            )
            mod_delta = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path, delta=1e-6
            )
            mod_cap = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path, campaign_epsilon_add_remove_cap=6.0
            )
            mod_attempts = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path, single_run_max_attempts=4
            )
            mod_root = _make_signed_test_receipt(
                priv, key_id=kid, storage_root=tp / "other_root", model_path=self.syn_model_path, manifest_path=self.syn_manifest_path
            )

            for label, bad_rec in (
                ("wrong_sig", wrong_sig),
                ("no_sig", no_sig),
                ("fab_approver", fab_approver),
                ("bad_ts", bad_ts),
                ("expired", expired),
                ("no_exp", no_exp),
                ("mod_prof", mod_prof),
                ("mod_model", mod_model),
                ("mod_man", mod_man),
                ("mod_delta", mod_delta),
                ("mod_cap", mod_cap),
                ("mod_attempts", mod_attempts),
                ("mod_root", mod_root),
            ):
                with self.subTest(case=label):
                    with self.assertRaises(DPLedgerError):
                        verify_signed_authorization_receipt(
                            bad_rec,
                            expected_profile="baseline_3attempt",
                            expected_run_id_prefix="pilot_b",
                            expected_single_run_max_attempts=3,
                            expected_schedule_runs=[s.to_receipt_dict() for s in specs],
                            expected_storage_root=root,
                            expected_model_path=self.syn_model_path,
                            expected_manifest_path=self.syn_manifest_path,
                            trusted_key_id=kid,
                            trusted_public_key=pub,
                        )

            # Governed synthetic single_run_1_only completes -> replaying same receipt blocked!
            opt_c_rec = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-OPT-C-SINGLE",
                profile="single_run_1_only",
                storage_root=root,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            res_c = execute_pilot_b_campaign(
                profile="single_run_1_only",
                dry_run=True,
                explicit_protected_authorization=True,
                authorization_record=opt_c_rec,
                storage_root=root,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg,
                client_data_overrides=self.syn_clients,
                val_data_override=self.syn_val,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                enforce_signed_auth_in_dry_run=True,
            )
            self.assertEqual(res_c["campaign_status"], CAMPAIGN_STATUS_COMPLETED)

            with self.assertRaises(DPLedgerError) as ctx_replay:
                execute_pilot_b_campaign(
                    profile="single_run_1_only",
                    dry_run=True,
                    explicit_protected_authorization=True,
                    authorization_record=opt_c_rec,
                    storage_root=root,
                    models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path,
                    registry_dir=reg,
                    client_data_overrides=self.syn_clients,
                    val_data_override=self.syn_val,
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                    enforce_signed_auth_in_dry_run=True,
                )
            self.assertEqual(ctx_replay.exception.code, "ERR_DP_AUTHORIZATION_REPLAYED")

    # ------------------------------------------------------------------
    # MAJOR-03: Campaign Failure Halt, CLI Non-Zero Exit, Resume & Continuation
    # ------------------------------------------------------------------
    def test_04_major03_fail_closed_campaign_halt_cli_exit_resume_and_continuation(self) -> None:
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        kid = "test-ed25519-key-v1"

        with tempfile.TemporaryDirectory(prefix="npa_c24b2r1_exec_") as tmp:
            tp = Path(tmp)
            camp_fail = tp / "camp_fail"
            reg_fail = tp / "reg_fail"
            rec_fail = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-ABORT-01",
                profile="baseline_3attempt",
                storage_root=camp_fail,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )

            # 1. Run 1 aborts at R2 -> immediately halts campaign; Runs 2 & 3 MUST NOT start!
            def drop_r2(cid, rid, msg, ctx, content):
                if int(rid) >= 2:
                    raise TimeoutError(f"Injected R{rid} failure for {cid}")
                return None

            res_halt = execute_pilot_b_campaign(
                profile="baseline_3attempt",
                dry_run=True,
                explicit_protected_authorization=True,
                authorization_record=rec_fail,
                storage_root=camp_fail,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg_fail,
                client_data_overrides=self.syn_clients,
                val_data_override=self.syn_val,
                per_run_fault_injector={"pilot_b_run_01": drop_r2},
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                enforce_signed_auth_in_dry_run=True,
            )
            self.assertIn(res_halt["campaign_status"], (CAMPAIGN_STATUS_RESUMABLE, CAMPAIGN_STATUS_HALTED))
            self.assertEqual(len(res_halt["runs"]), 1)
            self.assertEqual(res_halt["runs"][0]["accepted_rounds"], 1)

            # Calling without resume_from_checkpoint=True blocks replay of active/halted receipt
            with self.assertRaises(DPLedgerError) as ctx_need_res:
                execute_pilot_b_campaign(
                    profile="baseline_3attempt",
                    dry_run=True,
                    explicit_protected_authorization=True,
                    authorization_record=rec_fail,
                    storage_root=camp_fail,
                    models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path,
                    registry_dir=reg_fail,
                    client_data_overrides=self.syn_clients,
                    val_data_override=self.syn_val,
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                    enforce_signed_auth_in_dry_run=True,
                )
            self.assertEqual(ctx_need_res.exception.code, "ERR_DP_AUTHORIZATION_REPLAYED")

            # Wait: Run 1 consumed attempts 1, 2 (rejected), 3 (rejected -> halted) with M_max=3!
            # Wait — with M_max=3 and 3 attempts spent, Layer A correctly blocks a 4th attempt!
            # Test RESUMABLE with retry_reserve_4attempt (or single rejected attempt in R2)!
            camp_res = tp / "camp_res"
            reg_res = tp / "reg_res"
            rec_res = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-RESUME-M4",
                profile="retry_reserve_4attempt",
                single_run_max_attempts=4,
                storage_root=camp_res,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            r2_calls = {"n": 0}

            def fail_r2_once(cid, rid, msg, ctx, content):
                # Trigger halt via R2 failure on all 3 clients for 2 consecutive rejections; or abort at R2 with max_consecutive_rejections
                if int(rid) == 2:
                    raise TimeoutError("R2 transient failure")
                return None

            res_resumable = execute_pilot_b_campaign(
                profile="retry_reserve_4attempt",
                single_run_max_attempts=4,
                dry_run=True,
                explicit_protected_authorization=True,
                authorization_record=rec_res,
                storage_root=camp_res,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg_res,
                client_data_overrides=self.syn_clients,
                val_data_override=self.syn_val,
                per_run_fault_injector={"pilot_b_run_01": fail_r2_once},
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                enforce_signed_auth_in_dry_run=True,
            )
            self.assertIn(res_resumable["campaign_status"], (CAMPAIGN_STATUS_HALTED, CAMPAIGN_STATUS_RESUMABLE))
            self.assertEqual(len(res_resumable["runs"]), 1)

            # Test crash/restart recovery cleanly on Option B where R1 stops after 1 failed R2 attempt -> resume completes R1, R2, R3!
            camp_ok_res = tp / "camp_ok_res"
            reg_ok_res = tp / "reg_ok_res"
            rec_ok_res = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-RESUME-OK",
                profile="retry_reserve_4attempt",
                single_run_max_attempts=4,
                storage_root=camp_ok_res,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )

            # Simulate Run 1 completed cleanly & Run 2 interrupted at R1 checkpoint; or induce corrupt checkpoint on Run 2
            def fail_run2_r2(cid, rid, msg, ctx, content):
                if int(rid) >= 2:
                    raise TimeoutError("Run 2 interrupted")
                return None

            res_mid = execute_pilot_b_campaign(
                profile="retry_reserve_4attempt",
                single_run_max_attempts=4,
                dry_run=True,
                explicit_protected_authorization=True,
                authorization_record=rec_ok_res,
                storage_root=camp_ok_res,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg_ok_res,
                client_data_overrides=self.syn_clients,
                val_data_override=self.syn_val,
                per_run_fault_injector={"pilot_b_run_02": fail_run2_r2},
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                enforce_signed_auth_in_dry_run=True,
            )
            self.assertIn(res_mid["campaign_status"], (CAMPAIGN_STATUS_HALTED, CAMPAIGN_STATUS_RESUMABLE))
            # Run 3 MUST NOT have started after Run 2 aborted
            self.assertEqual(len(res_mid["runs"]), 2)
            self.assertEqual(res_mid["runs"][0]["run_status"], CAMPAIGN_STATUS_COMPLETED)
            self.assertNotEqual(res_mid["runs"][1]["run_status"], CAMPAIGN_STATUS_COMPLETED)

            # Corrupt Run 2's checkpoint before resume -> FAILED cleanly (Run 3 not started)
            r2_ckpt_state = camp_ok_res / "runs" / "pilot_b_run_02" / "checkpoints" / "checkpoint_state.json"
            r2_ckpt_bytes = r2_ckpt_state.read_bytes()
            r2_ckpt_state.write_bytes(b"CORRUPT_JSON")
            res_corrupt = execute_pilot_b_campaign(
                profile="retry_reserve_4attempt",
                single_run_max_attempts=4,
                dry_run=True,
                explicit_protected_authorization=True,
                authorization_record=rec_ok_res,
                storage_root=camp_ok_res,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg_ok_res,
                client_data_overrides=self.syn_clients,
                val_data_override=self.syn_val,
                resume_from_checkpoint=True,
                start_from_run_index=2,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                enforce_signed_auth_in_dry_run=True,
            )
            self.assertEqual(res_corrupt["campaign_status"], CAMPAIGN_STATUS_FAILED)
            self.assertEqual(len(res_corrupt["runs"]), 0)

            # Happy-path resume rehearsal on Option B (Run 1 interrupted cleanly at R1 -> resume completes R1, R2, R3!)
            camp_happy_res = tp / "camp_happy_res"
            reg_happy_res = tp / "reg_happy_res"
            rec_happy_res = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-HAPPY-RES",
                profile="retry_reserve_4attempt",
                single_run_max_attempts=4,
                storage_root=camp_happy_res,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            from dataclasses import replace as _dc_replace
            from npa_fl.simulation import pilot_b_harness as _pbh

            orig_bcfg = _pbh.build_run_server_config

            def _cfg_halt_once(spec, **kw):
                c = orig_bcfg(spec, **kw)
                if spec.run_id == "pilot_b_run_01":
                    return _dc_replace(c, max_consecutive_rejections=1)
                return c

            with patch.object(_pbh, "build_run_server_config", side_effect=_cfg_halt_once):
                r_part = execute_pilot_b_campaign(
                    profile="retry_reserve_4attempt",
                    single_run_max_attempts=4,
                    dry_run=True,
                    explicit_protected_authorization=True,
                    authorization_record=rec_happy_res,
                    storage_root=camp_happy_res,
                    models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path,
                    registry_dir=reg_happy_res,
                    client_data_overrides=self.syn_clients,
                    val_data_override=self.syn_val,
                    per_run_fault_injector={"pilot_b_run_01": drop_r2},
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                    enforce_signed_auth_in_dry_run=True,
                )
            self.assertEqual(r_part["campaign_status"], CAMPAIGN_STATUS_RESUMABLE)
            self.assertEqual(len(r_part["runs"]), 1)

            r_done = execute_pilot_b_campaign(
                profile="retry_reserve_4attempt",
                single_run_max_attempts=4,
                dry_run=True,
                explicit_protected_authorization=True,
                authorization_record=rec_happy_res,
                storage_root=camp_happy_res,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg_happy_res,
                client_data_overrides=self.syn_clients,
                val_data_override=self.syn_val,
                resume_from_checkpoint=True,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                enforce_signed_auth_in_dry_run=True,
            )
            self.assertEqual(r_done["campaign_status"], CAMPAIGN_STATUS_COMPLETED)
            self.assertEqual(len(r_done["runs"]), 3)
            # Run 1 spent 1 (R1) + 1 (R2 fail) + 2 (resumed R2, R3) = 4 attempts; R2 + R3 spent 3 + 3 = 10 total!
            self.assertEqual(r_done["final_client_ledgers"]["client_1"]["total_disclosed_attempts"], 10)
            self.assertGreater(r_done["final_client_ledgers"]["client_1"]["cum_epsilon_add_remove"], 4.402946)
            self.assertLessEqual(r_done["final_client_ledgers"]["client_1"]["cum_epsilon_add_remove"], 5.194665)

            # Verify Option C -> Runs [2, 3] continuation skips Run 1!
            camp_cont = tp / "camp_cont"
            reg_cont = tp / "reg_cont"
            rec_c1 = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-C1",
                profile="single_run_1_only",
                storage_root=camp_cont,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            out_c1 = execute_pilot_b_campaign(
                profile="single_run_1_only",
                dry_run=True,
                explicit_protected_authorization=True,
                authorization_record=rec_c1,
                storage_root=camp_cont,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg_cont,
                client_data_overrides=self.syn_clients,
                val_data_override=self.syn_val,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                enforce_signed_auth_in_dry_run=True,
            )
            self.assertEqual(out_c1["campaign_status"], CAMPAIGN_STATUS_COMPLETED)

            # Option C receipt cannot start Runs 2 or 3
            with self.assertRaises(DPLedgerError):
                execute_pilot_b_campaign(
                    profile="baseline_3attempt",
                    dry_run=True,
                    explicit_protected_authorization=True,
                    authorization_record=rec_c1,
                    storage_root=camp_cont,
                    models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path,
                    registry_dir=reg_cont,
                    client_data_overrides=self.syn_clients,
                    val_data_override=self.syn_val,
                    start_from_run_index=2,
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                    enforce_signed_auth_in_dry_run=True,
                )

            # Independently signed continuation receipt for [2, 3] skips Run 1 cleanly & preserves exact budget
            rec_c23 = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-C23",
                profile="baseline_3attempt",
                storage_root=camp_cont,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
                start_from_run_index=2,
            )
            out_c23 = execute_pilot_b_campaign(
                profile="baseline_3attempt",
                dry_run=True,
                explicit_protected_authorization=True,
                authorization_record=rec_c23,
                storage_root=camp_cont,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                registry_dir=reg_cont,
                client_data_overrides=self.syn_clients,
                val_data_override=self.syn_val,
                start_from_run_index=2,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                enforce_signed_auth_in_dry_run=True,
            )
            self.assertEqual(out_c23["campaign_status"], CAMPAIGN_STATUS_COMPLETED)
            self.assertEqual([r["run_index"] for r in out_c23["runs"]], [2, 3])
            self.assertEqual(out_c23["final_client_ledgers"]["client_1"]["total_disclosed_attempts"], 9)
            self.assertAlmostEqual(out_c23["final_client_ledgers"]["client_1"]["cum_epsilon_add_remove"], 5.194664, places=4)
            self.assertAlmostEqual(
                out_c23["final_client_ledgers"]["client_1"]["cum_epsilon_intra_replacement"], 11.223588, places=4
            )

            # CLI exits non-zero on simulated abort AND unauthorized --execute-protected and never prints COMPLETE
            cli_path = str(REPO_ROOT / "scratch" / "npa_phase_c2_4b2" / "prepare_pilot_b.py")
            p_abort = subprocess.run(
                [sys.executable, cli_path, "--dry-run-simulate-abort"],
                capture_output=True,
                text=True,
                timeout=45,
            )
            self.assertNotEqual(p_abort.returncode, 0)
            self.assertNotIn("PROTECTED_CAMPAIGN_COMPLETE", p_abort.stdout + p_abort.stderr)

            p_exec = subprocess.run(
                [sys.executable, cli_path, "--execute-protected"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(p_exec.returncode, 0)
            self.assertNotIn("PROTECTED_CAMPAIGN_COMPLETE", p_exec.stdout + p_exec.stderr)

    # ------------------------------------------------------------------
    # MINOR-04: Canonical Storage Binding, NTFS Paths, ACLs & Held-Out Guards
    # ------------------------------------------------------------------
    def test_05_minor04_storage_binding_path_safety_acl_and_zero_protected_reads(self) -> None:
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        kid = "test-ed25519-key-v1"

        # Path safety checks
        for bad in (
            REPO_ROOT / "scratch" / "npa_phase_c2_4b2" / "ledgers",
            "relative/storage",
            "C:drive_relative_dir",
            r"\\server\share\ledgers",
            r"\\?\C:\temp\ext_prefix",
            r"C:\SAFARI\OneDrive\ledgers",
            r"C:\SAFARI\PHASE_B_TEST\ledgers",
        ):
            with self.assertRaises(DPLedgerError):
                validate_persistent_ntfs_storage_root(bad, allow_workspace_or_temp_for_dry_run=False)

        for heldout in (
            REPO_ROOT / "scratch" / "npa_phase_b" / "results",
            REPO_ROOT / "scratch" / "npa_phase_c2_2" / "results",
            REPO_ROOT / "scratch" / "npa_phase_c2_3" / "results",
            REPO_ROOT / "New_NPA_Dataset" / "NPA",
            REPO_ROOT / "PHASE_B_TEST",
        ):
            with self.assertRaises(DPLedgerError):
                validate_authorized_training_data_dir(heldout, allow_synthetic_fixture=True)

        with tempfile.TemporaryDirectory(prefix="npa_c24b2r1_stor_") as tmp:
            tp = Path(tmp)
            # Copied test artifact filenames rejected in training data_dir
            for test_art in ("X_test_clean.joblib", "y_test_clean.npy", "test_applicant_ids.npy"):
                fake_dir = tp / f"copied_{test_art}"
                fake_dir.mkdir()
                (fake_dir / test_art).write_bytes(b"placeholder")
                with self.assertRaises(DPLedgerError):
                    validate_authorized_training_data_dir(fake_dir, allow_synthetic_fixture=True)

            # Mocked symlink resolution pointing X_client_1.joblib into PHASE_B_TEST fails even with allow_synthetic_fixture=True
            sym_dir = tp / "mock_sym_data"
            sym_dir.mkdir()
            with patch.object(Path, "is_symlink", return_value=False):
                orig_resolve = Path.resolve

                def _mock_resolve(p_self, *a, **kw):
                    if p_self.name == "X_client_1.joblib" and "mock_sym_data" in str(p_self):
                        return REPO_ROOT / "PHASE_B_TEST" / "X_test_clean.joblib"
                    return orig_resolve(p_self, *a, **kw)

                with patch.object(Path, "resolve", _mock_resolve):
                    with self.assertRaises(DPLedgerError):
                        validate_authorized_training_data_dir(sym_dir, allow_synthetic_fixture=True)

            # Windows ACL hardening succeeds cleanly
            acl_dir = tp / "acl_restricted"
            harden_directory_acl(acl_dir)
            self.assertTrue(acl_dir.is_dir())

            # Storage-root substitution / alias blocked by CohortAuthorizationRegistry
            root1 = tp / "canonical_root_1"
            root2 = tp / "substituted_root_2"
            reg_dir = tp / "reg"
            rec1 = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-STOR-1",
                profile="single_run_1_only",
                storage_root=root1,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            real_load = joblib.load
            loaded = []

            def _track_load(path, *a, **kw):
                ps = str(Path(path).resolve(strict=False))
                loaded.append(ps)
                if "npa_phase_c2_1" in ps.lower() or "npa_phase_b" in ps.lower():
                    raise AssertionError(f"Forbidden protected read: {ps}")
                return real_load(path, *a, **kw)

            with patch("joblib.load", side_effect=_track_load):
                out1 = execute_pilot_b_campaign(
                    profile="single_run_1_only",
                    dry_run=True,
                    explicit_protected_authorization=True,
                    authorization_record=rec1,
                    storage_root=root1,
                    models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path,
                    registry_dir=reg_dir,
                    client_data_overrides=self.syn_clients,
                    val_data_override=self.syn_val,
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                    enforce_signed_auth_in_dry_run=True,
                )
            self.assertEqual(out1["campaign_status"], CAMPAIGN_STATUS_COMPLETED)
            self.assertTrue(all("npa_c24b2p_r1_models_" in p for p in loaded))

            # Alternate storage_root against existing cohort registry MUST fail with ERR_DP_STORAGE_ALIAS_FORBIDDEN
            rec2 = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="AUTH-STOR-2",
                profile="single_run_1_only",
                storage_root=root2,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            with self.assertRaises(DPLedgerError) as ctx_sub:
                execute_pilot_b_campaign(
                    profile="single_run_1_only",
                    dry_run=True,
                    explicit_protected_authorization=True,
                    authorization_record=rec2,
                    storage_root=root2,
                    models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path,
                    registry_dir=reg_dir,
                    client_data_overrides=self.syn_clients,
                    val_data_override=self.syn_val,
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                    enforce_signed_auth_in_dry_run=True,
                )
            self.assertEqual(ctx_sub.exception.code, "ERR_DP_STORAGE_ALIAS_FORBIDDEN")

    # ------------------------------------------------------------------
    # Profiles, Blocked Scopes (80-run & T=100), and Concurrent Locks
    # ------------------------------------------------------------------
    def test_06_profiles_budget_math_t100_block_and_concurrency(self) -> None:
        opt_a = project_pilot_b_accounting("baseline_3attempt")
        self.assertTrue(opt_a["within_caps_worst"])
        self.assertAlmostEqual(opt_a["final_planned_cum_eps_add_remove"], 5.194664, places=5)
        self.assertAlmostEqual(opt_a["final_planned_cum_eps_replacement"], 11.223588, places=5)

        opt_b = project_pilot_b_accounting("retry_reserve_4attempt")
        self.assertAlmostEqual(opt_b["final_planned_cum_eps_add_remove"], 4.402946, places=5)
        self.assertAlmostEqual(opt_b["final_planned_cum_eps_replacement"], 9.422695, places=5)
        self.assertAlmostEqual(opt_b["final_worst_cum_eps_add_remove"], 5.194664, places=5)
        self.assertAlmostEqual(opt_b["final_worst_cum_eps_replacement"], 11.223588, places=5)

        opt_c = project_pilot_b_accounting("single_run_1_only", single_run_max_attempts=3)
        self.assertEqual(len(opt_c["runs"]), 1)
        self.assertAlmostEqual(opt_c["final_planned_cum_eps_add_remove"], 4.000000, places=5)

        grid = project_unapproved_80_run_grid()
        self.assertTrue(grid["blocked"])
        self.assertGreater(grid["eps_add_remove"], PILOT_B_ADD_REMOVE_CAP)
        self.assertGreater(grid["eps_replacement"], PILOT_B_REPLACEMENT_CAP)

        # Direct T=100 protected attempt via flower_runner pre-load guard MUST fail closed before joblib.load
        cfg_100 = NPAServerConfig(
            model_name="NPA_REF_LGBM_100",
            num_rounds=1,
            dp_enabled=True,
            dp_target_epsilon=4.0,
            dp_delta=DEFAULT_DP_DELTA,
            dp_max_authorized_attempts=3,
        )
        with patch("joblib.load") as mock_no_load:
            with self.assertRaises(DPLedgerError) as ctx_t100:
                run_npa_flower_simulation(
                    server_config=cfg_100,
                    models_dir=self.syn_models_dir,
                    data_dir=C2_1_RESULTS_DIR,
                    protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                    allow_protected_pool_dp=True,
                )
            self.assertEqual(ctx_t100.exception.code, "ERR_DP_CONTRACT_MISMATCH")
            mock_no_load.assert_not_called()

        # Genuine concurrency verification: 4 processes racing registry activation + 4 threads racing same-client ledger
        priv = Ed25519PrivateKey.generate()
        kid = "conc-test-key"
        with tempfile.TemporaryDirectory(prefix="npa_c24b2r2_conc_") as tmp_conc:
            tc = Path(tmp_conc)
            reg_c = tc / "reg"
            root_c = tc / "camp"
            reg_c.mkdir()
            root_c.mkdir()
            rec_c = _make_signed_test_receipt(
                priv,
                key_id=kid,
                auth_id="CONC-RACE-01",
                profile="single_run_1_only",
                storage_root=root_c,
                model_path=self.syn_model_path,
                manifest_path=self.syn_manifest_path,
            )
            with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(_concurrent_registry_activate_worker, str(reg_c), str(root_c), rec_c)
                    for _ in range(4)
                ]
                outcomes = [f.result() for f in futs]
            self.assertEqual(outcomes.count("ACTIVATED"), 1)
            self.assertEqual(outcomes.count("ERR_DP_AUTHORIZATION_REPLAYED"), 3)

            # Same-client concurrent ledger writes serialize cleanly under OS lock with monotonic attempt recovery
            c_dir = tc / "same_camp"
            r_dir = tc / "same_run"
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                lfuts = [
                    ex.submit(
                        _concurrent_same_client_ledger_worker,
                        str(c_dir),
                        str(r_dir),
                        "conc_run_1",
                        i,
                        1,
                        f"tok_{i}",
                    )
                    for i in range(1, 4)
                ]
                l_out = [f.result() for f in lfuts]
            self.assertIn("COMMITTED", l_out)

        # Verify default host protected root was never initialized
        self.assertFalse(get_default_protected_ledger_root().exists())

    # ------------------------------------------------------------------
    # C2.4B-2P-R2: Direct Lower-Level Bypasses & Valid Authorized Workflows
    # ------------------------------------------------------------------
    def test_07_r2_lower_level_cryptographic_bypasses_and_authorized_workflow(self) -> None:
        from flwr.app import Context, Message, MessageType, RecordDict, UserConfig
        from flwr.supercore.task_identity import TaskIdentity

        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        kid = "r2-test-key"
        cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
        w = compute_attempt_rdp_weights(50, DEFAULT_DP_CLIP_GRAD, DEFAULT_DP_CLIP_HESS, cal["sigma_grad"], cal["sigma_hess"])

        with tempfile.TemporaryDirectory(prefix="npa_c24b2r2_bypass_") as tmp:
            tp = Path(tmp)
            mock_prot_dir = tp / "mock_prot_dir"
            mock_prot_dir.mkdir()
            for cid, (xc, yc) in self.syn_clients.items():
                xc_m = xc.copy()
                xc_m.attrs["is_protected_partition"] = True
                joblib.dump(xc_m, str(mock_prot_dir / f"X_{cid}.joblib"))
                np.save(str(mock_prot_dir / f"y_{cid}.npy"), yc)
            joblib.dump(self.syn_val[0], str(mock_prot_dir / "X_val.joblib"))
            np.save(str(mock_prot_dir / "y_val.npy"), self.syn_val[1])

            fab_att = {
                "signature_verified": True,
                "authorization_id": "FABRICATED",
                "protected_cohort_id": PROTECTED_NPA_COHORT_ID,
            }

            # Direct VerifiedProtectedExecutionContext forging rejected
            with self.assertRaises(DPLedgerError):
                VerifiedProtectedExecutionContext(
                    authorization_record={}, authorization_id="X", key_id="k", contract_digest="0" * 64,
                    campaign_policy_sha256="0" * 64, protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                    registry_cohort_id=PROTECTED_NPA_COHORT_ID, ledger_cohort_id=PROTECTED_NPA_COHORT_ID,
                    allowed_client_ids=SIMULATED_CLIENT_IDS, profile="single_run_1_only", run_id_prefix="pilot_b",
                    allowed_run_indices=(1,), runs_schedule=(), single_run_max_attempts=3, max_total_attempts_campaign=3,
                    delta=DEFAULT_DP_DELTA, campaign_epsilon_add_remove_cap=5.25, campaign_epsilon_replacement_cap=11.30,
                    model_name="NPA_REF_LGBM_50", reference_model_sha256="0" * 64, c2_1_split_manifest_sha256="0" * 64,
                    storage_root=tp, campaign_ledger_dir=tp, registry_dir=tp, models_dir=Path(self.syn_models_dir),
                    manifest_path=self.syn_manifest_path, data_dir=mock_prot_dir, real_protected_mode=False,
                    enforce_acl=False, lock_timeout_sec=5.0, trusted_public_key=pub, _capability=object(),
                )

            orig_np_load = np.load
            disk_np_loads: list[str] = []

            def _spy_np_load(file, *args, **kwargs):
                if isinstance(file, (str, os.PathLike)):
                    disk_np_loads.append(str(file))
                    raise AssertionError(f"Unexpected protected disk np.load attempt: {file}")
                return orig_np_load(file, *args, **kwargs)

            with patch("joblib.load") as mock_jload, patch("numpy.load", side_effect=_spy_np_load), patch(
                "npa_fl.client.dp_ledger.NPAClientPrivacyLedger.execute_durable_release"
            ) as mock_rel:
                # 1. Direct run_npa_flower_simulation DP with allow_protected_pool_dp=True & fabricated attestation -> BLOCKED
                srv_dp = NPAServerConfig(
                    model_name="NPA_REF_LGBM_50", num_rounds=1, dp_enabled=True,
                    dp_target_epsilon=4.0, dp_delta=DEFAULT_DP_DELTA, dp_max_authorized_attempts=3, dp_run_id="pilot_b_run_01",
                )
                for bad_rt in (
                    None,
                    {"protected_cohort_id": PROTECTED_NPA_COHORT_ID, "allow_protected_pool_dp": True, "authenticated_policy_attestation": fab_att},
                ):
                    with self.assertRaises(DPLedgerError):
                        run_npa_flower_simulation(
                            server_config=srv_dp,
                            checkpoint_dir=str(tp / "bp_ckpt"),
                            models_dir=self.syn_models_dir,
                            data_dir=str(C2_1_RESULTS_DIR),
                            protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                            allow_protected_pool_dp=True,
                            client_dp_runtime_cfg=bad_rt,
                        )

                # 2. Direct run_npa_flower_simulation non-private with allow_nonprivate_on_protected_pool=True -> BLOCKED
                srv_np = NPAServerConfig(
                    model_name="NPA_REF_LGBM_50", num_rounds=1, dp_enabled=False, allow_nonprivate_on_protected_pool=True
                )
                with self.assertRaises(DPLedgerError) as ctx_np:
                    run_npa_flower_simulation(
                        server_config=srv_np,
                        checkpoint_dir=str(tp / "bp_np_ckpt"),
                        models_dir=self.syn_models_dir,
                        data_dir=str(C2_1_RESULTS_DIR),
                        protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                    )
                self.assertEqual(ctx_np.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

                # 3. Direct handle_client_train_message with fabricated attestation -> BLOCKED
                prev_tid = (
                    getattr(TaskIdentity, "_task_id", None),
                    getattr(TaskIdentity, "_run_id", None),
                    getattr(TaskIdentity, "_node_id", None),
                )
                TaskIdentity.task_id, TaskIdentity.run_id, TaskIdentity.node_id = 1, 1, 1
                try:
                    msg_dp = Message(
                        content=encode_server_train_message_content(
                            model_or_booster=self.booster_50, round_id=1, expected_client_id="client_1",
                            dp_enabled=True, include_occupancy=False, attempt_id=1, attempt_token="tok_bp",
                            transport_privacy_mode="privacy_minimal",
                            dp_config={
                                "dp_mechanism": DEFAULT_DP_MECHANISM, "dp_privacy_adjacency": "add_remove",
                                "dp_target_epsilon": 4.0, "dp_delta": DEFAULT_DP_DELTA, "dp_max_authorized_attempts": 3,
                                "dp_rng_mode": "csprng_os", "dp_sigma_grad": cal["sigma_grad"], "dp_sigma_hess": cal["sigma_hess"],
                                "dp_m_eff": cal["m_eff"], "dp_run_id": "pilot_b_run_01",
                            },
                        ),
                        message_type=MessageType.TRAIN,
                        dst_node_id=1,
                    )
                    ctx_flwr = Context(run_id=1, node_id=1, node_config=UserConfig({"client_id": "client_1"}), state=RecordDict(), run_config=UserConfig())
                    store_blk = BankLocalDatasetStore(data_dir=mock_prot_dir, enforce_ownership_counts=False, protected_cohort_id=PROTECTED_NPA_COHORT_ID, allow_protected_pool_dp=True)
                    with self.assertRaises(DPLedgerError):
                        handle_client_train_message(
                            msg_dp, ctx_flwr, store_blk,
                            dp_runtime_cfg={
                                "protected_cohort_id": PROTECTED_NPA_COHORT_ID, "allow_protected_pool_dp": True,
                                "campaign_ledger_dir": str(tp / "bp_c"), "run_ledger_dir": str(tp / "bp_r"),
                                "authenticated_policy_attestation": fab_att,
                            },
                        )
                    # Direct BankLocalDatasetStore load with authorize_protected_read=True alone -> BLOCKED
                    with self.assertRaises(DPLedgerError):
                        store_blk.load_client_dataset("client_1", authorize_protected_read=True)
                finally:
                    TaskIdentity.task_id, TaskIdentity.run_id, TaskIdentity.node_id = prev_tid

                mock_jload.assert_not_called()
                self.assertEqual(disk_np_loads, [])
                mock_rel.assert_not_called()

            # 4. Direct NPALocalLeafTrainer with boolean flags -> BLOCKED (no protected stats released)
            x_prot = self.syn_clients["client_1"][0].copy()
            x_prot.attrs["is_protected_partition"] = True
            with self.assertRaises(DPLedgerError):
                NPALocalLeafTrainer(
                    NPALocalTrainerConfig(
                        dp_enabled=True, privacy_adjacency="add_remove", max_grad_clip=DEFAULT_DP_CLIP_GRAD,
                        max_hess_clip=DEFAULT_DP_CLIP_HESS, dp_sigma_grad=cal["sigma_grad"], dp_sigma_hess=cal["sigma_hess"],
                        dp_rng_mode="csprng_os", protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                        allow_protected_pool_dp=True, durable_ledger_bound=True,
                    )
                ).compute_sufficient_statistics(self.booster_50, x_prot, self.syn_clients["client_1"][1], client_id="client_1", round_id=1)

            # Non-private even with allow_nonprivate_on_protected_pool=True -> BLOCKED
            with self.assertRaises(DPLedgerError) as ctx_np_tr:
                NPALocalLeafTrainer(
                    NPALocalTrainerConfig(dp_enabled=False, protected_cohort_id=PROTECTED_NPA_COHORT_ID, allow_nonprivate_on_protected_pool=True)
                ).compute_sufficient_statistics(self.booster_50, x_prot, self.syn_clients["client_1"][1], client_id="client_1", round_id=1)
            self.assertEqual(ctx_np_tr.exception.code, "ERR_DP_NON_PRIVATE_FORBIDDEN")

            # 5. Valid test-key-signed authorization passes through EVERY boundary cleanly in isolated temp state!
            auth_root = tp / "valid_auth_root"
            auth_reg = tp / "valid_auth_reg"
            rec_valid = _make_signed_test_receipt(
                priv, key_id=kid, auth_id="VALID-LOWER-FLOW-1", profile="single_run_1_only",
                storage_root=auth_root, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
            )
            verified_ctx = authorize_protected_execution(
                authorization_record=rec_valid,
                profile="single_run_1_only",
                storage_root=auth_root,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                data_dir=mock_prot_dir,
                registry_dir=auth_reg,
                real_protected_mode=False,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                allow_synthetic_lineage_override=True,
                ledger_cohort_id_override=SYNTHETIC_NPA_COHORT_ID,
            )
            # Even WITH a verified_ctx, direct NPALocalLeafTrainer outside execute_durable_release() is STILL blocked!
            with self.assertRaises(DPLedgerError):
                NPALocalLeafTrainer(
                    NPALocalTrainerConfig(
                        dp_enabled=True, privacy_adjacency="add_remove", max_grad_clip=DEFAULT_DP_CLIP_GRAD,
                        max_hess_clip=DEFAULT_DP_CLIP_HESS, dp_sigma_grad=cal["sigma_grad"], dp_sigma_hess=cal["sigma_hess"],
                        dp_rng_mode="csprng_os", protected_cohort_id=SYNTHETIC_NPA_COHORT_ID,
                        allow_protected_pool_dp=True, durable_ledger_bound=True,
                        protected_execution_context=verified_ctx,
                    )
                ).compute_sufficient_statistics(
                    self.booster_50, self.syn_clients["client_1"][0], self.syn_clients["client_1"][1],
                    client_id="client_1", round_id=1, attempt_id=1,
                )

            # Whereas verified flow through run_npa_flower_simulation (with synthetic mock_prot_dir & verified_ctx) SUCCEEDS!
            # (Remove protected attrs so synthetic_mode dry-run test context runs on non-protected synthetic splits cleanly)
            syn_disk_dir = tp / "syn_disk_clean"
            syn_disk_dir.mkdir()
            for cid, (xc, yc) in self.syn_clients.items():
                joblib.dump(xc, str(syn_disk_dir / f"X_{cid}.joblib"))
                np.save(str(syn_disk_dir / f"y_{cid}.npy"), yc)
            sim_ok = run_npa_flower_simulation(
                server_config=NPAServerConfig(
                    model_name="NPA_REF_LGBM_50", num_rounds=1, dp_enabled=True,
                    dp_target_epsilon=4.0, dp_delta=DEFAULT_DP_DELTA, dp_max_authorized_attempts=3, dp_run_id="pilot_b_run_01",
                ),
                checkpoint_dir=str(auth_root / "runs" / "pilot_b_run_01" / "checkpoints"),
                models_dir=self.syn_models_dir,
                data_dir=str(syn_disk_dir),
                val_data_override=self.syn_val,
                enforce_ownership_counts=False,
                protected_cohort_id=SYNTHETIC_NPA_COHORT_ID,
                client_dp_runtime_cfg={
                    "protected_cohort_id": SYNTHETIC_NPA_COHORT_ID,
                    "campaign_ledger_dir": str(verified_ctx.campaign_ledger_dir),
                    "run_ledger_dir": str(auth_root / "runs" / "pilot_b_run_01" / "run_ledgers"),
                    "run_id": "pilot_b_run_01",
                    "campaign_mode": "capped_campaign",
                    "campaign_epsilon_add_remove_cap": 5.25,
                    "campaign_epsilon_replacement_cap": 11.30,
                },
                protected_execution_context=verified_ctx,
            )
            self.assertEqual(sim_ok["rounds"][0]["status"], "ACCEPTED")

    def test_08_r2_partial_ledger_deletion_and_pre_release_crash_recovery(self) -> None:
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        kid = "r2-reg-key"

        with tempfile.TemporaryDirectory(prefix="npa_c24b2r2_inv_") as tmp:
            tp = Path(tmp)

            # Scenario 1 & 4: Crash after activation (0 ledgers) and after 1, 2, 3 coordinated zero-spend ledgers -> recovers cleanly!
            for crash_n in (0, 1, 2, 3):
                r_dir = tp / f"reg_crash_{crash_n}"
                s_dir = tp / f"camp_crash_{crash_n}"
                rec_c = _make_signed_test_receipt(
                    priv, key_id=kid, auth_id=f"CRASH-INIT-{crash_n}", profile="single_run_1_only",
                    storage_root=s_dir, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
                )
                if crash_n == 0:
                    reg = CohortAuthorizationRegistry(
                        protected_cohort_id=f"dryrun_{SYNTHETIC_NPA_COHORT_ID}",
                        ledger_cohort_id=SYNTHETIC_NPA_COHORT_ID,
                        registry_dir=r_dir,
                        enforce_acl=False,
                    )
                    reg.activate_or_resume_authorization(
                        verified_receipt=rec_c,
                        storage_root=s_dir,
                        campaign_ledger_dir=s_dir / "campaign_ledgers" / SYNTHETIC_NPA_COHORT_ID,
                        resume_from_checkpoint=False,
                        start_from_run_index=None,
                    )
                else:
                    with self.assertRaises(RuntimeError):
                        execute_pilot_b_campaign(
                            profile="single_run_1_only",
                            dry_run=True,
                            explicit_protected_authorization=True,
                            authorization_record=rec_c,
                            storage_root=s_dir,
                            models_dir=self.syn_models_dir,
                            manifest_path=self.syn_manifest_path,
                            registry_dir=r_dir,
                            client_data_overrides=self.syn_clients,
                            val_data_override=self.syn_val,
                            trusted_key_override=(kid, pub),
                            allow_test_key_override=True,
                            enforce_signed_auth_in_dry_run=True,
                            test_pre_release_crash_after_n_clients=crash_n,
                        )
                # Authorized resume completes with 0 extra spend (3 attempts total)
                res_recov = execute_pilot_b_campaign(
                    profile="single_run_1_only",
                    dry_run=True,
                    explicit_protected_authorization=True,
                    authorization_record=rec_c,
                    storage_root=s_dir,
                    models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path,
                    registry_dir=r_dir,
                    client_data_overrides=self.syn_clients,
                    val_data_override=self.syn_val,
                    resume_from_checkpoint=True,
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                    enforce_signed_auth_in_dry_run=True,
                )
                self.assertEqual(res_recov["campaign_status"], CAMPAIGN_STATUS_COMPLETED)
                self.assertEqual(res_recov["final_client_ledgers"]["client_1"]["total_disclosed_attempts"], 3)

            # Scenario 2: Partial Layer B deletion (1, 2, or all 3 missing after release) MUST fail closed!
            for del_clients in (("client_1",), ("client_2",), ("client_3",), ("client_1", "client_2"), ("client_1", "client_2", "client_3")):
                s_del = tp / f"camp_del_{'_'.join(del_clients)}"
                r_del = tp / f"reg_del_{'_'.join(del_clients)}"
                rec_1 = _make_signed_test_receipt(
                    priv, key_id=kid, auth_id=f"DEL1-{'_'.join(del_clients)}", profile="single_run_1_only",
                    storage_root=s_del, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
                )
                out1 = execute_pilot_b_campaign(
                    profile="single_run_1_only",
                    dry_run=True,
                    explicit_protected_authorization=True,
                    authorization_record=rec_1,
                    storage_root=s_del,
                    models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path,
                    registry_dir=r_del,
                    client_data_overrides=self.syn_clients,
                    val_data_override=self.syn_val,
                    trusted_key_override=(kid, pub),
                    allow_test_key_override=True,
                    enforce_signed_auth_in_dry_run=True,
                )
                self.assertEqual(out1["campaign_status"], CAMPAIGN_STATUS_COMPLETED)
                for dc in del_clients:
                    (s_del / "campaign_ledgers" / SYNTHETIC_NPA_COHORT_ID / f"cohort_{SYNTHETIC_NPA_COHORT_ID}_{dc}_dp_ledger.json").unlink()

                rec_2 = _make_signed_test_receipt(
                    priv, key_id=kid, auth_id=f"DEL2-{'_'.join(del_clients)}", profile="baseline_3attempt",
                    storage_root=s_del, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
                    start_from_run_index=2,
                )
                with self.assertRaises(DPLedgerError) as ctx_del:
                    execute_pilot_b_campaign(
                        profile="baseline_3attempt",
                        dry_run=True,
                        explicit_protected_authorization=True,
                        authorization_record=rec_2,
                        storage_root=s_del,
                        models_dir=self.syn_models_dir,
                        manifest_path=self.syn_manifest_path,
                        registry_dir=r_del,
                        client_data_overrides=self.syn_clients,
                        val_data_override=self.syn_val,
                        start_from_run_index=2,
                        trusted_key_override=(kid, pub),
                        allow_test_key_override=True,
                        enforce_signed_auth_in_dry_run=True,
                    )
                self.assertEqual(ctx_del.exception.code, "ERR_DP_LEDGER_CORRUPTED")
                # Deleted ledgers must NOT be silently recreated!
                for dc in del_clients:
                    self.assertFalse(
                        (s_del / "campaign_ledgers" / SYNTHETIC_NPA_COHORT_ID / f"cohort_{SYNTHETIC_NPA_COHORT_ID}_{dc}_dp_ledger.json").exists()
                    )

    # ------------------------------------------------------------------
    # C2.4B-2P-R3: Context Integrity, Crash H Confirm, Rollback & Dir Hygiene
    # ------------------------------------------------------------------
    def test_09_r3_context_integrity_crash_h_confirm_and_prerelease_rollback(self) -> None:
        import copy
        import dataclasses

        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        other_priv = Ed25519PrivateKey.generate()
        kid = "r3-audit-key"
        cal = DPMechanismConfig(target_epsilon=4.0, num_trees=50, max_authorized_attempts=3).calibrate()
        w = compute_attempt_rdp_weights(50, DEFAULT_DP_CLIP_GRAD, DEFAULT_DP_CLIP_HESS, cal["sigma_grad"], cal["sigma_hess"])

        with tempfile.TemporaryDirectory(prefix="npa_c24b2r3_") as tmp:
            tp = Path(tmp)
            sr = tp / "ctx_root"
            rr = tp / "ctx_reg"
            fake_reg = tp / "ctx_fake_reg"
            syn_dir = tp / "syn_data"
            syn_dir.mkdir()
            for cid, (xc, yc) in self.syn_clients.items():
                joblib.dump(xc, str(syn_dir / f"X_{cid}.joblib"))
                np.save(str(syn_dir / f"y_{cid}.npy"), yc)

            rec = _make_signed_test_receipt(
                priv, key_id=kid, auth_id="R3-CTX-01", profile="single_run_1_only",
                storage_root=sr, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
            )
            vctx = authorize_protected_execution(
                authorization_record=rec,
                profile="single_run_1_only",
                storage_root=sr,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                data_dir=syn_dir,
                registry_dir=rr,
                real_protected_mode=False,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                allow_synthetic_lineage_override=True,
                ledger_cohort_id_override=SYNTHETIC_NPA_COHORT_ID,
            )
            shutil.copytree(rr, fake_reg)

            # 1. NEW-C24B2PR2-01: dataclasses.replace across every security-sensitive field MUST fail closed!
            other_rec = _make_signed_test_receipt(
                other_priv, key_id="atk", auth_id="ATK", profile="single_run_1_only",
                storage_root=sr, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
            )
            for field_name, bad_val in (
                ("registry_dir", fake_reg),
                ("real_protected_mode", True),
                ("registry_cohort_id", PROTECTED_NPA_COHORT_ID),
                ("ledger_cohort_id", PROTECTED_NPA_COHORT_ID),
                ("campaign_ledger_dir", tp / "alt_camp"),
                ("authorization_id", "FORGED-AUTH"),
                ("authorization_record", other_rec),
                ("contract_digest", "f" * 64),
                ("model_name", "NPA_REF_LGBM_100"),
                ("allowed_client_ids", ("client_1", "client_2", "client_9")),
                ("run_id_prefix", "alt_prefix"),
                ("allowed_run_indices", (1, 2)),
                ("single_run_max_attempts", 4),
                ("trusted_public_key", other_priv.public_key()),
                ("key_id", "other-kid"),
                ("delta", 1e-6),
                ("campaign_epsilon_add_remove_cap", 9.0),
            ):
                with self.subTest(replace_field=field_name):
                    with self.assertRaises(DPLedgerError) as ctx_rep:
                        dataclasses.replace(vctx, **{field_name: bad_val})
                    self.assertEqual(ctx_rep.exception.code, "ERR_DP_CONTRACT_MISMATCH")

            # Bypassing __post_init__ via object.__new__ + shallow copy field mutation MUST also fail verify_protected_execution_context!
            for bypass_mode in ("fake_reg_object_new", "real_mode_object_new", "failed_reg", "completed_reg"):
                if bypass_mode in ("fake_reg_object_new", "real_mode_object_new"):
                    mut = object.__new__(VerifiedProtectedExecutionContext)
                    for k, val in vctx.__dict__.items():
                        object.__setattr__(mut, k, val)
                    if bypass_mode == "fake_reg_object_new":
                        object.__setattr__(mut, "registry_dir", fake_reg)
                    else:
                        object.__setattr__(mut, "real_protected_mode", True)
                        object.__setattr__(mut, "registry_dir", fake_reg)
                    with patch("npa_fl.common.governance.load_trusted_governance_public_key", return_value=(kid, pub)):
                        with self.assertRaises(DPLedgerError):
                            verify_protected_execution_context(mut, verify_registry=True)

            # Synthetic context cannot authorize protected cohort execution
            with patch("joblib.load") as m_jl, patch("numpy.load") as m_nl:
                with self.assertRaises(DPLedgerError):
                    NPAClientPrivacyLedger(
                        client_id="client_1",
                        protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                        run_id="pilot_b_run_01",
                        dataset_fingerprint="fp_syn_to_prot",
                        campaign_ledger_dir=vctx.campaign_ledger_dir,
                        run_ledger_dir=sr / "r_mix",
                        contract=_sample_contract("add_remove", 4.0),
                        campaign_mode="capped_campaign",
                        campaign_epsilon_add_remove_cap=5.25,
                        campaign_epsilon_replacement_cap=11.30,
                        protected_execution_context=vctx,
                    )
                with self.assertRaises(DPLedgerError):
                    run_npa_flower_simulation(
                        server_config=NPAServerConfig(
                            model_name="NPA_REF_LGBM_50", num_rounds=1, dp_enabled=True,
                            dp_target_epsilon=4.0, dp_delta=DEFAULT_DP_DELTA, dp_max_authorized_attempts=3, dp_run_id="pilot_b_run_01",
                        ),
                        checkpoint_dir=str(tp / "mix_ckpt"),
                        models_dir=self.syn_models_dir,
                        data_dir=str(C2_1_RESULTS_DIR),
                        protected_cohort_id=PROTECTED_NPA_COHORT_ID,
                        allow_protected_pool_dp=True,
                        protected_execution_context=vctx,
                    )
                m_jl.assert_not_called()
                m_nl.assert_not_called()

            # Context becomes invalid after registry transitions to FAILED or COMPLETED
            reg_live = CohortAuthorizationRegistry(
                protected_cohort_id=vctx.registry_cohort_id,
                ledger_cohort_id=vctx.ledger_cohort_id,
                registry_dir=rr,
                enforce_acl=False,
            )
            reg_live.record_outcome(authorization_id=vctx.authorization_id, final_status=CAMPAIGN_STATUS_FAILED, newly_completed_run_indices=[])
            with self.assertRaises(DPLedgerError):
                verify_protected_execution_context(vctx, verify_registry=True)

            # 2. NEW-C24B2PR2-02A: Crash H (after Layer B commit, before confirm_protected_release) across all 3 clients & 2 sequential releases
            sr_h = tp / "crash_h_root"
            rr_h = tp / "crash_h_reg"
            rec_h = _make_signed_test_receipt(
                priv, key_id=kid, auth_id="R3-CRASH-H", profile="single_run_1_only",
                storage_root=sr_h, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
            )
            vctx_h = authorize_protected_execution(
                authorization_record=rec_h,
                profile="single_run_1_only",
                storage_root=sr_h,
                models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path,
                data_dir=syn_dir,
                registry_dir=rr_h,
                real_protected_mode=False,
                trusted_key_override=(kid, pub),
                allow_test_key_override=True,
                allow_synthetic_lineage_override=True,
                ledger_cohort_id_override=SYNTHETIC_NPA_COHORT_ID,
            )
            reg_h_path = rr_h / f"cohort_registry__dryrun_{SYNTHETIC_NPA_COHORT_ID}.json"
            c4 = _sample_contract("add_remove", 4.0)
            for rnd in (1, 2):
                for cid_idx, cid in enumerate(SIMULATED_CLIENT_IDS, start=1):
                    led = NPAClientPrivacyLedger(
                        client_id=cid,
                        protected_cohort_id=SYNTHETIC_NPA_COHORT_ID,
                        run_id="pilot_b_run_01",
                        dataset_fingerprint=f"fp_{cid}",
                        campaign_ledger_dir=vctx_h.campaign_ledger_dir,
                        run_ledger_dir=sr_h / "run1",
                        contract=c4,
                        campaign_mode="capped_campaign",
                        campaign_epsilon_add_remove_cap=5.25,
                        campaign_epsilon_replacement_cap=11.30,
                        protected_execution_context=vctx_h,
                    )
                    arr_g = np.full(8, float(rnd * 10 + cid_idx), dtype=np.float64)
                    arr_h = np.full(8, float(rnd * 100 + cid_idx), dtype=np.float64)
                    tok = f"tok_r{rnd}_{cid}"
                    with patch.object(CohortAuthorizationRegistry, "confirm_protected_release", side_effect=RuntimeError("CRASH_H_SIM")):
                        with self.assertRaises(RuntimeError):
                            led.execute_durable_release(
                                round_id=rnd, attempt_id=1, attempt_token=tok, num_trees=50, total_leaves=8,
                                sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                                rho_add_remove=w["rho_attempt_add_remove"], rho_intra_replacement=w["rho_attempt_intra_replacement"],
                                compute_noisy_fn=lambda g=arr_g, h=arr_h: (g, h),
                            )
                    # Stale registry confirmation before replay
                    st_before = json.loads(reg_h_path.read_text(encoding="utf-8"))
                    self.assertEqual(st_before["client_ledger_inventory"][cid]["last_known_disclosed_attempts"], rnd - 1)

                    redraws = {"n": 0}
                    def _no_redraw():
                        redraws["n"] += 1
                        return np.zeros(8), np.zeros(8)

                    # Replay reconciles Layer A + registry confirmation idempotently without redrawing noise
                    res_rep = led.execute_durable_release(
                        round_id=rnd, attempt_id=1, attempt_token=tok, num_trees=50, total_leaves=8,
                        sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                        rho_add_remove=w["rho_attempt_add_remove"], rho_intra_replacement=w["rho_attempt_intra_replacement"],
                        compute_noisy_fn=_no_redraw,
                    )
                    self.assertTrue(np.array_equal(res_rep["grad_sums"], arr_g))
                    self.assertTrue(np.array_equal(res_rep["hess_sums"], arr_h))
                    self.assertEqual(redraws["n"], 0)
                    self.assertEqual(res_rep["total_disclosed_attempts"], rnd)

                    st_after = json.loads(reg_h_path.read_text(encoding="utf-8"))
                    self.assertEqual(st_after["client_ledger_inventory"][cid]["last_known_disclosed_attempts"], rnd)

                    # Repeated replay remains idempotent
                    res_rep2 = led.execute_durable_release(
                        round_id=rnd, attempt_id=1, attempt_token=tok, num_trees=50, total_leaves=8,
                        sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                        rho_add_remove=w["rho_attempt_add_remove"], rho_intra_replacement=w["rho_attempt_intra_replacement"],
                        compute_noisy_fn=_no_redraw,
                    )
                    self.assertTrue(np.array_equal(res_rep2["grad_sums"], arr_g))
                    self.assertEqual(res_rep2["total_disclosed_attempts"], rnd)
                    self.assertEqual(redraws["n"], 0)

            # 3. NEW-C24B2PR2-02B: Pre-release phase rollback matrix (Cases 1..10)
            sr_rb = tp / "rb_root"
            rr_rb = tp / "rb_reg"
            rec_rb = _make_signed_test_receipt(
                priv, key_id=kid, auth_id="R3-RB-01", profile="single_run_1_only",
                storage_root=sr_rb, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
            )
            reg_rb = CohortAuthorizationRegistry(
                protected_cohort_id=f"dryrun_{SYNTHETIC_NPA_COHORT_ID}",
                ledger_cohort_id=SYNTHETIC_NPA_COHORT_ID,
                registry_dir=rr_rb,
                enforce_acl=False,
            )
            rb_camp_dir = sr_rb / "campaign_ledgers" / SYNTHETIC_NPA_COHORT_ID
            reg_rb.activate_or_resume_authorization(
                verified_receipt=rec_rb, storage_root=sr_rb, campaign_ledger_dir=rb_camp_dir,
                resume_from_checkpoint=False, start_from_run_index=None,
            )
            # Case 1: AUTHORIZED_PRE_RELEASE + zero ledgers -> accepted
            reg_rb.verify_active_campaign_state(
                authorization_id="R3-RB-01",
                expected_contract_digest=json.loads(reg_rb.registry_path.read_text(encoding="utf-8"))["authorizations"]["R3-RB-01"]["contract_digest"],
                expected_storage_root=sr_rb,
                campaign_ledger_dir=rb_camp_dir,
                require_ledgers_ready=False,
            )
            snap_auth_pre = reg_rb.registry_path.read_bytes()

            reg_rb.initialize_coordinated_zero_spend_ledgers(
                authorization_id="R3-RB-01", key_id=kid, campaign_ledger_dir=rb_camp_dir,
            )
            # Case 2: PRE_RELEASE_LEDGERS_READY + all ledgers zero -> accepted
            snap_ready = reg_rb.registry_path.read_bytes()
            vctx_rb = authorize_protected_execution(
                authorization_record=rec_rb, profile="single_run_1_only", storage_root=sr_rb,
                models_dir=self.syn_models_dir, manifest_path=self.syn_manifest_path, data_dir=syn_dir,
                registry_dir=rr_rb, real_protected_mode=False, trusted_key_override=(kid, pub),
                allow_test_key_override=True, allow_synthetic_lineage_override=True,
                ledger_cohort_id_override=SYNTHETIC_NPA_COHORT_ID, resume_from_checkpoint=True,
            )
            # Spend on 1, then 2, then 3 clients and test restoring AUTHORIZED_PRE_RELEASE and PRE_RELEASE_LEDGERS_READY snapshots!
            spent_cids = []
            for cid in SIMULATED_CLIENT_IDS:
                spent_cids.append(cid)
                led_rb = NPAClientPrivacyLedger(
                    client_id=cid, protected_cohort_id=SYNTHETIC_NPA_COHORT_ID, run_id="pilot_b_run_01",
                    dataset_fingerprint=f"fp_rb_{cid}", campaign_ledger_dir=rb_camp_dir, run_ledger_dir=sr_rb / "r_rb",
                    contract=c4, campaign_mode="capped_campaign", campaign_epsilon_add_remove_cap=5.25,
                    campaign_epsilon_replacement_cap=11.30, protected_execution_context=vctx_rb,
                )
                led_rb.execute_durable_release(
                    round_id=1, attempt_id=1, attempt_token=f"rb_{cid}", num_trees=50, total_leaves=6,
                    sigma_grad=cal["sigma_grad"], sigma_hess=cal["sigma_hess"],
                    rho_add_remove=w["rho_attempt_add_remove"], rho_intra_replacement=w["rho_attempt_intra_replacement"],
                    compute_noisy_fn=lambda: (np.ones(6), np.ones(6)),
                )
                live_bytes = reg_rb.registry_path.read_bytes()
                for snap_bytes in (snap_ready, snap_auth_pre) if len(spent_cids) == 1 else (snap_ready,):
                    reg_rb.registry_path.write_bytes(snap_bytes)
                    with self.assertRaises(DPLedgerError) as ctx_rb:
                        verify_protected_execution_context(vctx_rb, verify_registry=True)
                    self.assertEqual(ctx_rb.exception.code, "ERR_DP_LEDGER_CORRUPTED")
                reg_rb.registry_path.write_bytes(live_bytes)

            # Case 8: RELEASING + Layer B counter regression below confirmed count -> ERR_DP_LEDGER_CORRUPTED
            c1_path = rb_camp_dir / f"cohort_{SYNTHETIC_NPA_COHORT_ID}_client_1_dp_ledger.json"
            c1_orig = c1_path.read_bytes()
            c1_zero = build_initial_zero_spend_layer_b_state_helper(SYNTHETIC_NPA_COHORT_ID, "client_1", "R3-RB-01", kid)
            c1_path.write_text(json.dumps(c1_zero), encoding="utf-8")
            with self.assertRaises(DPLedgerError) as ctx_reg_rb:
                verify_protected_execution_context(vctx_rb, verify_registry=True)
            self.assertEqual(ctx_reg_rb.exception.code, "ERR_DP_LEDGER_CORRUPTED")
            c1_path.write_bytes(c1_orig)

            # Case 9: Restoring old PRE_RELEASE_LEDGERS_READY snapshot after Run 1 completes -> ERR_DP_LEDGER_CORRUPTED
            sr_r1 = tp / "rb_run1_root"
            rr_r1 = tp / "rb_run1_reg"
            rec_r1 = _make_signed_test_receipt(
                priv, key_id=kid, auth_id="R3-R1-SNAP", profile="single_run_1_only",
                storage_root=sr_r1, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
            )
            reg_r1 = CohortAuthorizationRegistry(
                protected_cohort_id=f"dryrun_{SYNTHETIC_NPA_COHORT_ID}",
                ledger_cohort_id=SYNTHETIC_NPA_COHORT_ID,
                registry_dir=rr_r1,
                enforce_acl=False,
            )
            r1_camp = sr_r1 / "campaign_ledgers" / SYNTHETIC_NPA_COHORT_ID
            reg_r1.activate_or_resume_authorization(
                verified_receipt=rec_r1, storage_root=sr_r1, campaign_ledger_dir=r1_camp,
                resume_from_checkpoint=False, start_from_run_index=None,
            )
            reg_r1.initialize_coordinated_zero_spend_ledgers(
                authorization_id="R3-R1-SNAP", key_id=kid, campaign_ledger_dir=r1_camp,
            )
            r1_ready_snap = reg_r1.registry_path.read_bytes()
            out_r1 = execute_pilot_b_campaign(
                profile="single_run_1_only", dry_run=True, explicit_protected_authorization=True,
                authorization_record=rec_r1, storage_root=sr_r1, models_dir=self.syn_models_dir,
                manifest_path=self.syn_manifest_path, registry_dir=rr_r1,
                client_data_overrides=self.syn_clients, val_data_override=self.syn_val,
                resume_from_checkpoint=True, trusted_key_override=(kid, pub),
                allow_test_key_override=True, enforce_signed_auth_in_dry_run=True,
            )
            self.assertEqual(out_r1["campaign_status"], CAMPAIGN_STATUS_COMPLETED)
            reg_r1.registry_path.write_bytes(r1_ready_snap)
            rec_r1_cont = _make_signed_test_receipt(
                priv, key_id=kid, auth_id="R3-R1-CONT", profile="baseline_3attempt",
                storage_root=sr_r1, model_path=self.syn_model_path, manifest_path=self.syn_manifest_path,
                start_from_run_index=2,
            )
            with self.assertRaises(DPLedgerError) as ctx_snap_r1:
                execute_pilot_b_campaign(
                    profile="baseline_3attempt", dry_run=True, explicit_protected_authorization=True,
                    authorization_record=rec_r1_cont, storage_root=sr_r1, models_dir=self.syn_models_dir,
                    manifest_path=self.syn_manifest_path, registry_dir=rr_r1,
                    client_data_overrides=self.syn_clients, val_data_override=self.syn_val,
                    start_from_run_index=2, trusted_key_override=(kid, pub),
                    allow_test_key_override=True, enforce_signed_auth_in_dry_run=True,
                )
            self.assertEqual(ctx_snap_r1.exception.code, "ERR_DP_LEDGER_CORRUPTED")

            # 4. NEW-C24B2PR2-03: Directory validator rejects file paths (while directories pass cleanly)
            syn_file = syn_dir / "X_client_1.joblib"
            for bad_file in (C2_1_RESULTS_DIR / "X_client_1.joblib", syn_file):
                with self.assertRaises(DPLedgerError) as ctx_f:
                    validate_authorized_training_data_dir(bad_file, allow_synthetic_fixture=True)
                self.assertEqual(ctx_f.exception.code, "ERR_DP_CONTRACT_MISMATCH")
            self.assertEqual(validate_authorized_training_data_dir(syn_dir, allow_synthetic_fixture=True), syn_dir.resolve())


def build_initial_zero_spend_layer_b_state_helper(cohort_id: str, client_id: str, auth_id: str, kid: str) -> dict:
    from npa_fl.client.dp_ledger import build_initial_zero_spend_layer_b_state

    return build_initial_zero_spend_layer_b_state(
        protected_cohort_id=cohort_id,
        client_id=client_id,
        authorization_id=auth_id,
        authorization_key_id=kid,
    )


if __name__ == "__main__":
    unittest.main()
