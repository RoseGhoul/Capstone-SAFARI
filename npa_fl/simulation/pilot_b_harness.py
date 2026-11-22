"""
SAFARI — NPA Phase C2.4B-2P-R1: Protected Pilot-B Launch-Readiness Harness (Disabled by Default).

Enforces:
- Disabled-by-default protected execution (`dry_run=True`, `explicit_protected_authorization=False`).
- Cryptographic Ed25519 signed authorization receipts pinned to a host-provisioned trusted
  governance public key (test keys strictly isolated to `dry_run=True` verification).
- Single canonical local non-OneDrive NTFS storage binding via CohortAuthorizationRegistry.
- Fail-closed campaign execution state machine (`COMPLETED`, `HALTED`, `FAILED`, `RESUMABLE`)
  that immediately aborts the campaign if any run fails or halts prematurely.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from npa_fl.client.dp_ledger import (
    DPLedgerError,
    NPAClientPrivacyLedger,
    PROTECTED_PILOT_B_ADD_REMOVE_CAP,
    PROTECTED_PILOT_B_DELTA,
    PROTECTED_PILOT_B_REPLACEMENT_CAP,
    compute_protected_campaign_policy_sha256,
)
from npa_fl.common.checkpointing import NPACheckpointManager
from npa_fl.common.config import (
    C2_1_MANIFESTS_DIR,
    C2_1_MODELS_DIR,
    C2_1_RESULTS_DIR,
    DEFAULT_DP_BASE_ETA,
    DEFAULT_DP_CLIP_GRAD,
    DEFAULT_DP_CLIP_HESS,
    DEFAULT_DP_DELTA,
    DEFAULT_DP_GRAD_RDP_SHARE,
    DEFAULT_DP_HESS_FLOOR,
    DEFAULT_DP_L2_REG,
    DEFAULT_DP_MAX_ABS_LEAF_DELTA,
    DEFAULT_DP_MECHANISM,
    DEFAULT_DP_RNG_MODE,
    PROTECTED_NPA_COHORT_ID,
    SYNTHETIC_NPA_COHORT_ID,
)
from npa_fl.common.dp_accountant import (
    DENSE_RDP_ORDERS,
    compute_attempt_rdp_weights,
    derive_component_noise_scales,
    rdp_to_dp,
    solve_effective_noise_multiplier,
)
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
    validate_authorized_training_data_dir,
    validate_persistent_ntfs_storage_root,
)
from npa_fl.server.strategy import NPAServerConfig
from npa_fl.simulation.flower_runner import run_npa_flower_simulation

PILOT_B_MODEL_NAME = "NPA_REF_LGBM_50"
PILOT_B_NUM_TREES = 50
PILOT_B_NUM_ROUNDS = 3
PILOT_B_CAMPAIGN_MODE = "capped_campaign"
PILOT_B_ADD_REMOVE_CAP = PROTECTED_PILOT_B_ADD_REMOVE_CAP
PILOT_B_REPLACEMENT_CAP = PROTECTED_PILOT_B_REPLACEMENT_CAP
PILOT_B_DRY_RUN_COHORT_ID = SYNTHETIC_NPA_COHORT_ID
PILOT_B_AUTH_SCHEMA_VERSION = PILOT_B_SIGNED_AUTH_SCHEMA_VERSION

APPROVED_PILOT_B_PROFILES = (
    "baseline_3attempt",
    "retry_reserve_4attempt",
    "single_run_1_only",
)


@dataclass(frozen=True)
class PilotBRunSpec:
    """Immutable specification of a single run within Pilot-B."""

    run_index: int
    run_id: str
    privacy_adjacency: str
    target_epsilon: float
    max_authorized_attempts: int
    planned_attempts: int = 3
    num_rounds: int = PILOT_B_NUM_ROUNDS

    def to_receipt_dict(self) -> Dict[str, Any]:
        return {
            "run_index": int(self.run_index),
            "run_id": str(self.run_id),
            "privacy_adjacency": str(self.privacy_adjacency),
            "target_epsilon": float(self.target_epsilon),
            "max_authorized_attempts": int(self.max_authorized_attempts),
            "num_rounds": int(self.num_rounds),
        }


def get_default_protected_ledger_root() -> Path:
    """
    Returns the canonical local non-OneDrive NTFS root for protected Pilot-B
    persistent state. Does NOT create any directories on disk.
    """
    import os

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "SAFARI_NPA" / "c2_4b2_protected"
    return Path.home() / "AppData" / "Local" / "SAFARI_NPA" / "c2_4b2_protected"


def build_storage_layout(storage_root: Path, *, protected_cohort_id: str) -> Dict[str, Path]:
    """Returns canonical subdirectories under a validated storage root without creating them."""
    root = Path(storage_root)
    return {
        "storage_root": root,
        "campaign_ledger_dir": root / "campaign_ledgers" / protected_cohort_id,
        "runs_root": root / "runs",
        "authorization_dir": root / "authorization",
        "reports_dir": root / "reports",
    }


def build_pilot_b_run_schedule(
    profile: str,
    *,
    single_run_max_attempts: int = 3,
    run_id_prefix: str = "pilot_b",
    start_from_run_index: Optional[int] = None,
) -> List[PilotBRunSpec]:
    """Builds the ordered run schedule for an approved Pilot-B profile, failing closed on 80-run/unknown."""
    prof = str(profile).strip()
    if prof == "80_run_grid":
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            "The 80-run sensitivity matrix exceeds Pilot-B campaign caps (eps_add~52.92, eps_rep~141.10) "
            "and is strictly unauthorized.",
        )
    if prof not in APPROVED_PILOT_B_PROFILES:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Unsupported Pilot-B profile {profile!r}; allowed={APPROVED_PILOT_B_PROFILES}.",
        )
    if prof == "baseline_3attempt":
        specs = [
            PilotBRunSpec(1, f"{run_id_prefix}_run_01", "add_remove", 4.0, 3, 3, PILOT_B_NUM_ROUNDS),
            PilotBRunSpec(2, f"{run_id_prefix}_run_02", "add_remove", 2.0, 3, 3, PILOT_B_NUM_ROUNDS),
            PilotBRunSpec(3, f"{run_id_prefix}_run_03", "replacement", 4.0, 3, 3, PILOT_B_NUM_ROUNDS),
        ]
    elif prof == "retry_reserve_4attempt":
        specs = [
            PilotBRunSpec(1, f"{run_id_prefix}_run_01", "add_remove", 4.0, 4, 3, PILOT_B_NUM_ROUNDS),
            PilotBRunSpec(2, f"{run_id_prefix}_run_02", "add_remove", 2.0, 4, 3, PILOT_B_NUM_ROUNDS),
            PilotBRunSpec(3, f"{run_id_prefix}_run_03", "replacement", 4.0, 4, 3, PILOT_B_NUM_ROUNDS),
        ]
    else:
        m_max = int(single_run_max_attempts)
        if m_max not in (3, 4):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"single_run_max_attempts must be 3 or 4, got {single_run_max_attempts!r}.",
            )
        specs = [
            PilotBRunSpec(1, f"{run_id_prefix}_run_01", "add_remove", 4.0, m_max, 3, PILOT_B_NUM_ROUNDS),
        ]

    if start_from_run_index is not None:
        idx = int(start_from_run_index)
        filtered = [s for s in specs if s.run_index >= idx]
        if not filtered:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"start_from_run_index={idx} leaves zero runs for profile={prof!r}.",
            )
        return filtered
    return specs


def _project_run_metrics(spec: PilotBRunSpec) -> Dict[str, Any]:
    cal = solve_effective_noise_multiplier(
        target_epsilon=spec.target_epsilon,
        delta=DEFAULT_DP_DELTA,
        max_authorized_attempts=spec.max_authorized_attempts,
        grad_rdp_share=DEFAULT_DP_GRAD_RDP_SHARE,
        num_trees_verify=PILOT_B_NUM_TREES,
        clip_grad_verify=DEFAULT_DP_CLIP_GRAD,
        clip_hess_verify=DEFAULT_DP_CLIP_HESS,
        adjacency_verify=spec.privacy_adjacency,
    )
    adj_norm = "intra_replacement" if spec.privacy_adjacency in ("replacement", "intra_replacement") else "add_remove"
    dg = math.sqrt(PILOT_B_NUM_TREES) * DEFAULT_DP_CLIP_GRAD * (2.0 if adj_norm == "intra_replacement" else 1.0)
    dh = math.sqrt(PILOT_B_NUM_TREES * (2.0 if adj_norm == "intra_replacement" else 1.0)) * DEFAULT_DP_CLIP_HESS
    sg, sh, _, _ = derive_component_noise_scales(cal["m_eff"], dg, dh, DEFAULT_DP_GRAD_RDP_SHARE)
    weights = compute_attempt_rdp_weights(PILOT_B_NUM_TREES, DEFAULT_DP_CLIP_GRAD, DEFAULT_DP_CLIP_HESS, sg, sh)
    rho_att_add = float(weights["rho_attempt_add_remove"])
    rho_att_rep = float(weights["rho_attempt_intra_replacement"])

    s_planned_add = float(spec.planned_attempts) * rho_att_add
    s_planned_rep = float(spec.planned_attempts) * rho_att_rep
    s_worst_add = float(spec.max_authorized_attempts) * rho_att_add
    s_worst_rep = float(spec.max_authorized_attempts) * rho_att_rep

    planned_eps_add, planned_alpha_add = rdp_to_dp(s_planned_add, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA)
    planned_eps_rep, planned_alpha_rep = rdp_to_dp(s_planned_rep, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA)
    worst_eps_add, worst_alpha_add = rdp_to_dp(s_worst_add, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA)
    worst_eps_rep, worst_alpha_rep = rdp_to_dp(s_worst_rep, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA)

    return {
        "run_index": int(spec.run_index),
        "run_id": spec.run_id,
        "privacy_adjacency": spec.privacy_adjacency,
        "target_epsilon": float(spec.target_epsilon),
        "max_authorized_attempts": int(spec.max_authorized_attempts),
        "planned_attempts": int(spec.planned_attempts),
        "m_eff": float(cal["m_eff"]),
        "sigma_grad": float(sg),
        "sigma_hess": float(sh),
        "rho_attempt_add_remove": rho_att_add,
        "rho_attempt_intra_replacement": rho_att_rep,
        "run_s_planned_add_remove": s_planned_add,
        "run_s_planned_replacement": s_planned_rep,
        "run_eps_planned_add_remove": float(planned_eps_add),
        "run_alpha_planned_add_remove": float(planned_alpha_add),
        "run_eps_planned_replacement": float(planned_eps_rep),
        "run_alpha_planned_replacement": float(planned_alpha_rep),
        "run_s_worst_add_remove": s_worst_add,
        "run_s_worst_replacement": s_worst_rep,
        "run_eps_worst_add_remove": float(worst_eps_add),
        "run_alpha_worst_add_remove": float(worst_alpha_add),
        "run_eps_worst_replacement": float(worst_eps_rep),
        "run_alpha_worst_replacement": float(worst_alpha_rep),
    }


def project_pilot_b_accounting(
    profile: str,
    *,
    single_run_max_attempts: int = 3,
) -> Dict[str, Any]:
    """
    Computes exact frozen Mechanism A calibration and cumulative RDP -> (epsilon, delta)
    bounds across the specified Pilot-B profile and asserts compliance with (5.25, 11.30).
    """
    specs = build_pilot_b_run_schedule(profile, single_run_max_attempts=single_run_max_attempts)
    runs_out: List[Dict[str, Any]] = []
    cum_s_planned_add = 0.0
    cum_s_planned_rep = 0.0
    cum_s_worst_add = 0.0
    cum_s_worst_rep = 0.0

    for spec in specs:
        row = _project_run_metrics(spec)
        cum_s_planned_add += row["run_s_planned_add_remove"]
        cum_s_planned_rep += row["run_s_planned_replacement"]
        cum_s_worst_add += row["run_s_worst_add_remove"]
        cum_s_worst_rep += row["run_s_worst_replacement"]

        cum_eps_planned_add, cum_alpha_planned_add = rdp_to_dp(
            cum_s_planned_add, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA
        )
        cum_eps_planned_rep, cum_alpha_planned_rep = rdp_to_dp(
            cum_s_planned_rep, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA
        )
        cum_eps_worst_add, cum_alpha_worst_add = rdp_to_dp(
            cum_s_worst_add, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA
        )
        cum_eps_worst_rep, cum_alpha_worst_rep = rdp_to_dp(
            cum_s_worst_rep, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA
        )

        row.update(
            {
                "cum_s_planned_add_remove": float(cum_s_planned_add),
                "cum_s_planned_replacement": float(cum_s_planned_rep),
                "cum_eps_planned_add_remove": float(cum_eps_planned_add),
                "cum_alpha_planned_add_remove": float(cum_alpha_planned_add),
                "cum_eps_planned_replacement": float(cum_eps_planned_rep),
                "cum_alpha_planned_replacement": float(cum_alpha_planned_rep),
                "cum_s_worst_add_remove": float(cum_s_worst_add),
                "cum_s_worst_replacement": float(cum_s_worst_rep),
                "cum_eps_worst_add_remove": float(cum_eps_worst_add),
                "cum_alpha_worst_add_remove": float(cum_alpha_worst_add),
                "cum_eps_worst_replacement": float(cum_eps_worst_rep),
                "cum_alpha_worst_replacement": float(cum_alpha_worst_rep),
            }
        )
        runs_out.append(row)

    last = runs_out[-1]
    within_caps_planned = (
        last["cum_eps_planned_add_remove"] <= PILOT_B_ADD_REMOVE_CAP
        and last["cum_eps_planned_replacement"] <= PILOT_B_REPLACEMENT_CAP
    )
    within_caps_worst = (
        last["cum_eps_worst_add_remove"] <= PILOT_B_ADD_REMOVE_CAP
        and last["cum_eps_worst_replacement"] <= PILOT_B_REPLACEMENT_CAP
    )
    return {
        "profile": str(profile),
        "protected_cohort_id": PROTECTED_NPA_COHORT_ID,
        "delta": float(DEFAULT_DP_DELTA),
        "campaign_epsilon_add_remove_cap": float(PILOT_B_ADD_REMOVE_CAP),
        "campaign_epsilon_replacement_cap": float(PILOT_B_REPLACEMENT_CAP),
        "runs": runs_out,
        "final_planned_cum_s_add_remove": last["cum_s_planned_add_remove"],
        "final_planned_cum_s_replacement": last["cum_s_planned_replacement"],
        "final_planned_cum_eps_add_remove": last["cum_eps_planned_add_remove"],
        "final_planned_cum_eps_replacement": last["cum_eps_planned_replacement"],
        "final_worst_cum_s_add_remove": last["cum_s_worst_add_remove"],
        "final_worst_cum_s_replacement": last["cum_s_worst_replacement"],
        "final_worst_cum_eps_add_remove": last["cum_eps_worst_add_remove"],
        "final_worst_cum_eps_replacement": last["cum_eps_worst_replacement"],
        "headroom_worst_add_remove": float(PILOT_B_ADD_REMOVE_CAP - last["cum_eps_worst_add_remove"]),
        "headroom_worst_replacement": float(PILOT_B_REPLACEMENT_CAP - last["cum_eps_worst_replacement"]),
        "within_caps_planned": bool(within_caps_planned),
        "within_caps_worst": bool(within_caps_worst),
    }


def project_unapproved_80_run_grid() -> Dict[str, Any]:
    """Quantifies why the unapproved 80-run sensitivity matrix is blocked under Pilot-B caps."""
    specs = []
    for idx, (adj, eps) in enumerate(
        [(a, e) for _ in range(10) for a in ("add_remove", "replacement") for e in (1.0, 2.0, 4.0, 8.0)], start=1
    ):
        specs.append(PilotBRunSpec(idx, f"grid_{idx}", adj, eps, 3, 3, PILOT_B_NUM_ROUNDS))
    cum_s_add = 0.0
    cum_s_rep = 0.0
    for spec in specs:
        row = _project_run_metrics(spec)
        cum_s_add += row["run_s_planned_add_remove"]
        cum_s_rep += row["run_s_planned_replacement"]
    eps_add, alpha_add = rdp_to_dp(cum_s_add, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA)
    eps_rep, alpha_rep = rdp_to_dp(cum_s_rep, orders=DENSE_RDP_ORDERS, delta=DEFAULT_DP_DELTA)
    return {
        "num_runs": len(specs),
        "cum_s_add_remove": float(cum_s_add),
        "cum_s_replacement": float(cum_s_rep),
        "eps_add_remove": float(eps_add),
        "alpha_add_remove": float(alpha_add),
        "eps_replacement": float(eps_rep),
        "alpha_replacement": float(alpha_rep),
        "blocked": True,
        "exceeds_add_remove_cap_by": float(eps_add - PILOT_B_ADD_REMOVE_CAP),
        "exceeds_replacement_cap_by": float(eps_rep - PILOT_B_REPLACEMENT_CAP),
    }


def build_run_server_config(
    spec: PilotBRunSpec,
    *,
    num_rounds_override: Optional[int] = None,
    allow_nonprivate_on_protected_pool: bool = False,
) -> NPAServerConfig:
    """Constructs the frozen canonical DP NPAServerConfig for a Pilot-B run."""
    if allow_nonprivate_on_protected_pool:
        raise DPLedgerError(
            "ERR_DP_NON_PRIVATE_FORBIDDEN",
            "Pilot-B strictly forbids allow_nonprivate_on_protected_pool=True.",
        )
    rounds = int(spec.num_rounds if num_rounds_override is None else num_rounds_override)
    return NPAServerConfig(
        model_name=PILOT_B_MODEL_NAME,
        num_rounds=rounds,
        start_round_id=1,
        base_eta=DEFAULT_DP_BASE_ETA,
        normalize_by_trees=True,
        l2_reg=DEFAULT_DP_L2_REG,
        max_abs_leaf_delta_cap=DEFAULT_DP_MAX_ABS_LEAF_DELTA,
        dp_enabled=True,
        validation_mode="dp_noisy",
        transport_privacy_mode="privacy_minimal",
        include_occupancy=False,
        dp_mechanism=DEFAULT_DP_MECHANISM,
        dp_accountant="rdp_dense_grid_257",
        dp_privacy_adjacency=spec.privacy_adjacency,
        dp_target_epsilon=float(spec.target_epsilon),
        dp_delta=float(PROTECTED_PILOT_B_DELTA),
        dp_clip_grad=float(DEFAULT_DP_CLIP_GRAD),
        dp_clip_hess=float(DEFAULT_DP_CLIP_HESS),
        dp_grad_rdp_share=float(DEFAULT_DP_GRAD_RDP_SHARE),
        dp_max_authorized_attempts=int(spec.max_authorized_attempts),
        dp_hess_floor=float(DEFAULT_DP_HESS_FLOOR),
        dp_rng_mode=DEFAULT_DP_RNG_MODE,
        dp_run_id=spec.run_id,
        allow_nonprivate_on_protected_pool=False,
    )


def _read_layer_b_snapshots(campaign_ledger_dir: Path, cohort_id: str) -> Dict[str, Any]:
    ledger_snapshots: Dict[str, Any] = {}
    for cid in ("client_1", "client_2", "client_3"):
        b_path = campaign_ledger_dir / f"cohort_{cohort_id}_{cid}_dp_ledger.json"
        if b_path.exists():
            b_obj = json.loads(b_path.read_text(encoding="utf-8"))
            ledger_snapshots[cid] = {
                "total_disclosed_attempts": int(b_obj["total_disclosed_attempts"]),
                "cum_s_add_remove": float(b_obj["cum_s_add_remove"]),
                "cum_s_intra_replacement": float(b_obj["cum_s_intra_replacement"]),
                "cum_epsilon_add_remove": float(b_obj["cum_epsilon_add_remove"]),
                "cum_epsilon_intra_replacement": float(b_obj["cum_epsilon_intra_replacement"]),
                "campaign_epsilon_add_remove_cap": float(b_obj["campaign_epsilon_add_remove_cap"]),
                "campaign_epsilon_replacement_cap": float(b_obj["campaign_epsilon_replacement_cap"]),
                "budget_amendments_count": len(b_obj.get("budget_amendments", [])),
            }
    return ledger_snapshots


def _verify_run_completion(
    *,
    spec: PilotBRunSpec,
    sim_res: Dict[str, Any],
    ckpt_dir: Path,
    run_ledger_dir: Path,
    campaign_ledger_dir: Path,
    cohort_id: str,
    expected_total_rounds: int,
) -> Tuple[str, Optional[str], int]:
    """
    Independently verifies run completion criteria (halted_reason, accepted_rounds,
    Layer A/B ledger integrity & cumulative attempts_spent, and checkpoint integrity).
    Returns (run_status, failure_reason, ledger_attempts_spent).
    """
    halted_reason = sim_res.get("halted_reason")
    dp_acct = sim_res.get("dp_accounting") or {}
    call_attempts = int(dp_acct.get("attempts_spent", 0))

    max_client_attempts = call_attempts
    for cid in ("client_1", "client_2", "client_3"):
        a_path = run_ledger_dir / f"{cid}_run_ledger.json"
        b_path = campaign_ledger_dir / f"cohort_{cohort_id}_{cid}_dp_ledger.json"
        if a_path.exists():
            try:
                a_obj = json.loads(a_path.read_text(encoding="utf-8"))
                att_i = int(a_obj.get("attempts_spent", 0))
                max_client_attempts = max(max_client_attempts, att_i)
            except Exception as exc:
                return CAMPAIGN_STATUS_FAILED, f"Corrupted Layer A run ledger '{a_path.name}': {exc}", max_client_attempts
        if b_path.exists():
            try:
                b_obj = json.loads(b_path.read_text(encoding="utf-8"))
                eps_add = float(b_obj.get("cum_epsilon_add_remove", 0.0))
                eps_rep = float(b_obj.get("cum_epsilon_intra_replacement", 0.0))
                if not math.isfinite(eps_add) or not math.isfinite(eps_rep):
                    return CAMPAIGN_STATUS_FAILED, f"Non-finite Layer B epsilon on {cid}.", max_client_attempts
                if eps_add > PILOT_B_ADD_REMOVE_CAP + 1e-12 or eps_rep > PILOT_B_REPLACEMENT_CAP + 1e-12:
                    return (
                        CAMPAIGN_STATUS_FAILED,
                        f"Layer B cap exceeded on {cid}: add={eps_add:.6f}, rep={eps_rep:.6f}.",
                        max_client_attempts,
                    )
            except Exception as exc:
                return CAMPAIGN_STATUS_FAILED, f"Corrupted Layer B ledger '{b_path.name}': {exc}", max_client_attempts

    if max_client_attempts > int(spec.max_authorized_attempts):
        return (
            CAMPAIGN_STATUS_FAILED,
            f"Attempts spent {max_client_attempts} exceeded max_authorized_attempts={spec.max_authorized_attempts}.",
            max_client_attempts,
        )

    if halted_reason is not None:
        ckpt_mgr = NPACheckpointManager(ckpt_dir)
        try:
            _, meta, _ = ckpt_mgr.load_latest_accepted_checkpoint()
            last_r = int(meta["round_id"])
            if 0 <= last_r < expected_total_rounds and max_client_attempts < int(spec.max_authorized_attempts):
                return CAMPAIGN_STATUS_RESUMABLE, str(halted_reason), max_client_attempts
        except Exception:
            pass
        return CAMPAIGN_STATUS_HALTED, str(halted_reason), max_client_attempts

    rounds_list = list(sim_res.get("rounds", []))
    accepted_here = sum(1 for r in rounds_list if r.get("status") == "ACCEPTED")
    try:
        _, ckpt_meta, _ = NPACheckpointManager(ckpt_dir).load_latest_accepted_checkpoint()
        ckpt_round = int(ckpt_meta["round_id"])
    except Exception as exc:
        return CAMPAIGN_STATUS_FAILED, f"Checkpoint verification failed: {exc}", max_client_attempts

    if ckpt_round != expected_total_rounds or accepted_here < 1:
        return (
            CAMPAIGN_STATUS_HALTED,
            f"Run '{spec.run_id}' reached checkpoint round {ckpt_round}/{expected_total_rounds} (accepted={accepted_here}).",
            max_client_attempts,
        )
    return CAMPAIGN_STATUS_COMPLETED, None, max_client_attempts


def execute_pilot_b_campaign(
    *,
    profile: str = "baseline_3attempt",
    dry_run: bool = True,
    explicit_protected_authorization: bool = False,
    authorization_record: Optional[Mapping[str, Any]] = None,
    storage_root: Optional[Path | str] = None,
    data_dir: Optional[Path | str] = None,
    models_dir: Optional[Path | str] = None,
    manifest_path: Optional[Path | str] = None,
    registry_dir: Optional[Path | str] = None,
    client_data_overrides: Optional[Dict[str, Tuple[pd.DataFrame, np.ndarray]]] = None,
    val_data_override: Optional[Tuple[pd.DataFrame, np.ndarray]] = None,
    single_run_max_attempts: int = 3,
    run_id_prefix: str = "pilot_b",
    per_run_fault_injector: Optional[Dict[str, Callable[..., Any]]] = None,
    lock_timeout_sec: float = 5.0,
    resume_from_checkpoint: bool = False,
    start_from_run_index: Optional[int] = None,
    trusted_key_override: Optional[Tuple[str, Any]] = None,
    allow_test_key_override: bool = False,
    enforce_signed_auth_in_dry_run: bool = False,
    test_pre_release_crash_after_n_clients: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Executes the Pilot-B campaign harness with fail-closed governance and execution state machine.

    Safety Contract:
    - `dry_run=True` (DEFAULT): executes ONLY on supplied synthetic overrides into a
      temporary/rehearsal `storage_root`. When `enforce_signed_auth_in_dry_run=True`,
      exercises the complete Ed25519 signature verifier and `CohortAuthorizationRegistry`
      against an explicit ephemeral test key and synthetic artifacts.
    - `dry_run=False` (real protected execution):
      * MUST have `explicit_protected_authorization=True`.
      * MUST NOT accept test keys (`allow_test_key_override=False` strictly enforced).
      * Loads the pinned trusted root public key from the host trust path (fails closed
        with `ERR_DP_TRUST_KEY_MISSING` when none is installed).
      * Verifies Ed25519 signature, expiration, model SHA-256, C2.1 split manifest SHA-256,
        non-OneDrive local NTFS storage binding, and `CohortAuthorizationRegistry` lifecycle
        BEFORE touching any protected partition.
    - Halts IMMEDIATELY if any run terminates prematurely or fails verification; never
      starts subsequent runs and surfaces explicit `campaign_status != COMPLETED`.
    """
    specs = build_pilot_b_run_schedule(
        profile,
        single_run_max_attempts=single_run_max_attempts,
        run_id_prefix=run_id_prefix,
        start_from_run_index=start_from_run_index,
    )
    accounting = project_pilot_b_accounting(profile, single_run_max_attempts=single_run_max_attempts)
    if not accounting["within_caps_worst"]:
        raise DPLedgerError(
            "ERR_DP_BUDGET_EXHAUSTED",
            f"Projected worst-case spend exceeds Pilot-B caps: {accounting}",
        )
    if storage_root is None:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            "Explicit storage_root must be passed to execute_pilot_b_campaign (never auto-created implicitly).",
        )

    use_governed_flow = (not dry_run) or enforce_signed_auth_in_dry_run
    auth_receipt: Optional[Dict[str, Any]] = None
    registry: Optional[CohortAuthorizationRegistry] = None
    verified_ctx: Optional[VerifiedProtectedExecutionContext] = None

    if dry_run:
        if client_data_overrides is None or val_data_override is None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Dry-run mode requires explicit synthetic client_data_overrides and val_data_override "
                "(never loads disk applicant partitions).",
            )
        if models_dir is None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Dry-run mode requires explicit synthetic models_dir containing the rehearsal booster.",
            )
        validated_root = validate_persistent_ntfs_storage_root(
            storage_root,
            allow_workspace_or_temp_for_dry_run=True,
        )
        resolved_data_dir = validated_root / "synthetic_unused_data_dir"
        resolved_models_dir = Path(models_dir).resolve(strict=False)
        resolved_manifest_path = (
            Path(manifest_path).resolve(strict=False)
            if manifest_path is not None
            else C2_1_MANIFESTS_DIR / "c2_1_split_manifest.json"
        )
        cohort_id = SYNTHETIC_NPA_COHORT_ID
        allow_prot = False
    else:
        if allow_test_key_override or trusted_key_override is not None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Protected execution permanently forbids synthetic/test public-key overrides.",
            )
        if explicit_protected_authorization is not True:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Protected Pilot-B execution refused: explicit_protected_authorization must be boolean True.",
            )
        if client_data_overrides is not None or val_data_override is not None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Protected mode (dry_run=False) forbids synthetic data overrides.",
            )
        validated_root = validate_persistent_ntfs_storage_root(
            storage_root,
            allow_workspace_or_temp_for_dry_run=False,
        )
        resolved_data_dir = validate_authorized_training_data_dir(
            data_dir if data_dir is not None else C2_1_RESULTS_DIR,
            allow_synthetic_fixture=False,
        )
        resolved_models_dir = Path(models_dir).resolve(strict=False) if models_dir is not None else C2_1_MODELS_DIR
        resolved_manifest_path = (
            Path(manifest_path).resolve(strict=False)
            if manifest_path is not None
            else C2_1_MANIFESTS_DIR / "c2_1_split_manifest.json"
        )
        cohort_id = PROTECTED_NPA_COHORT_ID
        allow_prot = True

    layout = build_storage_layout(validated_root, protected_cohort_id=cohort_id)

    if use_governed_flow:
        if explicit_protected_authorization is not True:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Governed Pilot-B execution refused: explicit_protected_authorization must be True.",
            )
        receipt_verify_specs = specs
        if resume_from_checkpoint and start_from_run_index is not None:
            full_specs = build_pilot_b_run_schedule(
                profile,
                single_run_max_attempts=single_run_max_attempts,
                run_id_prefix=run_id_prefix,
            )
            if isinstance(authorization_record, Mapping) and list(authorization_record.get("allowed_run_indices", [])) == [
                s.run_index for s in full_specs
            ]:
                receipt_verify_specs = full_specs

        verified_ctx = authorize_protected_execution(
            authorization_record=authorization_record,
            profile=profile,
            storage_root=validated_root,
            models_dir=resolved_models_dir,
            manifest_path=resolved_manifest_path,
            data_dir=(resolved_data_dir if not dry_run else None),
            registry_dir=(registry_dir if (dry_run and registry_dir is not None) else None),
            run_id_prefix=run_id_prefix,
            single_run_max_attempts=single_run_max_attempts,
            expected_schedule_runs=[s.to_receipt_dict() for s in receipt_verify_specs],
            real_protected_mode=not dry_run,
            activate_in_registry=True,
            initialize_ledgers=True,
            resume_from_checkpoint=bool(resume_from_checkpoint),
            start_from_run_index=start_from_run_index,
            lock_timeout_sec=float(lock_timeout_sec),
            trusted_key_override=trusted_key_override,
            allow_test_key_override=bool(dry_run and allow_test_key_override),
            allow_synthetic_lineage_override=bool(dry_run),
            ledger_cohort_id_override=(cohort_id if dry_run else None),
            test_crash_after_n_clients=(test_pre_release_crash_after_n_clients if dry_run else None),
        )
        auth_receipt = dict(verified_ctx.authorization_record)
        registry = CohortAuthorizationRegistry(
            protected_cohort_id=verified_ctx.registry_cohort_id,
            ledger_cohort_id=verified_ctx.ledger_cohort_id,
            registry_dir=verified_ctx.registry_dir,
            lock_timeout_sec=verified_ctx.lock_timeout_sec,
            enforce_acl=verified_ctx.enforce_acl,
        )

    if not dry_run:
        harden_directory_acl(validated_root)
        harden_directory_acl(layout["campaign_ledger_dir"])
        harden_directory_acl(layout["runs_root"])
        harden_directory_acl(layout["authorization_dir"])
    else:
        layout["campaign_ledger_dir"].mkdir(parents=True, exist_ok=True)
        layout["runs_root"].mkdir(parents=True, exist_ok=True)

    run_results: List[Dict[str, Any]] = []
    newly_completed_indices: List[int] = []
    fault_map = per_run_fault_injector or {}
    campaign_status = CAMPAIGN_STATUS_COMPLETED
    campaign_failure_reason: Optional[str] = None

    for spec in specs:
        run_dir = layout["runs_root"] / spec.run_id
        run_ledger_dir = run_dir / "run_ledgers"
        ckpt_dir = run_dir / "checkpoints"
        run_ledger_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        use_resume_here = False
        rounds_for_call = int(spec.num_rounds)
        if resume_from_checkpoint and (ckpt_dir / "checkpoint_state.json").exists():
            ckpt_mgr = NPACheckpointManager(ckpt_dir)
            try:
                _, ckpt_meta, _ = ckpt_mgr.load_latest_accepted_checkpoint()
                resumed_r = int(ckpt_meta["round_id"])
            except Exception as exc:
                campaign_status = CAMPAIGN_STATUS_FAILED
                campaign_failure_reason = f"Checkpoint corrupt for '{spec.run_id}': {exc}"
                if registry is not None and auth_receipt is not None:
                    registry.record_outcome(
                        authorization_id=str(auth_receipt["authorization_id"]),
                        final_status=CAMPAIGN_STATUS_FAILED,
                        newly_completed_run_indices=newly_completed_indices,
                    )
                break
            if resumed_r >= int(spec.num_rounds):
                # This run already completed previously; skip without repeating!
                newly_completed_indices.append(int(spec.run_index))
                run_results.append(
                    {
                        "run_index": int(spec.run_index),
                        "run_id": spec.run_id,
                        "privacy_adjacency": spec.privacy_adjacency,
                        "target_epsilon": float(spec.target_epsilon),
                        "max_authorized_attempts": int(spec.max_authorized_attempts),
                        "run_status": CAMPAIGN_STATUS_COMPLETED,
                        "skipped_already_completed": True,
                        "accepted_rounds": int(spec.num_rounds),
                        "rejected_rounds": 0,
                        "attempts_spent": int(spec.num_rounds),
                        "initial_model_version": None,
                        "final_model_version": str(ckpt_meta["model_version"]),
                        "halted_reason": None,
                        "checkpoint_dir": str(ckpt_dir),
                        "run_ledger_dir": str(run_ledger_dir),
                    }
                )
                continue
            use_resume_here = True
            rounds_for_call = int(spec.num_rounds) - resumed_r

        srv_cfg = build_run_server_config(spec, num_rounds_override=rounds_for_call)
        client_dp_runtime_cfg: Dict[str, Any] = {
            "protected_cohort_id": cohort_id,
            "campaign_ledger_dir": str(layout["campaign_ledger_dir"]),
            "run_ledger_dir": str(run_ledger_dir),
            "run_id": spec.run_id,
            "campaign_mode": PILOT_B_CAMPAIGN_MODE,
            "campaign_epsilon_add_remove_cap": float(PILOT_B_ADD_REMOVE_CAP),
            "campaign_epsilon_replacement_cap": float(PILOT_B_REPLACEMENT_CAP),
            "allow_cohort_lineage_continuation": False,
            "lock_timeout_sec": float(lock_timeout_sec),
            "enforce_campaign_cap_immutability": True,
            "synthetic_mode": bool(dry_run),
            "allow_protected_pool_dp": bool(allow_prot),
        }
        if verified_ctx is not None:
            client_dp_runtime_cfg["protected_execution_context"] = verified_ctx

        try:
            sim_res = run_npa_flower_simulation(
                server_config=srv_cfg,
                checkpoint_dir=str(ckpt_dir),
                resume_from_checkpoint=use_resume_here,
                models_dir=str(resolved_models_dir),
                data_dir=str(resolved_data_dir),
                fault_injector=fault_map.get(spec.run_id),
                client_data_overrides=client_data_overrides,
                val_data_override=val_data_override,
                enforce_ownership_counts=not dry_run,
                lock_timeout_sec=float(lock_timeout_sec),
                protected_cohort_id=cohort_id,
                allow_protected_pool_dp=allow_prot,
                client_dp_runtime_cfg=client_dp_runtime_cfg,
                protected_execution_context=verified_ctx,
            )
        except Exception as exc:
            campaign_status = CAMPAIGN_STATUS_FAILED
            campaign_failure_reason = f"Run '{spec.run_id}' raised exception: {exc}"
            run_results.append(
                {
                    "run_index": int(spec.run_index),
                    "run_id": spec.run_id,
                    "privacy_adjacency": spec.privacy_adjacency,
                    "target_epsilon": float(spec.target_epsilon),
                    "max_authorized_attempts": int(spec.max_authorized_attempts),
                    "run_status": CAMPAIGN_STATUS_FAILED,
                    "accepted_rounds": 0,
                    "rejected_rounds": 0,
                    "attempts_spent": 0,
                    "halted_reason": campaign_failure_reason,
                    "checkpoint_dir": str(ckpt_dir),
                    "run_ledger_dir": str(run_ledger_dir),
                }
            )
            if registry is not None and auth_receipt is not None:
                registry.record_outcome(
                    authorization_id=str(auth_receipt["authorization_id"]),
                    final_status=CAMPAIGN_STATUS_FAILED,
                    newly_completed_run_indices=newly_completed_indices,
                )
            break

        run_status, failure_reason, attempts_spent = _verify_run_completion(
            spec=spec,
            sim_res=sim_res,
            ckpt_dir=ckpt_dir,
            run_ledger_dir=run_ledger_dir,
            campaign_ledger_dir=layout["campaign_ledger_dir"],
            cohort_id=cohort_id,
            expected_total_rounds=int(spec.num_rounds),
        )
        rounds_list = list(sim_res.get("rounds", []))
        accepted_rounds = sum(1 for r in rounds_list if r.get("status") == "ACCEPTED")
        rejected_rounds = sum(1 for r in rounds_list if r.get("status") != "ACCEPTED")
        init_mv = (sim_res.get("round_0_baseline") or {}).get("model_version")

        run_results.append(
            {
                "run_index": int(spec.run_index),
                "run_id": spec.run_id,
                "privacy_adjacency": spec.privacy_adjacency,
                "target_epsilon": float(spec.target_epsilon),
                "max_authorized_attempts": int(spec.max_authorized_attempts),
                "run_status": run_status,
                "accepted_rounds": int(accepted_rounds),
                "rejected_rounds": int(rejected_rounds),
                "attempts_spent": attempts_spent,
                "initial_model_version": init_mv,
                "final_model_version": sim_res.get("final_model_version"),
                "halted_reason": sim_res.get("halted_reason") or failure_reason,
                "simulation": sim_res,
                "checkpoint_dir": str(ckpt_dir),
                "run_ledger_dir": str(run_ledger_dir),
            }
        )

        if run_status != CAMPAIGN_STATUS_COMPLETED:
            campaign_status = run_status
            campaign_failure_reason = failure_reason or sim_res.get("halted_reason")
            if registry is not None and auth_receipt is not None:
                registry.record_outcome(
                    authorization_id=str(auth_receipt["authorization_id"]),
                    final_status=run_status,
                    newly_completed_run_indices=newly_completed_indices,
                )
            # Fail closed immediately: do NOT begin any subsequent run.
            break

        newly_completed_indices.append(int(spec.run_index))

    if campaign_status == CAMPAIGN_STATUS_COMPLETED and registry is not None and auth_receipt is not None:
        registry.record_outcome(
            authorization_id=str(auth_receipt["authorization_id"]),
            final_status=CAMPAIGN_STATUS_COMPLETED,
            newly_completed_run_indices=newly_completed_indices,
        )

    ledger_snapshots = _read_layer_b_snapshots(layout["campaign_ledger_dir"], cohort_id)
    return {
        "dry_run": bool(dry_run),
        "campaign_status": campaign_status,
        "failure_reason": campaign_failure_reason,
        "profile": str(profile),
        "protected_cohort_id": cohort_id,
        "storage_layout": {k: str(v) for k, v in layout.items()},
        "authorization_receipt": auth_receipt,
        "projected_accounting": accounting,
        "runs": run_results,
        "final_client_ledgers": ledger_snapshots,
    }
