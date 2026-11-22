"""
SAFARI — NPA Phase C2.3 Flower Aggregation Strategy (Non-Private Sufficient Statistics).

ARCHITECTURAL ISOLATION GUARANTEE:
This server module NEVER imports BankLocalDatasetStore and NEVER loads client
training files (X_client_*.joblib, y_client_*.npy, or X_pool). It operates
strictly on the global LightGBM Booster, versioned sufficient-statistics replies,
server-side validation data (X_val, y_val), and atomic checkpoints.
"""

from dataclasses import dataclass
import hashlib
import secrets
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import Strategy

from npa_fl.common.checkpointing import NPACheckpointManager
from npa_fl.common.config import (
    DEFAULT_BASE_ETA,
    DEFAULT_DP_ACCOUNTANT,
    DEFAULT_DP_BASE_ETA,
    DEFAULT_DP_CLIP_GRAD,
    DEFAULT_DP_CLIP_HESS,
    DEFAULT_DP_DELTA,
    DEFAULT_DP_GRAD_RDP_SHARE,
    DEFAULT_DP_HESS_FLOOR,
    DEFAULT_DP_L2_REG,
    DEFAULT_DP_MAX_ABS_LEAF_DELTA,
    DEFAULT_DP_MECHANISM,
    DEFAULT_DP_PRIVACY_ADJACENCY,
    DEFAULT_DP_RNG_MODE,
    DEFAULT_L2_REG,
    DEFAULT_LOSS_INCREASE_TOLERANCE,
    DEFAULT_MAX_ABS_LEAF_DELTA,
    DEFAULT_MAX_CONSECUTIVE_REJECTS,
    DEFAULT_ROUND_TIMEOUT_SEC,
    NPA_FEATURE_CONTRACT_ID,
    NPA_PAYLOAD_CONTRACT_VERSION,
    REFERENCE_SCALE_POS_WEIGHT,
    SIMULATED_CLIENT_IDS,
    UNSET_CONFIG_VALUE,
    normalize_dp_mechanism,
    normalize_dp_privacy_adjacency,
    resolve_optimizer_defaults,
)
from npa_fl.common.dp_accountant import DPMechanismConfig, NPARDPAccountant
from npa_fl.common.evaluation import evaluate_npa_server_validation
from npa_fl.common.leaf_interface import (
    compute_booster_topology_fingerprint,
    compute_model_version,
    extract_booster,
    inspect_ensemble_topology,
)
from npa_fl.common.optimization import (
    CandidateStepConfig,
    CandidateStepResult,
    evaluate_and_accept_candidate_step,
)
from npa_fl.common.payload_validator import (
    build_expected_payload_spec,
    validate_round_payload_batch,
)
from npa_fl.common.protocol import (
    decode_client_train_reply_content,
    encode_server_train_message_content,
    measure_message_transport_bytes,
    resolve_transport_privacy_mode,
    serialize_booster_to_uint8_array,
)


@dataclass(frozen=True)
class NPAServerConfig:
    """Frozen hyperparameter, participation, rollback, DP accounting, and checkpoint configuration."""

    model_name: str
    num_rounds: int = 3
    start_round_id: int = 1
    base_eta: Optional[float] = None
    normalize_by_trees: Optional[bool] = None
    l2_reg: Optional[float] = None
    max_abs_leaf_delta_cap: Any = UNSET_CONFIG_VALUE
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT
    loss_increase_tolerance: float = DEFAULT_LOSS_INCREASE_TOLERANCE
    max_allowed_abs_margin_shift: Optional[float] = None
    max_consecutive_rejections: int = DEFAULT_MAX_CONSECUTIVE_REJECTS
    allowed_client_ids: Tuple[str, ...] = SIMULATED_CLIENT_IDS
    round_timeout_sec: float = DEFAULT_ROUND_TIMEOUT_SEC
    include_occupancy: Optional[bool] = None
    dp_enabled: bool = False
    validation_mode: str = "exact"
    transport_privacy_mode: Optional[str] = None
    dp_mechanism: str = DEFAULT_DP_MECHANISM
    dp_accountant: str = DEFAULT_DP_ACCOUNTANT
    dp_privacy_adjacency: str = DEFAULT_DP_PRIVACY_ADJACENCY
    dp_target_epsilon: Optional[float] = None
    dp_delta: float = DEFAULT_DP_DELTA
    dp_clip_grad: float = DEFAULT_DP_CLIP_GRAD
    dp_clip_hess: float = DEFAULT_DP_CLIP_HESS
    dp_grad_rdp_share: float = DEFAULT_DP_GRAD_RDP_SHARE
    dp_max_authorized_attempts: Optional[int] = None
    dp_hess_floor: Optional[float] = None
    dp_rng_mode: str = DEFAULT_DP_RNG_MODE
    dp_reproducible_research_seed: Optional[int] = None
    dp_run_id: Optional[str] = None
    allow_nonprivate_on_protected_pool: Optional[bool] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dp_mechanism", normalize_dp_mechanism(self.dp_mechanism))
        object.__setattr__(
            self,
            "dp_privacy_adjacency",
            normalize_dp_privacy_adjacency(self.dp_privacy_adjacency),
        )

        resolved_opt = resolve_optimizer_defaults(
            dp_enabled=bool(self.dp_enabled),
            base_eta=self.base_eta,
            normalize_by_trees=self.normalize_by_trees,
            l2_reg=self.l2_reg,
            max_abs_leaf_delta_cap=self.max_abs_leaf_delta_cap,
            hess_floor=self.dp_hess_floor,
        )
        object.__setattr__(self, "base_eta", resolved_opt["base_eta"])
        object.__setattr__(self, "normalize_by_trees", resolved_opt["normalize_by_trees"])
        object.__setattr__(self, "l2_reg", resolved_opt["l2_reg"])
        object.__setattr__(self, "max_abs_leaf_delta_cap", resolved_opt["max_abs_leaf_delta_cap"])
        object.__setattr__(self, "dp_hess_floor", resolved_opt["hess_floor"])

        raw_inc = self.include_occupancy
        if raw_inc is None:
            eff_in = False if (bool(self.dp_enabled) or self.transport_privacy_mode == "privacy_minimal") else True
            object.__setattr__(self, "include_occupancy", eff_in)
        else:
            eff_in = bool(raw_inc)

        resolve_transport_privacy_mode(
            include_occupancy=eff_in,
            dp_enabled=bool(self.dp_enabled),
            transport_privacy_mode=self.transport_privacy_mode,
        )

        if self.dp_enabled:
            if self.dp_target_epsilon is None:
                raise ValueError("dp_target_epsilon is required when dp_enabled=True.")
            if self.validation_mode == "exact":
                object.__setattr__(self, "validation_mode", "dp_noisy")
            if self.validation_mode != "dp_noisy":
                raise ValueError(f"dp_enabled=True requires validation_mode='dp_noisy', got {self.validation_mode!r}.")
            if self.dp_max_authorized_attempts is None:
                object.__setattr__(self, "dp_max_authorized_attempts", max(1, int(self.num_rounds)))
            DPMechanismConfig(
                dp_enabled=True,
                mechanism=self.dp_mechanism,
                accountant=self.dp_accountant,
                privacy_adjacency=self.dp_privacy_adjacency,
                target_epsilon=float(self.dp_target_epsilon),
                delta=float(self.dp_delta),
                num_trees=1,
                max_authorized_attempts=int(self.dp_max_authorized_attempts),
                clip_grad=float(self.dp_clip_grad),
                clip_hess=float(self.dp_clip_hess),
                grad_rdp_share=float(self.dp_grad_rdp_share),
                rng_mode=self.dp_rng_mode,
                reproducible_research_seed=self.dp_reproducible_research_seed,
            ).validate()

    @property
    def effective_transport_policy(self) -> Tuple[str, bool, bool]:
        """Returns (effective_mode, effective_include_occupancy, is_privacy_minimal)."""
        return resolve_transport_privacy_mode(
            include_occupancy=bool(self.include_occupancy),
            dp_enabled=bool(self.dp_enabled),
            transport_privacy_mode=self.transport_privacy_mode,
        )


class NPASufficientStatsStrategy(Strategy):
    """
    Flower 1.39 Message-API Strategy implementing fixed-topology sufficient-statistics
    aggregation, strict all-client participation, trust-region clamping, validation
    rollback gating, and durable atomic checkpointing.
    """

    def __init__(
        self,
        config: NPAServerConfig,
        initial_booster: Any,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        node_to_client_id: Dict[int, str],
        checkpoint_manager: Optional[NPACheckpointManager] = None,
        reference_provenance: Optional[Dict[str, Any]] = None,
    ):
        self.config = config
        self.current_booster: lgb.Booster = lgb.Booster(
            model_str=extract_booster(initial_booster).model_to_string()
        )
        self.X_val = X_val
        self.y_val = y_val
        self.node_to_client_id = dict(node_to_client_id)
        self.client_id_to_node = {cid: nid for nid, cid in self.node_to_client_id.items()}
        self.checkpoint_manager = checkpoint_manager
        self.reference_provenance = dict(reference_provenance or {})

        topo = inspect_ensemble_topology(self.current_booster)
        self.num_trees = int(topo["num_trees"])
        self.total_leaves = int(topo["total_leaves"])
        self.topology_fingerprint = compute_booster_topology_fingerprint(self.current_booster)
        self.current_model_version = compute_model_version(self.current_booster)
        self.consecutive_rejections = 0
        self.round_history: List[Dict[str, Any]] = []
        self.baseline_eval: Optional[Dict[str, Any]] = None
        self.halted_reason: Optional[str] = None
        self._round_context_cache: Dict[int, Dict[str, Any]] = {}
        self._attempt_counters: Dict[int, int] = {}

        if sorted(self.client_id_to_node.keys()) != sorted(self.config.allowed_client_ids):
            raise ValueError(
                f"Server node routing mismatch: mapped clients={sorted(self.client_id_to_node.keys())}, "
                f"expected={sorted(self.config.allowed_client_ids)}."
            )

        self.dp_accountant: Optional[NPARDPAccountant] = None
        if self.config.dp_enabled:
            mech_cfg = DPMechanismConfig(
                dp_enabled=True,
                mechanism=self.config.dp_mechanism,
                accountant=self.config.dp_accountant,
                privacy_adjacency=self.config.dp_privacy_adjacency,
                target_epsilon=float(self.config.dp_target_epsilon),
                delta=float(self.config.dp_delta),
                num_trees=self.num_trees,
                max_authorized_attempts=int(self.config.dp_max_authorized_attempts),
                clip_grad=float(self.config.dp_clip_grad),
                clip_hess=float(self.config.dp_clip_hess),
                grad_rdp_share=float(self.config.dp_grad_rdp_share),
                rng_mode=self.config.dp_rng_mode,
                reproducible_research_seed=self.config.dp_reproducible_research_seed,
            )
            self.dp_accountant = NPARDPAccountant(mech_cfg)

        if self.checkpoint_manager is not None:
            reconciled_state = self.checkpoint_manager.reconcile_committed_checkpoints(
                finalize_abandoned_reservations=True
            )
            self.consecutive_rejections = int(reconciled_state.get("consecutive_rejections", 0))
            if self.dp_accountant is not None:
                # Reconstruct prior DP attempts from durable checkpoint attempt_journal
                # (including accepted, rejected, aborted, and abandoned in-flight retries).
                seen_attempts: Dict[Tuple[str, int, int], str] = {}
                for je in reconciled_state.get("attempt_journal", []):
                    if not isinstance(je, dict):
                        continue
                    rid = int(je.get("round_id", 0))
                    if rid <= 0:
                        continue
                    aid = int(je.get("attempt_id", 1))
                    res_id = str(je.get("reservation_id") or f"r{rid}_a{aid}")
                    key = (res_id, rid, aid)
                    status = str(je.get("status", "UNKNOWN"))
                    # Prefer terminal outcome label over initial RESERVED_IN_FLIGHT
                    if key not in seen_attempts or status != "RESERVED_IN_FLIGHT":
                        seen_attempts[key] = status
                for (_, rid, aid), status in seen_attempts.items():
                    self.dp_accountant.record_attempt(
                        round_id=rid,
                        attempt_id=aid,
                        outcome=status,
                        disclosed_clients=self.config.allowed_client_ids,
                        note="recovered_from_checkpoint_attempt_journal",
                    )
                # Verify frozen optimizer & DP contract immutability across resumes (F-C24B1-04)
                cur_summary = self._optimizer_summary()
                prior_opt_configs: List[Dict[str, Any]] = []
                for je in reversed(reconciled_state.get("attempt_journal", [])):
                    prev_opt = je.get("optimizer_config") if isinstance(je, dict) else None
                    if isinstance(prev_opt, dict) and prev_opt.get("dp_enabled"):
                        prior_opt_configs.append(prev_opt)
                        break
                try:
                    _, latest_ckpt_meta, _ = self.checkpoint_manager.load_latest_accepted_checkpoint()
                    ckpt_opt = latest_ckpt_meta.get("optimizer_config")
                    if isinstance(ckpt_opt, dict) and ckpt_opt.get("dp_enabled"):
                        prior_opt_configs.append(ckpt_opt)
                except FileNotFoundError:
                    pass

                for prev_opt in prior_opt_configs:
                    for opt_key in ("base_eta", "normalize_by_trees", "l2_reg", "max_abs_leaf_delta_cap", "hess_floor", "scale_pos_weight", "validation_mode"):
                        if opt_key in prev_opt and prev_opt[opt_key] != cur_summary.get(opt_key):
                            raise ValueError(
                                f"ERR_DP_CONTRACT_MISMATCH: active DP optimizer field '{opt_key}' mutated "
                                f"from {prev_opt[opt_key]!r} to {cur_summary.get(opt_key)!r}."
                            )
                    cur_c = cur_summary.get("dp_contract", {})
                    if "dp_contract" in prev_opt and isinstance(prev_opt["dp_contract"], dict):
                        prev_c = prev_opt["dp_contract"]
                        for c_key in ("mechanism", "accountant", "privacy_adjacency", "target_epsilon", "delta", "clip_grad", "clip_hess", "grad_rdp_share", "max_authorized_attempts"):
                            if c_key in prev_c and prev_c[c_key] != cur_c.get(c_key):
                                raise ValueError(
                                    f"ERR_DP_CONTRACT_MISMATCH: active DP contract field '{c_key}' mutated "
                                    f"from {prev_c[c_key]!r} to {cur_c.get(c_key)!r}."
                                )
                    for flat_k, c_key in (
                        ("dp_mechanism", "mechanism"),
                        ("dp_accountant", "accountant"),
                        ("dp_privacy_adjacency", "privacy_adjacency"),
                        ("dp_target_epsilon", "target_epsilon"),
                        ("dp_delta", "delta"),
                        ("dp_clip_grad", "clip_grad"),
                        ("dp_clip_hess", "clip_hess"),
                        ("dp_grad_rdp_share", "grad_rdp_share"),
                        ("dp_max_authorized_attempts", "max_authorized_attempts"),
                    ):
                        if flat_k in prev_opt and prev_opt[flat_k] != cur_c.get(c_key):
                            raise ValueError(
                                f"ERR_DP_CONTRACT_MISMATCH: active DP contract field '{flat_k}' mutated "
                                f"from {prev_opt[flat_k]!r} to {cur_c.get(c_key)!r}."
                            )

    def _notice_banner(self) -> str:
        if not self.config.dp_enabled:
            return "NON-PRIVATE EXPERIMENTAL"
        if self.config.dp_rng_mode == "reproducible_research_seed":
            return "SYNTHETIC RESEARCH SEEDED DP SIMULATION (NON-CSPRNG TEST MODE)"
        return "APPLICANT-LEVEL DP (MECHANISM A, CONDITIONAL ON FIXED M0/SCHEMA)"

    def _charge_dp_attempt(
        self,
        round_id: int,
        attempt_id: int,
        outcome: str,
        disclosed_clients: Iterable[str],
        note: str = "",
    ) -> Optional[Dict[str, Any]]:
        if self.dp_accountant is None:
            return None
        return self.dp_accountant.record_attempt(
            round_id=int(round_id),
            attempt_id=int(attempt_id),
            outcome=str(outcome),
            disclosed_clients=list(disclosed_clients),
            note=note,
        )

    def _next_attempt_id(self, round_id: int) -> int:
        r_id = int(round_id)
        mem_next = int(self._attempt_counters.get(r_id, 0)) + 1
        ckpt_next = (
            int(self.checkpoint_manager.get_next_attempt_id(r_id))
            if self.checkpoint_manager is not None
            else 1
        )
        attempt_id = max(mem_next, ckpt_next)
        self._attempt_counters[r_id] = attempt_id
        return attempt_id

    def _optimizer_summary(self) -> Dict[str, Any]:
        eff_step = (
            float(self.config.base_eta) / float(self.num_trees)
            if self.config.normalize_by_trees
            else float(self.config.base_eta)
        )
        eff_mode, eff_inc_occ, is_priv_min = self.config.effective_transport_policy
        summary = {
            "model_name": self.config.model_name,
            "num_trees": self.num_trees,
            "total_leaves": self.total_leaves,
            "base_eta": float(self.config.base_eta),
            "normalize_by_trees": bool(self.config.normalize_by_trees),
            "effective_step_size": eff_step,
            "l2_reg": float(self.config.l2_reg),
            "max_abs_leaf_delta_cap": self.config.max_abs_leaf_delta_cap,
            "scale_pos_weight": float(self.config.scale_pos_weight),
            "loss_increase_tolerance": float(self.config.loss_increase_tolerance),
            "dp_enabled": bool(self.config.dp_enabled),
            "include_occupancy": bool(eff_inc_occ),
            "transport_privacy_mode": eff_mode,
            "privacy_minimal": bool(is_priv_min),
            "validation_mode": self.config.validation_mode,
            "hess_floor": float(self.config.dp_hess_floor),
        }
        if self.config.dp_enabled and self.dp_accountant is not None:
            summary["dp_contract"] = {
                "mechanism": self.config.dp_mechanism,
                "accountant": self.config.dp_accountant,
                "privacy_adjacency": self.config.dp_privacy_adjacency,
                "target_epsilon": float(self.config.dp_target_epsilon),
                "delta": float(self.config.dp_delta),
                "clip_grad": float(self.config.dp_clip_grad),
                "clip_hess": float(self.config.dp_clip_hess),
                "grad_rdp_share": float(self.config.dp_grad_rdp_share),
                "max_authorized_attempts": int(self.config.dp_max_authorized_attempts),
                "rng_mode": self.config.dp_rng_mode,
                "sigma_grad": float(self.dp_accountant.sigma_grad),
                "sigma_hess": float(self.dp_accountant.sigma_hess),
                "m_eff": float(self.dp_accountant.m_eff),
            }
        return summary

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Builds one targeted TRAIN Message per authorized bank client."""
        registered = set(grid.get_node_ids())
        missing_nodes = [
            cid for cid, nid in self.client_id_to_node.items() if nid not in registered
        ]
        if missing_nodes:
            raise RuntimeError(
                f"Missing SuperNodes in Flower Grid for required clients {missing_nodes}."
            )

        if self.dp_accountant is not None:
            ok_budget, reason_budget, _ = self.dp_accountant.can_authorize_attempt()
            if not ok_budget:
                self.halted_reason = reason_budget
                raise RuntimeError(reason_budget)

        incoming_booster = lgb.Booster(model_str=self.current_booster.model_to_string())
        incoming_mv = compute_model_version(incoming_booster)
        incoming_fp = compute_booster_topology_fingerprint(incoming_booster)
        if incoming_fp != self.topology_fingerprint:
            raise RuntimeError(
                f"Server invariant violated: topology changed before round {server_round}."
            )

        eff_mode, eff_inc_occ, is_priv_min = self.config.effective_transport_policy
        tokens_by_client: Dict[str, str] = {
            cid: secrets.token_urlsafe(24) for cid in self.config.allowed_client_ids
        }
        client_token_digests: Dict[str, str] = {
            cid: hashlib.sha256(
                f"{int(server_round)}:{cid}:{self.client_id_to_node[cid]}:{incoming_mv}:{tok}".encode("utf-8")
            ).hexdigest()
            for cid, tok in tokens_by_client.items()
        }

        reservation_id: Optional[str] = None
        if self.checkpoint_manager is not None:
            reservation = self.checkpoint_manager.reserve_round_attempt(
                round_id=server_round,
                incoming_model_version=incoming_mv,
                expected_client_ids=self.config.allowed_client_ids,
                client_token_digests=client_token_digests,
                optimizer_config=self._optimizer_summary(),
            )
            attempt_id = int(reservation["attempt_id"])
            reservation_id = str(reservation["reservation_id"])
            self._attempt_counters[int(server_round)] = attempt_id
        else:
            attempt_id = self._next_attempt_id(server_round)

        attempt_token_summary = reservation_id or f"inmem_r{int(server_round)}_a{attempt_id}"

        spec_dp_kwargs: Dict[str, Any] = {}
        if self.config.dp_enabled and self.dp_accountant is not None:
            spec_dp_kwargs = {
                "expected_dp_mechanism": self.config.dp_mechanism,
                "expected_dp_accountant": self.config.dp_accountant,
                "expected_dp_privacy_adjacency": self.config.dp_privacy_adjacency,
                "expected_dp_rng_mode": self.config.dp_rng_mode,
                "expected_dp_clip_grad": float(self.config.dp_clip_grad),
                "expected_dp_clip_hess": float(self.config.dp_clip_hess),
                "expected_dp_grad_rdp_share": float(self.config.dp_grad_rdp_share),
                "expected_dp_target_epsilon": float(self.config.dp_target_epsilon),
                "expected_dp_delta": float(self.config.dp_delta),
                "expected_dp_max_authorized_attempts": int(self.config.dp_max_authorized_attempts),
                "expected_dp_sigma_grad": float(self.dp_accountant.sigma_grad),
                "expected_dp_sigma_hess": float(self.dp_accountant.sigma_hess),
                "expected_dp_noise_multiplier": float(self.dp_accountant.m_eff),
                "expected_dp_hess_floor": float(self.config.dp_hess_floor),
                "expected_dp_l2_reg": float(self.config.l2_reg),
                "expected_dp_base_eta": float(self.config.base_eta),
                "expected_dp_max_abs_leaf_delta": float(self.config.max_abs_leaf_delta_cap),
            }

        spec = build_expected_payload_spec(
            model_or_booster=incoming_booster,
            round_id=server_round,
            scale_pos_weight=self.config.scale_pos_weight,
            allowed_client_ids=self.config.allowed_client_ids,
            expected_dp_enabled=self.config.dp_enabled,
            validation_mode=self.config.validation_mode,
            forbid_occupancy=not eff_inc_occ,
            privacy_minimal_mode=is_priv_min,
            expected_attempt_id=attempt_id,
            expected_attempt_tokens=tokens_by_client,
            **spec_dp_kwargs,
        )

        messages: List[Message] = []
        outbound_proto_bytes: Dict[str, int] = {}
        outbound_raw_bytes: Dict[str, int] = {}

        dp_config_payload: Optional[Dict[str, Any]] = None
        if self.config.dp_enabled and self.dp_accountant is not None:
            dp_config_payload = {
                "dp_mechanism": self.config.dp_mechanism,
                "dp_accountant": self.config.dp_accountant,
                "dp_privacy_adjacency": self.config.dp_privacy_adjacency,
                "dp_target_epsilon": float(self.config.dp_target_epsilon),
                "dp_delta": float(self.config.dp_delta),
                "dp_clip_grad": float(self.config.dp_clip_grad),
                "dp_clip_hess": float(self.config.dp_clip_hess),
                "dp_grad_rdp_share": float(self.config.dp_grad_rdp_share),
                "dp_max_authorized_attempts": int(self.config.dp_max_authorized_attempts),
                "dp_rng_mode": self.config.dp_rng_mode,
                "dp_sigma_grad": float(self.dp_accountant.sigma_grad),
                "dp_sigma_hess": float(self.dp_accountant.sigma_hess),
                "dp_m_eff": float(self.dp_accountant.m_eff),
                "dp_hess_floor": float(self.config.dp_hess_floor),
                "dp_l2_reg": float(self.config.l2_reg),
                "dp_base_eta": float(self.config.base_eta),
                "dp_max_abs_leaf_delta": (
                    float(self.config.max_abs_leaf_delta_cap)
                    if self.config.max_abs_leaf_delta_cap is not None
                    else 0.0
                ),
                "dp_run_id": str(self.config.dp_run_id or self.config.model_name),
            }
            if self.config.dp_rng_mode == "reproducible_research_seed":
                dp_config_payload["dp_reproducible_research_seed"] = int(
                    self.config.dp_reproducible_research_seed
                )

        for client_id in self.config.allowed_client_ids:
            dst_node_id = self.client_id_to_node[client_id]
            client_token = tokens_by_client[client_id]
            content = encode_server_train_message_content(
                model_or_booster=incoming_booster,
                round_id=server_round,
                expected_client_id=client_id,
                scale_pos_weight=self.config.scale_pos_weight,
                frozen_margins=True,
                dp_enabled=self.config.dp_enabled,
                contract_version=NPA_PAYLOAD_CONTRACT_VERSION,
                feature_contract_id=NPA_FEATURE_CONTRACT_ID,
                accumulation_dtype="float64",
                include_occupancy=eff_inc_occ,
                attempt_id=attempt_id,
                attempt_token=client_token,
                transport_privacy_mode=eff_mode,
                dp_config=dp_config_payload,
            )
            msg = Message(
                content=content,
                message_type=MessageType.TRAIN,
                dst_node_id=dst_node_id,
                group_id=f"round_{server_round}_attempt_{attempt_id}",
                ttl=float(self.config.round_timeout_sec),
            )
            b_stats = measure_message_transport_bytes(msg)
            outbound_proto_bytes[client_id] = b_stats["serialized_proto_bytes"]
            outbound_raw_bytes[client_id] = b_stats["raw_array_bytes"]
            messages.append(msg)

        self._round_context_cache[int(server_round)] = {
            "incoming_booster": incoming_booster,
            "incoming_model_version": incoming_mv,
            "expected_spec": spec,
            "attempt_id": int(attempt_id),
            "attempt_token": attempt_token_summary,
            "reservation_id": reservation_id,
            "expected_attempt_tokens": dict(tokens_by_client),
            "client_token_digests": dict(client_token_digests),
            "transport_privacy_mode": eff_mode,
            "privacy_minimal": bool(is_priv_min),
            "outbound_proto_bytes": outbound_proto_bytes,
            "outbound_raw_bytes": outbound_raw_bytes,
            "round_start_perf": time.perf_counter(),
        }
        return messages

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> Tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        """
        Validates all-client replies, enforces strict round/model/topology/source-node
        contracts, aggregates exact sufficient statistics, runs trust-region + server
        validation rollback gating, and commits or rolls back atomically.
        """
        r_ctx = self._round_context_cache.pop(int(server_round))
        incoming_booster: lgb.Booster = r_ctx["incoming_booster"]
        incoming_mv: str = r_ctx["incoming_model_version"]
        spec = r_ctx["expected_spec"]
        attempt_id: int = int(r_ctx["attempt_id"])
        attempt_token: str = str(r_ctx["attempt_token"])
        reservation_id: Optional[str] = r_ctx.get("reservation_id")
        client_token_digests: Dict[str, str] = dict(r_ctx.get("client_token_digests") or {})
        eff_mode: str = str(r_ctx["transport_privacy_mode"])
        is_priv_min: bool = bool(r_ctx["privacy_minimal"])
        t_round0: float = r_ctx["round_start_perf"]

        reply_list = list(replies)
        inbound_proto_bytes: Dict[str, int] = {}
        inbound_raw_bytes: Dict[str, int] = {}
        reply_errors: List[str] = []
        decoded_payloads: List[Dict[str, Any]] = []
        seen_src_node_ids: set[int] = set()

        for idx, rep in enumerate(reply_list):
            src_node_id = int(rep.metadata.src_node_id)
            expected_cid = self.node_to_client_id.get(src_node_id)
            src_label = expected_cid if expected_cid is not None else f"unknown_node_{src_node_id}"
            b_stats = measure_message_transport_bytes(rep)
            inbound_proto_bytes[f"{src_label}#{idx}"] = b_stats["serialized_proto_bytes"]
            inbound_raw_bytes[f"{src_label}#{idx}"] = b_stats["raw_array_bytes"]

            if expected_cid is None:
                reply_errors.append(
                    f"Unauthorized/unknown Flower src_node_id={src_node_id} not in routing table {sorted(self.node_to_client_id.keys())}."
                )
                continue

            if src_node_id in seen_src_node_ids:
                reply_errors.append(
                    f"Duplicate Flower reply from src_node_id={src_node_id} (expected_client_id='{expected_cid}')."
                )
                continue
            seen_src_node_ids.add(src_node_id)

            if rep.has_error():
                err = rep.error
                reply_errors.append(f"{expected_cid} returned Flower Error(code={err.code}, reason={err.reason})")
                continue
            try:
                payload = decode_client_train_reply_content(
                    rep.content,
                    strict_privacy_minimal=is_priv_min,
                )
                if payload.get("client_id") != expected_cid:
                    reply_errors.append(
                        f"Source-node identity mismatch (Missing required reply for '{expected_cid}'): "
                        f"src_node_id={src_node_id} is bound to '{expected_cid}', "
                        f"but payload declared client_id={payload.get('client_id')!r}."
                    )
                    continue
                decoded_payloads.append(payload)
            except Exception as exc:
                reply_errors.append(f"{expected_cid} reply decode failed: {exc}")

        if len(reply_list) != len(self.config.allowed_client_ids):
            reply_errors.append(
                f"Expected {len(self.config.allowed_client_ids)} client replies for strict all-client "
                f"participation, received {len(reply_list)}."
            )

        batch_ok = False
        batch_errors: List[str] = []
        valid_payloads: List[Dict[str, Any]] = []

        if not reply_errors:
            batch_ok, batch_errors, valid_payloads = validate_round_payload_batch(
                decoded_payloads,
                spec=spec,
                require_all_allowed_clients=True,
            )

        all_prefail_errors = reply_errors + batch_errors
        if all_prefail_errors or not batch_ok:
            elapsed_sec = float(time.perf_counter() - t_round0)
            self.consecutive_rejections += 1
            dp_entry = self._charge_dp_attempt(
                server_round,
                attempt_id,
                "FAILED_ABORTED",
                self.config.allowed_client_ids,
                note="; ".join(all_prefail_errors)[:200],
            )
            record = {
                "notice": self._notice_banner(),
                "round_id": int(server_round),
                "attempt_id": attempt_id,
                "attempt_token": attempt_token,
                "reservation_id": reservation_id,
                "client_token_digests": client_token_digests,
                "transport_privacy_mode": eff_mode,
                "privacy_minimal": is_priv_min,
                "status": "FAILED_ABORTED",
                "accepted": False,
                "model_changed": False,
                "incoming_model_version": incoming_mv,
                "resulting_model_version": incoming_mv,
                "topology_fingerprint": self.topology_fingerprint,
                "errors": all_prefail_errors,
                "round_runtime_sec": elapsed_sec,
                "transport": {
                    "outbound_proto_bytes": r_ctx["outbound_proto_bytes"],
                    "outbound_raw_bytes": r_ctx["outbound_raw_bytes"],
                    "inbound_proto_bytes": inbound_proto_bytes,
                    "inbound_raw_bytes": inbound_raw_bytes,
                    "total_outbound_proto_bytes": int(sum(r_ctx["outbound_proto_bytes"].values())),
                    "total_inbound_proto_bytes": int(sum(inbound_proto_bytes.values())),
                },
            }
            if dp_entry is not None:
                record["dp_accounting"] = dp_entry
            if self.checkpoint_manager is not None:
                self.checkpoint_manager.save_rejected_round(
                    round_id=server_round,
                    status="FAILED_ABORTED",
                    current_accepted_model_version=incoming_mv,
                    topology_fingerprint=self.topology_fingerprint,
                    rejection_reasons=all_prefail_errors,
                    attempt_id=attempt_id,
                    attempt_token=attempt_token,
                    reservation_id=reservation_id,
                    client_token_digests=client_token_digests,
                    details={
                        "transport": record["transport"],
                        "transport_privacy_mode": eff_mode,
                        "privacy_minimal": is_priv_min,
                        "round_runtime_sec": elapsed_sec,
                        **({"dp_accounting": dp_entry} if dp_entry is not None else {}),
                    },
                )
            self.round_history.append(record)
            return None, MetricRecord({"round_id": int(server_round), "attempt_id": attempt_id, "accepted": 0})

        # Compute per-client gradient & curvature contribution shares before aggregation
        client_contributions: Dict[str, Dict[str, float]] = {}
        total_grad_abs = float(sum(float(np.sum(np.abs(p["grad_sums"]))) for p in valid_payloads))
        total_hess_sum = float(sum(float(np.sum(p["hess_sums"])) for p in valid_payloads))
        total_samples = int(sum(int(p.get("num_samples", 0)) for p in valid_payloads))
        for p in valid_payloads:
            cid = str(p["client_id"])
            g_l1 = float(np.sum(np.abs(p["grad_sums"])))
            h_s = float(np.sum(p["hess_sums"]))
            n_c = int(p.get("num_samples", 0))
            client_contributions[cid] = {
                "num_samples": n_c,
                "sample_share": float(n_c / total_samples) if total_samples > 0 else 0.0,
                "grad_l1": g_l1,
                "grad_l1_share": float(g_l1 / total_grad_abs) if total_grad_abs > 0.0 else 0.0,
                "hess_sum": h_s,
                "hess_curvature_share": float(h_s / total_hess_sum) if total_hess_sum > 0.0 else 0.0,
                "grad_l2": float(np.linalg.norm(p["grad_sums"])),
                "client_compute_sec": float(p.get("client_compute_sec", 0.0)),
            }

        step_cfg = CandidateStepConfig(
            base_eta=float(self.config.base_eta),
            normalize_by_trees=bool(self.config.normalize_by_trees),
            l2_reg=float(self.config.l2_reg),
            max_abs_leaf_delta_cap=self.config.max_abs_leaf_delta_cap,
            scale_pos_weight=float(self.config.scale_pos_weight),
            validation_mode=str(self.config.validation_mode),
            loss_increase_tolerance=float(self.config.loss_increase_tolerance),
            max_allowed_abs_margin_shift=self.config.max_allowed_abs_margin_shift,
            eval_dataset_role="server_validation_monitor",
            expected_round_id=int(server_round),
            allowed_client_ids=tuple(self.config.allowed_client_ids),
            hess_floor=float(self.config.dp_hess_floor),
            dp_enabled=bool(self.config.dp_enabled),
            privacy_minimal_mode=bool(is_priv_min),
        )

        try:
            next_booster, cand_res = evaluate_and_accept_candidate_step(
                reference_model=incoming_booster,
                client_stats_or_payloads=valid_payloads,
                X_diag=self.X_val,
                y_diag=self.y_val,
                config=step_cfg,
            )
        except Exception as exc:
            elapsed_sec = float(time.perf_counter() - t_round0)
            self.consecutive_rejections += 1
            err_msg = f"Server aggregation/evaluation exception: {type(exc).__name__}: {exc}"
            dp_entry = self._charge_dp_attempt(
                server_round,
                attempt_id,
                "FAILED_EXCEPTION",
                [str(p["client_id"]) for p in valid_payloads],
                note=err_msg[:200],
            )
            record = {
                "notice": self._notice_banner(),
                "round_id": int(server_round),
                "attempt_id": attempt_id,
                "attempt_token": attempt_token,
                "reservation_id": reservation_id,
                "client_token_digests": client_token_digests,
                "transport_privacy_mode": eff_mode,
                "privacy_minimal": is_priv_min,
                "status": "FAILED_EXCEPTION",
                "accepted": False,
                "model_changed": False,
                "incoming_model_version": incoming_mv,
                "resulting_model_version": incoming_mv,
                "topology_fingerprint": self.topology_fingerprint,
                "errors": [err_msg],
                "round_runtime_sec": elapsed_sec,
            }
            if dp_entry is not None:
                record["dp_accounting"] = dp_entry
            if self.checkpoint_manager is not None:
                self.checkpoint_manager.save_rejected_round(
                    round_id=server_round,
                    status="FAILED_EXCEPTION",
                    current_accepted_model_version=incoming_mv,
                    topology_fingerprint=self.topology_fingerprint,
                    rejection_reasons=[err_msg],
                    attempt_id=attempt_id,
                    attempt_token=attempt_token,
                    reservation_id=reservation_id,
                    client_token_digests=client_token_digests,
                )
            self.round_history.append(record)
            return None, MetricRecord({"round_id": int(server_round), "attempt_id": attempt_id, "accepted": 0})

        if cand_res.accepted:
            candidate_booster = extract_booster(next_booster)
            val_metrics = evaluate_npa_server_validation(
                candidate_booster,
                self.X_val,
                self.y_val,
                scale_pos_weight=float(self.config.scale_pos_weight),
            )
            elapsed_sec = float(time.perf_counter() - t_round0)
            acceptance_reason = (
                f"Validation weighted loss improved/non-worsened "
                f"({cand_res.weighted_loss_before:.6f} -> {cand_res.weighted_loss_after:.6f}, "
                f"delta={cand_res.weighted_loss_delta:+.6f})"
            )

            # Persist checkpoint FIRST before promoting in-memory model state (F-C23-05)
            if self.checkpoint_manager is not None:
                try:
                    self.checkpoint_manager.save_accepted_checkpoint(
                        booster_or_model=candidate_booster,
                        round_id=server_round,
                        parent_model_version=incoming_mv,
                        optimizer_config=self._optimizer_summary(),
                        validation_metrics=val_metrics,
                        acceptance_reason=acceptance_reason,
                        attempt_id=attempt_id,
                        attempt_token=attempt_token,
                        reset_consecutive_rejections=True,
                        reservation_id=reservation_id,
                        client_token_digests=client_token_digests,
                    )
                except Exception as ckpt_exc:
                    self.consecutive_rejections += 1
                    err_msg = (
                        f"Accepted checkpoint persistence failed before in-memory promotion: "
                        f"{type(ckpt_exc).__name__}: {ckpt_exc}"
                    )
                    dp_entry = self._charge_dp_attempt(
                        server_round,
                        attempt_id,
                        "FAILED_CHECKPOINT_PERSISTENCE",
                        [str(p["client_id"]) for p in valid_payloads],
                        note=err_msg[:200],
                    )
                    try:
                        self.checkpoint_manager.save_rejected_round(
                            round_id=server_round,
                            status="FAILED_CHECKPOINT_PERSISTENCE",
                            current_accepted_model_version=incoming_mv,
                            topology_fingerprint=self.topology_fingerprint,
                            rejection_reasons=[err_msg],
                            attempt_id=attempt_id,
                            attempt_token=attempt_token,
                            reservation_id=reservation_id,
                            client_token_digests=client_token_digests,
                            details={"candidate_model_version": cand_res.resulting_model_version},
                        )
                    except Exception:
                        pass
                    fail_record = {
                        "notice": self._notice_banner(),
                        "round_id": int(server_round),
                        "attempt_id": attempt_id,
                        "attempt_token": attempt_token,
                        "reservation_id": reservation_id,
                        "client_token_digests": client_token_digests,
                        "transport_privacy_mode": eff_mode,
                        "privacy_minimal": is_priv_min,
                        "status": "FAILED_CHECKPOINT_PERSISTENCE",
                        "accepted": False,
                        "model_changed": False,
                        "incoming_model_version": incoming_mv,
                        "resulting_model_version": incoming_mv,
                        "topology_fingerprint": self.topology_fingerprint,
                        "errors": [err_msg],
                        "round_runtime_sec": elapsed_sec,
                    }
                    if dp_entry is not None:
                        fail_record["dp_accounting"] = dp_entry
                    self.round_history.append(fail_record)
                    return None, MetricRecord({"round_id": int(server_round), "attempt_id": attempt_id, "accepted": 0})

            self.current_booster = candidate_booster
            self.current_model_version = cand_res.resulting_model_version
            self.consecutive_rejections = 0
            status_label = "ACCEPTED"
            resulting_mv = cand_res.resulting_model_version
            model_changed = bool(cand_res.model_changed)
            accepted_flag = True
        else:
            # Rollback explicitly: keep current_booster and current_model_version untouched
            self.consecutive_rejections += 1
            status_label = "REJECTED_ROLLED_BACK"
            resulting_mv = incoming_mv
            model_changed = False
            accepted_flag = False
            val_metrics = evaluate_npa_server_validation(
                self.current_booster,
                self.X_val,
                self.y_val,
                scale_pos_weight=float(self.config.scale_pos_weight),
            )
            elapsed_sec = float(time.perf_counter() - t_round0)
            if self.checkpoint_manager is not None:
                self.checkpoint_manager.save_rejected_round(
                    round_id=server_round,
                    status="REJECTED_ROLLED_BACK",
                    current_accepted_model_version=incoming_mv,
                    topology_fingerprint=self.topology_fingerprint,
                    rejection_reasons=list(cand_res.rejection_reasons),
                    attempt_id=attempt_id,
                    attempt_token=attempt_token,
                    reservation_id=reservation_id,
                    client_token_digests=client_token_digests,
                    details={
                        "weighted_loss_before": cand_res.weighted_loss_before,
                        "weighted_loss_after": cand_res.weighted_loss_after,
                        "weighted_loss_delta": cand_res.weighted_loss_delta,
                        "max_abs_leaf_delta": cand_res.max_abs_leaf_delta,
                    },
                )

        dp_entry = self._charge_dp_attempt(
            server_round,
            attempt_id,
            status_label,
            [str(p["client_id"]) for p in valid_payloads],
            note="accepted_round" if accepted_flag else "rejected_rolled_back",
        )
        record = {
            "notice": self._notice_banner(),
            "round_id": int(server_round),
            "attempt_id": attempt_id,
            "attempt_token": attempt_token,
            "reservation_id": reservation_id,
            "client_token_digests": client_token_digests,
            "transport_privacy_mode": eff_mode,
            "privacy_minimal": is_priv_min,
            "status": status_label,
            "accepted": accepted_flag,
            "model_changed": model_changed,
            "incoming_model_version": cand_res.reference_model_version,
            "resulting_model_version": resulting_mv,
            "topology_fingerprint": cand_res.topology_fingerprint,
            "topology_invariant": bool(cand_res.topology_invariant),
            "rejection_reasons": list(cand_res.rejection_reasons),
            "effective_step_size": float(cand_res.effective_step_size),
            "max_unclipped_abs_leaf_delta": float(cand_res.max_unclipped_abs_leaf_delta),
            "max_abs_leaf_delta": float(cand_res.max_abs_leaf_delta),
            "num_clipped_leaves": int(cand_res.num_clipped_leaves),
            "fraction_clipped_leaves": float(cand_res.fraction_clipped_leaves),
            "max_abs_margin_shift": float(cand_res.max_abs_margin_shift),
            "mean_abs_margin_shift": float(cand_res.mean_abs_margin_shift),
            "median_abs_margin_shift": float(cand_res.median_abs_margin_shift),
            "p99_abs_margin_shift": float(cand_res.p99_abs_margin_shift),
            "weighted_loss_before": float(cand_res.weighted_loss_before),
            "weighted_loss_after": float(cand_res.weighted_loss_after),
            "weighted_loss_delta": float(cand_res.weighted_loss_delta),
            "is_monotonic_descent_guaranteed": bool(cand_res.is_monotonic_descent_guaranteed),
            "validation_metrics": val_metrics,
            "client_contributions": client_contributions,
            "transport": {
                "outbound_proto_bytes": r_ctx["outbound_proto_bytes"],
                "outbound_raw_bytes": r_ctx["outbound_raw_bytes"],
                "inbound_proto_bytes": inbound_proto_bytes,
                "inbound_raw_bytes": inbound_raw_bytes,
                "total_outbound_proto_bytes": int(sum(r_ctx["outbound_proto_bytes"].values())),
                "total_inbound_proto_bytes": int(sum(inbound_proto_bytes.values())),
            },
            "round_runtime_sec": elapsed_sec,
            **({"dp_accounting": dp_entry} if dp_entry is not None else {}),
        }
        self.round_history.append(record)

        if not accepted_flag:
            return None, MetricRecord({"round_id": int(server_round), "attempt_id": attempt_id, "accepted": 0})

        arr_uint8, _ = serialize_booster_to_uint8_array(self.current_booster)
        return (
            ArrayRecord({"booster_bytes": Array(arr_uint8)}),
            MetricRecord(
                {
                    "round_id": int(server_round),
                    "attempt_id": attempt_id,
                    "accepted": 1,
                    "roc_auc": float(val_metrics["roc_auc"]),
                    "pr_auc": float(val_metrics["pr_auc"]),
                    "weighted_log_loss_mean": float(val_metrics["weighted_log_loss_mean"]),
                }
            ),
        )

    def configure_evaluate(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        """Server evaluation uses authorized server validation data directly."""
        return []

    def aggregate_evaluate(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> Optional[MetricRecord]:
        return None

    def summary(self) -> None:
        return None

    def run(self, grid: Grid) -> Dict[str, Any]:
        """
        Executes multi-round Flower training over the supplied Grid using the
        configured NPAServerConfig, recording Round 0 baseline and per-round updates
        with bounded consecutive-rejection early stopping.
        """
        t_total0 = time.perf_counter()

        # Round 0 baseline evaluation (and initial checkpoint if starting at round 1)
        self.baseline_eval = evaluate_npa_server_validation(
            self.current_booster,
            self.X_val,
            self.y_val,
            scale_pos_weight=float(self.config.scale_pos_weight),
        )
        if self.checkpoint_manager is not None and not self.checkpoint_manager.has_accepted_checkpoint():
            self.checkpoint_manager.save_accepted_checkpoint(
                booster_or_model=self.current_booster,
                round_id=0,
                parent_model_version=self.current_model_version,
                optimizer_config=self._optimizer_summary(),
                validation_metrics=self.baseline_eval,
                acceptance_reason="Initial frozen reference baseline (Round 0)",
            )

        arr_uint8, _ = serialize_booster_to_uint8_array(self.current_booster)
        current_arrays = ArrayRecord({"booster_bytes": Array(arr_uint8)})
        empty_cfg = ConfigRecord()

        logical_round = int(self.config.start_round_id)
        max_iterations = int(self.config.num_rounds)

        for _ in range(max_iterations):
            if self.dp_accountant is not None:
                ok_budget, reason_budget, _ = self.dp_accountant.can_authorize_attempt()
                if not ok_budget:
                    self.halted_reason = reason_budget
                    break
            msgs = list(self.configure_train(logical_round, current_arrays, empty_cfg, grid))
            replies = list(
                grid.send_and_receive(messages=msgs, timeout=float(self.config.round_timeout_sec))
            )
            new_arrays, _ = self.aggregate_train(logical_round, replies)
            if new_arrays is not None:
                current_arrays = new_arrays

            if self.round_history and bool(self.round_history[-1].get("accepted", False)):
                logical_round += 1

            if self.consecutive_rejections >= int(self.config.max_consecutive_rejections):
                self.halted_reason = (
                    f"Stopped after {self.consecutive_rejections} consecutive rejected/aborted rounds "
                    f"(limit={self.config.max_consecutive_rejections})."
                )
                break

        total_elapsed = float(time.perf_counter() - t_total0)
        return {
            "notice": self._notice_banner(),
            "model_name": self.config.model_name,
            "optimizer_config": self._optimizer_summary(),
            "reference_provenance": self.reference_provenance,
            "topology_fingerprint": self.topology_fingerprint,
            "round_0_baseline": {
                "round_id": 0,
                "model_version": compute_model_version(
                    extract_booster(self.current_booster)
                )
                if not self.round_history
                else self.round_history[0]["incoming_model_version"],
                "validation_metrics": self.baseline_eval,
            },
            "rounds": self.round_history,
            "final_model_version": self.current_model_version,
            "halted_reason": self.halted_reason,
            "total_runtime_sec": total_elapsed,
            **(
                {"dp_accounting": self.dp_accountant.snapshot()}
                if self.dp_accountant is not None
                else {}
            ),
        }
