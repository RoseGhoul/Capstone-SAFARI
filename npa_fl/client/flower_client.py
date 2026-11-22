"""
SAFARI — NPA Flower ClientApp & Strict Local Bank Data Ownership.

Implements an authentic Flower 1.39 ClientApp (@client_app.train) for the three
simulated NPA banks (client_1, client_2, client_3). Each simulated node loads ONLY
its own bank's local feature matrix and labels, independently verifies incoming
global LightGBM Booster digests/topology, computes frozen-margin sufficient statistics
once per round, and transmits ONLY validated aggregate leaf statistics.
"""

from pathlib import Path
import hashlib
import math
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from flwr.app import Context, Error, Message, RecordDict
from flwr.clientapp import ClientApp
from flwr.common.constant import ErrorCode

from npa_fl.client.dp_ledger import DPLedgerError, NPAClientPrivacyLedger
from npa_fl.client.local_trainer import (
    NPALocalLeafTrainer,
    NPALocalTrainerConfig,
    validate_binary_targets,
)
from npa_fl.common.config import (
    C2_1_RESULTS_DIR,
    CLIENT_DATA_OWNERSHIP_SPEC,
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
    NPA_FEATURE_CONTRACT_ID,
    NPA_PAYLOAD_CONTRACT_VERSION,
    PROTECTED_NPA_COHORT_ID,
    SIMULATED_CLIENT_IDS,
    SYNTHETIC_NPA_COHORT_ID,
    is_protected_data_location,
    normalize_dp_mechanism,
    normalize_dp_privacy_adjacency,
)
from npa_fl.common.dp_accountant import DPMechanismConfig, rdp_to_dp
from npa_fl.common.feature_contract import validate_feature_matrix
from npa_fl.common.protocol import (
    decode_server_train_message_content,
    encode_client_train_reply_content,
)

STATIC_DP_ERROR_CODES = frozenset(
    {
        "ERR_DP_BUDGET_EXHAUSTED",
        "ERR_DP_CONTRACT_MISMATCH",
        "ERR_DP_LEDGER_CORRUPTED",
        "ERR_DP_REPLAY_BLOCKED",
        "ERR_DP_LOCK_TIMEOUT",
        "ERR_DP_CSPRNG_FAILURE",
        "ERR_DP_NON_PRIVATE_FORBIDDEN",
        "ERR_DP_PROTECTED_BUDGET_AMENDMENT_FORBIDDEN",
        "ERR_DP_TRUST_KEY_MISSING",
        "ERR_DP_AUTHORIZATION_REPLAYED",
        "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
        "ERR_DP_TRAIN_EXCEPTION",
    }
)


def _sanitize_dp_error_reason(exc: Exception) -> str:
    if isinstance(exc, DPLedgerError) and exc.code in STATIC_DP_ERROR_CODES:
        return exc.code
    text = str(exc)
    for code in sorted(STATIC_DP_ERROR_CODES):
        if text.startswith(code):
            return code
    return "ERR_DP_TRAIN_EXCEPTION"


def compute_dataset_fingerprint(X_df: pd.DataFrame, y_vec: np.ndarray) -> str:
    """Computes deterministic SHA-256 over schema, dimensions, features, and binary targets."""
    h = hashlib.sha256()
    h.update(f"{len(X_df)}|{','.join(str(c) for c in X_df.columns)}".encode("utf-8"))
    if len(X_df) > 0:
        row_hashes = pd.util.hash_pandas_object(X_df, index=False).to_numpy(dtype=np.uint64)
        h.update(row_hashes.tobytes())
    y_arr = np.ascontiguousarray(np.asarray(y_vec, dtype=np.float64))
    h.update(y_arr.tobytes())
    return h.hexdigest()


class BankLocalDatasetStore:
    """
    Isolated per-bank dataset registry that loads and caches ONLY the requested
    client_id's local partition from disk (X_client_<k>.joblib and y_client_<k>.npy).
    Never loads pooled data or another bank's dataset into a bank worker.
    """

    def __init__(
        self,
        data_dir: Path | str = C2_1_RESULTS_DIR,
        enforce_ownership_counts: bool = True,
        client_data_overrides: Optional[Dict[str, Tuple[pd.DataFrame, np.ndarray]]] = None,
        protected_cohort_id: Optional[str] = None,
        allow_protected_pool_dp: Optional[bool] = None,
        allow_nonprivate_on_protected_pool: Optional[bool] = None,
        synthetic_mode: Optional[bool] = None,
        protected_execution_context: Optional[Any] = None,
    ):
        self.data_dir = Path(data_dir)
        self.enforce_ownership_counts = bool(enforce_ownership_counts)
        self._overrides = dict(client_data_overrides or {})
        self.allow_protected_pool_dp = allow_protected_pool_dp
        self.allow_nonprivate_on_protected_pool = allow_nonprivate_on_protected_pool
        self.synthetic_mode = synthetic_mode
        self.protected_execution_context = protected_execution_context
        self._explicit_cohort_id = protected_cohort_id is not None
        if protected_cohort_id is not None:
            self.protected_cohort_id = str(protected_cohort_id)
        elif self._overrides:
            self.protected_cohort_id = SYNTHETIC_NPA_COHORT_ID
        elif is_protected_data_location(self.data_dir):
            self.protected_cohort_id = PROTECTED_NPA_COHORT_ID
        else:
            self.protected_cohort_id = SYNTHETIC_NPA_COHORT_ID
        self._cache: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}
        self._fingerprints: Dict[str, str] = {}
        self._is_protected_flags: Dict[str, bool] = {}
        self._lock = threading.Lock()

    def is_protected_location(self, client_id: Optional[str] = None) -> bool:
        """Returns True before disk read if client_id would load from a protected NPA disk location."""
        if client_id is not None and client_id in self._overrides:
            return False
        if is_protected_data_location(self.data_dir, client_id=client_id):
            return True
        if client_id is not None and is_protected_data_location(self.data_dir / f"X_{client_id}.joblib"):
            return True
        return False

    def is_protected_partition(self, client_id: str) -> bool:
        """Returns True if client partition corresponds to the real protected NPA bank pool."""
        if self.is_protected_location(client_id):
            return True
        if self.protected_cohort_id == PROTECTED_NPA_COHORT_ID and client_id not in self._overrides:
            return True
        with self._lock:
            return bool(self._is_protected_flags.get(client_id, False))

    def get_dataset_fingerprint(self, client_id: str) -> str:
        with self._lock:
            if client_id not in self._fingerprints:
                raise KeyError(f"Dataset fingerprint unavailable until {client_id} is loaded.")
            return self._fingerprints[client_id]

    def load_client_dataset(
        self,
        client_id: str,
        *,
        authorize_protected_read: Optional[bool] = None,
        protected_execution_context: Optional[Any] = None,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        if client_id not in SIMULATED_CLIENT_IDS:
            raise ValueError(
                f"Unauthorized or unknown client_id '{client_id}'; expected one of {SIMULATED_CLIENT_IDS}."
            )
        with self._lock:
            if client_id in self._cache:
                return self._cache[client_id]

            if client_id in self._overrides:
                X_c, y_c = self._overrides[client_id]
            else:
                from npa_fl.common.governance import (
                    validate_authorized_training_data_dir,
                    verify_protected_execution_context,
                )

                validate_authorized_training_data_dir(self.data_dir, allow_synthetic_fixture=False)
                x_path = self.data_dir / f"X_{client_id}.joblib"
                y_path = self.data_dir / f"y_{client_id}.npy"
                # F-C24B1-01 & C2.4B-2P-R2: Cryptographic authorization & registry check BEFORE any joblib.load / np.load.
                is_prot_disk = (
                    is_protected_data_location(self.data_dir, client_id=client_id)
                    or is_protected_data_location(x_path)
                    or is_protected_data_location(y_path)
                )
                if is_prot_disk or self.protected_cohort_id == PROTECTED_NPA_COHORT_ID:
                    if self.synthetic_mode is True or self.protected_cohort_id != PROTECTED_NPA_COHORT_ID:
                        raise DPLedgerError(
                            "ERR_DP_CONTRACT_MISMATCH",
                            f"Protected disk path for {client_id} cannot run under synthetic_mode or cohort "
                            f"{self.protected_cohort_id!r}.",
                        )
                    if authorize_protected_read is not True and self.allow_protected_pool_dp is not True:
                        raise DPLedgerError(
                            "ERR_DP_NON_PRIVATE_FORBIDDEN",
                            f"Unauthorized read of protected partition for {client_id} refused before disk load.",
                        )
                    eff_ctx = (
                        protected_execution_context
                        if protected_execution_context is not None
                        else self.protected_execution_context
                    )
                    verify_protected_execution_context(
                        eff_ctx,
                        expected_client_id=client_id,
                        expected_data_path=x_path,
                        expected_ledger_cohort_id=(
                            PROTECTED_NPA_COHORT_ID
                            if (is_prot_disk or self.protected_cohort_id == PROTECTED_NPA_COHORT_ID)
                            else self.protected_cohort_id
                        ),
                        require_ledgers_ready=True,
                        verify_registry=True,
                    )
                if not x_path.exists() or not y_path.exists():
                    raise FileNotFoundError(
                        f"Missing local partition files for {client_id}: {x_path} / {y_path}."
                    )
                X_c = joblib.load(x_path)
                y_c = np.load(y_path)

            ok_x, x_errs = validate_feature_matrix(
                X_c, strict_order=True, allow_extra_columns=False
            )
            if not ok_x:
                raise ValueError(f"Feature contract validation failed for {client_id}: {x_errs}")
            y_vec = validate_binary_targets(y_c, expected_len=len(X_c))

            if self.enforce_ownership_counts and client_id in CLIENT_DATA_OWNERSHIP_SPEC:
                spec = CLIENT_DATA_OWNERSHIP_SPEC[client_id]
                if len(X_c) != spec["n_samples"] or int(np.sum(y_vec == 1.0)) != spec["n_positives"]:
                    raise ValueError(
                        f"Bank ownership mismatch for {client_id}: got n={len(X_c)}, "
                        f"pos={int(np.sum(y_vec == 1.0))}; expected n={spec['n_samples']}, "
                        f"pos={spec['n_positives']}."
                    )

            matches_protected_spec = False
            if client_id in CLIENT_DATA_OWNERSHIP_SPEC:
                spec = CLIENT_DATA_OWNERSHIP_SPEC[client_id]
                if len(X_c) == spec["n_samples"] and int(np.sum(y_vec == 1.0)) == spec["n_positives"]:
                    matches_protected_spec = True

            self._cache[client_id] = (X_c, y_vec)
            self._fingerprints[client_id] = compute_dataset_fingerprint(X_c, y_vec)
            self._is_protected_flags[client_id] = matches_protected_spec or (
                client_id not in self._overrides and is_protected_data_location(self.data_dir, client_id=client_id)
            )
            return self._cache[client_id]

    def loaded_client_ids(self) -> Tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._cache.keys()))


FaultInjectorFn = Callable[[str, int, Message, Context, RecordDict], Optional[Message]]


def handle_client_train_message(
    msg: Message,
    context: Context,
    data_store: BankLocalDatasetStore,
    fault_injector: Optional[FaultInjectorFn] = None,
    dp_runtime_cfg: Optional[Dict[str, Any]] = None,
) -> Message:
    """
    Core Flower ClientApp train handler for one logical NPA bank.
    Enforces explicit bank identity, incoming Booster verification, C2.4B-1 protected-cohort
    guards, independent Mechanism A DP noise calibration + durable two-tier privacy ledger
    transactions, and safe RecordDict serialization.
    """
    t0 = time.perf_counter()

    client_id = str(context.node_config.get("client_id", "")).strip()
    if client_id not in SIMULATED_CLIENT_IDS:
        raise ValueError(
            f"Worker Context missing valid 'client_id' binding: got {client_id!r}."
        )

    booster, bcast_cfg = decode_server_train_message_content(msg.content)

    expected_cid = str(bcast_cfg["expected_client_id"])
    if expected_cid != client_id:
        raise ValueError(
            f"Node identity binding mismatch: worker bound to '{client_id}', "
            f"but server addressed message to '{expected_cid}'."
        )

    if not bool(bcast_cfg["frozen_margins"]):
        raise ValueError("Server requested frozen_margins=False, which is forbidden.")
    if str(bcast_cfg["accumulation_dtype"]) != "float64":
        raise ValueError(f"Unsupported accumulation_dtype '{bcast_cfg['accumulation_dtype']}'.")

    rt_cfg = dict(dp_runtime_cfg or {})
    round_id = int(bcast_cfg["round_id"])
    attempt_id = int(bcast_cfg["attempt_id"])
    attempt_token = str(bcast_cfg["attempt_token"])
    dp_enabled = bool(bcast_cfg["dp_enabled"])

    req_cohort = rt_cfg.get("protected_cohort_id", data_store.protected_cohort_id)
    req_synth = rt_cfg.get("synthetic_mode", data_store.synthetic_mode)
    if req_cohort not in (None, PROTECTED_NPA_COHORT_ID, SYNTHETIC_NPA_COHORT_ID):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Unrecognized protected_cohort_id {req_cohort!r}.")

    if rt_cfg.get("authenticated_policy_attestation") is not None:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            "Unsigned authenticated_policy_attestation dicts are forbidden; pass VerifiedProtectedExecutionContext.",
        )
    gov_ctx = rt_cfg.get("protected_execution_context") or data_store.protected_execution_context

    def _enforce_runtime_auth(is_protected_flag: bool) -> None:
        if is_protected_flag:
            if req_synth is True or req_cohort != PROTECTED_NPA_COHORT_ID:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected partition '{client_id}' cannot be disguised with synthetic_mode or cohort {req_cohort!r}.",
                )
        elif rt_cfg.get("protected_cohort_id") == PROTECTED_NPA_COHORT_ID and data_store.protected_cohort_id != PROTECTED_NPA_COHORT_ID:
            if not dp_enabled:
                raise DPLedgerError(
                    "ERR_DP_NON_PRIVATE_FORBIDDEN",
                    f"Non-private FL execution unconditionally forbidden under protected cohort '{PROTECTED_NPA_COHORT_ID}'.",
                )

        prot_effective = bool(is_protected_flag or (req_cohort == PROTECTED_NPA_COHORT_ID))
        if not dp_enabled:
            if prot_effective or gov_ctx is not None:
                raise DPLedgerError(
                    "ERR_DP_NON_PRIVATE_FORBIDDEN",
                    f"Non-private FL execution unconditionally forbidden on protected cohort/data for {client_id}.",
                )
        else:
            allow_prot_dp = rt_cfg.get("allow_protected_pool_dp", data_store.allow_protected_pool_dp)
            if prot_effective and allow_prot_dp is False:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected DP execution blocked by allow_protected_pool_dp=False for '{client_id}'.",
                )

    is_protected_pre = data_store.is_protected_partition(client_id)
    _enforce_runtime_auth(is_protected_pre)

    if dp_enabled:
        srv_dp = dict(bcast_cfg.get("dp_config") or {})
        mechanism = normalize_dp_mechanism(str(srv_dp.get("dp_mechanism", DEFAULT_DP_MECHANISM)))
        accountant = str(srv_dp.get("dp_accountant", DEFAULT_DP_ACCOUNTANT))
        adjacency = normalize_dp_privacy_adjacency(
            str(srv_dp.get("dp_privacy_adjacency", DEFAULT_DP_PRIVACY_ADJACENCY))
        )
        target_epsilon = float(srv_dp["dp_target_epsilon"])
        delta = float(srv_dp.get("dp_delta", DEFAULT_DP_DELTA))
        clip_grad = float(srv_dp.get("dp_clip_grad", DEFAULT_DP_CLIP_GRAD))
        clip_hess = float(srv_dp.get("dp_clip_hess", DEFAULT_DP_CLIP_HESS))
        grad_rdp_share = float(srv_dp.get("dp_grad_rdp_share", DEFAULT_DP_GRAD_RDP_SHARE))
        max_attempts = int(srv_dp["dp_max_authorized_attempts"])
        rng_mode = str(srv_dp.get("dp_rng_mode", DEFAULT_DP_RNG_MODE))
        repro_seed = srv_dp.get("dp_reproducible_research_seed")
        campaign_mode = str(rt_cfg.get("campaign_mode", "capped_campaign"))
        run_id_cand = str(rt_cfg.get("run_id") or srv_dp.get("dp_run_id") or "dp_run_default")

        prot_effective_pre = bool(is_protected_pre or (req_cohort == PROTECTED_NPA_COHORT_ID))
        if rng_mode == "reproducible_research_seed" and prot_effective_pre:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "reproducible_research_seed is permanently forbidden on protected NPA partitions.",
            )
        if prot_effective_pre and campaign_mode != "capped_campaign":
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Protected NPA DP execution requires campaign_mode='capped_campaign', got {campaign_mode!r}.",
            )
        if rng_mode == "csprng_os" and repro_seed is not None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Seed parameter is forbidden when rng_mode='csprng_os'.",
            )

        campaign_ledger_dir = rt_cfg.get("campaign_ledger_dir")
        run_ledger_dir = rt_cfg.get("run_ledger_dir")
        if not campaign_ledger_dir or not run_ledger_dir:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "DP execution requires durable campaign_ledger_dir and run_ledger_dir bindings.",
            )

        if prot_effective_pre or gov_ctx is not None:
            from npa_fl.common.governance import verify_protected_execution_context

            gov_ctx = verify_protected_execution_context(
                gov_ctx,
                expected_client_id=client_id,
                expected_run_id=run_id_cand,
                expected_round_id=round_id,
                expected_attempt_id=attempt_id,
                expected_dp_adjacency=adjacency,
                expected_target_epsilon=target_epsilon,
                expected_delta=delta,
                expected_campaign_ledger_dir=Path(campaign_ledger_dir),
                expected_data_path=(
                    None if client_id in data_store._overrides else data_store.data_dir / f"X_{client_id}.joblib"
                ),
                expected_ledger_cohort_id=(
                    PROTECTED_NPA_COHORT_ID if is_protected_pre else req_cohort
                ),
                require_ledgers_ready=True,
                verify_registry=True,
            )

    # All pre-load authorization and contract checks passed; now load local bank data.
    X_local, y_local = data_store.load_client_dataset(
        client_id,
        authorize_protected_read=True,
        protected_execution_context=gov_ctx,
    )
    is_protected_post = data_store.is_protected_partition(client_id)
    _enforce_runtime_auth(is_protected_post)

    if not dp_enabled:
        allow_nonpriv = rt_cfg.get("allow_nonprivate_on_protected_pool", data_store.allow_nonprivate_on_protected_pool)
        trainer_cfg = NPALocalTrainerConfig(
            scale_pos_weight=float(bcast_cfg["scale_pos_weight"]),
            frozen_margins=True,
            accumulation_dtype="float64",
            contract_version=NPA_PAYLOAD_CONTRACT_VERSION,
            feature_contract_id=NPA_FEATURE_CONTRACT_ID,
            dp_enabled=False,
            protected_cohort_id=req_cohort,
            allow_nonprivate_on_protected_pool=allow_nonpriv,
            synthetic_mode=req_synth,
            is_protected_partition=is_protected_post,
        )
        trainer = NPALocalLeafTrainer(trainer_cfg)
        stats = trainer.compute_sufficient_statistics(
            model_or_booster=booster,
            X_client=X_local,
            y_client=y_local,
            client_id=client_id,
            round_id=round_id,
            attempt_id=attempt_id,
        )
        compute_sec = float(time.perf_counter() - t0)
        reply_content = encode_client_train_reply_content(
            stats,
            include_occupancy=bool(bcast_cfg["include_occupancy"]),
            client_compute_sec=compute_sec,
            attempt_id=attempt_id,
            attempt_token=attempt_token,
            transport_privacy_mode=str(bcast_cfg["transport_privacy_mode"]),
        )
    else:
        prot_effective_post = bool(is_protected_post or (req_cohort == PROTECTED_NPA_COHORT_ID))
        if rng_mode == "reproducible_research_seed" and prot_effective_post:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "reproducible_research_seed is permanently forbidden on protected NPA partitions.",
            )
        if prot_effective_post and campaign_mode != "capped_campaign":
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Protected NPA DP execution requires campaign_mode='capped_campaign', got {campaign_mode!r}.",
            )

        num_trees = int(bcast_cfg["num_trees"])
        total_leaves = int(bcast_cfg["total_leaves"])
        if prot_effective_post or gov_ctx is not None:
            if num_trees != 50:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected Pilot-B cohort forbids num_trees={num_trees}; only T=50 (NPA_REF_LGBM_50) is authorized.",
                )
            from npa_fl.common.governance import verify_protected_execution_context

            gov_ctx = verify_protected_execution_context(
                gov_ctx,
                expected_client_id=client_id,
                expected_run_id=run_id_cand,
                expected_round_id=round_id,
                expected_attempt_id=attempt_id,
                expected_num_trees=num_trees,
                expected_dp_adjacency=adjacency,
                expected_target_epsilon=target_epsilon,
                expected_delta=delta,
                expected_campaign_ledger_dir=Path(campaign_ledger_dir),
                expected_data_path=(
                    None if client_id in data_store._overrides else data_store.data_dir / f"X_{client_id}.joblib"
                ),
                expected_ledger_cohort_id=(
                    PROTECTED_NPA_COHORT_ID if is_protected_post else req_cohort
                ),
                require_ledgers_ready=True,
                verify_registry=True,
            )
        try:
            mech_cfg = DPMechanismConfig(
                dp_enabled=True,
                mechanism=mechanism,
                accountant=accountant,
                privacy_adjacency=adjacency,
                target_epsilon=target_epsilon,
                delta=delta,
                num_trees=num_trees,
                max_authorized_attempts=max_attempts,
                clip_grad=clip_grad,
                clip_hess=clip_hess,
                grad_rdp_share=grad_rdp_share,
                rng_mode=rng_mode,
                reproducible_research_seed=int(repro_seed) if repro_seed is not None else None,
            )
            cal = mech_cfg.calibrate()
        except Exception as exc:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Invalid DP calibration contract: {exc}") from exc

        sigma_grad = float(cal["sigma_grad"])
        sigma_hess = float(cal["sigma_hess"])
        # Independently verify server broadcast noise scales match local calibration
        if "dp_sigma_grad" in srv_dp and not math.isclose(
            float(srv_dp["dp_sigma_grad"]), sigma_grad, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Broadcast dp_sigma_grad mismatches local calibration.")
        if "dp_sigma_hess" in srv_dp and not math.isclose(
            float(srv_dp["dp_sigma_hess"]), sigma_hess, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Broadcast dp_sigma_hess mismatches local calibration.")
        if "dp_m_eff" in srv_dp and not math.isclose(
            float(srv_dp["dp_m_eff"]), float(cal["m_eff"]), rel_tol=1e-9, abs_tol=1e-9
        ):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Broadcast dp_m_eff mismatches local calibration.")

        hess_floor = float(srv_dp.get("dp_hess_floor", DEFAULT_DP_HESS_FLOOR))
        l2_reg_dp = float(srv_dp.get("dp_l2_reg", DEFAULT_DP_L2_REG))
        base_eta_dp = float(srv_dp.get("dp_base_eta", DEFAULT_DP_BASE_ETA))
        max_leaf_dp = float(srv_dp.get("dp_max_abs_leaf_delta", DEFAULT_DP_MAX_ABS_LEAF_DELTA))
        protected_cohort_id = str(req_cohort)
        run_id = str(rt_cfg.get("run_id") or srv_dp.get("dp_run_id") or "dp_run_default")
        dataset_fp = data_store.get_dataset_fingerprint(client_id)

        contract_dict = {
            "mechanism": mechanism,
            "accountant": accountant,
            "privacy_adjacency": adjacency,
            "target_epsilon": target_epsilon,
            "delta": delta,
            "num_trees": num_trees,
            "clip_grad": clip_grad,
            "clip_hess": clip_hess,
            "grad_rdp_share": grad_rdp_share,
            "max_authorized_attempts": max_attempts,
            "rng_mode": rng_mode,
            "hess_floor": hess_floor,
            "l2_reg_dp": l2_reg_dp,
            "base_eta_dp": base_eta_dp,
            "max_abs_leaf_delta_dp": max_leaf_dp,
        }
        ledger = NPAClientPrivacyLedger(
            client_id=client_id,
            protected_cohort_id=protected_cohort_id,
            run_id=run_id,
            dataset_fingerprint=dataset_fp,
            campaign_ledger_dir=Path(campaign_ledger_dir),
            run_ledger_dir=Path(run_ledger_dir),
            contract=contract_dict,
            delta=delta,
            campaign_mode=campaign_mode,
            campaign_epsilon_add_remove_cap=rt_cfg.get("campaign_epsilon_add_remove_cap"),
            campaign_epsilon_replacement_cap=rt_cfg.get("campaign_epsilon_replacement_cap"),
            allow_cohort_lineage_continuation=bool(rt_cfg.get("allow_cohort_lineage_continuation", False)),
            lock_timeout_sec=float(rt_cfg.get("lock_timeout_sec", 5.0)),
            enforce_campaign_cap_immutability=rt_cfg.get("enforce_campaign_cap_immutability"),
            require_authenticated_policy=bool(prot_effective_post or gov_ctx is not None),
            protected_execution_context=gov_ctx,
        )

        allow_prot_dp = rt_cfg.get("allow_protected_pool_dp", data_store.allow_protected_pool_dp)
        trainer_cfg = NPALocalTrainerConfig(
            scale_pos_weight=float(bcast_cfg["scale_pos_weight"]),
            frozen_margins=True,
            accumulation_dtype="float64",
            contract_version=NPA_PAYLOAD_CONTRACT_VERSION,
            feature_contract_id=NPA_FEATURE_CONTRACT_ID,
            dp_enabled=True,
            privacy_adjacency=adjacency,
            max_grad_clip=clip_grad,
            max_hess_clip=clip_hess,
            dp_mechanism=mechanism,
            dp_accountant=accountant,
            dp_sigma_grad=sigma_grad,
            dp_sigma_hess=sigma_hess,
            dp_rng_mode=rng_mode,
            dp_reproducible_research_seed=int(repro_seed) if repro_seed is not None else None,
            protected_cohort_id=protected_cohort_id,
            allow_protected_pool_dp=allow_prot_dp,
            durable_ledger_bound=True,
            synthetic_mode=req_synth,
            is_protected_partition=is_protected_post,
            protected_execution_context=gov_ctx,
        )
        trainer = NPALocalLeafTrainer(trainer_cfg)

        stats_box: Dict[str, Any] = {}

        def _compute_noisy() -> Tuple[np.ndarray, np.ndarray]:
            st = trainer.compute_sufficient_statistics(
                model_or_booster=booster,
                X_client=X_local,
                y_client=y_local,
                client_id=client_id,
                round_id=round_id,
                attempt_id=attempt_id,
            )
            stats_box["stats"] = st
            return st.grad_sums, st.hess_sums

        crash_target = rt_cfg.get("simulate_crash_after_phase1_for")
        should_crash = bool(
            crash_target is not None and tuple(crash_target) == (client_id, round_id, attempt_id)
        )
        crash_layer_b_target = rt_cfg.get("simulate_crash_before_layer_b_for")
        should_crash_layer_b = bool(
            crash_layer_b_target is not None and tuple(crash_layer_b_target) == (client_id, round_id, attempt_id)
        )

        release_res = ledger.execute_durable_release(
            round_id=round_id,
            attempt_id=attempt_id,
            attempt_token=attempt_token,
            num_trees=num_trees,
            total_leaves=total_leaves,
            sigma_grad=sigma_grad,
            sigma_hess=sigma_hess,
            rho_add_remove=float(cal["rho_attempt_add_remove"]),
            rho_intra_replacement=float(cal["rho_attempt_intra_replacement"]),
            compute_noisy_fn=_compute_noisy,
            model_version=str(bcast_cfg["model_version"]),
            simulate_crash_after_phase1=should_crash,
            simulate_crash_before_layer_b=should_crash_layer_b,
        )

        if "stats" in stats_box:
            stats = stats_box["stats"]
        else:
            # Recovered cached noisy arrays from Layer B PENDING_RUN_SYNC crash without redrawing noise
            from npa_fl.common.leaf_interface import inspect_ensemble_topology, compute_booster_topology_fingerprint, compute_model_version
            from npa_fl.client.local_trainer import LocalLeafStatistics

            topo_info = inspect_ensemble_topology(booster)
            stats = LocalLeafStatistics(
                client_id=client_id,
                num_samples=None,
                num_trees=int(topo_info["num_trees"]),
                total_leaves=int(topo_info["total_leaves"]),
                leaf_counts=list(topo_info["leaf_counts"]),
                tree_offsets=list(topo_info["tree_offsets"]),
                scale_pos_weight=float(bcast_cfg["scale_pos_weight"]),
                frozen_margins_verified=True,
                weighted_log_loss_sum=None,
                weighted_log_loss_mean=None,
                raw_margin_summary=None,
                grad_sums=release_res["grad_sums"],
                hess_sums=release_res["hess_sums"],
                occupancy=None,
                empty_leaf_count=None,
                visit_count=None,
                topology_fingerprint=compute_booster_topology_fingerprint(booster),
                round_id=round_id,
                model_version=compute_model_version(booster),
                contract_version=NPA_PAYLOAD_CONTRACT_VERSION,
                feature_contract_id=NPA_FEATURE_CONTRACT_ID,
                accumulation_dtype="float64",
                dp_enabled=True,
                dp_metadata=trainer._build_dp_metadata(int(topo_info["num_trees"]), float(bcast_cfg["scale_pos_weight"])),
            )

        active_run_eps = (
            float(release_res["run_epsilon_add_remove"])
            if adjacency == "add_remove"
            else float(release_res["run_epsilon_intra_replacement"])
        )
        stats.dp_metadata.update(
            {
                "mechanism": mechanism,
                "privacy_adjacency": adjacency,
                "noise_multiplier": float(cal["m_eff"]),
                "grad_rdp_share": float(grad_rdp_share),
                "hess_floor": float(hess_floor),
                "l2_reg_dp": float(l2_reg_dp),
                "base_eta_dp": float(base_eta_dp),
                "max_abs_leaf_delta_dp": float(max_leaf_dp),
                "target_epsilon": float(target_epsilon),
                "target_delta": float(delta),
                "max_authorized_attempts": int(max_attempts),
                "attempts_spent": int(release_res["attempts_spent"]),
                "cumulative_epsilon_run_dp": float(active_run_eps),
                "release_tx_id": str(release_res["release_tx_id"]),
            }
        )

        reply_content = encode_client_train_reply_content(
            stats,
            include_occupancy=False,
            client_compute_sec=0.0,
            attempt_id=attempt_id,
            attempt_token=attempt_token,
            transport_privacy_mode="privacy_minimal",
        )

    if fault_injector is not None:
        injected = fault_injector(
            client_id, round_id, msg, context, reply_content
        )
        if injected is not None:
            return injected

    # Track per-client round & attempt history inside Flower's persistent node state.
    # Keyed by attempt rather than round_id alone so valid retries at an unaccepted
    # logical round are never blocked by prior failed attempts.
    from flwr.app import ConfigRecord

    round_log = list(context.state.config_records.get("completed_rounds", {}).get("rounds", []))
    round_log.append(round_id)
    context.state["completed_rounds"] = ConfigRecord({"rounds": round_log})

    attempt_log = list(context.state.config_records.get("completed_attempts", {}).get("attempts", []))
    attempt_log.append(f"{round_id}:{attempt_id}:{attempt_token}")
    context.state["completed_attempts"] = ConfigRecord({"attempts": attempt_log})

    return Message(content=reply_content, reply_to=msg)


def create_npa_client_app(
    data_store: Optional[BankLocalDatasetStore] = None,
    fault_injector: Optional[FaultInjectorFn] = None,
    dp_runtime_cfg: Optional[Dict[str, Any]] = None,
) -> ClientApp:
    """Builds an isolated Flower 1.39 ClientApp bound to the supplied BankLocalDatasetStore."""
    store = data_store or BankLocalDatasetStore()
    app = ClientApp()

    @app.train()
    def train(msg: Message, context: Context) -> Message:
        try:
            return handle_client_train_message(
                msg=msg,
                context=context,
                data_store=store,
                fault_injector=fault_injector,
                dp_runtime_cfg=dp_runtime_cfg,
            )
        except Exception as exc:
            is_dp_msg = False
            try:
                is_dp_msg = bool(msg.content.get("config", {}).get("dp_enabled", False)) or bool(dp_runtime_cfg)
            except Exception:
                is_dp_msg = bool(dp_runtime_cfg)
            reason = _sanitize_dp_error_reason(exc) if is_dp_msg else f"{type(exc).__name__}: {exc}"
            return Message(
                Error(
                    code=ErrorCode.CLIENT_APP_RAISED_EXCEPTION,
                    reason=reason,
                ),
                reply_to=msg,
            )

    return app
