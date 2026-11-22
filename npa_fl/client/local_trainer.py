"""
SAFARI — NPA Local Leaf Trainer (Non-Private Fixed-Topology Sufficient Statistics).

Computes exact frozen-margin first-order (g_i) and second-order (h_i) derivatives
under the class-weighted binary logistic objective and accumulates them into stacked
leaf coordinates matching the shared LightGBM reference ensemble topology.

Phase C2.2 Notice:
  - Non-private stage only (no DP clipping bounds or Gaussian noise added here).
  - Frozen incoming global margins z^(0) = f(x_i) evaluated strictly once per update step.
  - Fixed positive-class weight sourced from the public/reference pool (35701 / 3251),
    never recomputed from private client label counts.
"""

from dataclasses import dataclass, field
import hashlib
import math
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from npa_fl.client.dp_ledger import DPLedgerError, assert_active_protected_release_tx
from npa_fl.common.config import (
    CLIENT_DATA_OWNERSHIP_SPEC,
    DEFAULT_DP_ACCOUNTANT,
    DEFAULT_DP_MECHANISM,
    DEFAULT_DP_RNG_MODE,
    NPA_35_FEATURES,
    NPA_FEATURE_CONTRACT_ID,
    NPA_PAYLOAD_CONTRACT_VERSION,
    PRIVATE_POOL_COUNT,
    PROTECTED_NPA_COHORT_ID,
    REFERENCE_SCALE_POS_WEIGHT,
    SYNTHETIC_NPA_COHORT_ID,
    VALID_DP_PRIVACY_ADJACENCIES,
    VALID_DP_RNG_MODES,
    is_protected_data_location,
    normalize_dp_mechanism,
    normalize_dp_privacy_adjacency,
)
from npa_fl.common.feature_contract import validate_feature_matrix
from npa_fl.common.leaf_interface import (
    compute_booster_topology_fingerprint,
    compute_model_version,
    compute_stacked_leaf_occupancy,
    extract_booster,
    flatten_leaf_matrix,
    inspect_ensemble_topology,
    validate_leaf_statistics_contract,
)


@dataclass(frozen=True)
class NPALocalTrainerConfig:
    """
    Configuration contract for fixed-topology client-side sufficient-statistics extraction.
    """

    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT
    frozen_margins: bool = True
    accumulation_dtype: str = "float64"
    contract_version: str = NPA_PAYLOAD_CONTRACT_VERSION
    feature_contract_id: str = NPA_FEATURE_CONTRACT_ID
    # Phase C2.4 Mechanism A DP configuration fields (inactive when dp_enabled=False)
    dp_enabled: bool = False
    privacy_adjacency: Optional[str] = None
    max_grad_clip: Optional[float] = None
    max_hess_clip: Optional[float] = None
    dp_mechanism: Optional[str] = None
    dp_accountant: Optional[str] = None
    dp_sigma_grad: Optional[float] = None
    dp_sigma_hess: Optional[float] = None
    dp_rng_mode: str = DEFAULT_DP_RNG_MODE
    dp_reproducible_research_seed: Optional[int] = None
    # Provenance & protected-pool authorization fields (fail-closed defaults)
    protected_cohort_id: Optional[str] = None
    allow_nonprivate_on_protected_pool: Optional[bool] = None
    allow_protected_pool_dp: Optional[bool] = None
    durable_ledger_bound: bool = False
    synthetic_mode: Optional[bool] = None
    dataset_source_path: Optional[str] = None
    is_protected_partition: Optional[bool] = None
    protected_execution_context: Optional[Any] = None

    def __post_init__(self) -> None:
        if self.dp_mechanism is not None:
            object.__setattr__(self, "dp_mechanism", normalize_dp_mechanism(self.dp_mechanism))
        elif self.dp_enabled:
            object.__setattr__(self, "dp_mechanism", DEFAULT_DP_MECHANISM)
        if self.privacy_adjacency is not None:
            object.__setattr__(
                self, "privacy_adjacency", normalize_dp_privacy_adjacency(self.privacy_adjacency)
            )
        if self.dp_enabled and self.dp_accountant is None:
            object.__setattr__(self, "dp_accountant", DEFAULT_DP_ACCOUNTANT)

    def validate(self) -> None:
        if isinstance(self.scale_pos_weight, bool) or not isinstance(
            self.scale_pos_weight, (int, float, np.number)
        ):
            raise ValueError(
                f"scale_pos_weight must be a finite positive number, got {type(self.scale_pos_weight)}."
            )
        spw = float(self.scale_pos_weight)
        if not np.isfinite(spw) or spw <= 0.0:
            raise ValueError(f"scale_pos_weight must be finite and > 0, got {self.scale_pos_weight}.")
        if not self.frozen_margins:
            raise ValueError(
                "frozen_margins must be True: derivatives must be computed simultaneously "
                "from incoming global raw margins z^(0) without sequential tree updates."
            )
        if self.accumulation_dtype != "float64":
            raise ValueError(
                f"Only float64 accumulation is authorized for NPA verification, got '{self.accumulation_dtype}'."
            )
        if self.dp_rng_mode not in VALID_DP_RNG_MODES:
            raise ValueError(f"Unsupported dp_rng_mode {self.dp_rng_mode!r}; expected one of {VALID_DP_RNG_MODES}.")
        if self.dp_enabled:
            norm_mech = normalize_dp_mechanism(self.dp_mechanism)
            if norm_mech != DEFAULT_DP_MECHANISM:
                raise ValueError(
                    f"DP Mechanism A requires dp_mechanism={DEFAULT_DP_MECHANISM!r}, got {self.dp_mechanism!r}."
                )
            if self.dp_accountant not in (None, DEFAULT_DP_ACCOUNTANT):
                raise ValueError(
                    f"Unsupported dp_accountant {self.dp_accountant!r}; expected {DEFAULT_DP_ACCOUNTANT!r}."
                )
            norm_adj = normalize_dp_privacy_adjacency(self.privacy_adjacency) if self.privacy_adjacency else None
            if norm_adj not in VALID_DP_PRIVACY_ADJACENCIES:
                raise ValueError(
                    f"DP requires privacy_adjacency in {VALID_DP_PRIVACY_ADJACENCIES}, got {self.privacy_adjacency!r}."
                )
            for fname, val in (
                ("max_grad_clip", self.max_grad_clip),
                ("max_hess_clip", self.max_hess_clip),
                ("dp_sigma_grad", self.dp_sigma_grad),
                ("dp_sigma_hess", self.dp_sigma_hess),
            ):
                if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
                    raise ValueError(f"DP parameter {fname} must be a finite positive float, got {val!r}.")
                fv = float(val)
                if not math.isfinite(fv) or fv <= 0.0:
                    raise ValueError(f"DP parameter {fname} must be finite and > 0, got {val!r}.")
            if self.dp_rng_mode == "csprng_os" and self.dp_reproducible_research_seed is not None:
                raise ValueError(
                    "ERR_DP_CONTRACT_MISMATCH: dp_reproducible_research_seed is forbidden when dp_rng_mode='csprng_os'."
                )
            if self.dp_rng_mode == "reproducible_research_seed" and self.dp_reproducible_research_seed is None:
                raise ValueError(
                    "dp_reproducible_research_seed is required when dp_rng_mode='reproducible_research_seed'."
                )
        else:
            if self.privacy_adjacency is not None:
                norm_adj = normalize_dp_privacy_adjacency(self.privacy_adjacency)
                if norm_adj not in VALID_DP_PRIVACY_ADJACENCIES:
                    raise ValueError(f"Unsupported privacy_adjacency '{self.privacy_adjacency}'.")


@dataclass
class LocalLeafStatistics:
    """
    Structured, deterministic client sufficient-statistics bundle adhering to the NPA leaf contract.
    Deliberately excludes borrower IDs (SK_ID_CURR), raw features, and sample-level targets.
    """

    client_id: str
    num_samples: Optional[int]
    num_trees: int
    total_leaves: int
    leaf_counts: List[int]
    tree_offsets: List[int]
    scale_pos_weight: float
    frozen_margins_verified: bool
    weighted_log_loss_sum: Optional[float]
    weighted_log_loss_mean: Optional[float]
    raw_margin_summary: Optional[Dict[str, float]]
    grad_sums: np.ndarray
    hess_sums: np.ndarray
    occupancy: Optional[np.ndarray]
    empty_leaf_count: Optional[int]
    visit_count: Optional[int]
    topology_fingerprint: str
    round_id: int = 0
    model_version: str = ""
    contract_version: str = NPA_PAYLOAD_CONTRACT_VERSION
    feature_contract_id: str = NPA_FEATURE_CONTRACT_ID
    accumulation_dtype: str = "float64"
    dp_enabled: bool = False
    dp_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_payload_dict(self, include_occupancy: bool = True) -> Dict[str, Any]:
        """
        Exports only safe aggregate statistics and versioning/identity metadata for transport/logging.
        Zero individual borrower identifiers or raw attributes are permitted.
        When dp_enabled=True, private counts/occupancy/loss summaries are strictly omitted.
        """
        payload: Dict[str, Any] = {
            "client_id": str(self.client_id),
            "contract_version": str(self.contract_version),
            "round_id": int(self.round_id),
            "model_version": str(self.model_version),
            "topology_fingerprint": str(self.topology_fingerprint),
            "feature_contract_id": str(self.feature_contract_id),
            "expected_leaf_length": int(self.total_leaves),
            "accumulation_dtype": str(self.accumulation_dtype),
            "num_trees": int(self.num_trees),
            "total_leaves": int(self.total_leaves),
            "leaf_counts": list(self.leaf_counts),
            "tree_offsets": list(self.tree_offsets),
            "scale_pos_weight": float(self.scale_pos_weight),
            "frozen_margins_verified": bool(self.frozen_margins_verified),
            "dp_enabled": bool(self.dp_enabled),
            "grad_sums": self.grad_sums.astype(np.float64, copy=True),
            "hess_sums": self.hess_sums.astype(np.float64, copy=True),
            "dp_metadata": dict(self.dp_metadata),
        }
        if include_occupancy and not self.dp_enabled and self.occupancy is not None:
            payload["num_samples"] = int(self.num_samples) if self.num_samples is not None else 0
            payload["visit_count"] = int(self.visit_count) if self.visit_count is not None else 0
            payload["empty_leaf_count"] = int(self.empty_leaf_count) if self.empty_leaf_count is not None else 0
            payload["occupancy"] = self.occupancy.astype(np.int64, copy=True)
        return payload


def box_muller_from_uint64_pairs(raw_pairs: np.ndarray, scale: float) -> np.ndarray:
    """
    Converts (L, 2) uint64 words into N(0, scale^2) float64 variates via frozen Box-Muller:
        u1 = ((raw[:, 0] >> 11) + 1.0) * 2^-53   in [2^-53, 1.0]
        u2 = (raw[:, 1] >> 11) * 2^-53           in [0, 1 - 2^-53]
        z  = sqrt(-2 * ln(u1)) * cos(2 * pi * u2)

    Endpoint contract (C2.4B-0 Check 4):
        When (raw[:, 0] >> 11) == 2^53 - 1, U1 equals 1.0 exactly, yielding
        sqrt(-2 * ln(1.0)) == 0.0 -> Z == 0.0 (probability 2^-53 per coordinate),
        with zero log(0) or NaN/Inf risk. When (raw[:, 0] >> 11) == 0, U1 == 2^-53
        bounds |Z| <= sqrt(106 * ln(2)) ~= 8.571674.
    """
    arr = np.asarray(raw_pairs, dtype=np.uint64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise RuntimeError(f"ERR_DP_CSPRNG_FAILURE: expected shape (L, 2) uint64 pairs, got {arr.shape}.")
    if arr.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    sigma = float(scale)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"Noise scale must be finite and > 0, got {scale!r}.")

    u1 = ((arr[:, 0] >> np.uint64(11)).astype(np.float64) + 1.0) * (2.0 ** -53)
    u2 = (arr[:, 1] >> np.uint64(11)).astype(np.float64) * (2.0 ** -53)
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    noise = (sigma * z).astype(np.float64, copy=False)
    if not np.all(np.isfinite(noise)):
        raise RuntimeError("ERR_DP_CSPRNG_FAILURE: non-finite Gaussian variates produced.")
    return noise


def sample_dp_gaussian_vector(
    length: int,
    scale: float,
    *,
    rng_mode: str = DEFAULT_DP_RNG_MODE,
    role: str = "grad",
    reproducible_research_seed: Optional[int] = None,
    round_id: int = 0,
    attempt_id: int = 1,
    client_id: str = "client",
) -> np.ndarray:
    """
    Draws an independent length-L N(0, scale^2) vector for Mechanism A.

    In default 'csprng_os' mode, reads 16 * length bytes directly from os.urandom
    (caller issues separate invocations for gradients vs Hessians).
    In 'reproducible_research_seed' test mode, uses independent SHA-256 derived
    PCG64 generators strictly separated by role ('grad' vs 'hess').
    """
    n_len = int(length)
    if n_len < 0:
        raise ValueError(f"length must be >= 0, got {length!r}.")
    sigma = float(scale)
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}.")
    if rng_mode == "csprng_os":
        if reproducible_research_seed is not None:
            raise ValueError("ERR_DP_CONTRACT_MISMATCH: seed must be None in csprng_os mode.")
        if n_len == 0:
            return np.zeros(0, dtype=np.float64)
        byte_len = 16 * n_len
        raw_bytes = os.urandom(byte_len)
        if len(raw_bytes) != byte_len:
            raise RuntimeError(f"ERR_DP_CSPRNG_FAILURE: expected {byte_len} bytes, got {len(raw_bytes)}.")
        raw_pairs = np.frombuffer(raw_bytes, dtype=np.uint64).reshape(n_len, 2)
        return box_muller_from_uint64_pairs(raw_pairs, sigma)

    if rng_mode == "reproducible_research_seed":
        if reproducible_research_seed is None:
            raise ValueError("reproducible_research_seed is required in reproducible_research_seed mode.")
        if n_len == 0:
            return np.zeros(0, dtype=np.float64)
        tag = f"{int(reproducible_research_seed)}|{role}|{client_id}|{int(round_id)}|{int(attempt_id)}".encode("utf-8")
        seed_words = np.frombuffer(hashlib.sha256(tag).digest(), dtype=np.uint32)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed_words)))
        noise = (sigma * rng.standard_normal(size=n_len)).astype(np.float64, copy=False)
        if not np.all(np.isfinite(noise)):
            raise RuntimeError("ERR_DP_CSPRNG_FAILURE: seeded Gaussian draw produced non-finite values.")
        return noise

    raise ValueError(f"Unsupported rng_mode {rng_mode!r}.")


def stable_sigmoid(margins: np.ndarray) -> np.ndarray:
    """
    Overflow-free logistic sigmoid sigma(z) = 1 / (1 + exp(-z)) evaluated in float64
    without clipping distortion across arbitrarily large finite margins.
    """
    z = np.asarray(margins, dtype=np.float64)
    if not np.all(np.isfinite(z)):
        raise ValueError("Input margins contain NaN or infinite values.")

    probs = np.empty_like(z, dtype=np.float64)
    pos_mask = z >= 0.0
    if np.any(pos_mask):
        probs[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))
    if np.any(~pos_mask):
        exp_z = np.exp(z[~pos_mask])
        probs[~pos_mask] = exp_z / (1.0 + exp_z)
    return probs


def weighted_logistic_loss(
    margins: np.ndarray,
    y: np.ndarray,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
) -> np.ndarray:
    """
    Computes exact per-record class-weighted binary logistic loss:
        w_i * [max(z_i, 0) - y_i * z_i + log1p(exp(-|z_i|))]
    Numerically stable across all finite margins z_i in (-inf, +inf).
    """
    z = np.asarray(margins, dtype=np.float64)
    targets = validate_binary_targets(y, expected_len=len(z))
    spw = _validate_positive_weight(scale_pos_weight)

    weights = np.where(targets == 1.0, spw, 1.0)
    per_record_bce = np.maximum(z, 0.0) - (targets * z) + np.log1p(np.exp(-np.abs(z)))
    return weights * per_record_bce


def compute_weighted_logistic_derivatives(
    margins: np.ndarray,
    y: np.ndarray,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes per-record probability, gradient, and Hessian from frozen raw margins:
        p_i = sigmoid(z_i)
        g_i = w_i * (p_i - y_i)
        h_i = w_i * p_i * (1 - p_i)
    where w_i = scale_pos_weight for y_i == 1 and w_i = 1.0 for y_i == 0.
    """
    z = np.asarray(margins, dtype=np.float64)
    targets = validate_binary_targets(y, expected_len=len(z))
    spw = _validate_positive_weight(scale_pos_weight)

    probs = stable_sigmoid(z)
    weights = np.where(targets == 1.0, spw, 1.0)
    grads = weights * (probs - targets)
    hess = weights * probs * (1.0 - probs)
    return probs, grads, hess


def _validate_positive_weight(scale_pos_weight: float) -> float:
    if isinstance(scale_pos_weight, bool) or not isinstance(
        scale_pos_weight, (int, float, np.number)
    ):
        raise ValueError(f"scale_pos_weight must be numeric, got {type(scale_pos_weight)}.")
    spw = float(scale_pos_weight)
    if not np.isfinite(spw) or spw <= 0.0:
        raise ValueError(f"scale_pos_weight must be finite and > 0, got {scale_pos_weight}.")
    return spw


def validate_binary_targets(y: Any, expected_len: int) -> np.ndarray:
    """Validates a 1D binary target array {0, 1} of expected length with finite entries."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"Target vector y must be 1D, got shape {arr.shape}.")
    if len(arr) != expected_len:
        raise ValueError(f"Target length {len(arr)} does not match feature row count {expected_len}.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Target vector y must be numeric binary {{0, 1}}, got dtype {arr.dtype}.")

    y_f = arr.astype(np.float64, copy=False)
    if len(y_f) > 0:
        if not np.all(np.isfinite(y_f)):
            raise ValueError("Target vector y contains NaN or infinite values.")
        if not np.all((y_f == 0.0) | (y_f == 1.0)):
            bad_vals = np.unique(y_f[(y_f != 0.0) & (y_f != 1.0)])[:5]
            raise ValueError(f"Target vector y must contain strictly binary {{0, 1}} labels, found {bad_vals}.")
    return y_f


def compute_topology_fingerprint(model_or_booster: Any) -> str:
    """
    Computes a deterministic SHA-256 fingerprint of the complete immutable LightGBM
    ensemble tree structure (tree counts, leaf counts, feature ordering, split features,
    thresholds, decision types, child pointers, categorical boundaries, and shrinkage).

    Accepts a LightGBM Booster, sklearn LightGBM wrapper, or serialized model string.
    """
    if isinstance(model_or_booster, dict):
        raise TypeError(
            "compute_topology_fingerprint() no longer accepts dimension-only topology dicts; "
            "pass a LightGBM Booster, sklearn wrapper, or model string so full split topology is hashed."
        )
    return compute_booster_topology_fingerprint(model_or_booster)


def _validate_round_id(round_id: int) -> int:
    if isinstance(round_id, bool) or not isinstance(round_id, (int, np.integer)):
        raise ValueError(f"round_id must be a non-negative integer, got {type(round_id)}.")
    rid = int(round_id)
    if rid < 0:
        raise ValueError(f"round_id must be >= 0, got {round_id}.")
    return rid


class NPALocalLeafTrainer:
    """
    Stateless client-side trainer for fixed-topology NPA GBDT leaf statistics extraction.
    """

    def __init__(self, config: Optional[NPALocalTrainerConfig] = None):
        self.config = config or NPALocalTrainerConfig()
        self.config.validate()

    def _build_dp_metadata(self, num_trees: int, spw: float) -> Dict[str, Any]:
        norm_adj = (
            normalize_dp_privacy_adjacency(self.config.privacy_adjacency)
            if self.config.privacy_adjacency is not None
            else None
        )
        if not self.config.dp_enabled:
            meta: Dict[str, Any] = {
                "dp_enabled": False,
                "privacy_adjacency": norm_adj,
                "num_trees": int(num_trees),
                "scale_pos_weight": float(spw),
                "frozen_margins": True,
            }
            if self.config.max_grad_clip is not None:
                meta["max_grad_clip"] = float(self.config.max_grad_clip)
            if self.config.max_hess_clip is not None:
                meta["max_hess_clip"] = float(self.config.max_hess_clip)
            return meta
        return {
            "dp_enabled": True,
            "privacy_adjacency": str(norm_adj),
            "mechanism": str(normalize_dp_mechanism(self.config.dp_mechanism)),
            "accountant": str(self.config.dp_accountant or DEFAULT_DP_ACCOUNTANT),
            "dp_rng_mode": str(self.config.dp_rng_mode),
            "num_trees": int(num_trees),
            "scale_pos_weight": float(spw),
            "frozen_margins": True,
            "max_grad_clip": float(self.config.max_grad_clip),
            "max_hess_clip": float(self.config.max_hess_clip),
            "sigma_grad": float(self.config.dp_sigma_grad),
            "sigma_hess": float(self.config.dp_sigma_hess),
        }

    def _assert_protected_data_authorized(
        self,
        *,
        X_client: pd.DataFrame,
        y_vec: np.ndarray,
        client_id: str,
        round_id: int,
        attempt_id: int,
        protected_cohort_id: Optional[str],
        allow_nonprivate_on_protected_pool: Optional[bool],
        allow_protected_pool_dp: Optional[bool],
        durable_ledger_bound: Optional[bool],
        synthetic_mode: Optional[bool],
        dataset_source_path: Optional[str],
        is_protected_partition: Optional[bool],
        protected_execution_context: Optional[Any],
    ) -> Optional[Any]:
        eff_cohort = protected_cohort_id if protected_cohort_id is not None else self.config.protected_cohort_id
        _ = allow_nonprivate_on_protected_pool  # Never permits non-private extraction on protected data.
        eff_allow_dp = (
            allow_protected_pool_dp if allow_protected_pool_dp is not None else self.config.allow_protected_pool_dp
        )
        eff_durable = (
            bool(durable_ledger_bound)
            if durable_ledger_bound is not None
            else bool(self.config.durable_ledger_bound)
        )
        eff_synth = synthetic_mode if synthetic_mode is not None else self.config.synthetic_mode
        eff_ctx = (
            protected_execution_context
            if protected_execution_context is not None
            else self.config.protected_execution_context
        )
        eff_source_path = (
            dataset_source_path if dataset_source_path is not None else self.config.dataset_source_path
        )
        attrs = getattr(X_client, "attrs", None) or {}
        if eff_source_path is None and isinstance(attrs, dict):
            eff_source_path = attrs.get("source_path") or attrs.get("dataset_path")

        attrs_cohort = attrs.get("protected_cohort_id") or attrs.get("cohort_id") if isinstance(attrs, dict) else None
        attrs_tier = str(attrs.get("dataset_tier", "")).lower() if isinstance(attrs, dict) else ""
        attrs_protected = (
            (isinstance(attrs, dict) and bool(attrs.get("is_protected_partition")))
            or attrs_cohort == PROTECTED_NPA_COHORT_ID
            or "protected" in attrs_tier
            or (eff_source_path is not None and is_protected_data_location(eff_source_path))
        )

        n_rows = int(len(X_client))
        n_pos = int(np.sum(y_vec == 1)) if len(y_vec) else 0
        spec_match = any(
            (n_rows, n_pos) == (int(s["n_samples"]), int(s["n_positives"]))
            for s in CLIENT_DATA_OWNERSHIP_SPEC.values()
        ) or (n_rows == PRIVATE_POOL_COUNT)

        detected_protected = (
            bool(is_protected_partition)
            or bool(self.config.is_protected_partition)
            or attrs_protected
            or spec_match
        )
        declared_protected = (eff_cohort == PROTECTED_NPA_COHORT_ID)

        # Reject forged/disguised cohort identifiers or synthetic_mode on protected data.
        if detected_protected:
            if eff_synth is True or (eff_cohort is not None and eff_cohort != PROTECTED_NPA_COHORT_ID):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    "Protected NPA partition cannot be marked synthetic or run under a forged cohort identifier.",
                )
        elif eff_cohort not in (None, PROTECTED_NPA_COHORT_ID, SYNTHETIC_NPA_COHORT_ID):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Unrecognized protected_cohort_id {eff_cohort!r}.",
            )

        if not (detected_protected or declared_protected or eff_ctx is not None):
            return None

        if not self.config.dp_enabled:
            raise DPLedgerError(
                "ERR_DP_NON_PRIVATE_FORBIDDEN",
                "Non-private gradient/Hessian extraction on protected NPA data is unconditionally forbidden.",
            )

        if self.config.dp_rng_mode != "csprng_os":
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Protected NPA DP execution requires dp_rng_mode='csprng_os'.",
            )
        if not eff_durable or ((detected_protected or declared_protected) and eff_allow_dp is False):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Protected NPA DP execution requires binding to a durable client privacy ledger.",
            )

        from npa_fl.common.governance import verify_protected_execution_context

        verified_ctx = verify_protected_execution_context(
            eff_ctx,
            expected_client_id=client_id,
            expected_round_id=round_id,
            expected_attempt_id=attempt_id,
            expected_dp_adjacency=self.config.privacy_adjacency,
            expected_data_path=eff_source_path,
            expected_ledger_cohort_id=(PROTECTED_NPA_COHORT_ID if detected_protected else eff_cohort),
            require_ledgers_ready=True,
            verify_registry=True,
        )
        # Ensure protected DP computation cannot execute outside an active Layer B execute_durable_release() commit
        tx_cohort = str(eff_cohort or verified_ctx.ledger_cohort_id)
        assert_active_protected_release_tx(
            protected_cohort_id=tx_cohort,
            client_id=client_id,
            round_id=round_id,
            attempt_id=attempt_id,
            protected_execution_context=verified_ctx,
        )
        return verified_ctx

    def compute_sufficient_statistics(
        self,
        model_or_booster: Any,
        X_client: pd.DataFrame,
        y_client: Any,
        scale_pos_weight: Optional[float] = None,
        topology: Optional[Dict[str, Any]] = None,
        client_id: str = "client",
        round_id: int = 0,
        attempt_id: int = 1,
        protected_cohort_id: Optional[str] = None,
        allow_nonprivate_on_protected_pool: Optional[bool] = None,
        allow_protected_pool_dp: Optional[bool] = None,
        durable_ledger_bound: Optional[bool] = None,
        synthetic_mode: Optional[bool] = None,
        dataset_source_path: Optional[str] = None,
        is_protected_partition: Optional[bool] = None,
        protected_execution_context: Optional[Any] = None,
    ) -> LocalLeafStatistics:
        """
        Computes exact frozen-margin gradient sums, Hessian sums, and occupancy counts
        for all leaves L across all T trees of the incoming global LightGBM model.
        Creates an immutable local model snapshot before computing model_version,
        topology_fingerprint, margins, and leaf assignments.
        """
        import lightgbm as lgb

        rid = _validate_round_id(round_id)
        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError(f"client_id must be a non-empty string, got {client_id!r}.")

        spw = (
            _validate_positive_weight(scale_pos_weight)
            if scale_pos_weight is not None
            else float(self.config.scale_pos_weight)
        )

        # 1. Validate client 35-feature schema and binary targets
        if not isinstance(X_client, pd.DataFrame):
            raise TypeError(f"X_client must be a pandas DataFrame, got {type(X_client)}.")
        missing_cols = [c for c in NPA_35_FEATURES if c not in X_client.columns]
        if missing_cols:
            raise ValueError(f"Feature contract validation failed for {client_id}: Missing features {missing_cols}")
        valid_X, x_errors = validate_feature_matrix(X_client, strict_order=True, allow_extra_columns=False)
        if not valid_X:
            raise ValueError(f"Feature contract validation failed for {client_id}: {x_errors}")
        y_vec = validate_binary_targets(y_client, expected_len=len(X_client))
        verified_gov_ctx = self._assert_protected_data_authorized(
            X_client=X_client,
            y_vec=y_vec,
            client_id=client_id,
            round_id=rid,
            attempt_id=int(attempt_id),
            protected_cohort_id=protected_cohort_id,
            allow_nonprivate_on_protected_pool=allow_nonprivate_on_protected_pool,
            allow_protected_pool_dp=allow_protected_pool_dp,
            durable_ledger_bound=durable_ledger_bound,
            synthetic_mode=synthetic_mode,
            dataset_source_path=dataset_source_path,
            is_protected_partition=is_protected_partition,
            protected_execution_context=protected_execution_context,
        )

        # 2. Extract immutable Booster snapshot and verify topology, model_version & feature order
        incoming_booster = extract_booster(model_or_booster)
        booster = lgb.Booster(model_str=incoming_booster.model_to_string())
        booster_features = booster.feature_name()
        if booster_features and booster_features != NPA_35_FEATURES:
            raise ValueError(
                f"Booster feature_name() mismatch against NPA_35_FEATURES: {booster_features[:5]}..."
            )

        inferred_topo = inspect_ensemble_topology(booster)
        if topology is not None:
            for key in ("num_trees", "total_leaves", "leaf_counts", "tree_offsets"):
                if topology.get(key) != inferred_topo.get(key):
                    raise ValueError(
                        f"Provided topology metadata mismatch on '{key}': "
                        f"expected {inferred_topo.get(key)}, got {topology.get(key)}."
                    )
        topo = inferred_topo

        num_trees = int(topo["num_trees"])
        if verified_gov_ctx is not None and num_trees != 50:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Protected execution forbids num_trees={num_trees}; expected 50.")
        total_leaves = int(topo["total_leaves"])
        leaf_counts: List[int] = [int(c) for c in topo["leaf_counts"]]
        tree_offsets: List[int] = [int(o) for o in topo["tree_offsets"]]
        topo_fp = compute_booster_topology_fingerprint(booster)
        model_ver = compute_model_version(booster)

        n_samples = len(X_client)
        dp_active = bool(self.config.dp_enabled)
        if n_samples == 0:
            zeros_f = np.zeros(total_leaves, dtype=np.float64)
            if dp_active:
                pre_ok, _pre_errs = validate_leaf_statistics_contract(
                    None, zeros_f, zeros_f, total_leaves=total_leaves, validation_mode="exact"
                )
                if not pre_ok:
                    raise RuntimeError(
                        f"ERR_DP_CONTRACT_MISMATCH: Pre-noise empty-shard DP statistics failed exact contract "
                        f"(issues={len(_pre_errs)})."
                    )
                # Empty shard under Mechanism A MUST still inject independent Gaussian noise
                # to preserve indistinguishable zero-record vs non-empty transcript support.
                g_noise = sample_dp_gaussian_vector(
                    total_leaves,
                    float(self.config.dp_sigma_grad),
                    rng_mode=self.config.dp_rng_mode,
                    role="grad",
                    reproducible_research_seed=self.config.dp_reproducible_research_seed,
                    round_id=rid,
                    attempt_id=int(attempt_id),
                    client_id=client_id,
                )
                h_noise = sample_dp_gaussian_vector(
                    total_leaves,
                    float(self.config.dp_sigma_hess),
                    rng_mode=self.config.dp_rng_mode,
                    role="hess",
                    reproducible_research_seed=self.config.dp_reproducible_research_seed,
                    round_id=rid,
                    attempt_id=int(attempt_id),
                    client_id=client_id,
                )
                noisy_g = zeros_f + g_noise
                noisy_h = zeros_f + h_noise
                ok, errs = validate_leaf_statistics_contract(
                    None, noisy_g, noisy_h, total_leaves=total_leaves, validation_mode="dp_noisy"
                )
                if not ok:
                    raise RuntimeError(
                        f"ERR_DP_CONTRACT_MISMATCH: Empty dataset DP statistics failed contract (issues={len(errs)})."
                    )
                return LocalLeafStatistics(
                    client_id=client_id,
                    num_samples=None,
                    num_trees=num_trees,
                    total_leaves=total_leaves,
                    leaf_counts=leaf_counts,
                    tree_offsets=tree_offsets,
                    scale_pos_weight=spw,
                    frozen_margins_verified=True,
                    weighted_log_loss_sum=None,
                    weighted_log_loss_mean=None,
                    raw_margin_summary=None,
                    grad_sums=noisy_g,
                    hess_sums=noisy_h,
                    occupancy=None,
                    empty_leaf_count=None,
                    visit_count=None,
                    topology_fingerprint=topo_fp,
                    round_id=rid,
                    model_version=model_ver,
                    contract_version=self.config.contract_version,
                    feature_contract_id=self.config.feature_contract_id,
                    accumulation_dtype=self.config.accumulation_dtype,
                    dp_enabled=True,
                    dp_metadata=self._build_dp_metadata(num_trees, spw),
                )

            zeros_occ, _ = compute_stacked_leaf_occupancy(booster, X_client)
            ok, errs = validate_leaf_statistics_contract(
                zeros_occ, zeros_f, zeros_f, total_leaves=total_leaves, validation_mode="exact"
            )
            if not ok:
                raise RuntimeError(f"Empty dataset statistics failed contract: {errs}")
            return LocalLeafStatistics(
                client_id=client_id,
                num_samples=0,
                num_trees=num_trees,
                total_leaves=total_leaves,
                leaf_counts=leaf_counts,
                tree_offsets=tree_offsets,
                scale_pos_weight=spw,
                frozen_margins_verified=True,
                weighted_log_loss_sum=0.0,
                weighted_log_loss_mean=0.0,
                raw_margin_summary={"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0},
                grad_sums=zeros_f,
                hess_sums=zeros_f.copy(),
                occupancy=zeros_occ,
                empty_leaf_count=total_leaves,
                visit_count=0,
                topology_fingerprint=topo_fp,
                round_id=rid,
                model_version=model_ver,
                contract_version=self.config.contract_version,
                feature_contract_id=self.config.feature_contract_id,
                accumulation_dtype=self.config.accumulation_dtype,
                dp_enabled=False,
                dp_metadata=self._build_dp_metadata(num_trees, spw),
            )

        # 3. Evaluate FROZEN global prediction margins ONCE for all trees
        raw_margins = np.asarray(booster.predict(X_client, raw_score=True), dtype=np.float64)
        if raw_margins.ndim != 1 or len(raw_margins) != n_samples:
            raise RuntimeError(
                f"Unexpected raw_score shape {raw_margins.shape}; expected ({n_samples},)."
            )
        if not np.all(np.isfinite(raw_margins)):
            raise RuntimeError("Non-finite raw margins encountered from Booster.predict(raw_score=True).")

        # 4. Compute exact weighted binary logistic derivatives from frozen margins
        _, grads, hess = compute_weighted_logistic_derivatives(
            margins=raw_margins,
            y=y_vec,
            scale_pos_weight=spw,
        )
        if grads.shape != (n_samples,) or hess.shape != (n_samples,):
            raise RuntimeError(
                f"Unexpected derivative shapes: grads={grads.shape}, hess={hess.shape}; expected ({n_samples},)."
            )

        if dp_active:
            # Mechanism A step 1: sample-level coordinate clipping PRIOR to bincount sum
            c_g = float(self.config.max_grad_clip)
            c_h = float(self.config.max_hess_clip)
            grads = np.clip(grads, -c_g, c_g)
            hess = np.clip(hess, 0.0, c_h)
        else:
            losses = weighted_logistic_loss(
                margins=raw_margins,
                y=y_vec,
                scale_pos_weight=spw,
            )
            total_weight = float(np.sum(np.where(y_vec == 1.0, spw, 1.0)))
            loss_sum = float(np.sum(losses, dtype=np.float64))
            weighted_loss_mean = float(loss_sum / total_weight) if total_weight > 0.0 else 0.0

        # 5. Obtain leaf assignments across all trees and convert to flattened [0, L) indices
        leaf_matrix = np.asarray(booster.predict(X_client, pred_leaf=True), dtype=np.int64)
        if leaf_matrix.ndim == 1:
            leaf_matrix = leaf_matrix[:, None]
        if leaf_matrix.shape != (n_samples, num_trees):
            raise RuntimeError(
                f"Unexpected leaf_matrix shape {leaf_matrix.shape}; expected ({n_samples}, {num_trees})."
            )
        flat_leaf_matrix = flatten_leaf_matrix(leaf_matrix, topo)

        if dp_active:
            if flat_leaf_matrix.shape != (n_samples, num_trees):
                raise RuntimeError(
                    "ERR_DP_CONTRACT_MISMATCH: Flattened leaf alignment matrix shape mismatch prior to DP noise."
                )
            grad_slices = []
            hess_slices = []
            for t_idx, n_l in enumerate(leaf_counts):
                col_t = leaf_matrix[:, t_idx]
                if np.any(col_t < 0) or np.any(col_t >= n_l):
                    raise RuntimeError(
                        f"ERR_DP_CONTRACT_MISMATCH: Out-of-bounds leaf index in tree {t_idx} prior to DP noise."
                    )
                grad_slices.append(np.bincount(col_t, weights=grads, minlength=n_l).astype(np.float64))
                hess_slices.append(np.bincount(col_t, weights=hess, minlength=n_l).astype(np.float64))
            clipped_grad_sums = np.concatenate(grad_slices, axis=0).astype(np.float64, copy=False)
            clipped_hess_sums = np.concatenate(hess_slices, axis=0).astype(np.float64, copy=False)

            if clipped_grad_sums.shape != (total_leaves,) or clipped_hess_sums.shape != (total_leaves,):
                raise RuntimeError(
                    "ERR_DP_CONTRACT_MISMATCH: Pre-noise clipped leaf vector length mismatch."
                )
            # F-C24B1-07: Validate exact finite/non-negative-Hessian contract on clipped sums BEFORE noise injection.
            pre_valid, pre_errs = validate_leaf_statistics_contract(
                occupancy=None,
                grad_sums=clipped_grad_sums,
                hess_sums=clipped_hess_sums,
                total_leaves=total_leaves,
                validation_mode="exact",
            )
            if not pre_valid:
                raise RuntimeError(
                    f"ERR_DP_CONTRACT_MISMATCH: Pre-noise clipped DP leaf statistics failed exact contract "
                    f"for {client_id} (issues={len(pre_errs)})."
                )

            # Mechanism A step 2: two separate independent Gaussian draws over G and H
            g_noise = sample_dp_gaussian_vector(
                total_leaves,
                float(self.config.dp_sigma_grad),
                rng_mode=self.config.dp_rng_mode,
                role="grad",
                reproducible_research_seed=self.config.dp_reproducible_research_seed,
                round_id=rid,
                attempt_id=int(attempt_id),
                client_id=client_id,
            )
            h_noise = sample_dp_gaussian_vector(
                total_leaves,
                float(self.config.dp_sigma_hess),
                rng_mode=self.config.dp_rng_mode,
                role="hess",
                reproducible_research_seed=self.config.dp_reproducible_research_seed,
                round_id=rid,
                attempt_id=int(attempt_id),
                client_id=client_id,
            )
            grad_sums = (clipped_grad_sums + g_noise).astype(np.float64, copy=False)
            hess_sums = (clipped_hess_sums + h_noise).astype(np.float64, copy=False)

            is_valid, errs = validate_leaf_statistics_contract(
                occupancy=None,
                grad_sums=grad_sums,
                hess_sums=hess_sums,
                total_leaves=total_leaves,
                validation_mode="dp_noisy",
            )
            if not is_valid:
                raise RuntimeError(
                    f"ERR_DP_CONTRACT_MISMATCH: Local DP leaf statistics contract violation for {client_id} "
                    f"(issues={len(errs)})."
                )

            return LocalLeafStatistics(
                client_id=client_id,
                num_samples=None,
                num_trees=num_trees,
                total_leaves=total_leaves,
                leaf_counts=leaf_counts,
                tree_offsets=tree_offsets,
                scale_pos_weight=spw,
                frozen_margins_verified=True,
                weighted_log_loss_sum=None,
                weighted_log_loss_mean=None,
                raw_margin_summary=None,
                grad_sums=grad_sums,
                hess_sums=hess_sums,
                occupancy=None,
                empty_leaf_count=None,
                visit_count=None,
                topology_fingerprint=topo_fp,
                round_id=rid,
                model_version=model_ver,
                contract_version=self.config.contract_version,
                feature_contract_id=self.config.feature_contract_id,
                accumulation_dtype=self.config.accumulation_dtype,
                dp_enabled=True,
                dp_metadata=self._build_dp_metadata(num_trees, spw),
            )

        # Cross-verify occupancy against authoritative leaf_interface helper (exact non-private path)
        ref_occupancy, _ = compute_stacked_leaf_occupancy(booster, X_client)

        # Use tree-by-tree bincount without materializing redundant broadcast buffers
        grad_slices: List[np.ndarray] = []
        hess_slices: List[np.ndarray] = []
        occ_slices: List[np.ndarray] = []
        for t_idx, n_l in enumerate(leaf_counts):
            col_t = leaf_matrix[:, t_idx]
            grad_slices.append(np.bincount(col_t, weights=grads, minlength=n_l).astype(np.float64))
            hess_slices.append(np.bincount(col_t, weights=hess, minlength=n_l).astype(np.float64))
            occ_slices.append(np.bincount(col_t, minlength=n_l).astype(np.int64))

        grad_sums = np.concatenate(grad_slices, axis=0).astype(np.float64, copy=False)
        hess_sums = np.concatenate(hess_slices, axis=0).astype(np.float64, copy=False)
        occupancy = np.concatenate(occ_slices, axis=0).astype(np.int64, copy=False)

        # Explicitly verify flat index equivalence & reference occupancy match
        if not np.array_equal(occupancy, ref_occupancy):
            raise RuntimeError("Occupancy mismatch between local trainer and compute_stacked_leaf_occupancy().")
        if flat_leaf_matrix.shape != (n_samples, num_trees):
            raise RuntimeError("Unexpected flattened leaf matrix shape.")
        flat_occ = np.bincount(flat_leaf_matrix.ravel(), minlength=total_leaves).astype(np.int64)
        if not np.array_equal(occupancy, flat_occ):
            raise RuntimeError("Flattened global leaf indexing mismatch detected.")

        # 6. Validate strict zero-occupancy and non-negative Hessian invariants
        is_valid, errs = validate_leaf_statistics_contract(
            occupancy=occupancy,
            grad_sums=grad_sums,
            hess_sums=hess_sums,
            total_leaves=total_leaves,
            validation_mode="exact",
        )
        if not is_valid:
            raise RuntimeError(f"Local leaf statistics contract violation for {client_id}: {errs}")

        empty_leaves = int(np.sum(occupancy == 0))
        visit_count = int(np.sum(occupancy))

        return LocalLeafStatistics(
            client_id=client_id,
            num_samples=n_samples,
            num_trees=num_trees,
            total_leaves=total_leaves,
            leaf_counts=leaf_counts,
            tree_offsets=tree_offsets,
            scale_pos_weight=spw,
            frozen_margins_verified=True,
            weighted_log_loss_sum=loss_sum,
            weighted_log_loss_mean=weighted_loss_mean,
            raw_margin_summary={
                "min": float(np.min(raw_margins)),
                "max": float(np.max(raw_margins)),
                "mean": float(np.mean(raw_margins)),
                "std": float(np.std(raw_margins)),
            },
            grad_sums=grad_sums,
            hess_sums=hess_sums,
            occupancy=occupancy,
            empty_leaf_count=empty_leaves,
            visit_count=visit_count,
            topology_fingerprint=topo_fp,
            round_id=rid,
            model_version=model_ver,
            contract_version=self.config.contract_version,
            feature_contract_id=self.config.feature_contract_id,
            accumulation_dtype=self.config.accumulation_dtype,
            dp_enabled=False,
            dp_metadata=self._build_dp_metadata(num_trees, spw),
        )


def compute_local_leaf_statistics(
    model_or_booster: Any,
    X_client: pd.DataFrame,
    y_client: Any,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
    config: Optional[NPALocalTrainerConfig] = None,
    topology: Optional[Dict[str, Any]] = None,
    client_id: str = "client",
    round_id: int = 0,
    attempt_id: int = 1,
    protected_cohort_id: Optional[str] = None,
    allow_nonprivate_on_protected_pool: Optional[bool] = None,
    allow_protected_pool_dp: Optional[bool] = None,
    durable_ledger_bound: Optional[bool] = None,
    synthetic_mode: Optional[bool] = None,
    dataset_source_path: Optional[str] = None,
    is_protected_partition: Optional[bool] = None,
    protected_execution_context: Optional[Any] = None,
) -> LocalLeafStatistics:
    """Convenience functional entry point wrapping NPALocalLeafTrainer."""
    cfg = config or NPALocalTrainerConfig(scale_pos_weight=scale_pos_weight)
    return NPALocalLeafTrainer(config=cfg).compute_sufficient_statistics(
        model_or_booster=model_or_booster,
        X_client=X_client,
        y_client=y_client,
        scale_pos_weight=scale_pos_weight,
        topology=topology,
        client_id=client_id,
        round_id=round_id,
        attempt_id=attempt_id,
        protected_cohort_id=protected_cohort_id,
        allow_nonprivate_on_protected_pool=allow_nonprivate_on_protected_pool,
        allow_protected_pool_dp=allow_protected_pool_dp,
        durable_ledger_bound=durable_ledger_bound,
        synthetic_mode=synthetic_mode,
        dataset_source_path=dataset_source_path,
        is_protected_partition=is_protected_partition,
        protected_execution_context=protected_execution_context,
    )
