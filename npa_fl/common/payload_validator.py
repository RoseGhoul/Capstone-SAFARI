"""
SAFARI — NPA Pure Server-Ingestion Payload Validator.

Validates client sufficient-statistics payloads strictly against the server's
expected round state, schema contract, feature contract, full structural topology
fingerprint, and canonical model-version digest without touching Flower networking.
"""

from dataclasses import dataclass
import hmac
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np

from npa_fl.common.config import (
    NPA_FEATURE_CONTRACT_ID,
    NPA_PAYLOAD_CONTRACT_VERSION,
    NPA_TRANSPORT_MODE_PRIVACY_MINIMAL,
    REFERENCE_SCALE_POS_WEIGHT,
    SIMULATED_CLIENT_IDS,
    normalize_dp_mechanism,
    normalize_dp_privacy_adjacency,
)
from npa_fl.common.leaf_interface import (
    compute_booster_topology_fingerprint,
    compute_model_version,
    inspect_ensemble_topology,
    validate_leaf_statistics_contract,
)

PROHIBITED_PAYLOAD_KEYS = frozenset(
    {
        "SK_ID_CURR",
        "TARGET",
        "raw_features",
        "X_client",
        "y_client",
        "applicant_ids",
        "applicant_id",
        "features",
        "targets",
        "raw_margins",
        "raw_scores",
        "probabilities",
        "row_indices",
        "borrower_ids",
    }
)

PRIVACY_MINIMAL_FORBIDDEN_FIELDS = frozenset(
    {
        "occupancy",
        "num_samples",
        "visit_count",
        "empty_leaf_count",
        "grad_l2_norm",
        "grad_l1_norm",
        "grad_sum_total",
        "hess_sum",
        "hess_sum_total",
        "weighted_log_loss_sum",
        "weighted_log_loss_mean",
        "client_compute_sec",
        "raw_margin_summary",
        "n_positives",
        "n_negatives",
        "residual_sum",
    }
)

ALLOWED_PRIVACY_MINIMAL_CONFIG_KEYS = frozenset(
    {
        "client_id",
        "contract_version",
        "round_id",
        "attempt_id",
        "attempt_token",
        "model_version",
        "topology_fingerprint",
        "feature_contract_id",
        "expected_leaf_length",
        "accumulation_dtype",
        "num_trees",
        "total_leaves",
        "leaf_counts_json",
        "tree_offsets_json",
        "scale_pos_weight",
        "frozen_margins_verified",
        "dp_enabled",
        "dp_metadata_json",
        "include_occupancy",
        "transport_privacy_mode",
    }
)

ALLOWED_DP_METADATA_PUBLIC_KEYS = frozenset(
    {
        "dp_enabled",
        "num_trees",
        "scale_pos_weight",
        "frozen_margins",
        "max_grad_clip",
        "max_hess_clip",
        "mechanism",
        "privacy_adjacency",
        "epsilon_round",
        "delta_round",
        "noise_multiplier",
        "clip_norm_grad",
        "clip_norm_hess",
        "accountant",
        "dp_contract",
        "grad_rdp_share",
        "hess_floor",
        "l2_reg_dp",
        "base_eta_dp",
        "max_abs_leaf_delta_dp",
        "target_epsilon",
        "target_delta",
        "dp_rng_mode",
        "max_authorized_attempts",
        "attempts_spent",
        "cumulative_epsilon_run_dp",
        "sigma_grad",
        "sigma_hess",
        "release_tx_id",
    }
)

ALLOWED_PRIVACY_MINIMAL_PAYLOAD_KEYS = frozenset(
    {
        "client_id",
        "contract_version",
        "round_id",
        "attempt_id",
        "attempt_token",
        "model_version",
        "topology_fingerprint",
        "feature_contract_id",
        "expected_leaf_length",
        "accumulation_dtype",
        "num_trees",
        "total_leaves",
        "leaf_counts",
        "tree_offsets",
        "scale_pos_weight",
        "frozen_margins_verified",
        "dp_enabled",
        "grad_sums",
        "hess_sums",
        "dp_metadata",
        "include_occupancy",
        "transport_privacy_mode",
        "_wire_array_keys",
        "_wire_config_keys",
        "_wire_metrics_keys",
    }
)

ALLOWED_LEGACY_EXTRA_PAYLOAD_KEYS = frozenset(
    {
        "occupancy",
        "client_compute_sec",
        "grad_l2_norm",
        "hess_sum",
        "num_samples",
        "visit_count",
        "empty_leaf_count",
        "weighted_log_loss_sum",
        "weighted_log_loss_mean",
    }
)

ALLOWED_LEGACY_PAYLOAD_KEYS = ALLOWED_PRIVACY_MINIMAL_PAYLOAD_KEYS | ALLOWED_LEGACY_EXTRA_PAYLOAD_KEYS

_DP_META_NUMERIC_KEYS = frozenset(
    {
        "scale_pos_weight",
        "max_grad_clip",
        "max_hess_clip",
        "epsilon_round",
        "delta_round",
        "noise_multiplier",
        "clip_norm_grad",
        "clip_norm_hess",
        "grad_rdp_share",
        "hess_floor",
        "l2_reg_dp",
        "base_eta_dp",
        "max_abs_leaf_delta_dp",
        "target_epsilon",
        "target_delta",
        "cumulative_epsilon_run_dp",
        "sigma_grad",
        "sigma_hess",
    }
)
_DP_META_STRING_KEYS = frozenset(
    {"mechanism", "privacy_adjacency", "accountant", "dp_contract", "dp_rng_mode", "release_tx_id"}
)
_DP_META_BOOL_KEYS = frozenset({"dp_enabled", "frozen_margins"})
_DP_META_INT_KEYS = frozenset({"num_trees", "max_authorized_attempts", "attempts_spent"})

REQUIRED_PAYLOAD_FIELDS = (
    "client_id",
    "contract_version",
    "round_id",
    "model_version",
    "topology_fingerprint",
    "feature_contract_id",
    "expected_leaf_length",
    "accumulation_dtype",
    "num_trees",
    "total_leaves",
    "leaf_counts",
    "tree_offsets",
    "scale_pos_weight",
    "frozen_margins_verified",
    "dp_enabled",
    "grad_sums",
    "hess_sums",
)


@dataclass(frozen=True)
class ExpectedPayloadSpec:
    """Authoritative server expectations for one round of NPA leaf-statistics ingestion."""

    expected_round_id: int
    expected_model_version: str
    expected_topology_fingerprint: str
    expected_total_leaves: int
    expected_leaf_counts: Optional[Tuple[int, ...]] = None
    expected_scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT
    expected_contract_version: str = NPA_PAYLOAD_CONTRACT_VERSION
    expected_feature_contract_id: str = NPA_FEATURE_CONTRACT_ID
    allowed_client_ids: Tuple[str, ...] = SIMULATED_CLIENT_IDS
    expected_accumulation_dtype: str = "float64"
    expected_dp_enabled: bool = False
    validation_mode: str = "exact"
    require_frozen_margins: bool = True
    forbid_occupancy: bool = False
    privacy_minimal_mode: bool = False
    expected_attempt_id: Optional[int] = None
    expected_attempt_token: Optional[str] = None
    expected_attempt_tokens: Optional[Mapping[str, str]] = None
    expected_num_trees: Optional[int] = None
    expected_dp_mechanism: Optional[str] = None
    expected_dp_accountant: Optional[str] = None
    expected_dp_privacy_adjacency: Optional[str] = None
    expected_dp_rng_mode: Optional[str] = None
    expected_dp_clip_grad: Optional[float] = None
    expected_dp_clip_hess: Optional[float] = None
    expected_dp_grad_rdp_share: Optional[float] = None
    expected_dp_target_epsilon: Optional[float] = None
    expected_dp_delta: Optional[float] = None
    expected_dp_max_authorized_attempts: Optional[int] = None
    expected_dp_sigma_grad: Optional[float] = None
    expected_dp_sigma_hess: Optional[float] = None
    expected_dp_noise_multiplier: Optional[float] = None
    expected_dp_hess_floor: Optional[float] = None
    expected_dp_l2_reg: Optional[float] = None
    expected_dp_base_eta: Optional[float] = None
    expected_dp_max_abs_leaf_delta: Optional[float] = None
    expected_release_tx_ids: Optional[Mapping[str, str]] = None


@dataclass(frozen=True)
class PayloadValidationResult:
    """Outcome of validating a single client payload against an ExpectedPayloadSpec."""

    is_valid: bool
    errors: List[str]
    client_id: Optional[str]
    round_id: Optional[int]
    payload: Optional[Dict[str, Any]]


def build_expected_payload_spec(
    model_or_booster: Any,
    round_id: int,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
    allowed_client_ids: Sequence[str] = SIMULATED_CLIENT_IDS,
    expected_dp_enabled: bool = False,
    validation_mode: str = "exact",
    forbid_occupancy: bool = False,
    privacy_minimal_mode: bool = False,
    expected_attempt_id: Optional[int] = None,
    expected_attempt_token: Optional[str] = None,
    expected_attempt_tokens: Optional[Mapping[str, str]] = None,
    expected_dp_mechanism: Optional[str] = None,
    expected_dp_accountant: Optional[str] = None,
    expected_dp_privacy_adjacency: Optional[str] = None,
    expected_dp_rng_mode: Optional[str] = None,
    expected_dp_clip_grad: Optional[float] = None,
    expected_dp_clip_hess: Optional[float] = None,
    expected_dp_grad_rdp_share: Optional[float] = None,
    expected_dp_target_epsilon: Optional[float] = None,
    expected_dp_delta: Optional[float] = None,
    expected_dp_max_authorized_attempts: Optional[int] = None,
    expected_dp_sigma_grad: Optional[float] = None,
    expected_dp_sigma_hess: Optional[float] = None,
    expected_dp_noise_multiplier: Optional[float] = None,
    expected_dp_hess_floor: Optional[float] = None,
    expected_dp_l2_reg: Optional[float] = None,
    expected_dp_base_eta: Optional[float] = None,
    expected_dp_max_abs_leaf_delta: Optional[float] = None,
    expected_release_tx_ids: Optional[Mapping[str, str]] = None,
) -> ExpectedPayloadSpec:
    """Constructs an ExpectedPayloadSpec directly from a global Booster/model snapshot."""
    if isinstance(round_id, bool) or not isinstance(round_id, (int, np.integer)) or int(round_id) < 0:
        raise ValueError(f"round_id must be a non-negative integer, got {round_id!r}.")
    if expected_dp_enabled and not (forbid_occupancy or privacy_minimal_mode):
        raise ValueError(
            "expected_dp_enabled=True requires privacy_minimal_mode=True and forbid_occupancy=True."
        )
    effective_privacy_minimal = bool(privacy_minimal_mode or forbid_occupancy or expected_dp_enabled)
    effective_forbid_occ = bool(forbid_occupancy or privacy_minimal_mode or expected_dp_enabled)
    canon_mech = (
        normalize_dp_mechanism(expected_dp_mechanism)
        if expected_dp_mechanism is not None
        else None
    )
    canon_adj = (
        normalize_dp_privacy_adjacency(expected_dp_privacy_adjacency)
        if expected_dp_privacy_adjacency is not None
        else None
    )
    topo = inspect_ensemble_topology(model_or_booster)
    return ExpectedPayloadSpec(
        expected_round_id=int(round_id),
        expected_model_version=compute_model_version(model_or_booster),
        expected_topology_fingerprint=compute_booster_topology_fingerprint(model_or_booster),
        expected_total_leaves=int(topo["total_leaves"]),
        expected_leaf_counts=tuple(int(c) for c in topo["leaf_counts"]),
        expected_scale_pos_weight=float(scale_pos_weight),
        allowed_client_ids=tuple(allowed_client_ids),
        expected_dp_enabled=bool(expected_dp_enabled),
        validation_mode=validation_mode,
        forbid_occupancy=effective_forbid_occ,
        privacy_minimal_mode=effective_privacy_minimal,
        expected_attempt_id=int(expected_attempt_id) if expected_attempt_id is not None else None,
        expected_attempt_token=str(expected_attempt_token) if expected_attempt_token is not None else None,
        expected_attempt_tokens=(
            {str(k): str(v) for k, v in expected_attempt_tokens.items()}
            if expected_attempt_tokens is not None
            else None
        ),
        expected_num_trees=int(topo["num_trees"]),
        expected_dp_mechanism=canon_mech,
        expected_dp_accountant=str(expected_dp_accountant) if expected_dp_accountant is not None else None,
        expected_dp_privacy_adjacency=canon_adj,
        expected_dp_rng_mode=str(expected_dp_rng_mode) if expected_dp_rng_mode is not None else None,
        expected_dp_clip_grad=float(expected_dp_clip_grad) if expected_dp_clip_grad is not None else None,
        expected_dp_clip_hess=float(expected_dp_clip_hess) if expected_dp_clip_hess is not None else None,
        expected_dp_grad_rdp_share=float(expected_dp_grad_rdp_share) if expected_dp_grad_rdp_share is not None else None,
        expected_dp_target_epsilon=float(expected_dp_target_epsilon) if expected_dp_target_epsilon is not None else None,
        expected_dp_delta=float(expected_dp_delta) if expected_dp_delta is not None else None,
        expected_dp_max_authorized_attempts=(
            int(expected_dp_max_authorized_attempts)
            if expected_dp_max_authorized_attempts is not None
            else None
        ),
        expected_dp_sigma_grad=float(expected_dp_sigma_grad) if expected_dp_sigma_grad is not None else None,
        expected_dp_sigma_hess=float(expected_dp_sigma_hess) if expected_dp_sigma_hess is not None else None,
        expected_dp_noise_multiplier=(
            float(expected_dp_noise_multiplier)
            if expected_dp_noise_multiplier is not None
            else None
        ),
        expected_dp_hess_floor=float(expected_dp_hess_floor) if expected_dp_hess_floor is not None else None,
        expected_dp_l2_reg=float(expected_dp_l2_reg) if expected_dp_l2_reg is not None else None,
        expected_dp_base_eta=float(expected_dp_base_eta) if expected_dp_base_eta is not None else None,
        expected_dp_max_abs_leaf_delta=(
            float(expected_dp_max_abs_leaf_delta)
            if expected_dp_max_abs_leaf_delta is not None
            else None
        ),
        expected_release_tx_ids=(
            {str(k): str(v) for k, v in expected_release_tx_ids.items()}
            if expected_release_tx_ids is not None
            else None
        ),
    )


def _is_nonbool_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, np.integer))


def _expected_num_trees_for_spec(spec: ExpectedPayloadSpec) -> Optional[int]:
    if spec.expected_num_trees is not None:
        return int(spec.expected_num_trees)
    if spec.expected_leaf_counts is not None:
        return len(spec.expected_leaf_counts)
    return None


def _validate_dp_metadata_strict(
    dp_meta: Any,
    spec: ExpectedPayloadSpec,
    errors: List[str],
    payload: Optional[Dict[str, Any]] = None,
) -> None:
    if dp_meta is None:
        if spec.expected_dp_enabled:
            errors.append("Missing required dp_metadata when expected_dp_enabled=True.")
        return
    if not isinstance(dp_meta, dict):
        errors.append(f"dp_metadata must be a dict, got {type(dp_meta)}.")
        return

    bad_dp_keys = sorted(set(dp_meta.keys()) - ALLOWED_DP_METADATA_PUBLIC_KEYS)
    if bad_dp_keys:
        errors.append(
            f"dp_metadata contains unapproved/diagnostic keys: {bad_dp_keys}"
        )

    exp_trees = _expected_num_trees_for_spec(spec)
    optional_dp_nullable_keys = _DP_META_STRING_KEYS | (_DP_META_NUMERIC_KEYS - frozenset({"scale_pos_weight"}))
    for mk, mv in dp_meta.items():
        if isinstance(mv, (list, tuple, dict, set, np.ndarray)):
            errors.append(
                f"dp_metadata field '{mk}' cannot hold nested containers/vectors."
            )
            continue
        if mv is None and mk in optional_dp_nullable_keys:
            continue
        if mk in _DP_META_BOOL_KEYS:
            if not isinstance(mv, bool):
                errors.append(f"dp_metadata['{mk}'] must be bool, got {mv!r}.")
                continue
            if mk == "dp_enabled" and mv != bool(spec.expected_dp_enabled):
                errors.append(
                    f"dp_metadata['dp_enabled'] mismatch: got {mv!r}, expected {bool(spec.expected_dp_enabled)!r}."
                )
            elif mk == "frozen_margins" and spec.require_frozen_margins and not mv:
                errors.append(f"dp_metadata['frozen_margins'] must be True, got {mv!r}.")
        elif mk in _DP_META_INT_KEYS:
            if not _is_nonbool_int(mv):
                errors.append(f"dp_metadata['{mk}'] must be non-bool int, got {mv!r}.")
                continue
            if mk == "num_trees" and exp_trees is not None and int(mv) != int(exp_trees):
                errors.append(
                    f"dp_metadata['num_trees'] mismatch: got {int(mv)}, expected {int(exp_trees)}."
                )
        elif mk in _DP_META_NUMERIC_KEYS:
            if isinstance(mv, bool) or not isinstance(mv, (int, float, np.number)) or not np.isfinite(float(mv)):
                errors.append(f"dp_metadata['{mk}'] must be a finite numeric scalar, got {mv!r}.")
                continue
            if mk == "scale_pos_weight" and not np.isclose(
                float(mv), float(spec.expected_scale_pos_weight), rtol=1e-12, atol=1e-12
            ):
                errors.append(
                    f"dp_metadata['scale_pos_weight'] mismatch: got {float(mv)}, expected {float(spec.expected_scale_pos_weight)}."
                )
        elif mk in _DP_META_STRING_KEYS:
            if not isinstance(mv, str):
                errors.append(f"dp_metadata['{mk}'] must be str, got {mv!r}.")

    # Complete DP schedule verification when expected_dp_enabled=True (F-C24B1-02)
    if spec.expected_dp_enabled:
        required_base_dp_keys = (
            "dp_enabled",
            "mechanism",
            "accountant",
            "privacy_adjacency",
            "dp_rng_mode",
            "num_trees",
            "scale_pos_weight",
            "frozen_margins",
            "max_grad_clip",
            "max_hess_clip",
            "sigma_grad",
            "sigma_hess",
        )
        for rk in required_base_dp_keys:
            if rk not in dp_meta or dp_meta.get(rk) is None:
                errors.append(f"dp_metadata missing required DP field '{rk}'.")

        def _check_str_exact(field_key: str, expected_val: Optional[str], required: bool = False) -> None:
            if expected_val is None:
                return
            val = dp_meta.get(field_key)
            if val is None:
                if required:
                    errors.append(f"dp_metadata missing required field '{field_key}'.")
                return
            if not isinstance(val, str) or val != str(expected_val):
                errors.append(
                    f"dp_metadata['{field_key}'] mismatch: got {val!r}, expected canonical {expected_val!r}."
                )

        def _check_float_close(
            field_key: str,
            expected_val: Optional[float],
            required: bool = True,
            rtol: float = 1e-9,
            atol: float = 1e-12,
        ) -> None:
            if expected_val is None:
                return
            val = dp_meta.get(field_key)
            if val is None:
                if required:
                    errors.append(f"dp_metadata missing required field '{field_key}'.")
                return
            if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
                errors.append(f"dp_metadata['{field_key}'] must be finite float, got {val!r}.")
                return
            fv = float(val)
            if not math.isfinite(fv) or not np.isclose(fv, float(expected_val), rtol=rtol, atol=atol):
                errors.append(
                    f"dp_metadata['{field_key}'] mismatch: got {fv!r}, expected {float(expected_val)!r}."
                )

        _check_str_exact("mechanism", spec.expected_dp_mechanism, required=True)
        _check_str_exact("accountant", spec.expected_dp_accountant, required=True)
        _check_str_exact("privacy_adjacency", spec.expected_dp_privacy_adjacency, required=True)
        _check_str_exact("dp_rng_mode", spec.expected_dp_rng_mode, required=True)

        _check_float_close("max_grad_clip", spec.expected_dp_clip_grad, required=True)
        _check_float_close("clip_norm_grad", spec.expected_dp_clip_grad, required=False)
        _check_float_close("max_hess_clip", spec.expected_dp_clip_hess, required=True)
        _check_float_close("clip_norm_hess", spec.expected_dp_clip_hess, required=False)
        _check_float_close("grad_rdp_share", spec.expected_dp_grad_rdp_share, required=True)
        _check_float_close("target_epsilon", spec.expected_dp_target_epsilon, required=True)
        _check_float_close("target_delta", spec.expected_dp_delta, required=True, rtol=1e-12, atol=1e-15)
        _check_float_close("sigma_grad", spec.expected_dp_sigma_grad, required=True, rtol=1e-9, atol=1e-9)
        _check_float_close("sigma_hess", spec.expected_dp_sigma_hess, required=True, rtol=1e-9, atol=1e-9)
        _check_float_close("noise_multiplier", spec.expected_dp_noise_multiplier, required=True, rtol=1e-9, atol=1e-9)
        _check_float_close("hess_floor", spec.expected_dp_hess_floor, required=True)
        _check_float_close("l2_reg_dp", spec.expected_dp_l2_reg, required=True)
        _check_float_close("base_eta_dp", spec.expected_dp_base_eta, required=True)
        _check_float_close("max_abs_leaf_delta_dp", spec.expected_dp_max_abs_leaf_delta, required=True)

        if spec.expected_dp_max_authorized_attempts is not None:
            m_att = dp_meta.get("max_authorized_attempts")
            if not _is_nonbool_int(m_att) or int(m_att) != int(spec.expected_dp_max_authorized_attempts):
                errors.append(
                    f"dp_metadata['max_authorized_attempts'] mismatch: got {m_att!r}, "
                    f"expected {int(spec.expected_dp_max_authorized_attempts)}."
                )
            att_spent = dp_meta.get("attempts_spent")
            if att_spent is None:
                errors.append("dp_metadata missing required field 'attempts_spent'.")
            elif not _is_nonbool_int(att_spent) or not (1 <= int(att_spent) <= int(spec.expected_dp_max_authorized_attempts)):
                errors.append(
                    f"dp_metadata['attempts_spent'] out of authorized bounds: got {att_spent!r}."
                )

        if spec.expected_dp_target_epsilon is not None:
            cum_eps = dp_meta.get("cumulative_epsilon_run_dp")
            if cum_eps is None:
                errors.append("dp_metadata missing required field 'cumulative_epsilon_run_dp'.")
            elif isinstance(cum_eps, bool) or not isinstance(cum_eps, (int, float, np.number)):
                errors.append(f"dp_metadata['cumulative_epsilon_run_dp'] invalid: {cum_eps!r}.")
            else:
                ce = float(cum_eps)
                if not math.isfinite(ce) or ce <= 0.0 or ce > float(spec.expected_dp_target_epsilon) + 1e-12:
                    errors.append(
                        f"dp_metadata['cumulative_epsilon_run_dp']={ce!r} exceeds target_epsilon={spec.expected_dp_target_epsilon!r}."
                    )

        # Require valid non-empty transaction identity when full schedule is expected
        has_full_schedule = any(
            v is not None
            for v in (
                spec.expected_dp_sigma_grad,
                spec.expected_dp_noise_multiplier,
                spec.expected_dp_target_epsilon,
            )
        )
        if has_full_schedule:
            tx_id = dp_meta.get("release_tx_id")
            if not isinstance(tx_id, str) or len(tx_id.strip()) < 8:
                errors.append(f"dp_metadata missing valid 'release_tx_id', got {tx_id!r}.")
            elif spec.expected_release_tx_ids is not None and payload is not None:
                cid = str(payload.get("client_id", ""))
                exp_tx = spec.expected_release_tx_ids.get(cid)
                if exp_tx is not None and not hmac.compare_digest(tx_id, str(exp_tx)):
                    errors.append(
                        f"dp_metadata['release_tx_id'] mismatch for client {cid!r}."
                    )


def _coerce_strict_float64_vector(
    raw: Any,
    name: str,
    expected_dtype: str,
    errors: List[str],
) -> Optional[np.ndarray]:
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
            errors.append(f"Field '{name}' must be numeric (non-bool), got dtype {raw.dtype}.")
            return None
        if expected_dtype == "float64" and raw.dtype != np.float64:
            errors.append(f"Field '{name}' must have float64 precision, got dtype {raw.dtype}.")
            return None
        arr = raw
    else:
        try:
            arr = np.asarray(raw)
        except Exception as exc:  # pragma: no cover - defensive conversion guard
            errors.append(f"Field '{name}' could not be converted to numeric array: {exc}")
            return None
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            errors.append(f"Field '{name}' must be numeric (non-bool), got dtype {arr.dtype}.")
            return None
        arr = arr.astype(np.float64, copy=False)

    if arr.ndim != 1:
        errors.append(f"Field '{name}' must be a 1D vector, got shape {arr.shape}.")
        return None
    return arr


def validate_client_payload(
    payload_or_stats: Union[Dict[str, Any], Any],
    spec: ExpectedPayloadSpec,
) -> PayloadValidationResult:
    """
    Validates one client leaf-statistics payload (dict or LocalLeafStatistics) strictly
    against the server's ExpectedPayloadSpec. Never permits legacy contracts, mismatched
    rounds, mismatched model weights, or structural topology drift.
    """
    errors: List[str] = []

    if hasattr(payload_or_stats, "to_payload_dict") and callable(payload_or_stats.to_payload_dict):
        payload = payload_or_stats.to_payload_dict(include_occupancy=True)
    elif isinstance(payload_or_stats, dict):
        payload = dict(payload_or_stats)
    else:
        return PayloadValidationResult(
            is_valid=False,
            errors=[f"Expected payload dict or LocalLeafStatistics, got {type(payload_or_stats)}."],
            client_id=None,
            round_id=None,
            payload=None,
        )

    # Check prohibited raw attributes immediately
    leaked = sorted(k for k in PROHIBITED_PAYLOAD_KEYS if k in payload)
    if leaked:
        errors.append(f"Prohibited raw/audit keys detected in payload: {leaked}")

    missing = [f for f in REQUIRED_PAYLOAD_FIELDS if f not in payload]
    if missing:
        errors.append(f"Missing required payload fields: {missing}")

    raw_cid = payload.get("client_id")
    raw_rid = payload.get("round_id")
    client_id_out = raw_cid if isinstance(raw_cid, str) else None
    round_id_out = int(raw_rid) if _is_nonbool_int(raw_rid) else None

    if missing:
        return PayloadValidationResult(
            is_valid=False,
            errors=errors,
            client_id=client_id_out,
            round_id=round_id_out,
            payload=None,
        )

    # Identity & schema validation
    if not isinstance(raw_cid, str) or not raw_cid.strip():
        errors.append(f"Invalid client_id: expected non-empty str, got {raw_cid!r}.")
    elif raw_cid not in spec.allowed_client_ids:
        errors.append(f"Unauthorized/unexpected client_id '{raw_cid}'; allowed={spec.allowed_client_ids}.")

    contract_ver = payload.get("contract_version")
    if contract_ver != spec.expected_contract_version:
        errors.append(
            f"Unsupported or mismatched contract_version '{contract_ver}'; expected '{spec.expected_contract_version}'."
        )

    feature_contract_id = payload.get("feature_contract_id")
    if feature_contract_id != spec.expected_feature_contract_id:
        errors.append(
            f"Feature contract mismatch '{feature_contract_id}'; expected '{spec.expected_feature_contract_id}'."
        )

    if not _is_nonbool_int(raw_rid) or int(raw_rid) < 0:
        errors.append(f"Invalid round_id '{raw_rid}'; expected non-negative integer.")
    elif int(raw_rid) != int(spec.expected_round_id):
        errors.append(
            f"Stale or future round_id mismatch: got {int(raw_rid)}, expected {int(spec.expected_round_id)}."
        )

    topo_fp = payload.get("topology_fingerprint")
    if not isinstance(topo_fp, str) or topo_fp != spec.expected_topology_fingerprint:
        errors.append(
            f"topology_fingerprint mismatch: got {topo_fp!r}, expected {spec.expected_topology_fingerprint!r}."
        )

    model_ver = payload.get("model_version")
    if not isinstance(model_ver, str) or model_ver != spec.expected_model_version:
        errors.append(
            f"model_version mismatch: got {model_ver!r}, expected {spec.expected_model_version!r}."
        )

    accum_dtype = payload.get("accumulation_dtype")
    if accum_dtype != spec.expected_accumulation_dtype:
        errors.append(
            f"accumulation_dtype mismatch: got {accum_dtype!r}, expected {spec.expected_accumulation_dtype!r}."
        )

    frozen_flag = payload.get("frozen_margins_verified")
    if not isinstance(frozen_flag, bool) or (spec.require_frozen_margins and not frozen_flag):
        errors.append(f"frozen_margins_verified must be True, got {frozen_flag!r}.")

    dp_flag = payload.get("dp_enabled")
    if not isinstance(dp_flag, bool) or dp_flag != bool(spec.expected_dp_enabled):
        errors.append(f"dp_enabled mismatch: got {dp_flag!r}, expected {spec.expected_dp_enabled!r}.")

    spw = payload.get("scale_pos_weight")
    if isinstance(spw, bool) or not isinstance(spw, (int, float, np.number)) or not np.isfinite(float(spw)):
        errors.append(f"Invalid scale_pos_weight: {spw!r}.")
    elif not np.isclose(float(spw), float(spec.expected_scale_pos_weight), rtol=1e-12, atol=1e-12):
        errors.append(
            f"scale_pos_weight mismatch: got {float(spw)}, expected {float(spec.expected_scale_pos_weight)}."
        )

    # Server-issued per-attempt stale-reply protection (non-cryptographic ordering/freshness token)
    if spec.expected_attempt_tokens is not None:
        tok = payload.get("attempt_token")
        if not isinstance(raw_cid, str) or raw_cid not in spec.expected_attempt_tokens:
            errors.append(
                f"Client '{raw_cid}' has no expected per-client attempt_token assignment."
            )
        elif not isinstance(tok, str) or not tok.strip():
            errors.append("Missing required server-issued per-client 'attempt_token' in client payload.")
        elif not hmac.compare_digest(tok, spec.expected_attempt_tokens[raw_cid]):
            errors.append(
                f"Stale or mismatched per-client attempt_token for client '{raw_cid}'."
            )
    elif spec.expected_attempt_token is not None:
        tok = payload.get("attempt_token")
        if not isinstance(tok, str) or not tok.strip():
            errors.append("Missing required server-issued 'attempt_token' in client payload.")
        elif not hmac.compare_digest(tok, spec.expected_attempt_token):
            errors.append(
                f"Stale or mismatched attempt_token: got {tok!r}, expected active server token."
            )

    if spec.expected_attempt_id is not None:
        att_id = payload.get("attempt_id")
        if not _is_nonbool_int(att_id) or int(att_id) != int(spec.expected_attempt_id):
            errors.append(
                f"attempt_id mismatch: got {att_id!r}, expected {int(spec.expected_attempt_id)}."
            )

    # Privacy-minimal transport enforcement (trusted server dictates policy; client flags cannot override)
    if spec.privacy_minimal_mode or spec.forbid_occupancy:
        bad_top_keys = sorted(set(payload.keys()) - ALLOWED_PRIVACY_MINIMAL_PAYLOAD_KEYS)
        if bad_top_keys:
            errors.append(
                f"Privacy-minimal policy forbids unwhitelisted top-level payload keys: {bad_top_keys}"
            )
        sensitive_present = sorted(k for k in PRIVACY_MINIMAL_FORBIDDEN_FIELDS if k in payload and payload[k] is not None)
        if sensitive_present:
            errors.append(
                f"Privacy-minimal policy forbids sensitive/unnoised summary fields: {sensitive_present}"
            )
        if "include_occupancy" in payload and bool(payload["include_occupancy"]):
            errors.append("Client reported include_occupancy=True under privacy-minimal policy.")
        if "transport_privacy_mode" in payload and payload["transport_privacy_mode"] != NPA_TRANSPORT_MODE_PRIVACY_MINIMAL:
            errors.append(
                f"Client transport_privacy_mode '{payload['transport_privacy_mode']}' violates privacy-minimal policy."
            )
        wire_metrics_keys = payload.get("_wire_metrics_keys")
        if wire_metrics_keys:
            errors.append(
                f"Privacy-minimal policy requires empty MetricRecord, got forbidden keys: {sorted(wire_metrics_keys)}"
            )
        wire_array_keys = payload.get("_wire_array_keys")
        if wire_array_keys is not None:
            bad_arr_keys = sorted(set(wire_array_keys) - {"grad_sums", "hess_sums"})
            if bad_arr_keys:
                errors.append(f"Privacy-minimal policy forbids extra ArrayRecord fields: {bad_arr_keys}")
        wire_cfg_keys = payload.get("_wire_config_keys")
        if wire_cfg_keys is not None:
            bad_cfg_keys = sorted(set(wire_cfg_keys) - ALLOWED_PRIVACY_MINIMAL_CONFIG_KEYS)
            if bad_cfg_keys:
                errors.append(f"Privacy-minimal policy forbids unwhitelisted ConfigRecord fields: {bad_cfg_keys}")
    else:
        bad_legacy_top_keys = sorted(set(payload.keys()) - ALLOWED_LEGACY_PAYLOAD_KEYS)
        if bad_legacy_top_keys:
            errors.append(f"Unexpected top-level payload keys: {bad_legacy_top_keys}")
        wire_array_keys = payload.get("_wire_array_keys")
        if wire_array_keys is not None:
            bad_arr_keys = sorted(set(wire_array_keys) - {"grad_sums", "hess_sums", "occupancy"})
            if bad_arr_keys:
                errors.append(f"Unexpected ArrayRecord fields in client payload: {bad_arr_keys}")
        wire_cfg_keys = payload.get("_wire_config_keys")
        if wire_cfg_keys is not None:
            bad_cfg_keys = sorted(set(wire_cfg_keys) - ALLOWED_PRIVACY_MINIMAL_CONFIG_KEYS)
            if bad_cfg_keys:
                errors.append(f"Unexpected ConfigRecord fields in client payload: {bad_cfg_keys}")
        wire_metrics_keys = payload.get("_wire_metrics_keys")
        if wire_metrics_keys is not None:
            bad_metrics_keys = sorted(set(wire_metrics_keys) - (ALLOWED_LEGACY_EXTRA_PAYLOAD_KEYS - {"occupancy"}))
            if bad_metrics_keys:
                errors.append(f"Unexpected MetricRecord fields in client payload: {bad_metrics_keys}")

    if spec.expected_dp_enabled:
        if "dp_metadata" not in payload or payload.get("dp_metadata") is None:
            errors.append("Missing required dp_metadata when expected_dp_enabled=True.")
        else:
            _validate_dp_metadata_strict(payload.get("dp_metadata"), spec, errors, payload=payload)
    elif "dp_metadata" in payload and payload["dp_metadata"] is not None:
        _validate_dp_metadata_strict(payload.get("dp_metadata"), spec, errors, payload=payload)

    # Ensemble leaf-dimension checks
    total_leaves = payload.get("total_leaves")
    expected_leaf_len = payload.get("expected_leaf_length")
    if not _is_nonbool_int(total_leaves) or int(total_leaves) != int(spec.expected_total_leaves):
        errors.append(f"total_leaves mismatch: got {total_leaves!r}, expected {spec.expected_total_leaves}.")
    if not _is_nonbool_int(expected_leaf_len) or int(expected_leaf_len) != int(spec.expected_total_leaves):
        errors.append(
            f"expected_leaf_length mismatch: got {expected_leaf_len!r}, expected {spec.expected_total_leaves}."
        )

    leaf_counts = payload.get("leaf_counts")
    tree_offsets = payload.get("tree_offsets")
    num_trees = payload.get("num_trees")
    if not isinstance(leaf_counts, (list, tuple)) or not all(_is_nonbool_int(x) for x in leaf_counts):
        errors.append("leaf_counts must be a sequence of integers.")
    else:
        lc_tuple = tuple(int(x) for x in leaf_counts)
        if spec.expected_leaf_counts is not None and lc_tuple != spec.expected_leaf_counts:
            errors.append(f"leaf_counts mismatch against expected ensemble.")
        if not _is_nonbool_int(num_trees) or int(num_trees) != len(lc_tuple):
            errors.append(f"num_trees ({num_trees!r}) does not match len(leaf_counts) ({len(lc_tuple)}).")
        if sum(lc_tuple) != int(spec.expected_total_leaves):
            errors.append(f"sum(leaf_counts)={sum(lc_tuple)} != expected_total_leaves={spec.expected_total_leaves}.")
        expected_offsets = list(np.cumsum([0] + list(lc_tuple[:-1]))) if lc_tuple else []
        if not isinstance(tree_offsets, (list, tuple)) or [int(x) for x in tree_offsets if _is_nonbool_int(x)] != expected_offsets or len(tree_offsets) != len(lc_tuple):
            errors.append("tree_offsets inconsistent with leaf_counts.")

    # Vector precision, finiteness, and statistical contract validation
    g_arr = _coerce_strict_float64_vector(
        payload.get("grad_sums"), "grad_sums", spec.expected_accumulation_dtype, errors
    )
    h_arr = _coerce_strict_float64_vector(
        payload.get("hess_sums"), "hess_sums", spec.expected_accumulation_dtype, errors
    )

    occ_arr: Optional[np.ndarray] = None
    if "occupancy" in payload and payload["occupancy"] is not None:
        if spec.forbid_occupancy:
            errors.append("Raw/unnoised occupancy vector is forbidden under the active spec.")
        else:
            raw_occ = payload["occupancy"]
            if isinstance(raw_occ, np.ndarray):
                if raw_occ.dtype != np.int64:
                    errors.append(f"Field 'occupancy' must have exact int64 dtype, got {raw_occ.dtype}.")
                elif raw_occ.ndim != 1:
                    errors.append(f"Field 'occupancy' must be a 1D vector, got shape {raw_occ.shape}.")
                else:
                    occ_arr = raw_occ
            else:
                occ_arr = np.asarray(raw_occ)

    if g_arr is not None and h_arr is not None:
        stats_ok, stats_errs = validate_leaf_statistics_contract(
            occupancy=occ_arr,
            grad_sums=g_arr,
            hess_sums=h_arr,
            total_leaves=spec.expected_total_leaves,
            validation_mode=spec.validation_mode,
        )
        if not stats_ok:
            errors.extend(stats_errs)

    is_valid = len(errors) == 0
    if is_valid:
        normalized_payload = dict(payload)
        normalized_payload["grad_sums"] = g_arr
        normalized_payload["hess_sums"] = h_arr
        return PayloadValidationResult(
            is_valid=True,
            errors=[],
            client_id=client_id_out,
            round_id=round_id_out,
            payload=normalized_payload,
        )

    return PayloadValidationResult(
        is_valid=False,
        errors=errors,
        client_id=client_id_out,
        round_id=round_id_out,
        payload=None,
    )


def validate_round_payload_batch(
    payloads: Sequence[Union[Dict[str, Any], Any]],
    spec: ExpectedPayloadSpec,
    require_all_allowed_clients: bool = False,
) -> Tuple[bool, List[str], List[Dict[str, Any]]]:
    """
    Validates a batch of client payloads for one federated round, rejecting stale rounds,
    model-version drift, malformed statistics, unauthorized senders, and duplicate
    client submissions within the same round.
    """
    errors: List[str] = []
    if not isinstance(payloads, (list, tuple)) or len(payloads) == 0:
        return False, ["Round payload batch must be a non-empty sequence."], []

    validated: List[Dict[str, Any]] = []
    seen_clients: Dict[str, int] = {}

    for idx, item in enumerate(payloads):
        res = validate_client_payload(item, spec)
        if not res.is_valid:
            prefix = f"Payload[{idx}]"
            if res.client_id:
                prefix += f" ({res.client_id})"
            for e in res.errors:
                errors.append(f"{prefix}: {e}")
            continue

        cid = res.client_id
        assert cid is not None and res.payload is not None
        if cid in seen_clients:
            errors.append(
                f"Duplicate submission for client_id '{cid}' in round {spec.expected_round_id} "
                f"(first at index {seen_clients[cid]}, duplicate at index {idx})."
            )
            continue

        seen_clients[cid] = idx
        validated.append(res.payload)

    if require_all_allowed_clients:
        missing_clients = [c for c in spec.allowed_client_ids if c not in seen_clients]
        if missing_clients:
            errors.append(
                f"Missing required client payloads for round {spec.expected_round_id}: {missing_clients}"
            )

    if errors:
        return False, errors, []
    validated.sort(key=lambda p: str(p["client_id"]))
    return True, [], validated
