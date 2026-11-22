"""
SAFARI — NPA Flower Protocol & Lossless Transport Serialization.

Encodes and decodes LightGBM Booster snapshots and exact float64 leaf sufficient
statistics using Flower 1.39 Message-API containers (RecordDict, ArrayRecord,
ConfigRecord, MetricRecord) without lossy precision conversion or exposing raw records.
"""

import hashlib
import json
import math
import secrets
from typing import Any, Dict, List, Optional, Tuple
import lightgbm as lgb
import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common.serde import message_to_proto

from npa_fl.client.local_trainer import LocalLeafStatistics
from npa_fl.common.config import (
    NPA_FEATURE_CONTRACT_ID,
    NPA_PAYLOAD_CONTRACT_VERSION,
    NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE,
    NPA_TRANSPORT_MODE_PRIVACY_MINIMAL,
    REFERENCE_SCALE_POS_WEIGHT,
    normalize_dp_mechanism,
    normalize_dp_privacy_adjacency,
)
from npa_fl.common.leaf_interface import (
    compute_booster_topology_fingerprint,
    compute_model_version,
    extract_booster,
    inspect_ensemble_topology,
)
from npa_fl.common.payload_validator import (
    ALLOWED_DP_METADATA_PUBLIC_KEYS,
    ALLOWED_LEGACY_EXTRA_PAYLOAD_KEYS,
    ALLOWED_PRIVACY_MINIMAL_CONFIG_KEYS,
    PRIVACY_MINIMAL_FORBIDDEN_FIELDS,
    PROHIBITED_PAYLOAD_KEYS,
)

ALLOWED_LEGACY_METRIC_KEYS = ALLOWED_LEGACY_EXTRA_PAYLOAD_KEYS - frozenset({"occupancy"})

PROHIBITED_WIRE_CONFIG_KEYS = PROHIBITED_PAYLOAD_KEYS | frozenset({"raw_features", "X_client", "y_client"})


def serialize_booster_to_uint8_array(model_or_booster: Any) -> Tuple[np.ndarray, str]:
    """
    Serializes a LightGBM Booster losslessly to UTF-8 text wrapped as a 1D uint8 array
    along with its exact SHA-256 hex digest.
    """
    booster = extract_booster(model_or_booster)
    booster_bytes = booster.model_to_string().encode("utf-8")
    booster_sha256 = hashlib.sha256(booster_bytes).hexdigest()
    arr = np.frombuffer(booster_bytes, dtype=np.uint8).copy()
    return arr, booster_sha256


def deserialize_booster_from_uint8_array(
    arr: np.ndarray,
    expected_sha256: Optional[str] = None,
) -> lgb.Booster:
    """
    Reconstructs a LightGBM Booster from a serialized uint8 UTF-8 byte array after
    verifying integrity against expected_sha256 when provided.
    """
    byte_arr = np.asarray(arr)
    if byte_arr.dtype != np.uint8 or byte_arr.ndim != 1 or byte_arr.size == 0:
        raise ValueError(
            f"Corrupted booster array: expected non-empty 1D uint8 array, "
            f"got shape={byte_arr.shape}, dtype={byte_arr.dtype}."
        )
    raw_bytes = byte_arr.tobytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256 != str(expected_sha256):
        raise ValueError(
            f"Booster wire SHA-256 mismatch: expected={expected_sha256}, actual={actual_sha256}."
        )
    try:
        model_str = raw_bytes.decode("utf-8")
        booster = lgb.Booster(model_str=model_str)
    except Exception as exc:
        raise ValueError(f"Failed to deserialize LightGBM Booster from wire payload: {exc}") from exc

    topo = inspect_ensemble_topology(booster)
    if topo["num_trees"] <= 0 or topo["total_leaves"] <= 0:
        raise ValueError("Deserialized Booster has empty tree or leaf topology.")
    return booster


def resolve_transport_privacy_mode(
    include_occupancy: bool,
    dp_enabled: bool = False,
    transport_privacy_mode: Optional[str] = None,
) -> Tuple[str, bool, bool]:
    """
    Resolves and validates the server-authoritative transport policy.

    Returns:
        (effective_mode, effective_include_occupancy, is_privacy_minimal)
    """
    valid_modes = (NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE, NPA_TRANSPORT_MODE_PRIVACY_MINIMAL)
    if transport_privacy_mode is not None and transport_privacy_mode not in valid_modes:
        raise ValueError(
            f"Unsupported transport_privacy_mode '{transport_privacy_mode}'; expected one of {valid_modes}."
        )
    if dp_enabled:
        if include_occupancy:
            raise ValueError("dp_enabled=True forbids include_occupancy=True.")
        if transport_privacy_mode == NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE:
            raise ValueError("dp_enabled=True forbids legacy non-private diagnostic transport.")
        return NPA_TRANSPORT_MODE_PRIVACY_MINIMAL, False, True

    if (not include_occupancy) or (transport_privacy_mode == NPA_TRANSPORT_MODE_PRIVACY_MINIMAL):
        return NPA_TRANSPORT_MODE_PRIVACY_MINIMAL, False, True

    return NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE, True, False


_WIRE_FORBIDDEN_SEED_KEYS = frozenset(
    {"seed", "noise_seed", "dp_seed", "dp_research_seed", "reproducible_research_seed", "dp_reproducible_research_seed"}
)
_DP_SERVER_CONFIG_SCALAR_KEYS = (
    "dp_mechanism",
    "dp_accountant",
    "dp_privacy_adjacency",
    "dp_target_epsilon",
    "dp_delta",
    "dp_clip_grad",
    "dp_clip_hess",
    "dp_grad_rdp_share",
    "dp_max_authorized_attempts",
    "dp_rng_mode",
    "dp_sigma_grad",
    "dp_sigma_hess",
    "dp_m_eff",
    "dp_hess_floor",
    "dp_l2_reg",
    "dp_base_eta",
    "dp_max_abs_leaf_delta",
    "dp_run_id",
)


def encode_server_train_message_content(
    model_or_booster: Any,
    round_id: int,
    expected_client_id: str,
    scale_pos_weight: float = REFERENCE_SCALE_POS_WEIGHT,
    frozen_margins: bool = True,
    dp_enabled: bool = False,
    contract_version: str = NPA_PAYLOAD_CONTRACT_VERSION,
    feature_contract_id: str = NPA_FEATURE_CONTRACT_ID,
    accumulation_dtype: str = "float64",
    include_occupancy: bool = True,
    attempt_id: int = 1,
    attempt_token: Optional[str] = None,
    transport_privacy_mode: Optional[str] = None,
    dp_config: Optional[Dict[str, Any]] = None,
) -> RecordDict:
    """
    Constructs the versioned server-to-client Flower RecordDict carrying the frozen
    global LightGBM Booster state, round identity, per-attempt replay token, and
    cryptographic version metadata.
    """
    if isinstance(attempt_id, bool) or not isinstance(attempt_id, (int, np.integer)) or int(attempt_id) < 1:
        raise ValueError(f"attempt_id must be a positive integer >= 1, got {attempt_id!r}.")
    eff_mode, eff_inc_occ, _ = resolve_transport_privacy_mode(
        include_occupancy=include_occupancy,
        dp_enabled=dp_enabled,
        transport_privacy_mode=transport_privacy_mode,
    )
    tok = str(attempt_token).strip() if attempt_token is not None else secrets.token_urlsafe(24)
    if not tok:
        raise ValueError("attempt_token must be a non-empty string.")

    booster = extract_booster(model_or_booster)
    booster_arr, booster_sha256 = serialize_booster_to_uint8_array(booster)
    topo = inspect_ensemble_topology(booster)
    model_version = compute_model_version(booster)
    topology_fingerprint = compute_booster_topology_fingerprint(booster)

    arrays = ArrayRecord({"booster_bytes": Array(booster_arr)})
    cfg_dict: Dict[str, Any] = {
        "contract_version": str(contract_version),
        "round_id": int(round_id),
        "attempt_id": int(attempt_id),
        "attempt_token": tok,
        "expected_client_id": str(expected_client_id),
        "model_version": str(model_version),
        "topology_fingerprint": str(topology_fingerprint),
        "booster_sha256": str(booster_sha256),
        "feature_contract_id": str(feature_contract_id),
        "num_trees": int(topo["num_trees"]),
        "total_leaves": int(topo["total_leaves"]),
        "scale_pos_weight": float(scale_pos_weight),
        "frozen_margins": bool(frozen_margins),
        "dp_enabled": bool(dp_enabled),
        "accumulation_dtype": str(accumulation_dtype),
        "include_occupancy": bool(eff_inc_occ),
        "transport_privacy_mode": str(eff_mode),
    }
    if bool(dp_enabled) and dp_config is not None:
        rng_mode = str(dp_config.get("dp_rng_mode", "csprng_os"))
        for key in _DP_SERVER_CONFIG_SCALAR_KEYS:
            if key in dp_config and dp_config[key] is not None:
                val = dp_config[key]
                if key == "dp_max_authorized_attempts":
                    cfg_dict[key] = int(val)
                elif key == "dp_mechanism":
                    cfg_dict[key] = normalize_dp_mechanism(val)
                elif key == "dp_privacy_adjacency":
                    cfg_dict[key] = normalize_dp_privacy_adjacency(val)
                elif key in ("dp_accountant", "dp_rng_mode", "dp_run_id"):
                    cfg_dict[key] = str(val)
                else:
                    cfg_dict[key] = float(val)
        if rng_mode == "csprng_os":
            for sk in _WIRE_FORBIDDEN_SEED_KEYS:
                if dp_config.get(sk) is not None:
                    raise ValueError(
                        f"ERR_DP_CONTRACT_MISMATCH: wire key '{sk}' is forbidden in csprng_os mode."
                    )
        elif rng_mode == "reproducible_research_seed":
            seed_val = dp_config.get("dp_reproducible_research_seed")
            if seed_val is not None:
                cfg_dict["dp_reproducible_research_seed"] = int(seed_val)
        else:
            raise ValueError(f"Unsupported dp_rng_mode {rng_mode!r}.")

    return RecordDict({"arrays": arrays, "config": ConfigRecord(cfg_dict)})


def decode_server_train_message_content(content: RecordDict) -> Tuple[lgb.Booster, Dict[str, Any]]:
    """
    Decodes and independently verifies the server-to-client broadcast Message content.
    Independently recomputes Booster SHA-256, topology fingerprint, and model version.
    """
    if "arrays" not in content or "config" not in content:
        raise ValueError("Server Message content must include 'arrays' and 'config' RecordDict entries.")
    arrays = content["arrays"]
    cfg = content["config"]

    required_cfg = (
        "contract_version",
        "round_id",
        "attempt_id",
        "attempt_token",
        "expected_client_id",
        "model_version",
        "topology_fingerprint",
        "booster_sha256",
        "feature_contract_id",
        "num_trees",
        "total_leaves",
        "scale_pos_weight",
        "frozen_margins",
        "dp_enabled",
        "accumulation_dtype",
        "transport_privacy_mode",
    )
    missing = [k for k in required_cfg if k not in cfg]
    if missing:
        raise ValueError(f"Server ConfigRecord missing required keys: {missing}")

    if "booster_bytes" not in arrays:
        raise ValueError("Server ArrayRecord missing 'booster_bytes'.")

    contract_version = str(cfg["contract_version"])
    if contract_version != NPA_PAYLOAD_CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported server contract_version '{contract_version}'; expected '{NPA_PAYLOAD_CONTRACT_VERSION}'."
        )
    feature_contract_id = str(cfg["feature_contract_id"])
    if feature_contract_id != NPA_FEATURE_CONTRACT_ID:
        raise ValueError(
            f"Incompatible feature_contract_id '{feature_contract_id}'; expected '{NPA_FEATURE_CONTRACT_ID}'."
        )
    round_id = cfg["round_id"]
    if isinstance(round_id, bool) or not isinstance(round_id, (int, np.integer)) or int(round_id) < 0:
        raise ValueError(f"Invalid broadcast round_id: {round_id!r}")

    attempt_id = cfg["attempt_id"]
    if isinstance(attempt_id, bool) or not isinstance(attempt_id, (int, np.integer)) or int(attempt_id) < 1:
        raise ValueError(f"Invalid broadcast attempt_id: {attempt_id!r}")

    attempt_token = cfg["attempt_token"]
    if not isinstance(attempt_token, str) or not attempt_token.strip():
        raise ValueError(f"Invalid broadcast attempt_token: {attempt_token!r}")

    raw_mode = str(cfg["transport_privacy_mode"])
    raw_dp = bool(cfg["dp_enabled"])
    raw_inc_occ = bool(cfg.get("include_occupancy", False))
    eff_mode, eff_inc_occ, is_priv_min = resolve_transport_privacy_mode(
        include_occupancy=raw_inc_occ,
        dp_enabled=raw_dp,
        transport_privacy_mode=raw_mode,
    )

    booster = deserialize_booster_from_uint8_array(
        arrays["booster_bytes"].numpy(),
        expected_sha256=str(cfg["booster_sha256"]),
    )

    actual_topo = inspect_ensemble_topology(booster)
    actual_fp = compute_booster_topology_fingerprint(booster)
    actual_mv = compute_model_version(booster)

    if int(actual_topo["num_trees"]) != int(cfg["num_trees"]) or int(actual_topo["total_leaves"]) != int(
        cfg["total_leaves"]
    ):
        raise ValueError(
            f"Reconstructed Booster tree/leaf counts ({actual_topo['num_trees']}, {actual_topo['total_leaves']}) "
            f"do not match broadcast ({cfg['num_trees']}, {cfg['total_leaves']})."
        )
    if actual_fp != str(cfg["topology_fingerprint"]):
        raise ValueError(
            f"Reconstructed topology_fingerprint mismatch: expected={cfg['topology_fingerprint']}, actual={actual_fp}."
        )
    if actual_mv != str(cfg["model_version"]):
        raise ValueError(
            f"Reconstructed model_version mismatch: expected={cfg['model_version']}, actual={actual_mv}."
        )

    decoded_cfg = {
        "contract_version": contract_version,
        "round_id": int(round_id),
        "attempt_id": int(attempt_id),
        "attempt_token": attempt_token,
        "expected_client_id": str(cfg["expected_client_id"]),
        "model_version": actual_mv,
        "topology_fingerprint": actual_fp,
        "booster_sha256": str(cfg["booster_sha256"]),
        "feature_contract_id": feature_contract_id,
        "num_trees": int(actual_topo["num_trees"]),
        "total_leaves": int(actual_topo["total_leaves"]),
        "scale_pos_weight": float(cfg["scale_pos_weight"]),
        "frozen_margins": bool(cfg["frozen_margins"]),
        "dp_enabled": raw_dp,
        "accumulation_dtype": str(cfg["accumulation_dtype"]),
        "include_occupancy": eff_inc_occ,
        "transport_privacy_mode": eff_mode,
        "privacy_minimal": is_priv_min,
    }
    if raw_dp:
        dp_rng_mode = str(cfg.get("dp_rng_mode", "csprng_os"))
        if dp_rng_mode == "csprng_os":
            bad_seeds = sorted(sk for sk in _WIRE_FORBIDDEN_SEED_KEYS if sk in cfg)
            if bad_seeds:
                raise ValueError(
                    f"ERR_DP_CONTRACT_MISMATCH: seed field(s) {bad_seeds} forbidden on wire in csprng_os mode."
                )
        dp_cfg_out: Dict[str, Any] = {}
        for key in _DP_SERVER_CONFIG_SCALAR_KEYS:
            if key in cfg:
                if key == "dp_mechanism":
                    dp_cfg_out[key] = normalize_dp_mechanism(cfg[key])
                elif key == "dp_privacy_adjacency":
                    dp_cfg_out[key] = normalize_dp_privacy_adjacency(cfg[key])
                else:
                    dp_cfg_out[key] = cfg[key]
        if dp_rng_mode == "reproducible_research_seed" and "dp_reproducible_research_seed" in cfg:
            dp_cfg_out["dp_reproducible_research_seed"] = int(cfg["dp_reproducible_research_seed"])
        decoded_cfg["dp_config"] = dp_cfg_out
    return booster, decoded_cfg


def _validate_dp_metadata_for_privacy_minimal(dp_meta: Any) -> Dict[str, Any]:
    if dp_meta is None:
        return {}
    if not isinstance(dp_meta, dict):
        raise ValueError(f"dp_metadata must be a dict, got {type(dp_meta)}.")
    bad_keys = sorted(set(dp_meta.keys()) - ALLOWED_DP_METADATA_PUBLIC_KEYS)
    if bad_keys:
        raise ValueError(
            f"Privacy-minimal transport forbids unapproved dp_metadata diagnostic keys: {bad_keys}"
        )
    cleaned: Dict[str, Any] = {}
    for k, v in dp_meta.items():
        if k in _WIRE_FORBIDDEN_SEED_KEYS:
            raise ValueError(f"Privacy-minimal transport forbids RNG seed field '{k}' in dp_metadata.")
        if isinstance(v, (list, tuple, dict, set, np.ndarray)):
            raise ValueError(
                f"Privacy-minimal transport forbids nested container/array values in dp_metadata['{k}']."
            )
        if v is not None and not isinstance(v, (bool, int, float, str)):
            raise ValueError(
                f"Privacy-minimal transport forbids non-scalar value type {type(v).__name__} in dp_metadata['{k}']."
            )
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"Privacy-minimal transport forbids non-finite float in dp_metadata['{k}']: {v!r}.")
        if k in ("dp_enabled", "frozen_margins") and not isinstance(v, bool):
            raise ValueError(f"dp_metadata['{k}'] must be bool, got {v!r}.")
        if k in ("num_trees", "scale_pos_weight") and v is None:
            raise ValueError(f"dp_metadata['{k}'] cannot be None.")
        if k in ("num_trees", "max_authorized_attempts", "attempts_spent") and v is not None and (
            isinstance(v, bool) or not isinstance(v, int)
        ):
            raise ValueError(f"dp_metadata['{k}'] must be non-bool int, got {v!r}.")
        if k == "mechanism" and v is not None:
            cleaned[str(k)] = normalize_dp_mechanism(v)
        elif k == "privacy_adjacency" and v is not None:
            cleaned[str(k)] = normalize_dp_privacy_adjacency(v)
        else:
            cleaned[str(k)] = v
    return cleaned


def encode_client_train_reply_content(
    stats: LocalLeafStatistics,
    include_occupancy: bool = True,
    client_compute_sec: float = 0.0,
    attempt_id: int = 1,
    attempt_token: Optional[str] = None,
    transport_privacy_mode: Optional[str] = None,
) -> RecordDict:
    """
    Serializes client sufficient statistics into Flower ArrayRecord/ConfigRecord/MetricRecord.

    When privacy-minimal transport is active (transport_privacy_mode='privacy_minimal',
    include_occupancy=False, or stats.dp_enabled=True):
      - ArrayRecord contains ONLY float64 'grad_sums' and 'hess_sums'.
      - MetricRecord is strictly empty (no grad_l2_norm, hess_sum, client_compute_sec,
        num_samples, visit_count, empty_leaf_count, or weighted_log_loss_*).
      - ConfigRecord contains only whitelisted public protocol identity/topology fields.
    """
    if isinstance(attempt_id, bool) or not isinstance(attempt_id, (int, np.integer)) or int(attempt_id) < 1:
        raise ValueError(f"attempt_id must be a positive integer >= 1, got {attempt_id!r}.")

    eff_mode, eff_inc_occ, is_priv_min = resolve_transport_privacy_mode(
        include_occupancy=include_occupancy,
        dp_enabled=bool(stats.dp_enabled),
        transport_privacy_mode=transport_privacy_mode,
    )

    g_raw = stats.grad_sums
    h_raw = stats.hess_sums
    if not isinstance(g_raw, np.ndarray) or g_raw.dtype != np.float64 or g_raw.ndim != 1:
        raise ValueError("Client stats.grad_sums must be a 1D float64 ndarray before encoding.")
    if not isinstance(h_raw, np.ndarray) or h_raw.dtype != np.float64 or h_raw.ndim != 1:
        raise ValueError("Client stats.hess_sums must be a 1D float64 ndarray before encoding.")

    payload_arrays: Dict[str, Array] = {
        "grad_sums": Array(g_raw.copy()),
        "hess_sums": Array(h_raw.copy()),
    }
    if eff_inc_occ:
        occ_raw = stats.occupancy
        if not isinstance(occ_raw, np.ndarray) or occ_raw.dtype != np.int64 or occ_raw.ndim != 1:
            raise ValueError("Client stats.occupancy must be a 1D int64 ndarray when included.")
        payload_arrays["occupancy"] = Array(occ_raw.copy())

    dp_meta_clean = (
        _validate_dp_metadata_for_privacy_minimal(stats.dp_metadata)
        if is_priv_min
        else dict(stats.dp_metadata or {})
    )

    cfg_dict: Dict[str, Any] = {
        "client_id": str(stats.client_id),
        "contract_version": str(stats.contract_version),
        "round_id": int(stats.round_id),
        "attempt_id": int(attempt_id),
        "attempt_token": str(attempt_token) if attempt_token is not None else "",
        "model_version": str(stats.model_version),
        "topology_fingerprint": str(stats.topology_fingerprint),
        "feature_contract_id": str(stats.feature_contract_id),
        "expected_leaf_length": int(stats.total_leaves),
        "accumulation_dtype": str(stats.accumulation_dtype),
        "num_trees": int(stats.num_trees),
        "total_leaves": int(stats.total_leaves),
        "leaf_counts_json": json.dumps([int(c) for c in stats.leaf_counts]),
        "tree_offsets_json": json.dumps([int(o) for o in stats.tree_offsets]),
        "scale_pos_weight": float(stats.scale_pos_weight),
        "frozen_margins_verified": bool(stats.frozen_margins_verified),
        "dp_enabled": bool(stats.dp_enabled),
        "dp_metadata_json": json.dumps(dp_meta_clean),
        "include_occupancy": bool(eff_inc_occ),
        "transport_privacy_mode": str(eff_mode),
    }

    if is_priv_min:
        # Defense-in-depth self-audit: never emit any sensitive scalar/metric on the wire
        bad_cfg = set(cfg_dict.keys()) - ALLOWED_PRIVACY_MINIMAL_CONFIG_KEYS
        if bad_cfg:
            raise ValueError(f"Unexpected ConfigRecord keys in privacy-minimal encoder: {sorted(bad_cfg)}")
        metrics = MetricRecord()
    else:
        metrics = MetricRecord(
            {
                "client_compute_sec": float(client_compute_sec),
                "grad_l2_norm": float(np.linalg.norm(stats.grad_sums)),
                "hess_sum": float(np.sum(stats.hess_sums)),
                "num_samples": int(stats.num_samples),
                "visit_count": int(stats.visit_count),
                "empty_leaf_count": int(stats.empty_leaf_count),
                "weighted_log_loss_sum": float(stats.weighted_log_loss_sum),
                "weighted_log_loss_mean": float(stats.weighted_log_loss_mean),
            }
        )

    return RecordDict({"arrays": ArrayRecord(payload_arrays), "config": ConfigRecord(cfg_dict), "metrics": metrics})


def _validate_exact_wire_vector(
    arr_obj: Array,
    name: str,
    expected_dtype: np.dtype,
    expected_length: int,
) -> np.ndarray:
    """Strictly validates dtype, dimensionality, exact length, and finiteness without casting."""
    raw = arr_obj.numpy()
    if not isinstance(raw, np.ndarray):
        raise ValueError(f"Wire Array '{name}' did not deserialize to np.ndarray (got {type(raw)}).")
    if raw.dtype != expected_dtype:
        raise ValueError(
            f"Wire Array '{name}' precision/dtype mismatch: expected {expected_dtype}, got {raw.dtype}."
        )
    if raw.ndim != 1:
        raise ValueError(f"Wire Array '{name}' must be 1D, got shape {raw.shape}.")
    if len(raw) != int(expected_length):
        raise ValueError(
            f"Wire Array '{name}' length mismatch: expected {int(expected_length)}, got {len(raw)}."
        )
    if np.issubdtype(expected_dtype, np.floating) and not np.all(np.isfinite(raw)):
        raise ValueError(f"Wire Array '{name}' contains NaN or infinite values.")
    if expected_dtype == np.int64 and np.any(raw < 0):
        raise ValueError(f"Wire Array '{name}' contains negative integer entries.")
    return np.array(raw, copy=True)


def decode_client_train_reply_content(
    content: RecordDict,
    strict_privacy_minimal: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Decodes a client reply RecordDict back into the authoritative payload dictionary
    validated by npa_fl.common.payload_validator.validate_client_payload().

    Enforces exact numpy dtypes (float64 for grad/hess, int64 for occupancy) at decode time
    with zero automatic float32/int32/uint conversion, and rejects forbidden metadata when
    strict_privacy_minimal is enabled by the server.
    """
    if "arrays" not in content or "config" not in content:
        raise ValueError("Client reply RecordDict must include 'arrays' and 'config'.")

    arrays = content["arrays"]
    cfg = content["config"]
    metrics = content["metrics"] if "metrics" in content else MetricRecord()

    for key_map in (arrays, cfg, metrics):
        for k in key_map.keys():
            if k in PROHIBITED_WIRE_CONFIG_KEYS:
                raise ValueError(f"Prohibited borrower-level field '{k}' detected in client wire message.")

    if "grad_sums" not in arrays or "hess_sums" not in arrays:
        raise ValueError("Client ArrayRecord missing required 'grad_sums' or 'hess_sums'.")

    required_cfg_keys = (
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
        "leaf_counts_json",
        "tree_offsets_json",
        "scale_pos_weight",
        "frozen_margins_verified",
        "dp_enabled",
    )
    missing_cfg = [k for k in required_cfg_keys if k not in cfg]
    if missing_cfg:
        raise ValueError(f"Client ConfigRecord missing required keys: {missing_cfg}")

    try:
        raw_lc = json.loads(str(cfg["leaf_counts_json"]))
        raw_to = json.loads(str(cfg["tree_offsets_json"]))
        dp_metadata = json.loads(str(cfg.get("dp_metadata_json", "{}")))
    except Exception as exc:
        raise ValueError(f"Invalid JSON metadata in client ConfigRecord: {exc}") from exc

    if not isinstance(raw_lc, list) or not all(not isinstance(x, bool) and isinstance(x, int) for x in raw_lc):
        raise ValueError("leaf_counts_json must decode to a list of non-bool integers.")
    if not isinstance(raw_to, list) or not all(not isinstance(x, bool) and isinstance(x, int) for x in raw_to):
        raise ValueError("tree_offsets_json must decode to a list of non-bool integers.")
    if not isinstance(dp_metadata, dict):
        raise ValueError(f"dp_metadata_json must decode to a JSON object, got {type(dp_metadata).__name__}.")
    leaf_counts = [int(x) for x in raw_lc]
    tree_offsets = [int(x) for x in raw_to]

    total_leaves_raw = cfg["total_leaves"]
    exp_len_raw = cfg["expected_leaf_length"]
    if (
        isinstance(total_leaves_raw, bool)
        or not isinstance(total_leaves_raw, (int, np.integer))
        or isinstance(exp_len_raw, bool)
        or not isinstance(exp_len_raw, (int, np.integer))
        or int(total_leaves_raw) <= 0
        or int(total_leaves_raw) != int(exp_len_raw)
    ):
        raise ValueError(
            f"Invalid wire leaf dimensions: total_leaves={total_leaves_raw!r}, expected_leaf_length={exp_len_raw!r}."
        )
    expected_len = int(total_leaves_raw)

    # Strict decode-time dtype & finiteness checks (before any downstream validation)
    grad_arr = _validate_exact_wire_vector(arrays["grad_sums"], "grad_sums", np.float64, expected_len)
    hess_arr = _validate_exact_wire_vector(arrays["hess_sums"], "hess_sums", np.float64, expected_len)

    # Reject unexpected wire container keys across BOTH privacy-minimal and legacy modes
    extra_cfg = sorted(set(cfg.keys()) - ALLOWED_PRIVACY_MINIMAL_CONFIG_KEYS)
    if extra_cfg:
        raise ValueError(f"Client reply ConfigRecord contains unwhitelisted keys: {extra_cfg}")

    # Server expectation overrides any untrusted client privacy flag
    wire_priv_min = bool(strict_privacy_minimal) if strict_privacy_minimal is not None else (
        bool(cfg["dp_enabled"])
        or (str(cfg.get("transport_privacy_mode", "")) == NPA_TRANSPORT_MODE_PRIVACY_MINIMAL)
        or (not bool(cfg.get("include_occupancy", True)))
    )

    if wire_priv_min:
        if len(metrics) > 0:
            raise ValueError(
                f"Privacy-minimal policy requires empty MetricRecord, got forbidden keys: {sorted(metrics.keys())}"
            )
        extra_arr = sorted(set(arrays.keys()) - {"grad_sums", "hess_sums"})
        if extra_arr:
            raise ValueError(
                f"Privacy-minimal policy forbids non-optimization arrays in ArrayRecord: {extra_arr}"
            )
        sensitive_in_cfg = sorted(k for k in PRIVACY_MINIMAL_FORBIDDEN_FIELDS if k in cfg)
        if sensitive_in_cfg:
            raise ValueError(
                f"Privacy-minimal policy detected sensitive fields in ConfigRecord: {sensitive_in_cfg}"
            )
        _validate_dp_metadata_for_privacy_minimal(dp_metadata)
        if bool(cfg.get("include_occupancy", False)):
            raise ValueError("Client cannot assert include_occupancy=True under server privacy-minimal policy.")
    else:
        extra_legacy_arr = sorted(set(arrays.keys()) - {"grad_sums", "hess_sums", "occupancy"})
        if extra_legacy_arr:
            raise ValueError(
                f"Legacy client ArrayRecord forbids unexpected array keys: {extra_legacy_arr}"
            )
        extra_legacy_metrics = sorted(set(metrics.keys()) - ALLOWED_LEGACY_METRIC_KEYS)
        if extra_legacy_metrics:
            raise ValueError(
                f"Legacy client MetricRecord forbids unexpected metric keys: {extra_legacy_metrics}"
            )

    payload: Dict[str, Any] = {
        "client_id": cfg["client_id"],
        "contract_version": cfg["contract_version"],
        "round_id": cfg["round_id"],
        "model_version": cfg["model_version"],
        "topology_fingerprint": cfg["topology_fingerprint"],
        "feature_contract_id": cfg["feature_contract_id"],
        "expected_leaf_length": expected_len,
        "accumulation_dtype": cfg["accumulation_dtype"],
        "num_trees": cfg["num_trees"],
        "total_leaves": expected_len,
        "leaf_counts": leaf_counts,
        "tree_offsets": tree_offsets,
        "scale_pos_weight": cfg["scale_pos_weight"],
        "frozen_margins_verified": cfg["frozen_margins_verified"],
        "dp_enabled": cfg["dp_enabled"],
        "grad_sums": grad_arr,
        "hess_sums": hess_arr,
        "dp_metadata": dp_metadata,
        "_wire_array_keys": sorted(arrays.keys()),
        "_wire_config_keys": sorted(cfg.keys()),
        "_wire_metrics_keys": sorted(metrics.keys()),
    }
    if "attempt_id" in cfg:
        payload["attempt_id"] = cfg["attempt_id"]
    if "attempt_token" in cfg:
        payload["attempt_token"] = str(cfg["attempt_token"])
    if "include_occupancy" in cfg:
        payload["include_occupancy"] = bool(cfg["include_occupancy"])
    if "transport_privacy_mode" in cfg:
        payload["transport_privacy_mode"] = str(cfg["transport_privacy_mode"])

    if "occupancy" in arrays:
        if wire_priv_min:
            raise ValueError("Privacy-minimal policy forbids 'occupancy' in ArrayRecord.")
        payload["occupancy"] = _validate_exact_wire_vector(
            arrays["occupancy"], "occupancy", np.int64, expected_len
        )

    if not wire_priv_min:
        if "client_compute_sec" in metrics:
            payload["client_compute_sec"] = float(metrics["client_compute_sec"])
        if "grad_l2_norm" in metrics:
            payload["grad_l2_norm"] = float(metrics["grad_l2_norm"])
        if "hess_sum" in metrics:
            payload["hess_sum"] = float(metrics["hess_sum"])
        if "num_samples" in metrics:
            payload["num_samples"] = int(metrics["num_samples"])
        if "visit_count" in metrics:
            payload["visit_count"] = int(metrics["visit_count"])
        if "empty_leaf_count" in metrics:
            payload["empty_leaf_count"] = int(metrics["empty_leaf_count"])
        if "weighted_log_loss_sum" in metrics:
            payload["weighted_log_loss_sum"] = float(metrics["weighted_log_loss_sum"])
        if "weighted_log_loss_mean" in metrics:
            payload["weighted_log_loss_mean"] = float(metrics["weighted_log_loss_mean"])

    return payload


def measure_message_transport_bytes(msg: Message) -> Dict[str, int]:
    """
    Measures both exact serialized Flower Protobuf message bytes on the wire and
    underlying raw NumPy array bytes so transport overhead is reported accurately.
    """
    proto_bytes = len(message_to_proto(msg).SerializeToString())
    raw_array_bytes = 0
    if msg.has_content() and "arrays" in msg.content:
        for arr in msg.content["arrays"].values():
            raw_array_bytes += int(arr.numpy().nbytes)
    return {
        "serialized_proto_bytes": int(proto_bytes),
        "raw_array_bytes": int(raw_array_bytes),
    }
