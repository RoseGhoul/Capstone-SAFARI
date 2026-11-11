import builtins
import contextlib
from enum import Enum
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import lightgbm as lgb
import numpy as np
import pandas as pd

from app_fl.client.model_manager import (
    extract_tree_topology_signature,
    load_baseline_booster,
    parse_lgbm_model_string,
    save_booster_artifacts,
)
from app_fl.common.config import (
    APP_MODEL_B_FEATURES,
    BASELINE_PKL_PATH,
    BASELINE_REGISTRY_DIR,
    BASELINE_TXT_PATH,
    CATEGORICAL_VOCABS,
    FEDERATED_REGISTRY_DIR,
    MODELS_ROOT,
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.dp_accountant import (
    DEFAULT_RDP_ORDERS,
    compute_single_gaussian_rdp,
    compute_two_release_gaussian_rdp,
    rdp_to_epsilon,
)
from app_fl.common.logging import get_fl_logger
from app_fl.common.schemas import (
    DPClassification,
    ModelPromotionStatus,
    ModelVersionMetadata,
)
from app_fl.server.validation import (
    MAX_VALIDATION_PR_AUC_DROP,
    MAX_VALIDATION_RECALL_01_DROP,
    MIN_VALIDATION_ROC_AUC,
)

logger = get_fl_logger("ModelRegistry")

EXPECTED_CATEGORICAL_VOCABS: List[List[str]] = [
    CATEGORICAL_VOCABS[col] for col in APP_MODEL_B_FEATURES if col in CATEGORICAL_VOCABS
]


def _is_valid_finite_number(val: Any) -> bool:
    """Returns True iff val is an int or float (excluding bool) and is finite."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


SAFE_MODEL_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _validate_safe_model_version(version: Any) -> str:
    """
    Strictly validates that a model version identifier contains no path separators,
    traversal sequences ('..'), absolute path indicators, null bytes, or unexpected formats (L-04).
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError(
            f"Invalid model version identifier: expected non-empty string, got {type(version).__name__}."
        )
    clean_v = version.strip()
    if "/" in clean_v or "\\" in clean_v:
        raise ValueError(f"Path separator detected in model version '{clean_v}'. Path traversal is rejected.")
    if ".." in clean_v:
        raise ValueError(f"Directory traversal sequence ('..') detected in model version '{clean_v}'.")
    if ":" in clean_v or "\0" in clean_v:
        raise ValueError(f"Invalid character detected in model version '{clean_v}'.")
    if clean_v in (".", ".."):
        raise ValueError(f"Reserved relative path indicator '{clean_v}' cannot be a model version.")
    if not SAFE_MODEL_VERSION_PATTERN.match(clean_v):
        raise ValueError(
            f"Unexpected model version format '{clean_v}': must match alphanumeric and standard delimiters without traversal."
        )
    return clean_v


def _resolve_and_constrain_path(base_dir: Union[str, Path], sub_path: str) -> str:
    """
    Resolves sub_path strictly within base_dir and verifies that the canonical resolved path
    is strictly a descendant of base_dir, preventing directory traversal and symlink escapes (L-04).
    """
    clean_sub = _validate_safe_model_version(sub_path)
    abs_base = os.path.realpath(os.path.abspath(str(base_dir)))
    joined = os.path.join(abs_base, clean_sub)
    abs_joined = os.path.realpath(os.path.abspath(joined))
    try:
        common = os.path.commonpath([abs_base, abs_joined])
    except ValueError:
        raise ValueError(f"Path escape detected: '{clean_sub}' resolves outside '{base_dir}'.")
    if common != abs_base or abs_joined == abs_base:
        raise ValueError(f"Path escape detected: '{clean_sub}' resolves outside authorized directory '{base_dir}'.")
    return abs_joined


def _verify_ancestor_dp_metadata(
    ancestor_version: str,
    parent_meta: Dict[str, Any],
    p_entry: Dict[str, Any],
    expected_prefix_eps: Optional[float],
    expected_dp_mode: str,
    expected_adjacency_type: str,
    is_modern_context: bool,
    acct_state: Dict[str, Any],
) -> List[str]:
    """
    Rigorously verifies an intermediate ancestor's own differential privacy metadata (L-02):
    - Session and round identity consistency against matched ledger entry
    - Mode, adjacency, and privacy reference version
    - Noise multiplier, delta, and max_epsilon values
    - Clipping norms and sensitivity parameters
    - Cumulative epsilon against ledger prefix and recomputed prefix RDP
    - Budget non-exhaustion
    """
    reasons: List[str] = []
    p_dp = parent_meta.get("dp_metadata")
    if not isinstance(p_dp, dict) or not p_dp.get("dp_enabled"):
        reasons.append(f"Ancestor model '{ancestor_version}' does not have valid differential privacy metadata.")
        return reasons

    # dp_mode, adjacency, privacy_reference_version
    if p_dp.get("dp_mode") != expected_dp_mode:
        reasons.append(
            f"Ancestor model '{ancestor_version}' dp_mode '{p_dp.get('dp_mode')}' mismatches candidate '{expected_dp_mode}'."
        )
    p_adj = p_dp.get("adjacency_type")
    if p_adj and p_adj != expected_adjacency_type:
        reasons.append(
            f"Ancestor model '{ancestor_version}' adjacency_type '{p_adj}' mismatches candidate '{expected_adjacency_type}'."
        )
    p_ref = p_dp.get("privacy_reference_version")
    if p_ref != "APP_B_v1":
        reasons.append(
            f"Ancestor model '{ancestor_version}' privacy_reference_version '{p_ref}' != 'APP_B_v1'."
        )
    if p_dp.get("budget_exhausted") is not False:
        reasons.append(
            f"Ancestor model '{ancestor_version}' budget is marked exhausted or invalid (budget_exhausted={p_dp.get('budget_exhausted')})."
        )

    # Session & round identity check
    p_sess = p_dp.get("session_id")
    p_rid = p_dp.get("round_id")
    l_sess = p_entry.get("session_id")
    l_rid = p_entry.get("round_id")
    anc_is_modern = bool(p_sess or p_rid or l_sess or l_rid or is_modern_context)

    if anc_is_modern:
        if not p_sess or not isinstance(p_sess, str) or not p_sess.strip():
            reasons.append(f"Modern ancestor '{ancestor_version}' dp_metadata is missing non-empty session_id.")
        if not p_rid or not isinstance(p_rid, str) or not p_rid.strip():
            reasons.append(f"Modern ancestor '{ancestor_version}' dp_metadata is missing non-empty round_id.")
        if not l_sess or not isinstance(l_sess, str) or not l_sess.strip():
            reasons.append(f"Modern ancestor '{ancestor_version}' ledger entry is missing non-empty session_id.")
        if not l_rid or not isinstance(l_rid, str) or not l_rid.strip():
            reasons.append(f"Modern ancestor '{ancestor_version}' ledger entry is missing non-empty round_id.")
        if p_sess and l_sess and p_sess != l_sess:
            reasons.append(f"Ancestor model '{ancestor_version}' dp_metadata session_id ('{p_sess}') mismatches ledger ('{l_sess}').")
        if p_rid and l_rid and p_rid != l_rid:
            reasons.append(f"Ancestor model '{ancestor_version}' dp_metadata round_id ('{p_rid}') mismatches ledger ('{l_rid}').")

        p_ra = p_dp.get("round_accounting")
        if isinstance(p_ra, dict):
            ra_sess = p_ra.get("session_id")
            ra_rid = p_ra.get("round_id")
            if ra_sess and p_sess and ra_sess != p_sess:
                reasons.append(f"Ancestor model '{ancestor_version}' round_accounting session_id ('{ra_sess}') mismatches dp_metadata ('{p_sess}').")
            if ra_rid and p_rid and ra_rid != p_rid:
                reasons.append(f"Ancestor model '{ancestor_version}' round_accounting round_id ('{ra_rid}') mismatches dp_metadata ('{p_rid}').")
    else:
        if p_sess and l_sess and p_sess != l_sess:
            reasons.append(f"Legacy ancestor '{ancestor_version}' session_id mismatch: '{p_sess}' != '{l_sess}'.")
        if p_rid and l_rid and p_rid != l_rid:
            reasons.append(f"Legacy ancestor '{ancestor_version}' round_id mismatch: '{p_rid}' != '{l_rid}'.")

    # Noise multiplier
    p_nm = p_dp.get("noise_multiplier")
    l_nm = p_entry.get("noise_multiplier")
    if not _is_valid_finite_number(p_nm) or float(p_nm) <= 0.0:
        reasons.append(f"Ancestor model '{ancestor_version}' has invalid noise_multiplier '{p_nm}'.")
    elif _is_valid_finite_number(l_nm) and abs(float(p_nm) - float(l_nm)) > 1e-9:
        reasons.append(f"Ancestor model '{ancestor_version}' dp_metadata noise_multiplier ({p_nm}) mismatches ledger ({l_nm}).")

    # Delta
    p_delta = p_dp.get("delta")
    l_delta = p_entry.get("delta", acct_state.get("delta"))
    if not _is_valid_finite_number(p_delta) or not (0.0 < float(p_delta) < 1.0):
        reasons.append(f"Ancestor model '{ancestor_version}' has invalid delta '{p_delta}'.")
    elif _is_valid_finite_number(l_delta) and abs(float(p_delta) - float(l_delta)) > 1e-12:
        reasons.append(f"Ancestor model '{ancestor_version}' dp_metadata delta ({p_delta}) mismatches ledger ({l_delta}).")

    # Max epsilon
    p_max_eps = p_dp.get("max_epsilon", p_dp.get("max_epsilon_budget"))
    l_max_eps = p_entry.get("max_epsilon", p_entry.get("max_epsilon_budget", acct_state.get("max_epsilon")))
    if not _is_valid_finite_number(p_max_eps) or float(p_max_eps) <= 0.0:
        reasons.append(f"Ancestor model '{ancestor_version}' has invalid max_epsilon '{p_max_eps}'.")
    elif _is_valid_finite_number(l_max_eps) and abs(float(p_max_eps) - float(l_max_eps)) > 1e-9:
        reasons.append(f"Ancestor model '{ancestor_version}' dp_metadata max_epsilon ({p_max_eps}) mismatches ledger ({l_max_eps}).")

    # Clipping and sensitivities
    if expected_dp_mode == "record_level":
        for param in ("clip_norm_g", "clip_norm_h", "sigma_g", "sigma_h", "delta_2_g", "delta_2_h"):
            dp_v = p_dp.get(param)
            l_v = p_entry.get(param)
            if not _is_valid_finite_number(dp_v) or float(dp_v) <= 0.0:
                reasons.append(f"Ancestor model '{ancestor_version}' has invalid {param} '{dp_v}'.")
            elif _is_valid_finite_number(l_v) and abs(float(dp_v) - float(l_v)) > 1e-5:
                reasons.append(f"Ancestor model '{ancestor_version}' dp_metadata {param} ({dp_v}) mismatches ledger ({l_v}).")
    elif expected_dp_mode == "client_level":
        for param in ("clip_norm_g", "sigma_g", "delta_2_g"):
            dp_v = p_dp.get(param)
            l_v = p_entry.get(param)
            if not _is_valid_finite_number(dp_v) or float(dp_v) <= 0.0:
                reasons.append(f"Ancestor model '{ancestor_version}' has invalid {param} '{dp_v}'.")
            elif _is_valid_finite_number(l_v) and abs(float(dp_v) - float(l_v)) > 1e-5:
                reasons.append(f"Ancestor model '{ancestor_version}' dp_metadata {param} ({dp_v}) mismatches ledger ({l_v}).")

    # Cumulative epsilon vs ledger and recomputed prefix
    p_ceps = p_dp.get("cumulative_epsilon")
    l_ceps = p_entry.get("cumulative_epsilon")
    if not _is_valid_finite_number(p_ceps) or float(p_ceps) <= 0.0:
        reasons.append(f"Ancestor model '{ancestor_version}' has invalid cumulative_epsilon '{p_ceps}'.")
    else:
        if _is_valid_finite_number(l_ceps) and abs(float(p_ceps) - float(l_ceps)) > 1e-4:
            reasons.append(f"Ancestor model '{ancestor_version}' dp_metadata cumulative_epsilon ({p_ceps}) mismatches ledger ({l_ceps}) > 1e-4.")
        if expected_prefix_eps is not None:
            if abs(float(p_ceps) - expected_prefix_eps) > 1e-4:
                reasons.append(
                    f"Ancestor model '{ancestor_version}' cumulative_epsilon ({float(p_ceps):.6f}) "
                    f"mismatches recomputed prefix cumulative_epsilon ({expected_prefix_eps:.6f}) > 1e-4."
                )
        if _is_valid_finite_number(p_max_eps) and float(p_ceps) > float(p_max_eps) + 1e-9:
            reasons.append(
                f"Ancestor model '{ancestor_version}' cumulative_epsilon ({float(p_ceps):.6f}) exceeds max_epsilon ({float(p_max_eps):.6f})."
            )

    return reasons


def _verify_baseline_seed_provenance(
    models_root: Optional[Union[str, Path]],
    seed_version: str,
    parent_meta: Optional[Dict[str, Any]],
) -> Tuple[bool, Optional[str]]:
    """
    Rigorously verifies that an ancestor claiming to be a baseline-equivalent seed
    is a genuine, verified Round-0 federated copy of the trusted fixed baseline prior APP_B_v1.

    Fails closed if:
    1. models_root is missing or not a valid directory.
    2. seed_version is not "APP_FL_v1" (the only authorized Round-0 seed version).
    3. parent_meta is not a valid dict.
    4. parent_meta training_round != 0.
    5. parent_meta training_method != "federated_seed_from_baseline".
    6. parent_meta parent_model_version != "APP_B_v1".
    7. parent_meta claims dp_enabled is True.
    8. Any serving-relevant artifact (model.txt or model.pkl) is missing for either
       APP_B_v1 or APP_FL_v1.
    9. SHA-256 of APP_FL_v1/model.txt does not match APP_B_v1/model.txt.
    10. SHA-256 of APP_FL_v1/model.pkl does not match APP_B_v1/model.pkl.
    """
    if models_root is None or not os.path.isdir(str(models_root)):
        return False, "Cannot verify baseline seed provenance without valid models_root directory."
    try:
        clean_seed = _validate_safe_model_version(seed_version)
    except ValueError as exc:
        return False, f"Invalid baseline seed version identifier: {exc}"
    if clean_seed != "APP_FL_v1":
        return False, f"Unauthorized baseline seed version '{clean_seed}'; only 'APP_FL_v1' may serve as Round-0 baseline seed."
    if not isinstance(parent_meta, dict):
        return False, f"Missing or invalid metadata dictionary for baseline seed '{clean_seed}'."
    if parent_meta.get("training_round") != 0 or isinstance(parent_meta.get("training_round"), bool):
        return False, f"Baseline seed '{clean_seed}' training_round ({parent_meta.get('training_round')}) != 0."
    if parent_meta.get("training_method") != "federated_seed_from_baseline":
        return False, f"Baseline seed '{clean_seed}' training_method ('{parent_meta.get('training_method')}') != 'federated_seed_from_baseline'."
    if parent_meta.get("parent_model_version") != "APP_B_v1":
        return False, f"Baseline seed '{clean_seed}' parent_model_version ('{parent_meta.get('parent_model_version')}') != 'APP_B_v1'."
    if parent_meta.get("dp_enabled") is True or (
        isinstance(parent_meta.get("dp_metadata"), dict) and parent_meta.get("dp_metadata").get("dp_enabled") is True
    ):
        return False, f"Baseline seed '{clean_seed}' cannot claim dp_enabled=True."

    try:
        base_dir = _resolve_and_constrain_path(os.path.join(str(models_root), "baseline"), "APP_B_v1")
        seed_dir = _resolve_and_constrain_path(os.path.join(str(models_root), "federated"), clean_seed)
    except Exception as exc:
        return False, f"Path constraint violation for baseline seed: {exc}"

    base_txt = os.path.join(base_dir, "model.txt")
    seed_txt = os.path.join(seed_dir, "model.txt")
    base_pkl = os.path.join(base_dir, "model.pkl")
    seed_pkl = os.path.join(seed_dir, "model.pkl")

    if not os.path.exists(base_txt):
        return False, f"Fixed baseline model.txt missing at '{base_txt}'."
    if not os.path.exists(seed_txt):
        return False, f"Baseline seed model.txt missing at '{seed_txt}'."
    if not os.path.exists(base_pkl):
        return False, f"Fixed baseline model.pkl missing at '{base_pkl}'."
    if not os.path.exists(seed_pkl):
        return False, f"Baseline seed model.pkl missing at '{seed_pkl}'."

    try:
        with open(seed_txt, "rb") as f1, open(base_txt, "rb") as f2:
            if hashlib.sha256(f1.read()).hexdigest() != hashlib.sha256(f2.read()).hexdigest():
                return False, f"Baseline seed '{clean_seed}' model.txt SHA-256 does not match APP_B_v1 model.txt."
        with open(seed_pkl, "rb") as f1, open(base_pkl, "rb") as f2:
            if hashlib.sha256(f1.read()).hexdigest() != hashlib.sha256(f2.read()).hexdigest():
                return False, f"Baseline seed '{clean_seed}' model.pkl SHA-256 does not match APP_B_v1 model.pkl."
    except Exception as exc:
        return False, f"Error verifying artifact hashes for baseline seed '{clean_seed}': {exc}"

    return True, None


def classify_and_verify_dp_metadata(
    metadata: Optional[Dict[str, Any]],
    booster: Optional[lgb.Booster] = None,
    models_root: Optional[str] = None,
    dp_state_path: Optional[str] = None,
    require_accountant_state: bool = True,
    strict_artifact_check: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """
    Phase 3B (Part A): Strict Differential Privacy Metadata Classifier and Verifier.

    Classifies a model into one of four mutually exclusive categories:
      1. NON_DP
      2. RECORD_LEVEL_DP
      3. CLIENT_LEVEL_DP
      4. INVALID_DP_METADATA

    Does NOT trust `dp_enabled=True` alone. Verifies mathematical bounds, adjacency
    consistency, explicit centralized APP_B_v1 prior conditioning, round_accounting
    lineage, persistent RDP accountant ledger agreement, and (for Record-Level DP)
    zeroed private leaf_count arrays in the serialized LightGBM Booster.
    Never silently repairs invalid or incomplete metadata.
    """
    if metadata is None:
        return DPClassification.NON_DP.value, {
            "classification": DPClassification.NON_DP.value,
            "valid": True,
            "dp_enabled": False,
            "dp_mode": "off",
            "formal_dp_guarantee": False,
            "reasons": [],
        }

    if not isinstance(metadata, dict):
        return DPClassification.INVALID_DP_METADATA.value, {
            "classification": DPClassification.INVALID_DP_METADATA.value,
            "valid": False,
            "dp_enabled": False,
            "dp_mode": "unknown",
            "reasons": ["Metadata passed to classify_and_verify_dp_metadata must be a dict."],
        }

    # Support passing either full ModelVersionMetadata dict or inner dp_metadata dict directly
    if (
        "dp_metadata" in metadata
        or "differential_privacy" in metadata
        or "model_version" in metadata
        or "promotion_status" in metadata
    ):
        model_meta = metadata
        dp_meta = (
            metadata.get("dp_metadata")
            if "dp_metadata" in metadata
            else metadata.get("differential_privacy")
        )
    else:
        model_meta = {}
        dp_meta = metadata

    model_version = model_meta.get("model_version")
    if model_version is not None:
        try:
            _validate_safe_model_version(model_version)
        except ValueError as exc:
            return DPClassification.INVALID_DP_METADATA.value, {
                "classification": DPClassification.INVALID_DP_METADATA.value,
                "valid": False,
                "dp_enabled": bool(isinstance(dp_meta, dict) and dp_meta.get("dp_enabled")),
                "dp_mode": str(dp_meta.get("dp_mode", "unknown") if isinstance(dp_meta, dict) else "unknown"),
                "reasons": [str(exc)],
            }
    training_method = str(model_meta.get("training_method", ""))

    # 1. Handle absent or empty dp_metadata (e.g., legacy NON_DP models)
    if dp_meta is None or (isinstance(dp_meta, dict) and len(dp_meta) == 0):
        if training_method.startswith("FedGBDT-DP-"):
            return DPClassification.INVALID_DP_METADATA.value, {
                "classification": DPClassification.INVALID_DP_METADATA.value,
                "valid": False,
                "dp_enabled": False,
                "dp_mode": "off",
                "reasons": [
                    f"Model training_method '{training_method}' claims DP training, but dp_metadata is missing."
                ],
            }
        return DPClassification.NON_DP.value, {
            "classification": DPClassification.NON_DP.value,
            "valid": True,
            "dp_enabled": False,
            "dp_mode": "off",
            "formal_dp_guarantee": False,
            "reasons": [],
        }

    if not isinstance(dp_meta, dict):
        return DPClassification.INVALID_DP_METADATA.value, {
            "classification": DPClassification.INVALID_DP_METADATA.value,
            "valid": False,
            "dp_enabled": False,
            "dp_mode": "unknown",
            "reasons": ["dp_metadata must be a dictionary when present."],
        }

    dp_enabled_raw = dp_meta.get("dp_enabled")
    dp_mode_raw = dp_meta.get("dp_mode", "off")

    if not isinstance(dp_enabled_raw, bool):
        return DPClassification.INVALID_DP_METADATA.value, {
            "classification": DPClassification.INVALID_DP_METADATA.value,
            "valid": False,
            "dp_enabled": False,
            "dp_mode": str(dp_mode_raw),
            "reasons": ["dp_metadata['dp_enabled'] must be an explicit boolean (True or False)."],
        }

    # 2. Handle explicit NON_DP models (dp_enabled == False)
    if dp_enabled_raw is False:
        reasons_non_dp: List[str] = []
        if dp_mode_raw not in ("off", "none", None):
            reasons_non_dp.append(
                f"Inconsistent dp_metadata: dp_enabled is False but dp_mode is '{dp_mode_raw}'."
            )
        if dp_meta.get("formal_dp_guarantee") is True:
            reasons_non_dp.append(
                "Inconsistent dp_metadata: dp_enabled is False but formal_dp_guarantee is True."
            )
        cum_eps_non_dp = dp_meta.get("cumulative_epsilon")
        if _is_valid_finite_number(cum_eps_non_dp) and float(cum_eps_non_dp) > 0.0:
            reasons_non_dp.append(
                f"Inconsistent dp_metadata: dp_enabled is False but cumulative_epsilon={cum_eps_non_dp} > 0."
            )
        if training_method.startswith("FedGBDT-DP-"):
            reasons_non_dp.append(
                f"Inconsistent metadata: training_method '{training_method}' claims DP while dp_enabled is False."
            )
        if reasons_non_dp:
            return DPClassification.INVALID_DP_METADATA.value, {
                "classification": DPClassification.INVALID_DP_METADATA.value,
                "valid": False,
                "dp_enabled": False,
                "dp_mode": str(dp_mode_raw),
                "reasons": reasons_non_dp,
            }
        return DPClassification.NON_DP.value, {
            "classification": DPClassification.NON_DP.value,
            "valid": True,
            "dp_enabled": False,
            "dp_mode": "off",
            "formal_dp_guarantee": False,
            "reasons": [],
        }

    # 3. dp_enabled is True: Verify Record-Level or Client-Level DP rigorously
    reasons: List[str] = []
    dp_mode = str(dp_mode_raw)
    if dp_mode not in ("record_level", "client_level"):
        reasons.append(
            f"Invalid dp_mode '{dp_mode}' when dp_enabled=True; must be 'record_level' or 'client_level'."
        )
        return DPClassification.INVALID_DP_METADATA.value, {
            "classification": DPClassification.INVALID_DP_METADATA.value,
            "valid": False,
            "dp_enabled": True,
            "dp_mode": dp_mode,
            "reasons": reasons,
        }

    required_fields = (
        "adjacency_model",
        "adjacency_type",
        "noise_multiplier",
        "delta",
        "cumulative_epsilon",
        "rounds_accounted",
        "prior_model_version",
        "round_accounting",
        "budget_exhausted",
    )
    for req_field in required_fields:
        if req_field not in dp_meta or dp_meta[req_field] is None:
            reasons.append(f"Missing required DP metadata field: '{req_field}'.")

    max_eps_raw = dp_meta.get("max_epsilon", dp_meta.get("max_epsilon_budget"))
    if max_eps_raw is None:
        reasons.append("Missing required DP metadata field: 'max_epsilon' (or 'max_epsilon_budget').")

    # Verify numeric bounds
    noise_multiplier = dp_meta.get("noise_multiplier")
    if not _is_valid_finite_number(noise_multiplier) or float(noise_multiplier) <= 0.0:
        reasons.append(f"Invalid noise_multiplier '{noise_multiplier}': must be finite float > 0.")

    delta = dp_meta.get("delta")
    if not _is_valid_finite_number(delta) or not (0.0 < float(delta) < 1.0):
        reasons.append(f"Invalid delta '{delta}': must satisfy 0 < delta < 1.")

    if not _is_valid_finite_number(max_eps_raw) or float(max_eps_raw) <= 0.0:
        reasons.append(f"Invalid max_epsilon '{max_eps_raw}': must be finite float > 0.")

    cum_eps = dp_meta.get("cumulative_epsilon")
    if not _is_valid_finite_number(cum_eps) or float(cum_eps) <= 0.0:
        reasons.append(f"Invalid cumulative_epsilon '{cum_eps}': must be finite float > 0.")
    elif _is_valid_finite_number(max_eps_raw) and float(cum_eps) > float(max_eps_raw):
        reasons.append(
            f"Privacy budget exceeded: cumulative_epsilon ({float(cum_eps):.6f}) > max_epsilon ({float(max_eps_raw):.6f})."
        )

    # Check both max_epsilon and max_epsilon_budget if both are supplied
    if (
        "max_epsilon" in dp_meta
        and "max_epsilon_budget" in dp_meta
        and _is_valid_finite_number(dp_meta["max_epsilon"])
        and _is_valid_finite_number(dp_meta["max_epsilon_budget"])
    ):
        if abs(float(dp_meta["max_epsilon"]) - float(dp_meta["max_epsilon_budget"])) > 1e-9:
            reasons.append(
                f"Inconsistent max_epsilon ({dp_meta['max_epsilon']}) vs max_epsilon_budget ({dp_meta['max_epsilon_budget']})."
            )

    rounds_accounted = dp_meta.get("rounds_accounted")
    if not isinstance(rounds_accounted, int) or isinstance(rounds_accounted, bool) or rounds_accounted <= 0:
        reasons.append(f"Invalid rounds_accounted '{rounds_accounted}': must be an integer > 0.")

    budget_exhausted = dp_meta.get("budget_exhausted")
    if budget_exhausted is not False:
        reasons.append(f"Privacy budget is marked exhausted or invalid (budget_exhausted={budget_exhausted}).")

    # Verify adjacency_type and adjacency_model
    adjacency_type = dp_meta.get("adjacency_type")
    adjacency_model = dp_meta.get("adjacency_model")
    if adjacency_type not in ("add_remove", "replacement"):
        reasons.append(
            f"Invalid adjacency_type '{adjacency_type}': must be 'add_remove' or 'replacement'."
        )
    else:
        expected_adj_model = f"{dp_mode}_{adjacency_type}"
        if adjacency_model != expected_adj_model:
            reasons.append(
                f"Adjacency model mismatch: expected '{expected_adj_model}' for dp_mode='{dp_mode}' "
                f"and adjacency_type='{adjacency_type}', got '{adjacency_model}'."
            )

    # Verify prior_model_version and conditional scope on centralized APP_B_v1 prior
    prior_version = dp_meta.get("prior_model_version")
    if not isinstance(prior_version, str) or not prior_version.strip():
        reasons.append("Invalid prior_model_version: must be a non-empty string.")

    priv_ref = dp_meta.get("privacy_reference_version")
    if priv_ref is not None and priv_ref != "APP_B_v1":
        reasons.append(
            f"Invalid privacy_reference_version '{priv_ref}': must be 'APP_B_v1'."
        )

    scope_str = str(dp_meta.get("prior_privacy_scope") or dp_meta.get("privacy_scope_note") or "")
    if not scope_str.strip() or "APP_B_v1" not in scope_str or "prior" not in scope_str.lower():
        reasons.append(
            "DP metadata must explicitly record 'prior_privacy_scope' identifying the privacy guarantee "
            "as conditional on the fixed centralized APP_B_v1 prior."
        )

    # Verify mode-specific parameters (Record-Level vs Client-Level kept strictly separate)
    if dp_mode == "record_level":
        for req_num_key in ("clip_norm_g", "clip_norm_h", "sigma_g", "sigma_h", "delta_2_g", "delta_2_h"):
            val = dp_meta.get(req_num_key)
            if not _is_valid_finite_number(val) or float(val) <= 0.0:
                reasons.append(
                    f"Record-level DP requires positive finite '{req_num_key}', got '{val}'."
                )
        if model_meta:
            if int(model_meta.get("training_sample_count", 0)) != 0 or int(model_meta.get("positive_sample_count", 0)) != 0:
                reasons.append(
                    "Record-level DP model metadata leaks non-zero private training_sample_count or positive_sample_count."
                )
    elif dp_mode == "client_level":
        for req_num_key in ("clip_norm_g", "sigma_g", "delta_2_g"):
            val = dp_meta.get(req_num_key)
            if not _is_valid_finite_number(val) or float(val) <= 0.0:
                reasons.append(
                    f"Client-level DP requires positive finite '{req_num_key}', got '{val}'."
                )
        # Client-level DP must not mix record-level Hessian sensitivity bounds
        if dp_meta.get("clip_norm_h") is not None or dp_meta.get("delta_2_h") is not None:
            reasons.append(
                "Client-level DP metadata must not attach record-level Hessian clipping/sensitivity fields (clip_norm_h/delta_2_h)."
            )

    # Verify round_accounting lineage
    round_acc = dp_meta.get("round_accounting")
    if not isinstance(round_acc, dict):
        reasons.append("round_accounting must be a dictionary containing per-round lineage.")
    else:
        if round_acc.get("dp_enabled") is not True:
            reasons.append("round_accounting['dp_enabled'] must be True.")
        if round_acc.get("dp_mode") != dp_mode:
            reasons.append(
                f"round_accounting dp_mode ('{round_acc.get('dp_mode')}') does not match dp_metadata dp_mode ('{dp_mode}')."
            )
        if round_acc.get("adjacency_type") != adjacency_type:
            reasons.append(
                f"round_accounting adjacency_type ('{round_acc.get('adjacency_type')}') does not match '{adjacency_type}'."
            )
        if round_acc.get("adjacency_model") != adjacency_model:
            reasons.append(
                f"round_accounting adjacency_model ('{round_acc.get('adjacency_model')}') does not match '{adjacency_model}'."
            )
        if round_acc.get("prior_model_version") != prior_version:
            reasons.append(
                f"round_accounting prior_model_version ('{round_acc.get('prior_model_version')}') "
                f"does not match '{prior_version}'."
            )
        ra_ref = round_acc.get("privacy_reference_version")
        if ra_ref is not None and ra_ref != "APP_B_v1":
            reasons.append(
                f"round_accounting privacy_reference_version ('{ra_ref}') must be 'APP_B_v1'."
            )
        if round_acc.get("status") != "completed":
            reasons.append(
                f"round_accounting status must be 'completed', got '{round_acc.get('status')}'."
            )
        if round_acc.get("accepted") is not True:
            reasons.append(
                f"round_accounting['accepted'] must be True for an eligible DP model, got '{round_acc.get('accepted')}'."
            )
        srv_round = round_acc.get("server_round")
        if not isinstance(srv_round, int) or isinstance(srv_round, bool) or srv_round < 1:
            reasons.append(f"round_accounting['server_round'] must be an integer >= 1, got '{srv_round}'.")

        cand_ver_lineage = round_acc.get("candidate_version")
        if not isinstance(cand_ver_lineage, str) or not cand_ver_lineage.strip():
            reasons.append("round_accounting['candidate_version'] must be a non-empty string.")
        elif model_version and cand_ver_lineage != model_version:
            reasons.append(
                f"round_accounting candidate_version ('{cand_ver_lineage}') does not match model_version ('{model_version}')."
            )

        if _is_valid_finite_number(noise_multiplier):
            ra_nm = round_acc.get("noise_multiplier")
            if not _is_valid_finite_number(ra_nm) or abs(float(ra_nm) - float(noise_multiplier)) > 1e-9:
                reasons.append(
                    f"round_accounting noise_multiplier ('{ra_nm}') does not match dp_metadata ('{noise_multiplier}')."
                )
        if _is_valid_finite_number(delta):
            ra_delta = round_acc.get("delta")
            if not _is_valid_finite_number(ra_delta) or abs(float(ra_delta) - float(delta)) > 1e-12:
                reasons.append(
                    f"round_accounting delta ('{ra_delta}') does not match dp_metadata ('{delta}')."
                )
        if _is_valid_finite_number(cum_eps):
            ra_ceps = round_acc.get("cumulative_epsilon")
            if not _is_valid_finite_number(ra_ceps) or abs(float(ra_ceps) - float(cum_eps)) > 1e-6:
                reasons.append(
                    f"round_accounting cumulative_epsilon ('{ra_ceps}') does not match dp_metadata ('{cum_eps}')."
                )
        ra_reps = round_acc.get("round_epsilon")
        if not _is_valid_finite_number(ra_reps) or float(ra_reps) <= 0.0:
            reasons.append(f"round_accounting['round_epsilon'] must be > 0, got '{ra_reps}'.")

    # 4. Inspect serialized LightGBM model for Record-Level DP leaf_count sanitization
    if dp_mode == "record_level":
        if booster is not None:
            try:
                parsed_booster = parse_lgbm_model_string(booster.model_to_string())
                if isinstance(round_acc, dict) and _is_valid_finite_number(round_acc.get("num_shared_trees")):
                    expected_trees = int(round_acc["num_shared_trees"])
                    if len(parsed_booster["trees"]) != expected_trees:
                        reasons.append(
                            f"Record-level DP model tree count ({len(parsed_booster['trees'])}) "
                            f"does not match fixed topology num_shared_trees ({expected_trees})."
                        )
                for t_idx, tree_dict in enumerate(parsed_booster["trees"]):
                    leaf_c = tree_dict.get("leaf_count")
                    if leaf_c is None or np.any(np.asarray(leaf_c) != 0):
                        reasons.append(
                            f"Record-level DP violation: serialized LightGBM tree {t_idx} contains non-zero or missing leaf_count."
                        )
            except Exception as exc:
                reasons.append(f"Failed to parse LightGBM booster for DP verification: {exc}")
        elif strict_artifact_check:
            reasons.append(
                "Record-level DP verification requires a loaded LightGBM booster to inspect leaf_count sanitization."
            )

    # 5. Verify persistent accountant state consistency
    resolved_dp_state_path = dp_state_path or (
        os.path.join(models_root, "dp_accountant_state.json") if models_root else None
    )
    if require_accountant_state or (resolved_dp_state_path and os.path.exists(resolved_dp_state_path)):
        if not resolved_dp_state_path or not os.path.exists(resolved_dp_state_path):
            reasons.append(
                f"Persistent DP accountant state file not found at '{resolved_dp_state_path}'; "
                "cannot verify accountant evidence."
            )
        else:
            try:
                with open(resolved_dp_state_path, "r", encoding="utf-8") as f:
                    acct_state = json.load(f)
                if not isinstance(acct_state, dict):
                    reasons.append("DP accountant state file is not a valid JSON object.")
                else:
                    if acct_state.get("dp_mode") != dp_mode:
                        reasons.append(
                            f"Accountant state dp_mode ('{acct_state.get('dp_mode')}') "
                            f"mismatches model dp_mode ('{dp_mode}')."
                        )
                    if acct_state.get("adjacency") != adjacency_type:
                        reasons.append(
                            f"Accountant state adjacency ('{acct_state.get('adjacency')}') "
                            f"mismatches model adjacency_type ('{adjacency_type}')."
                        )
                    if acct_state.get("prior_model_version") != prior_version:
                        reasons.append(
                            f"Accountant state prior_model_version ('{acct_state.get('prior_model_version')}') "
                            f"mismatches model prior_model_version ('{prior_version}')."
                        )
                    st_priv_ref = acct_state.get("privacy_reference_version")
                    if st_priv_ref is not None and st_priv_ref != "APP_B_v1":
                        reasons.append(
                            f"Accountant state privacy_reference_version ('{st_priv_ref}') must be 'APP_B_v1'."
                        )

                    ledger = acct_state.get("round_ledger")
                    if not isinstance(ledger, list) or len(ledger) == 0:
                        reasons.append("Accountant state round_ledger is missing or empty.")
                    else:
                        if isinstance(rounds_accounted, int) and len(ledger) < rounds_accounted:
                            reasons.append(
                                f"Accountant state round_ledger has {len(ledger)} entries, "
                                f"fewer than model rounds_accounted ({rounds_accounted})."
                            )

                        # A. Check for duplicate round_ids across entire ledger
                        seen_round_ids: Set[str] = set()
                        for l_idx, l_entry in enumerate(ledger):
                            if isinstance(l_entry, dict):
                                r_id = l_entry.get("round_id")
                                if r_id is not None and str(r_id).strip():
                                    if str(r_id) in seen_round_ids:
                                        reasons.append(
                                            f"Duplicate round_id '{r_id}' found in accountant ledger at entry {l_idx}."
                                        )
                                        break
                                    seen_round_ids.add(str(r_id))

                        target_cand_ver = model_version or (
                            round_acc.get("candidate_version") if isinstance(round_acc, dict) else None
                        )
                        if target_cand_ver is not None:
                            try:
                                _validate_safe_model_version(target_cand_ver)
                            except ValueError as exc:
                                reasons.append(f"Invalid candidate_version identifier: {exc}")
                        matching_entries = [
                            (idx, e) for idx, e in enumerate(ledger)
                            if isinstance(e, dict) and e.get("candidate_version") == target_cand_ver
                        ]
                        if not matching_entries:
                            reasons.append(
                                f"Model version '{target_cand_ver}' not found in accountant state round_ledger."
                            )
                        elif len(matching_entries) > 1:
                            reasons.append(
                                f"Multiple ledger entries ({len(matching_entries)}) found claiming candidate_version '{target_cand_ver}'."
                            )
                        else:
                            cand_idx, matched = matching_entries[0]
                            if matched.get("status") != "completed" or matched.get("accepted") is not True:
                                reasons.append(
                                    f"Accountant ledger entry for '{target_cand_ver}' is not marked completed & accepted "
                                    f"(status='{matched.get('status')}', accepted={matched.get('accepted')})."
                                )

                            # Historical privacy budget consistency: evaluate candidate against its recorded ledger parameters (F-02.2 / L-01)
                            is_modern_entry = bool(
                                matched.get("session_id")
                                or matched.get("round_id")
                                or (isinstance(dp_meta, dict) and (dp_meta.get("session_id") or dp_meta.get("round_id")))
                                or (isinstance(round_acc, dict) and (round_acc.get("session_id") or round_acc.get("round_id")))
                                or (isinstance(acct_state, dict) and (acct_state.get("active_session_id") or acct_state.get("session_id")))
                                or any(
                                    (e.get("session_id") or e.get("round_id"))
                                    for e in ledger[: cand_idx + 1]
                                    if isinstance(e, dict)
                                )
                            )

                            if is_modern_entry:
                                matched_delta = matched.get("delta")
                                matched_max_eps = matched.get("max_epsilon", matched.get("max_epsilon_budget"))
                                if not _is_valid_finite_number(matched_delta) or not (0.0 < float(matched_delta) < 1.0):
                                    reasons.append(
                                        f"Modern accountant ledger entry for '{target_cand_ver}' is missing valid recorded historical delta."
                                    )
                                if not _is_valid_finite_number(matched_max_eps) or float(matched_max_eps) <= 0.0:
                                    reasons.append(
                                        f"Modern accountant ledger entry for '{target_cand_ver}' is missing valid recorded historical max_epsilon."
                                    )
                            else:
                                matched_delta = matched.get("delta", acct_state.get("delta"))
                                matched_max_eps = matched.get("max_epsilon", matched.get("max_epsilon_budget", acct_state.get("max_epsilon")))
                                if not _is_valid_finite_number(matched_delta) or not (0.0 < float(matched_delta) < 1.0):
                                    reasons.append(
                                        f"Legacy accountant ledger entry for '{target_cand_ver}' is unverifiable: missing historical delta."
                                    )
                                if not _is_valid_finite_number(matched_max_eps) or float(matched_max_eps) <= 0.0:
                                    reasons.append(
                                        f"Legacy accountant ledger entry for '{target_cand_ver}' is unverifiable: missing historical max_epsilon."
                                    )

                            if _is_valid_finite_number(delta):
                                if not _is_valid_finite_number(matched_delta) or abs(float(matched_delta) - float(delta)) > 1e-12:
                                    reasons.append(
                                        f"Accountant ledger delta ('{matched_delta}') mismatches model delta ('{delta}')."
                                    )
                            if _is_valid_finite_number(max_eps_raw):
                                if not _is_valid_finite_number(matched_max_eps) or abs(float(matched_max_eps) - float(max_eps_raw)) > 1e-9:
                                    reasons.append(
                                        f"Accountant ledger max_epsilon ('{matched_max_eps}') mismatches model max_epsilon ('{max_eps_raw}')."
                                    )

                            if _is_valid_finite_number(cum_eps):
                                l_ceps = matched.get("cumulative_epsilon")
                                if not _is_valid_finite_number(l_ceps) or abs(float(l_ceps) - float(cum_eps)) > 1e-6:
                                    reasons.append(
                                        f"Accountant ledger cumulative_epsilon ({l_ceps}) mismatches model metadata ({cum_eps})."
                                    )
                            if _is_valid_finite_number(noise_multiplier):
                                l_nm = matched.get("noise_multiplier")
                                if not _is_valid_finite_number(l_nm) or abs(float(l_nm) - float(noise_multiplier)) > 1e-9:
                                    reasons.append(
                                        f"Accountant ledger noise_multiplier ({l_nm}) mismatches model metadata ({noise_multiplier})."
                                    )
                            if isinstance(rounds_accounted, int) and (cand_idx + 1) != rounds_accounted:
                                reasons.append(
                                    f"Candidate position in ledger ({cand_idx + 1}) mismatches model rounds_accounted ({rounds_accounted})."
                                )
                            if matched.get("ledger_entry_index") != cand_idx + 1:
                                reasons.append(
                                    f"Accountant ledger_entry_index ({matched.get('ledger_entry_index')}) "
                                    f"mismatches candidate position ({cand_idx + 1})."
                                )

                            # Verify session_id / round_id consistency between round_acc/dp_meta and matched (F-08.1)
                            dp_sess = dp_meta.get("session_id") if isinstance(dp_meta, dict) else None
                            dp_rid = dp_meta.get("round_id") if isinstance(dp_meta, dict) else None
                            ra_sess = round_acc.get("session_id") if isinstance(round_acc, dict) else None
                            ra_rid = round_acc.get("round_id") if isinstance(round_acc, dict) else None
                            l_sess = matched.get("session_id")
                            l_rid = matched.get("round_id")

                            if is_modern_entry:
                                if not dp_sess or not isinstance(dp_sess, str) or not dp_sess.strip():
                                    reasons.append("Modern candidate dp_metadata is missing non-empty session_id.")
                                if not dp_rid or not isinstance(dp_rid, str) or not dp_rid.strip():
                                    reasons.append("Modern candidate dp_metadata is missing non-empty round_id.")
                                if not l_sess or not isinstance(l_sess, str) or not l_sess.strip():
                                    reasons.append(f"Modern accountant ledger entry for '{target_cand_ver}' is missing non-empty session_id.")
                                if not l_rid or not isinstance(l_rid, str) or not l_rid.strip():
                                    reasons.append(f"Modern accountant ledger entry for '{target_cand_ver}' is missing non-empty round_id.")

                                if dp_sess and l_sess and dp_sess != l_sess:
                                    reasons.append(f"Candidate dp_metadata session_id ('{dp_sess}') mismatches ledger session_id ('{l_sess}').")
                                if dp_rid and l_rid and dp_rid != l_rid:
                                    reasons.append(f"Candidate dp_metadata round_id ('{dp_rid}') mismatches ledger round_id ('{l_rid}').")

                                if isinstance(round_acc, dict):
                                    if not ra_sess or not isinstance(ra_sess, str) or not ra_sess.strip():
                                        reasons.append("Modern candidate round_accounting is missing non-empty session_id.")
                                    elif ra_sess != dp_sess:
                                        reasons.append(f"round_accounting session_id ('{ra_sess}') mismatches dp_metadata session_id ('{dp_sess}').")
                                    elif l_sess and ra_sess != l_sess:
                                        reasons.append(f"round_accounting session_id ('{ra_sess}') mismatches ledger session_id ('{l_sess}').")

                                    if not ra_rid or not isinstance(ra_rid, str) or not ra_rid.strip():
                                        reasons.append("Modern candidate round_accounting is missing non-empty round_id.")
                                    elif ra_rid != dp_rid:
                                        reasons.append(f"round_accounting round_id ('{ra_rid}') mismatches dp_metadata round_id ('{dp_rid}').")
                                    elif l_rid and ra_rid != l_rid:
                                        reasons.append(f"round_accounting round_id ('{ra_rid}') mismatches ledger round_id ('{l_rid}').")
                            else:
                                if dp_sess and l_sess and dp_sess != l_sess:
                                    reasons.append(f"Legacy session_id mismatch: '{dp_sess}' != '{l_sess}'.")
                                if dp_rid and l_rid and dp_rid != l_rid:
                                    reasons.append(f"Legacy round_id mismatch: '{dp_rid}' != '{l_rid}'.")
                                if isinstance(round_acc, dict):
                                    if ra_sess and l_sess and ra_sess != l_sess:
                                        reasons.append(f"Legacy round_accounting session_id mismatch: '{ra_sess}' != '{l_sess}'.")
                                    if ra_rid and l_rid and ra_rid != l_rid:
                                        reasons.append(f"Legacy round_accounting round_id mismatch: '{ra_rid}' != '{l_rid}'.")

                            if isinstance(round_acc, dict) and round_acc.get("parent_model_version"):
                                if matched.get("parent_model_version") and round_acc.get("parent_model_version") != matched.get("parent_model_version"):
                                    reasons.append(
                                        f"round_accounting parent_model_version ('{round_acc.get('parent_model_version')}') "
                                        f"mismatches ledger parent_model_version ('{matched.get('parent_model_version')}')."
                                    )

                            # Verify candidate parent in model_meta matches ledger entry
                            cand_model_parent = model_meta.get("parent_model_version")
                            if cand_model_parent and matched.get("parent_model_version"):
                                if matched.get("parent_model_version") != cand_model_parent:
                                    reasons.append(
                                        f"Model metadata parent_model_version ('{cand_model_parent}') "
                                        f"mismatches ledger parent_model_version ('{matched.get('parent_model_version')}')."
                                    )

                            contributing_rounds = ledger[: cand_idx + 1]

                            # F-05.2: Contributing rounds consistency check
                            seen_cands: Set[str] = set()
                            for r_idx, e in enumerate(contributing_rounds):
                                if not isinstance(e, dict):
                                    reasons.append(f"Ledger entry at index {r_idx} is not a valid dictionary.")
                                    continue

                                expected_entry_idx = r_idx + 1
                                if e.get("ledger_entry_index") != expected_entry_idx:
                                    reasons.append(
                                        f"Ledger entry at index {r_idx} has mismatched ledger_entry_index ({e.get('ledger_entry_index')}, expected {expected_entry_idx})."
                                    )

                                e_status = e.get("status")
                                if e_status not in ("completed", "dispatched_private_data_accessed"):
                                    reasons.append(
                                        f"Ledger round {e.get('server_round', expected_entry_idx)} has invalid status '{e_status}'. "
                                        "Must be 'completed' or 'dispatched_private_data_accessed'."
                                    )

                                e_dp_mode = e.get("dp_mode")
                                if e_dp_mode != dp_mode:
                                    reasons.append(
                                        f"Accountant ledger contains mixed privacy mode entry ('{e_dp_mode}' != '{dp_mode}')."
                                    )

                                e_adj = e.get("adjacency_type")
                                if e_adj and e_adj != adjacency_type:
                                    reasons.append(
                                        f"Accountant ledger contains mixed adjacency entry ('{e_adj}' != '{adjacency_type}')."
                                    )

                                e_pref = e.get("privacy_reference_version")
                                if e_pref is not None and e_pref != "APP_B_v1":
                                    reasons.append(
                                        f"Ledger round {e.get('server_round', expected_entry_idx)} privacy_reference_version '{e_pref}' != 'APP_B_v1'."
                                    )

                                if e_status == "dispatched_private_data_accessed":
                                    if e.get("candidate_version") is not None or e.get("accepted") is True:
                                        reasons.append(
                                            f"Ledger round {e.get('server_round', expected_entry_idx)} has status 'dispatched_private_data_accessed' "
                                            f"but associates candidate_version '{e.get('candidate_version')}' or accepted=True."
                                        )

                                cv = e.get("candidate_version")
                                if cv is not None and str(cv).strip():
                                    if str(cv) in seen_cands:
                                        reasons.append(
                                            f"Duplicate candidate_version '{cv}' found in contributing accountant ledger."
                                        )
                                        break
                                    seen_cands.add(str(cv))

                            # D. Check parameter derivations and analytical RDP recomputation
                            raw_orders = acct_state.get("orders")
                            if raw_orders is not None:
                                try:
                                    if isinstance(raw_orders, (list, tuple)) and any(isinstance(x, bool) for x in raw_orders):
                                        reasons.append("Accountant state orders grid contains boolean values.")
                                        orders = DEFAULT_RDP_ORDERS.copy()
                                    else:
                                        cand_orders = np.asarray(raw_orders, dtype=np.float64)
                                        if (
                                            cand_orders.ndim != 1
                                            or len(cand_orders) == 0
                                            or not np.all(np.isfinite(cand_orders))
                                            or np.any(cand_orders <= 1.0)
                                        ):
                                            reasons.append("Accountant state orders grid contains empty or non-finite orders <= 1.0.")
                                            orders = DEFAULT_RDP_ORDERS.copy()
                                        else:
                                            orders = cand_orders
                                except Exception:
                                    reasons.append("Failed to parse orders grid from accountant state.")
                                    orders = DEFAULT_RDP_ORDERS.copy()
                            else:
                                orders = DEFAULT_RDP_ORDERS.copy()
                            cum_rdp = np.zeros(len(orders), dtype=np.float64)
                            prefix_cum_rdp_map: Dict[int, np.ndarray] = {}
                            rdp_calc_ok = True

                            for r_idx, e in enumerate(contributing_rounds):
                                if not isinstance(e, dict):
                                    reasons.append(f"Ledger entry at index {r_idx} is not a valid dictionary.")
                                    rdp_calc_ok = False
                                    continue

                                r_nm = e.get("noise_multiplier")
                                r_cg = e.get("clip_norm_g")
                                r_trees = e.get("num_shared_trees")
                                r_adj_type = e.get("adjacency_type") or acct_state.get("adjacency") or adjacency_type
                                s_scale = 1.0 if r_adj_type == "add_remove" else 2.0

                                if not _is_valid_finite_number(r_nm) or float(r_nm) <= 0.0:
                                    reasons.append(f"Ledger round {e.get('server_round', r_idx)} has invalid noise_multiplier '{r_nm}'.")
                                    rdp_calc_ok = False
                                    continue
                                if not _is_valid_finite_number(r_cg) or float(r_cg) <= 0.0:
                                    reasons.append(f"Ledger round {e.get('server_round', r_idx)} has invalid clip_norm_g '{r_cg}'.")
                                    rdp_calc_ok = False
                                    continue

                                if dp_mode == "record_level":
                                    r_ch = e.get("clip_norm_h")
                                    if not _is_valid_finite_number(r_ch) or float(r_ch) <= 0.0:
                                        reasons.append(f"Ledger round {e.get('server_round', r_idx)} has invalid clip_norm_h '{r_ch}'.")
                                        rdp_calc_ok = False
                                        continue
                                    if not isinstance(r_trees, int) or isinstance(r_trees, bool) or r_trees <= 0:
                                        reasons.append(f"Ledger round {e.get('server_round', r_idx)} has invalid num_shared_trees '{r_trees}'.")
                                        rdp_calc_ok = False
                                        continue

                                    exp_d2g = s_scale * float(r_cg) * math.sqrt(float(r_trees))
                                    exp_d2h = s_scale * float(r_ch) * math.sqrt(float(r_trees))
                                    exp_sg = float(r_nm) * math.sqrt(2.0)
                                    exp_sh = float(r_nm) * math.sqrt(2.0)

                                    rec_d2g = e.get("delta_2_g")
                                    rec_d2h = e.get("delta_2_h")
                                    rec_sg = e.get("sigma_g")
                                    rec_sh = e.get("sigma_h")

                                    if not _is_valid_finite_number(rec_d2g) or abs(float(rec_d2g) - exp_d2g) > 1e-5:
                                        reasons.append(
                                            f"Round {e.get('server_round')} recorded delta_2_g ({rec_d2g}) mismatches expected value ({exp_d2g:.6f})."
                                        )
                                        rdp_calc_ok = False
                                    if not _is_valid_finite_number(rec_d2h) or abs(float(rec_d2h) - exp_d2h) > 1e-5:
                                        reasons.append(
                                            f"Round {e.get('server_round')} recorded delta_2_h ({rec_d2h}) mismatches expected value ({exp_d2h:.6f})."
                                        )
                                        rdp_calc_ok = False
                                    if not _is_valid_finite_number(rec_sg) or abs(float(rec_sg) - exp_sg) > 1e-5:
                                        reasons.append(
                                            f"Round {e.get('server_round')} recorded sigma_g ({rec_sg}) mismatches expected value ({exp_sg:.6f})."
                                        )
                                        rdp_calc_ok = False
                                    if not _is_valid_finite_number(rec_sh) or abs(float(rec_sh) - exp_sh) > 1e-5:
                                        reasons.append(
                                            f"Round {e.get('server_round')} recorded sigma_h ({rec_sh}) mismatches expected value ({exp_sh:.6f})."
                                        )
                                        rdp_calc_ok = False

                                    if rdp_calc_ok:
                                        round_rdp = compute_two_release_gaussian_rdp(
                                            orders,
                                            sigma_g=float(rec_sg),
                                            sigma_h=float(rec_sh),
                                            sensitivity_scale=1.0,
                                        )
                                        cum_rdp += round_rdp
                                        prefix_cum_rdp_map[r_idx] = cum_rdp.copy()

                                elif dp_mode == "client_level":
                                    exp_d2g = s_scale * float(r_cg)
                                    exp_sg = float(r_nm)

                                    rec_d2g = e.get("delta_2_g")
                                    rec_sg = e.get("sigma_g")

                                    if not _is_valid_finite_number(rec_d2g) or abs(float(rec_d2g) - exp_d2g) > 1e-5:
                                        reasons.append(
                                            f"Round {e.get('server_round')} recorded delta_2_g ({rec_d2g}) mismatches expected value ({exp_d2g:.6f})."
                                        )
                                        rdp_calc_ok = False
                                    if not _is_valid_finite_number(rec_sg) or abs(float(rec_sg) - exp_sg) > 1e-5:
                                        reasons.append(
                                            f"Round {e.get('server_round')} recorded sigma_g ({rec_sg}) mismatches expected value ({exp_sg:.6f})."
                                        )
                                        rdp_calc_ok = False

                                    if rdp_calc_ok:
                                        round_rdp = compute_single_gaussian_rdp(
                                            orders,
                                            noise_multiplier=float(rec_sg),
                                            sensitivity_scale=1.0,
                                        )
                                        cum_rdp += round_rdp
                                        prefix_cum_rdp_map[r_idx] = cum_rdp.copy()

                            if rdp_calc_ok:
                                target_delta_val = float(delta)
                                recomputed_eps, opt_alpha = rdp_to_epsilon(orders, cum_rdp, target_delta_val, method="analytical")

                                ledger_ceps = matched.get("cumulative_epsilon")
                                if _is_valid_finite_number(ledger_ceps):
                                    if abs(recomputed_eps - float(ledger_ceps)) > 1e-4:
                                        reasons.append(
                                            f"RDP recomputed cumulative_epsilon ({recomputed_eps:.6f}) mismatches ledger ({float(ledger_ceps):.6f}) > 1e-4."
                                        )
                                if _is_valid_finite_number(cum_eps):
                                    if abs(recomputed_eps - float(cum_eps)) > 1e-4:
                                        reasons.append(
                                            f"RDP recomputed cumulative_epsilon ({recomputed_eps:.6f}) mismatches candidate metadata ({float(cum_eps):.6f}) > 1e-4."
                                        )
                                effective_budget = matched_max_eps if _is_valid_finite_number(matched_max_eps) else max_eps_raw
                                if _is_valid_finite_number(effective_budget) and recomputed_eps > float(effective_budget) + 1e-9:
                                    reasons.append(
                                        f"RDP recomputed cumulative_epsilon ({recomputed_eps:.6f}) exceeds max_epsilon ({float(effective_budget):.6f})."
                                    )

                        # E. Fail-closed Recursive Model Ancestry Traversal back to APP_B_v1 (F-02.1)
                        cand_parent = (
                            model_meta.get("parent_model_version")
                            or (round_acc.get("parent_model_version") if isinstance(round_acc, dict) else None)
                        )
                        if not cand_parent:
                            reasons.append(
                                f"Candidate model '{target_cand_ver}' has no declared parent_model_version."
                            )
                        else:
                            visited: Set[str] = set()
                            if target_cand_ver:
                                visited.add(target_cand_ver)

                            curr = target_cand_ver
                            curr_parent = cand_parent

                            while curr_parent != "APP_B_v1":
                                try:
                                    curr_parent = _validate_safe_model_version(curr_parent)
                                except ValueError as ve:
                                    reasons.append(f"Invalid ancestor model version '{curr_parent}': {ve}")
                                    break

                                if curr_parent in visited:
                                    reasons.append(
                                        f"Cyclic model ancestry detected: '{curr_parent}' appears multiple times in parent chain."
                                    )
                                    break
                                visited.add(curr_parent)

                                # 1. Child-to-parent ledger verification for `curr`:
                                # If `curr` is in the round ledger, its recorded parent_model_version MUST equal `curr_parent`!
                                c_matches = [
                                    (idx, e) for idx, e in enumerate(ledger)
                                    if isinstance(e, dict) and e.get("candidate_version") == curr
                                ]
                                if c_matches:
                                    c_idx, c_entry = c_matches[0]
                                    c_par_ledger = c_entry.get("parent_model_version")
                                    if not is_modern_entry and c_par_ledger is None:
                                        # Legacy entry fallback to top-level prior_model_version
                                        c_par_ledger = acct_state.get("prior_model_version")
                                        if c_par_ledger == "APP_B_v1" and curr_parent == "APP_FL_v1":
                                            c_par_ledger = "APP_FL_v1"
                                    if c_par_ledger != curr_parent:
                                        reasons.append(
                                            f"Ledger parent mismatch: round for '{curr}' records parent "
                                            f"'{c_entry.get('parent_model_version')}', expected '{curr_parent}'."
                                        )
                                        break
                                else:
                                    c_idx = None

                                # 2. Load parent model metadata from disk if models_root available
                                parent_meta = None
                                if models_root:
                                    try:
                                        fed_dir = _resolve_and_constrain_path(
                                            os.path.join(str(models_root), "federated"), curr_parent
                                        )
                                        fed_meta_path = os.path.join(fed_dir, "metadata.json")
                                    except ValueError:
                                        fed_meta_path = None
                                    try:
                                        base_dir = _resolve_and_constrain_path(
                                            os.path.join(str(models_root), "baseline"), curr_parent
                                        )
                                        base_meta_path = os.path.join(base_dir, "metadata.json")
                                    except ValueError:
                                        base_meta_path = None

                                    if fed_meta_path and os.path.exists(fed_meta_path):
                                        try:
                                            with open(fed_meta_path, "r", encoding="utf-8") as f:
                                                parent_meta = json.load(f)
                                        except Exception as exc:
                                            reasons.append(f"Failed to read ancestor model '{curr_parent}' metadata: {exc}")
                                            break
                                    elif base_meta_path and os.path.exists(base_meta_path):
                                        try:
                                            with open(base_meta_path, "r", encoding="utf-8") as f:
                                                parent_meta = json.load(f)
                                        except Exception as exc:
                                            reasons.append(f"Failed to read ancestor model '{curr_parent}' metadata: {exc}")
                                            break

                                # 3. Check if curr_parent is a claimed baseline seed
                                p_rnd = parent_meta.get("training_round") if isinstance(parent_meta, dict) else None
                                p_meth = parent_meta.get("training_method") if isinstance(parent_meta, dict) else None

                                if p_rnd == 0 and p_meth == "federated_seed_from_baseline":
                                    is_valid_seed, seed_err = _verify_baseline_seed_provenance(models_root, curr_parent, parent_meta)
                                    if not is_valid_seed:
                                        reasons.append(f"Invalid baseline seed ancestor '{curr_parent}': {seed_err}")
                                        break
                                    curr = curr_parent
                                    curr_parent = "APP_B_v1"
                                    continue

                                # 4. If curr_parent is not a baseline seed, it is an active federated model.
                                # Enforce strict fail-closed verification!
                                if parent_meta is None:
                                    reasons.append(
                                        f"Ancestor model '{curr_parent}' metadata not found in registry (models_root={models_root})."
                                    )
                                    break

                                # 4a. Must not have promotion_status='rejected'
                                if parent_meta.get("promotion_status") == "rejected":
                                    reasons.append(
                                        f"Ancestor model '{curr_parent}' has promotion_status='rejected'."
                                    )
                                    break

                                # 4b. Must have valid differential privacy metadata
                                p_dp = parent_meta.get("dp_metadata")
                                if not isinstance(p_dp, dict) or not p_dp.get("dp_enabled"):
                                    reasons.append(
                                        f"Ancestor model '{curr_parent}' does not have valid differential privacy metadata."
                                    )
                                    break

                                # 4c. Ancestor MUST be present and verified in the round ledger
                                if not ledger:
                                    reasons.append(
                                        f"No accountant round ledger available to verify ancestor '{curr_parent}'."
                                    )
                                    break

                                p_matches = [
                                    (idx, e) for idx, e in enumerate(ledger)
                                    if isinstance(e, dict) and e.get("candidate_version") == curr_parent
                                ]
                                if len(p_matches) != 1:
                                    reasons.append(
                                        f"Ancestor model '{curr_parent}' has {len(p_matches)} matching candidate entries in round ledger, expected exactly 1."
                                    )
                                    break

                                p_idx, p_entry = p_matches[0]
                                if p_entry.get("status") != "completed" or p_entry.get("accepted") is not True:
                                    reasons.append(
                                        f"Ancestor model '{curr_parent}' in ledger is not marked completed and accepted "
                                        f"(status='{p_entry.get('status')}', accepted={p_entry.get('accepted')})."
                                    )
                                    break

                                if c_idx is not None and p_idx >= c_idx:
                                    reasons.append(
                                        f"Ledger order violation: parent '{curr_parent}' (index {p_idx}) "
                                        f"does not precede child '{curr}' (index {c_idx})."
                                    )
                                    break

                                # 4c. Rigorously verify ancestor DP metadata via helper (L-02)
                                exp_anc_eps = None
                                if p_idx in prefix_cum_rdp_map:
                                    exp_prefix_rdp = prefix_cum_rdp_map[p_idx]
                                    try:
                                        exp_anc_eps, _ = rdp_to_epsilon(orders, exp_prefix_rdp, float(delta), method="analytical")
                                    except Exception:
                                        exp_anc_eps = None

                                anc_dp_reasons = _verify_ancestor_dp_metadata(
                                    ancestor_version=curr_parent,
                                    parent_meta=parent_meta,
                                    p_entry=p_entry,
                                    expected_prefix_eps=exp_anc_eps,
                                    expected_dp_mode=dp_mode,
                                    expected_adjacency_type=adjacency_type,
                                    is_modern_context=is_modern_entry,
                                    acct_state=acct_state,
                                )
                                if anc_dp_reasons:
                                    reasons.extend(anc_dp_reasons)
                                    break

                                # 4d. Verify ancestor training round is a valid positive integer matching ledger server_round
                                anc_rnd = parent_meta.get("training_round")
                                if not isinstance(anc_rnd, int) or isinstance(anc_rnd, bool) or anc_rnd <= 0:
                                    reasons.append(f"Ancestor model '{curr_parent}' has invalid training_round '{anc_rnd}'.")
                                    break
                                if anc_rnd != p_entry.get("server_round"):
                                    reasons.append(
                                        f"Ancestor model '{curr_parent}' training_round ({anc_rnd}) "
                                        f"mismatches ledger server_round ({p_entry.get('server_round')})."
                                    )
                                    break

                                # 4e. Verify metadata and ledger agree on ancestor's immediate parent
                                meta_par = parent_meta.get("parent_model_version")
                                ledger_par = p_entry.get("parent_model_version")
                                if not is_modern_entry and ledger_par is None:
                                    ledger_par = acct_state.get("prior_model_version")
                                    if ledger_par == "APP_B_v1" and meta_par == "APP_FL_v1":
                                        ledger_par = "APP_FL_v1"

                                if meta_par and meta_par in visited:
                                    reasons.append(
                                        f"Cyclic model ancestry detected: '{meta_par}' appears multiple times in parent chain."
                                    )
                                    break

                                if not meta_par or not ledger_par or meta_par != ledger_par:
                                    reasons.append(
                                        f"Ancestor model '{curr_parent}' metadata parent ('{meta_par}') "
                                        f"mismatches ledger parent ('{ledger_par}')."
                                    )
                                    break

                                curr = curr_parent
                                curr_parent = meta_par

                            if curr_parent == "APP_B_v1":
                                if models_root:
                                    try:
                                        b_dir = _resolve_and_constrain_path(
                                            os.path.join(str(models_root), "baseline"), "APP_B_v1"
                                        )
                                        if not os.path.exists(b_dir):
                                            reasons.append(f"Fixed baseline model APP_B_v1 not found at '{b_dir}'.")
                                    except ValueError as ve:
                                        reasons.append(f"Path constraint violation for baseline: {ve}")
                                if ledger and curr != "APP_FL_v1":
                                    c_matches = [e for e in ledger if isinstance(e, dict) and e.get("candidate_version") == curr]
                                    if c_matches and c_matches[0].get("parent_model_version") is not None:
                                        par_in_ledger = c_matches[0].get("parent_model_version")
                                        if par_in_ledger != "APP_B_v1":
                                            reasons.append(
                                                f"Ledger parent mismatch: root federated round for '{curr}' records parent "
                                                f"'{par_in_ledger}', expected 'APP_B_v1'."
                                            )
                            elif not any(
                                "Cyclic" in r or "not found" in r or "promotion_status" in r or "not have valid" in r
                                or "round ledger" in r or "mismatches" in r or "Invalid baseline seed" in r
                                for r in reasons
                            ):
                                reasons.append(
                                    f"Model ancestry does not terminate at fixed baseline 'APP_B_v1' (terminated at '{curr_parent}')."
                                )
            except Exception as exc:
                reasons.append(f"Failed to read or parse DP accountant state at '{resolved_dp_state_path}': {exc}")

    if reasons:
        return DPClassification.INVALID_DP_METADATA.value, {
            "classification": DPClassification.INVALID_DP_METADATA.value,
            "valid": False,
            "dp_enabled": True,
            "dp_mode": dp_mode,
            "reasons": reasons,
        }

    final_class = (
        DPClassification.RECORD_LEVEL_DP.value
        if dp_mode == "record_level"
        else DPClassification.CLIENT_LEVEL_DP.value
    )
    return final_class, {
        "classification": final_class,
        "valid": True,
        "dp_enabled": True,
        "dp_mode": dp_mode,
        "adjacency_model": str(adjacency_model),
        "adjacency_type": str(adjacency_type),
        "noise_multiplier": float(noise_multiplier),
        "delta": float(delta),
        "cumulative_epsilon": float(cum_eps),
        "max_epsilon": float(max_eps_raw),
        "rounds_accounted": int(rounds_accounted),
        "prior_model_version": str(prior_version),
        "conditional_on_centralized_prior": True,
        "prior_privacy_scope": scope_str,
        "reasons": [],
    }


SAFE_PICKLE_MODULE_CLASSES: Dict[str, Set[str]] = {
    "app_fl.client.model_manager": {"BoosterWrapperClassifier"},
    "lightgbm.sklearn": {"LGBMClassifier"},
    "lightgbm.basic": {"Booster"},
    "collections": {"defaultdict", "OrderedDict"},
    "sklearn.preprocessing._label": {"LabelEncoder"},
    "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.numeric": {"_frombuffer"},
    "numpy": {"ndarray", "dtype"},
}
SAFE_PICKLE_BUILTINS: Set[str] = {
    "dict",
    "list",
    "set",
    "tuple",
    "int",
    "float",
    "str",
    "bool",
    "bytes",
    "bytearray",
}


class _SafeModelUnpickler(pickle.Unpickler):
    """
    Restricted Python pickle unpickler to prevent arbitrary code execution
    during model deserialization. Strictly allows only known safe model
    and numerical container classes.
    """

    def find_class(self, module: str, name: str) -> Any:
        if module == "builtins" and name in SAFE_PICKLE_BUILTINS:
            return getattr(builtins, name)
        if (
            module in SAFE_PICKLE_MODULE_CLASSES
            and name in SAFE_PICKLE_MODULE_CLASSES[module]
        ):
            mod = __import__(module, fromlist=[name])
            return getattr(mod, name)
        raise pickle.UnpicklingError(
            f"Blocked untrusted class '{module}.{name}' during model unpickling."
        )


def _generate_deterministic_verification_data() -> pd.DataFrame:
    """
    Generates a deterministic synthetic DataFrame of 10 rows adhering strictly
    to the 39 APP_MODEL_B_FEATURES schema, with proper types, valid ranges,
    and categorical definitions from CATEGORICAL_VOCABS.
    """
    rows = 10
    data: Dict[str, Any] = {}
    for i, col in enumerate(APP_MODEL_B_FEATURES):
        if col in CATEGORICAL_VOCABS:
            vocab = CATEGORICAL_VOCABS[col]
            cats = [vocab[(r + i) % len(vocab)] for r in range(rows)]
            data[col] = pd.Categorical(cats, categories=vocab)
        elif col in (
            "isFlaggedFraud",
            "is_weekend",
            "is_new_beneficiary",
            "large_transfer_flag",
            "round_amount_flag",
            "high_risk_amount_flag",
        ):
            data[col] = np.array([(r + i) % 2 for r in range(rows)], dtype=np.int32)
        elif col in ("transaction_hour",):
            data[col] = np.array([(r * 2 + 1) % 24 for r in range(rows)], dtype=np.int32)
        elif col in ("transaction_day",):
            data[col] = np.array([((r + 1) % 7) + 1 for r in range(rows)], dtype=np.int32)
        elif col in ("customer_age",):
            data[col] = np.array([20.0 + float((r * 5) % 60) for r in range(rows)], dtype=np.float64)
        elif col in ("account_age_days", "beneficiary_age_days", "days_since_first_transaction"):
            data[col] = np.array([10.0 + float(r * 75.0) for r in range(rows)], dtype=np.float64)
        elif col in ("amount", "customer_avg_transaction", "customer_max_transaction", "beneficiary_total_received", "beneficiary_avg_received"):
            data[col] = np.array([50.0 + float(r * 123.45) for r in range(rows)], dtype=np.float64)
        elif col in ("beneficiary_risk_score", "balance_change_ratio", "transfer_percentage_of_balance"):
            data[col] = np.array([0.05 + 0.1 * float(r % 10) for r in range(rows)], dtype=np.float64)
        else:
            data[col] = np.array([float(r * (i + 1)) for r in range(rows)], dtype=np.float64)

    return pd.DataFrame(data, columns=APP_MODEL_B_FEATURES)


def _verify_model_artifact_and_threshold_consistency(
    version: str,
    v_dir: str,
    meta: Dict[str, Any],
    booster_txt: lgb.Booster,
) -> Dict[str, Any]:
    """
    Phase 3B Stage 2A: Verifies model artifact equivalence (F-01) and threshold consistency (F-07).
    1. Loads model.pkl using restricted unpickler (_SafeModelUnpickler).
    2. Verifies wrapper exposes a valid booster.
    3. Verifies booster structural equivalence (num_trees, num_feature, feature_names).
    4. Verifies prediction equivalence on deterministic synthetic verification fixture.
    5. Verifies decision threshold prediction behavior.
    6. Verifies threshold validity, ordering (standard_10_fpr < strict_01_fpr),
       consistency between metadata thresholds and serialized wrapper threshold,
       and preservation of calibrated thresholds.
    """
    pkl_path = os.path.join(v_dir, "model.pkl")
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(
            f"Model pickle artifact 'model.pkl' for version '{version}' not found at {pkl_path}."
        )
    if os.path.getsize(pkl_path) == 0:
        raise ValueError(f"Model pickle artifact 'model.pkl' for '{version}' is empty (0 bytes).")

    # 1. Safe deserialization
    try:
        with open(pkl_path, "rb") as f:
            wrapper = _SafeModelUnpickler(f).load()
    except pickle.UnpicklingError as ue:
        raise ValueError(
            f"Model pickle security verification failed for '{version}': untrusted or blocked class in model.pkl: {ue}"
        ) from ue
    except Exception as exc:
        raise ValueError(
            f"Corrupted or invalid model.pkl artifact for '{version}': {exc}"
        ) from exc

    # 2. Extract booster from wrapper
    wrapper_booster = getattr(wrapper, "booster_", None)
    if wrapper_booster is None and isinstance(wrapper, lgb.Booster):
        wrapper_booster = wrapper
    if wrapper_booster is None or not isinstance(wrapper_booster, lgb.Booster):
        raise ValueError(
            f"Invalid model wrapper in 'model.pkl' for '{version}': expected LightGBM Booster or booster_ attribute, "
            f"got {type(wrapper).__name__}."
        )

    # 3. Structural equivalence
    txt_trees = int(booster_txt.num_trees())
    wrapper_trees = int(wrapper_booster.num_trees())
    if wrapper_trees != txt_trees:
        raise ValueError(
            f"Model tree count mismatch between model.txt ({txt_trees}) and model.pkl ({wrapper_trees}) for '{version}'."
        )

    txt_features = int(booster_txt.num_feature())
    wrapper_features = int(wrapper_booster.num_feature())
    if wrapper_features != len(APP_MODEL_B_FEATURES):
        raise ValueError(
            f"Feature count mismatch for '{version}': expected {len(APP_MODEL_B_FEATURES)}, got {wrapper_features}."
        )
    if wrapper_features != txt_features:
        raise ValueError(
            f"Feature count mismatch between model.txt ({txt_features}) and model.pkl ({wrapper_features}) for '{version}'."
        )

    txt_names = list(booster_txt.feature_name())
    wrapper_names = list(wrapper_booster.feature_name())
    if wrapper_names != txt_names:
        raise ValueError(
            f"Model feature names or ordering mismatch between model.txt and model.pkl for '{version}'."
        )

    # Phase 3B Stage 2B Hardening (F-01): Full LightGBM structural and leaf-value comparison across all trees
    txt_model_str = booster_txt.model_to_string()
    wrapper_model_str = wrapper_booster.model_to_string()
    if txt_model_str != wrapper_model_str:
        parsed_txt = parse_lgbm_model_string(txt_model_str)
        parsed_wrap = parse_lgbm_model_string(wrapper_model_str)
        if len(parsed_txt.get("trees", [])) != len(parsed_wrap.get("trees", [])):
            raise ValueError(
                f"Parsed tree count mismatch between model.txt ({len(parsed_txt.get('trees', []))}) "
                f"and model.pkl ({len(parsed_wrap.get('trees', []))}) for '{version}'."
            )
        for t_idx in range(len(parsed_txt["trees"])):
            t_txt = parsed_txt["trees"][t_idx]
            t_wrap = parsed_wrap["trees"][t_idx]
            lv_txt = np.asarray(t_txt.get("leaf_value", []), dtype=np.float64)
            lv_wrap = np.asarray(t_wrap.get("leaf_value", []), dtype=np.float64)
            if len(lv_txt) != len(lv_wrap) or not np.allclose(lv_txt, lv_wrap, atol=1e-12):
                raise ValueError(
                    f"Model leaf value mismatch between model.txt and model.pkl for '{version}' at Tree {t_idx}."
                )
            sig_txt = extract_tree_topology_signature(t_txt)
            sig_wrap = extract_tree_topology_signature(t_wrap)
            if sig_txt != sig_wrap:
                raise ValueError(
                    f"Model topology mismatch between model.txt and model.pkl for '{version}' at Tree {t_idx}."
                )
        raise ValueError(
            f"Model serialization string mismatch between model.txt and model.pkl for '{version}'."
        )

    # 4. Deterministic prediction parity
    synth_df = _generate_deterministic_verification_data()
    try:
        preds_txt = np.asarray(booster_txt.predict(synth_df), dtype=np.float64)
    except Exception as exc:
        raise ValueError(
            f"Prediction failure on model.txt for '{version}' using synthetic verification fixture: {exc}"
        ) from exc

    if hasattr(wrapper, "predict_proba"):
        try:
            preds_proba = np.asarray(wrapper.predict_proba(synth_df), dtype=np.float64)
        except Exception as exc:
            raise ValueError(
                f"Prediction failure on model.pkl (predict_proba) for '{version}': {exc}"
            ) from exc
        if preds_proba.ndim != 2 or preds_proba.shape != (len(synth_df), 2):
            raise ValueError(
                f"Invalid predict_proba output shape from model.pkl for '{version}': "
                f"expected ({len(synth_df)}, 2), got {preds_proba.shape}."
            )
        if not np.all(np.isfinite(preds_proba)):
            raise ValueError(
                f"Non-finite probabilities generated by model.pkl for '{version}'."
            )
        row_sums = preds_proba[:, 0] + preds_proba[:, 1]
        if not np.allclose(row_sums, 1.0, atol=1e-5):
            raise ValueError(
                f"Probabilities from model.pkl for '{version}' do not sum to 1.0 (max diff: {np.max(np.abs(row_sums - 1.0)):.6e})."
            )
        preds_pos = preds_proba[:, 1]
    else:
        try:
            preds_pos = np.asarray(wrapper_booster.predict(synth_df), dtype=np.float64)
        except Exception as exc:
            raise ValueError(
                f"Prediction failure on model.pkl (booster.predict) for '{version}': {exc}"
            ) from exc

    max_diff = float(np.max(np.abs(preds_txt - preds_pos)))
    if not np.allclose(preds_txt, preds_pos, atol=1e-5, rtol=1e-5):
        raise ValueError(
            f"Prediction parity failure between model.txt and model.pkl for '{version}': "
            f"max absolute difference {max_diff:.8e} exceeds tolerance 1e-5."
        )

    # 5. Threshold validity, ordering, and consistency
    thresholds = meta.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError(f"Missing or invalid 'thresholds' dictionary in metadata for '{version}'.")

    for req_key in ("strict_01_fpr", "standard_10_fpr"):
        if req_key not in thresholds:
            raise ValueError(f"Missing required threshold key '{req_key}' in metadata for '{version}'.")
        val = thresholds[req_key]
        if not _is_valid_finite_number(val) or not (0.0 < float(val) <= 1.0):
            raise ValueError(
                f"Invalid threshold '{req_key}'={val} for '{version}': must be finite float in (0.0, 1.0]."
            )

    th_strict = float(thresholds["strict_01_fpr"])
    th_std = float(thresholds["standard_10_fpr"])
    if th_std >= th_strict:
        raise ValueError(
            f"Inconsistent thresholds (Threshold ordering violation) for '{version}': "
            f"standard_10_fpr ({th_std}) >= strict_01_fpr ({th_strict})."
        )

    # Check optional calibrated thresholds
    if "calibrated_strict_01_fpr" in thresholds and thresholds["calibrated_strict_01_fpr"] is not None:
        cal_strict = thresholds["calibrated_strict_01_fpr"]
        if not _is_valid_finite_number(cal_strict) or not (0.0 < float(cal_strict) <= 1.0):
            raise ValueError(
                f"Invalid calibrated_strict_01_fpr={cal_strict} for '{version}': must be finite float in (0.0, 1.0]."
            )
        if abs(th_strict - float(cal_strict)) > 1e-6:
            raise ValueError(
                f"Threshold mismatch for '{version}': strict_01_fpr ({th_strict}) does not match "
                f"calibrated_strict_01_fpr ({float(cal_strict)}). Baseline threshold must not overwrite calibrated threshold."
            )

    if "calibrated_standard_10_fpr" in thresholds and thresholds["calibrated_standard_10_fpr"] is not None:
        cal_std = thresholds["calibrated_standard_10_fpr"]
        if not _is_valid_finite_number(cal_std) or not (0.0 < float(cal_std) <= 1.0):
            raise ValueError(
                f"Invalid calibrated_standard_10_fpr={cal_std} for '{version}': must be finite float in (0.0, 1.0]."
            )
        if abs(th_std - float(cal_std)) > 1e-6:
            raise ValueError(
                f"Threshold mismatch for '{version}': standard_10_fpr ({th_std}) does not match "
                f"calibrated_standard_10_fpr ({float(cal_std)}). Baseline threshold must not overwrite calibrated threshold."
            )

    # Optional baseline thresholds check
    for b_key in ("baseline_strict_01_fpr", "baseline_standard_10_fpr"):
        if b_key in thresholds and thresholds[b_key] is not None:
            b_val = thresholds[b_key]
            if not _is_valid_finite_number(b_val) or not (0.0 < float(b_val) <= 1.0):
                raise ValueError(
                    f"Invalid optional threshold '{b_key}'={b_val} for '{version}': must be in (0.0, 1.0]."
                )
    if (
        "baseline_strict_01_fpr" in thresholds
        and "baseline_standard_10_fpr" in thresholds
        and thresholds["baseline_strict_01_fpr"] is not None
        and thresholds["baseline_standard_10_fpr"] is not None
    ):
        if float(thresholds["baseline_standard_10_fpr"]) >= float(thresholds["baseline_strict_01_fpr"]):
            raise ValueError(
                f"Threshold ordering violation in baseline thresholds for '{version}': "
                f"baseline_standard_10_fpr ({thresholds['baseline_standard_10_fpr']}) >= baseline_strict_01_fpr ({thresholds['baseline_strict_01_fpr']})."
            )

    # Consistency with serialized wrapper threshold
    wrapper_th = getattr(wrapper, "threshold", None)
    if wrapper_th is not None:
        if not _is_valid_finite_number(wrapper_th) or not (0.0 < float(wrapper_th) <= 1.0):
            raise ValueError(
                f"Invalid threshold in model.pkl wrapper for '{version}': {wrapper_th} (must be finite float in (0.0, 1.0])."
            )
        w_th_float = float(wrapper_th)
        if abs(w_th_float - th_strict) > 1e-6:
            raise ValueError(
                f"Threshold mismatch between metadata and model.pkl for '{version}': "
                f"model.pkl wrapper threshold ({w_th_float}) does not match metadata strict_01_fpr ({th_strict})."
            )

    # Verify predict() decisions on synthetic fixture
    if hasattr(wrapper, "predict") and wrapper_th is not None:
        try:
            preds_class = np.asarray(wrapper.predict(synth_df), dtype=np.int32)
        except Exception as exc:
            raise ValueError(
                f"Prediction failure on model.pkl (predict) for '{version}': {exc}"
            ) from exc
        expected_class = (preds_txt >= float(wrapper_th)).astype(np.int32)
        if not np.array_equal(preds_class, expected_class):
            raise ValueError(
                f"Binary decision parity failure in model.pkl for '{version}': "
                f"wrapper.predict() decisions do not match (preds_txt >= threshold)."
            )

    return {
        "wrapper_type": type(wrapper).__name__,
        "tree_count": wrapper_trees,
        "feature_count": wrapper_features,
        "prediction_parity": True,
        "prediction_max_abs_diff": max_diff,
        "wrapper_threshold": float(wrapper_th) if wrapper_th is not None else None,
        "threshold_consistency": True,
    }


# Phase 3B Stage 2B: Performance validation criteria (aligned with app_fl/server/validation.py)
MIN_VALIDATION_ROC_AUC: float = 0.9800
MAX_VALIDATION_PR_AUC_DROP: float = 0.0150
MAX_VALIDATION_RECALL_01_DROP: float = 0.0200


def _verify_performance_gate(
    version: str,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Phase 3B Stage 2B.1: Strict Server-Side Performance Validation Gate Verification.
    Ensures model promotion is dependent on genuine, trustworthy server-side validation performance.
    Validates:
      1. Presence of a valid, non-empty 'validation_gate' dictionary within evaluation_metrics.
      2. Strict boolean True for validation_gate['passed'].
      3. Binding of validation evidence to candidate version and registered thresholds.
      4. Mandatory quantitative criteria on server validation split:
         - ROC-AUC >= 0.9800 (mandatory, finite, [0, 1])
         - PR-AUC degradation <= 0.0150 (pr_auc_delta >= -0.0150, mandatory, finite)
         - Recall@0.1%FPR degradation <= 0.0200 (recall_01_delta >= -0.0200, mandatory, finite)
      5. Strict consistency between reported deltas and underlying raw candidate/reference metrics
         within 1e-5 numerical tolerance.
      6. Total prohibition of fallback to held-out final test evaluation metrics.
    """
    eval_metrics = meta.get("evaluation_metrics")
    if not isinstance(eval_metrics, dict) or not eval_metrics:
        raise ValueError(
            f"Missing required performance validation evidence for '{version}'. "
            "Candidate cannot be promoted without successful server validation."
        )

    vg = eval_metrics.get("validation_gate")
    if vg is None or not isinstance(vg, dict) or not vg:
        raise ValueError(
            f"Missing required 'validation_gate' dictionary in evaluation_metrics for '{version}'. "
            "Candidate performance must be verified against server validation data."
        )

    passed_flag = vg.get("passed")
    if not isinstance(passed_flag, bool) or passed_flag is not True:
        reasons = vg.get("reasons", ["Validation gate rejected candidate or passed status is not boolean True"])
        reason_str = "; ".join(str(r) for r in reasons) if isinstance(reasons, list) else str(reasons)
        raise ValueError(
            f"Candidate model '{version}' failed server validation gate (passed={passed_flag}): {reason_str}."
        )

    if "candidate_version" in vg and vg["candidate_version"] != version:
        raise ValueError(
            f"Validation gate evidence misassociated: recorded candidate_version '{vg['candidate_version']}' "
            f"does not match registered model version '{version}'."
        )

    if "candidate_thresholds" in vg and isinstance(vg["candidate_thresholds"], dict):
        vg_th = vg["candidate_thresholds"]
        meta_th = meta.get("thresholds", {})
        for req_k in ("strict_01_fpr", "standard_10_fpr"):
            if req_k in vg_th and req_k in meta_th:
                if abs(float(vg_th[req_k]) - float(meta_th[req_k])) > 1e-6:
                    raise ValueError(
                        f"Validation gate threshold mismatch for '{version}': {req_k} in validation_gate "
                        f"({vg_th[req_k]}) does not match registered threshold ({meta_th[req_k]})."
                    )

    cand_m = vg.get("candidate_val_metrics", {}) if isinstance(vg.get("candidate_val_metrics"), dict) else {}
    ref_m = vg.get("reference_val_metrics", {}) if isinstance(vg.get("reference_val_metrics"), dict) else {}

    # Strict isolation: NEVER query or fall back to final_test_evaluation (held-out test split)
    roc_auc_val = cand_m.get("roc_auc", vg.get("roc_auc"))
    cand_pr_auc_val = cand_m.get("pr_auc", vg.get("pr_auc"))

    # 1. Candidate ROC-AUC check (mandatory >= 0.9800)
    if roc_auc_val is None:
        raise ValueError(f"Missing mandatory ROC-AUC validation metric for '{version}'.")
    if not _is_valid_finite_number(roc_auc_val) or not (0.0 <= float(roc_auc_val) <= 1.0):
        raise ValueError(f"Invalid non-finite or out-of-range ROC-AUC={roc_auc_val} for '{version}'.")
    roc_auc = float(roc_auc_val)
    if roc_auc < MIN_VALIDATION_ROC_AUC:
        raise ValueError(
            f"Candidate ROC-AUC ({roc_auc:.4f}) below minimum required threshold of "
            f"{MIN_VALIDATION_ROC_AUC:.4f} for '{version}'."
        )

    # 2. Candidate PR-AUC check
    if cand_pr_auc_val is not None:
        if not _is_valid_finite_number(cand_pr_auc_val) or not (0.0 <= float(cand_pr_auc_val) <= 1.0):
            raise ValueError(f"Invalid non-finite or out-of-range PR-AUC={cand_pr_auc_val} for '{version}'.")

    # 3. PR-AUC degradation check (mandatory, finite, max drop <= 0.0150)
    pr_auc_delta_val = vg.get("pr_auc_delta")
    if pr_auc_delta_val is None and "pr_auc" in cand_m and "pr_auc" in ref_m:
        pr_auc_delta_val = float(cand_m["pr_auc"]) - float(ref_m["pr_auc"])

    if pr_auc_delta_val is None:
        raise ValueError(f"Missing mandatory PR-AUC degradation evidence (pr_auc_delta) for '{version}'.")
    if not _is_valid_finite_number(pr_auc_delta_val):
        raise ValueError(f"Invalid non-finite PR-AUC delta={pr_auc_delta_val} for '{version}'.")

    # Consistency check between reported delta and raw metrics
    if "pr_auc" in cand_m and "pr_auc" in ref_m:
        if not _is_valid_finite_number(cand_m["pr_auc"]) or not _is_valid_finite_number(ref_m["pr_auc"]):
            raise ValueError(f"Invalid non-finite candidate or reference pr_auc in validation_gate for '{version}'.")
        computed_pr_delta = float(cand_m["pr_auc"]) - float(ref_m["pr_auc"])
        if abs(float(pr_auc_delta_val) - computed_pr_delta) > 1e-5:
            raise ValueError(
                f"Contradictory PR-AUC metrics for '{version}': reported pr_auc_delta={pr_auc_delta_val} "
                f"differs from computed candidate ({cand_m['pr_auc']}) - reference ({ref_m['pr_auc']}) = {computed_pr_delta:.6f}."
            )

    pr_auc_delta = float(pr_auc_delta_val)
    if pr_auc_delta < -MAX_VALIDATION_PR_AUC_DROP:
        raise ValueError(
            f"Candidate PR-AUC degradation ({pr_auc_delta:.4f}) exceeds maximum allowable drop "
            f"of {MAX_VALIDATION_PR_AUC_DROP:.4f} for '{version}'."
        )

    # 4. Strict operating point Recall@0.1%FPR degradation check (mandatory, finite, max drop <= 0.0200)
    cand_at_01 = cand_m.get("at_01_fpr", {}) if isinstance(cand_m.get("at_01_fpr"), dict) else {}
    ref_at_01 = ref_m.get("at_01_fpr", {}) if isinstance(ref_m.get("at_01_fpr"), dict) else {}

    recall_01_delta_val = vg.get("recall_01_delta")
    if recall_01_delta_val is None and "recall" in cand_at_01 and "recall" in ref_at_01:
        recall_01_delta_val = float(cand_at_01["recall"]) - float(ref_at_01["recall"])

    if recall_01_delta_val is None:
        raise ValueError(f"Missing mandatory Recall@0.1%FPR degradation evidence (recall_01_delta) for '{version}'.")
    if not _is_valid_finite_number(recall_01_delta_val):
        raise ValueError(f"Invalid non-finite Recall@0.1%FPR delta={recall_01_delta_val} for '{version}'.")

    # Consistency check between reported recall delta and raw metrics
    if "recall" in cand_at_01 and "recall" in ref_at_01:
        if not _is_valid_finite_number(cand_at_01["recall"]) or not _is_valid_finite_number(ref_at_01["recall"]):
            raise ValueError(f"Invalid non-finite candidate or reference recall@0.1% in validation_gate for '{version}'.")
        computed_rec_delta = float(cand_at_01["recall"]) - float(ref_at_01["recall"])
        if abs(float(recall_01_delta_val) - computed_rec_delta) > 1e-5:
            raise ValueError(
                f"Contradictory Recall@0.1%FPR metrics for '{version}': reported recall_01_delta={recall_01_delta_val} "
                f"differs from computed candidate ({cand_at_01['recall']}) - reference ({ref_at_01['recall']}) = {computed_rec_delta:.6f}."
            )

    recall_01_delta = float(recall_01_delta_val)
    if recall_01_delta < -MAX_VALIDATION_RECALL_01_DROP:
        raise ValueError(
            f"Candidate Recall@0.1%FPR degradation ({recall_01_delta:.4f}) exceeds maximum allowable drop "
            f"of {MAX_VALIDATION_RECALL_01_DROP:.4f} for '{version}'."
        )

    return {
        "verified": True,
        "roc_auc": roc_auc,
        "pr_auc": float(cand_pr_auc_val) if cand_pr_auc_val is not None else None,
        "pr_auc_delta": pr_auc_delta,
        "recall_01_delta": recall_01_delta,
    }


class RegistryCrashSimulationError(RuntimeError):
    """Exception raised by fault injection hooks to simulate process termination."""
    _is_simulated_crash = True


class RegistryTransactionStatus(str, Enum):
    PREPARED = "prepared"
    COMMITTED = "committed"
    ABORTED = "aborted"


class RegistryTransactionAction(str, Enum):
    PROMOTE = "promote"
    ROLLBACK = "rollback"
    POST_TRAINING_EVAL = "post_training_eval"


class RegistryTransaction:
    """
    Phase 3B Stage 3: Isolated Multi-File Registry Transaction.
    Maintains pre-image backups and staged file replacements to ensure all-or-nothing
    atomicity, crash consistency, and deterministic recovery across metadata, models,
    and index pointers.
    """

    def __init__(
        self,
        tx_id: str,
        action: str,
        target_version: str,
        tx_folder: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.tx_id = tx_id
        self.action = action
        self.target_version = target_version
        self.tx_folder = tx_folder
        self.metadata = metadata or {}
        self.status = RegistryTransactionStatus.PREPARED
        self.operations: List[Dict[str, Any]] = []
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.committed_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tx_id": self.tx_id,
            "action": self.action,
            "target_version": self.target_version,
            "status": self.status.value,
            "created_at": self.created_at,
            "committed_at": self.committed_at,
            "operations": self.operations,
            "metadata": self.metadata,
        }


class RegistryTransactionManager:
    """
    Phase 3B Stage 3: Durable, Crash-Consistent Transaction Manager for APPModelRegistry.
    Provides two-phase commit (2PC) write-ahead logging (WAL) over local filesystem:
      Phase 1 (Prepare): Pre-image backups of existing files are recorded.
                        New file versions are staged and synced.
                        Transaction journal written with status='prepared'.
      Phase 2 (Commit): Journal updated atomically to status='committed' (Commit Point).
                        Staged files are applied to target locations using atomic os.replace.
                        Journal and staging directories are purged.

    Windows/NTFS Durability Notes:
      On Windows NTFS, file system write caching, delayed metadata flushing, and non-atomic
      multi-file directory operations mean that os.replace provides atomic replacement only
      at the single-file level. While flush() and os.fsync() force data to the OS and storage
      controller cache, consumer SSDs or OS power failures before the disk cache is flushed
      to non-volatile storage can still risk data loss unless hardware write-through or UPS
      is present. The write-ahead transaction journal with pre-image backups and explicit
      commit point provides crash consistency across multi-file operations for software-level
      process crashes, power interruptions, and restarts, but does not provide distributed
      two-phase commit or transactional filesystem guarantees beyond local NTFS semantics.

    Crash Recovery:
      - 'prepared' journal -> Roll back all files from pre-image backups (abort).
      - 'committed' journal -> Roll forward all staged files to target locations (apply).
    """

    def __init__(
        self,
        models_root: str,
        save_index_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.models_root = os.path.abspath(models_root)
        self.journal_path = os.path.join(self.models_root, ".registry_journal.json")
        self.tx_dir = os.path.join(self.models_root, ".transactions")
        self.save_index_fn = save_index_fn
        self._fault_hook: Optional[Tuple[str, Exception]] = None

    def set_fault_injection(self, point: Optional[str], exception: Optional[Exception] = None) -> None:
        """Configures a deterministic fault injection trigger for recovery testing."""
        if point is None:
            self._fault_hook = None
        else:
            exc = exception or RegistryCrashSimulationError(f"Simulated crash at {point}")
            setattr(exc, "_is_simulated_crash", True)
            self._fault_hook = (point, exc)

    def is_simulated_crash(self, exc: Exception) -> bool:
        return isinstance(exc, RegistryCrashSimulationError) or getattr(exc, "_is_simulated_crash", False)

    def _check_fault(self, point: str) -> None:
        if self._fault_hook and self._fault_hook[0] == point:
            exc = self._fault_hook[1]
            self._fault_hook = None
            raise exc

    def _validate_path_in_root(self, path: str) -> str:
        """Ensures path does not escape models_root (path-traversal protection)."""
        abs_root = os.path.normcase(os.path.abspath(self.models_root))
        abs_path = os.path.normcase(os.path.abspath(path))
        try:
            common = os.path.commonpath([abs_root, abs_path])
            if common != abs_root:
                raise ValueError(
                    f"Path traversal detected: path '{path}' escapes registry root '{self.models_root}'."
                )
        except Exception as exc:
            raise ValueError(
                f"Path traversal detected for path '{path}': {exc}"
            ) from exc
        return os.path.abspath(path)

    def begin_transaction(
        self,
        action: str,
        target_version: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RegistryTransaction:
        clean_v = _validate_safe_model_version(target_version)
        tx_id = f"tx_{uuid.uuid4().hex[:12]}_{int(time.time())}"
        tx_folder = os.path.join(self.tx_dir, tx_id)
        os.makedirs(os.path.join(tx_folder, "staged"), exist_ok=True)
        os.makedirs(os.path.join(tx_folder, "backups"), exist_ok=True)
        tx = RegistryTransaction(
            tx_id=tx_id,
            action=action,
            target_version=clean_v,
            tx_folder=tx_folder,
            metadata=metadata,
        )
        tx.stage_json = lambda target_p, data: self.stage_json(tx, target_p, data)
        tx.stage_bytes = lambda target_p, b_data, is_j=False: self.stage_bytes(tx, target_p, b_data, is_json=is_j)
        return tx

    def stage_json(
        self,
        tx: RegistryTransaction,
        target_path: str,
        data: Dict[str, Any],
    ) -> None:
        payload_bytes = json.dumps(data, indent=2).encode("utf-8")
        is_index = os.path.basename(target_path) == "registry_index.json"
        self.stage_bytes(tx, target_path, payload_bytes, is_json=True, is_index=is_index, data=data)

    def stage_bytes(
        self,
        tx: RegistryTransaction,
        target_path: str,
        payload_bytes: bytes,
        is_json: bool = False,
        is_index: bool = False,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        abs_target = self._validate_path_in_root(target_path)
        norm_target = abs_target.replace("\\", "/")
        if "/baseline/APP_B_v1" in norm_target:
            raise PermissionError(f"Cannot mutate immutable baseline artifact at '{abs_target}'!")

        file_id = f"f_{len(tx.operations)}_{uuid.uuid4().hex[:6]}"
        backup_path = None
        if os.path.exists(abs_target):
            ext = os.path.splitext(abs_target)[1]
            backup_path = os.path.join(tx.tx_folder, "backups", f"{file_id}_bak{ext}")
            shutil.copy2(abs_target, backup_path)

        ext = os.path.splitext(abs_target)[1]
        staged_path = os.path.join(tx.tx_folder, "staged", f"{file_id}_staged{ext}")
        with open(staged_path, "wb") as f:
            f.write(payload_bytes)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

        op_entry = {
            "target_path": abs_target,
            "staged_path": staged_path,
            "backup_path": backup_path,
            "is_json": is_json,
            "is_index": is_index,
        }
        if data is not None:
            op_entry["data"] = data
        tx.operations.append(op_entry)

    def prepare(self, tx: RegistryTransaction) -> None:
        self._check_fault("before_prepare")
        tx.status = RegistryTransactionStatus.PREPARED
        self._write_journal_atomically(tx.to_dict())
        self._check_fault("before_commit")

    def commit(self, tx: RegistryTransaction) -> None:
        """
        ATOMIC COMMIT POINT:
        Once the journal is updated with status='committed', the transaction is durable.
        Any subsequent failure will be rolled forward during recovery.
        """
        tx.status = RegistryTransactionStatus.COMMITTED
        tx.committed_at = datetime.now(timezone.utc).isoformat()
        self._write_journal_atomically(tx.to_dict())
        self._check_fault("after_commit")

    def apply(self, tx: RegistryTransaction) -> None:
        """Applies staged files to targets using atomic replacement and clears journal."""
        self._apply_operations(tx.operations)
        self._clear_transaction(tx)

    def abort(self, tx: RegistryTransaction) -> None:
        """Aborts uncommitted transaction, restoring backups if any targets were modified."""
        self._abort_operations(tx.operations)
        self._clear_transaction(tx)

    def _write_journal_atomically(self, payload: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.journal_path), exist_ok=True)
        temp_journal = os.path.join(
            os.path.dirname(self.journal_path),
            f".tmp_journal_{uuid.uuid4().hex[:8]}.json",
        )
        try:
            with open(temp_journal, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(temp_journal, self.journal_path)
        except Exception:
            if os.path.exists(temp_journal):
                try:
                    os.remove(temp_journal)
                except OSError:
                    pass
            raise

    def _apply_operations(self, operations: List[Dict[str, Any]]) -> None:
        for idx, op in enumerate(operations):
            target = op["target_path"]
            staged = op["staged_path"]
            if not os.path.exists(staged):
                raise FileNotFoundError(f"Missing staged file during transaction apply: '{staged}'.")

            if op.get("is_index") and self.save_index_fn is not None:
                idx_data = op.get("data")
                if idx_data is None:
                    with open(staged, "r", encoding="utf-8") as f:
                        idx_data = json.load(f)
                self.save_index_fn(idx_data)
            else:
                target_dir = os.path.dirname(target)
                os.makedirs(target_dir, exist_ok=True)
                temp_target = os.path.join(target_dir, f".tmp_apply_{uuid.uuid4().hex[:8]}")
                shutil.copy2(staged, temp_target)
                with open(temp_target, "rb") as f:
                    try:
                        f.flush()
                        os.fsync(f.fileno())
                    except OSError:
                        pass
                os.replace(temp_target, target)

            if idx == 0:
                self._check_fault("mid_apply")

    def _abort_operations(self, operations: List[Dict[str, Any]]) -> None:
        for op in operations:
            target = op["target_path"]
            backup = op.get("backup_path")
            if backup and os.path.exists(backup):
                target_dir = os.path.dirname(target)
                os.makedirs(target_dir, exist_ok=True)
                temp_target = os.path.join(target_dir, f".tmp_abort_{uuid.uuid4().hex[:8]}")
                shutil.copy2(backup, temp_target)
                os.replace(temp_target, target)
            elif not backup and os.path.exists(target):
                try:
                    os.remove(target)
                except OSError:
                    pass

    def _clear_transaction(self, tx: RegistryTransaction) -> None:
        if os.path.exists(self.journal_path):
            try:
                os.remove(self.journal_path)
            except OSError:
                pass
        if os.path.exists(tx.tx_folder):
            shutil.rmtree(tx.tx_folder, ignore_errors=True)

    def recover(self) -> Dict[str, Any]:
        """
        Evaluates and recovers any pending transaction journal in models_root.
        Guarantees deterministic, idempotent recovery.
        Fails closed on corrupt, malformed, or path-traversing journals.
        """
        if not os.path.exists(self.journal_path):
            return {"recovered": False, "reason": "no_pending_transactions"}

        # Read journal
        try:
            with open(self.journal_path, "r", encoding="utf-8") as f:
                content = f.read()
            if not content.strip():
                raise ValueError("Transaction journal file is empty.")
            journal = json.loads(content)
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable transaction journal at '{self.journal_path}': {exc}") from exc

        if not isinstance(journal, dict):
            raise ValueError(f"Malformed transaction journal at '{self.journal_path}': expected JSON dict.")

        required_keys = ("tx_id", "action", "status", "target_version", "operations")
        for k in required_keys:
            if k not in journal:
                raise ValueError(f"Incomplete transaction journal at '{self.journal_path}': missing key '{k}'.")

        operations = journal.get("operations")
        if not isinstance(operations, list):
            raise ValueError(f"Malformed operations in journal: {type(operations).__name__}")

        for op in operations:
            if not isinstance(op, dict) or "target_path" not in op or "staged_path" not in op:
                raise ValueError(f"Malformed operation entry in journal: {op}")
            # Strict path traversal check on all paths
            self._validate_path_in_root(op["target_path"])
            self._validate_path_in_root(op["staged_path"])
            if op.get("backup_path"):
                self._validate_path_in_root(op["backup_path"])

        status = journal.get("status")
        tx_id = journal.get("tx_id")
        action = journal.get("action")
        target_v = journal.get("target_version")
        tx_folder = os.path.join(self.tx_dir, tx_id)

        if status == RegistryTransactionStatus.COMMITTED.value:
            # Committed transaction -> Roll Forward
            # Ensure target version is not rejected in staged metadata
            for op in operations:
                if op["target_path"].endswith("metadata.json"):
                    if os.path.exists(op["staged_path"]):
                        with open(op["staged_path"], "r", encoding="utf-8") as mf:
                            m_obj = json.load(mf)
                        if m_obj.get("promotion_status") == "rejected" and action in ("promote", "rollback"):
                            raise ValueError(
                                f"Cannot recover committed transaction: target model '{target_v}' is marked rejected."
                            )

            self._apply_operations(operations)
            if os.path.exists(self.journal_path):
                os.remove(self.journal_path)
            if os.path.exists(tx_folder):
                shutil.rmtree(tx_folder, ignore_errors=True)
            logger.info(f"[Recovery] Successfully rolled forward committed transaction {tx_id} ({action} {target_v}).")
            return {
                "recovered": True,
                "outcome": "rolled_forward",
                "tx_id": tx_id,
                "action": action,
                "target_version": target_v,
            }

        elif status == RegistryTransactionStatus.PREPARED.value:
            # Uncommitted transaction -> Roll Back
            self._abort_operations(operations)
            if os.path.exists(self.journal_path):
                os.remove(self.journal_path)
            if os.path.exists(tx_folder):
                shutil.rmtree(tx_folder, ignore_errors=True)
            logger.info(f"[Recovery] Successfully rolled back uncommitted transaction {tx_id} ({action} {target_v}).")
            return {
                "recovered": True,
                "outcome": "rolled_back",
                "tx_id": tx_id,
                "action": action,
                "target_version": target_v,
            }
        else:
            raise ValueError(f"Unrecognized transaction journal status '{status}' in '{self.journal_path}'.")


class APPModelRegistry:
    """
    Phase 10: Versioned Model Registry for APP Model B Baseline and Federated Models.
    Directory layout:
        models/
            app/
                registry_index.json
                baseline/
                    APP_B_v1/
                        model.txt
                        model.pkl
                        metadata.json
                federated/
                    APP_FL_v1/
                    APP_FL_v2/
                    ...
    Never overwrites the baseline model. Supports explicit promotion:
        candidate -> validated -> approved -> deployed
    """

    PROTECTED_IMMUTABLE_VERSIONS: Set[str] = {"APP_B_v1"}

    VALID_PROMOTION_TRANSITIONS: Dict[str, Set[str]] = {
        ModelPromotionStatus.CANDIDATE.value: {
            ModelPromotionStatus.VALIDATED.value,
            ModelPromotionStatus.REJECTED.value,
        },
        ModelPromotionStatus.VALIDATED.value: {
            ModelPromotionStatus.APPROVED.value,
            ModelPromotionStatus.REJECTED.value,
        },
        ModelPromotionStatus.APPROVED.value: {
            ModelPromotionStatus.DEPLOYED.value,
            ModelPromotionStatus.REJECTED.value,
        },
        ModelPromotionStatus.DEPLOYED.value: {
            ModelPromotionStatus.APPROVED.value,
            ModelPromotionStatus.REJECTED.value,
        },
        ModelPromotionStatus.REJECTED.value: set(),
    }

    def __init__(
        self,
        models_root: str = MODELS_ROOT,
        allow_non_dp_promotion: Optional[bool] = None,
        allow_client_level_dp_promotion: Optional[bool] = None,
        require_performance_validation: Optional[bool] = None,
    ):
        self.models_root = models_root
        self._thread_lock = threading.Lock()
        self.baseline_dir = os.path.join(models_root, "baseline", "APP_B_v1")
        self.federated_dir = os.path.join(models_root, "federated")
        self.index_path = os.path.join(models_root, "registry_index.json")
        self.journal_path = os.path.join(models_root, ".registry_journal.json")
        self._tx_manager = RegistryTransactionManager(
            models_root=self.models_root,
            save_index_fn=lambda data: self._save_index(data),
        )

        self.allow_non_dp_promotion: bool = (
            allow_non_dp_promotion
            if allow_non_dp_promotion is not None
            else (os.environ.get("FL_ALLOW_NON_DP_PROMOTION", "false").lower() in ("true", "1", "yes"))
        )
        self.allow_client_level_dp_promotion: bool = (
            allow_client_level_dp_promotion
            if allow_client_level_dp_promotion is not None
            else (os.environ.get("FL_ALLOW_CLIENT_LEVEL_DP_PROMOTION", "false").lower() in ("true", "1", "yes"))
        )
        self.require_performance_validation: bool = (
            require_performance_validation
            if require_performance_validation is not None
            else (os.environ.get("FL_REQUIRE_PERFORMANCE_VALIDATION", "true").lower() in ("true", "1", "yes"))
        )

        os.makedirs(self.baseline_dir, exist_ok=True)
        os.makedirs(self.federated_dir, exist_ok=True)
        with self._registry_lock():
            self._tx_manager.recover()
            self._ensure_baseline_registered()

    def recover_pending_transactions(self) -> Dict[str, Any]:
        """
        Recovers any pending transaction journal under cross-process registry lock.
        Deterministic and idempotent.
        """
        with self._registry_lock():
            return self._tx_manager.recover()

    def set_fault_injection(self, point: Optional[str], exception: Optional[Exception] = None) -> None:
        """Configures deterministic fault injection on the underlying transaction manager."""
        self._tx_manager.set_fault_injection(point, exception)

    @contextlib.contextmanager
    def _registry_lock(self, timeout: float = 10.0, retry_delay: float = 0.05):
        """
        Cross-process and cross-thread exclusive lock on models_root.
        Prevents concurrent registration attempts from claiming the same version.
        Uses atomic file creation (O_CREAT | O_EXCL) on Windows and POSIX.
        """
        lock_path = os.path.join(self.models_root, ".registry.lock")
        start_time = time.time()
        acquired = False

        with self._thread_lock:
            while time.time() - start_time < timeout:
                try:
                    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                    os.close(fd)
                    acquired = True
                    break
                except FileExistsError:
                    time.sleep(retry_delay)

            if not acquired:
                raise TimeoutError(
                    f"Could not acquire exclusive registry lock at {lock_path} within {timeout}s."
                )

            try:
                yield
            finally:
                if os.path.exists(lock_path):
                    try:
                        os.remove(lock_path)
                    except OSError:
                        pass

    def _ensure_baseline_registered(self) -> None:
        """Copies the immutable baseline model into models/app/baseline/APP_B_v1 if not yet present."""
        meta_path = os.path.join(self.baseline_dir, "metadata.json")
        txt_dest = os.path.join(self.baseline_dir, "model.txt")
        pkl_dest = os.path.join(self.baseline_dir, "model.pkl")

        if not os.path.exists(txt_dest) and os.path.exists(BASELINE_TXT_PATH):
            shutil.copy2(BASELINE_TXT_PATH, txt_dest)
        if not os.path.exists(pkl_dest) and os.path.exists(BASELINE_PKL_PATH):
            shutil.copy2(BASELINE_PKL_PATH, pkl_dest)

        if not os.path.exists(meta_path):
            baseline_meta = ModelVersionMetadata(
                model_version="APP_B_v1",
                model_type="LightGBM_GBDT_39F",
                training_method="centralized_temporal_baseline",
                training_round=0,
                training_timestamp="2026-08-14T12:23:41Z",
                client_count=1,
                training_sample_count=6166013,
                positive_sample_count=6674,
                evaluation_metrics={
                    "roc_auc": 0.996663,
                    "pr_auc": 0.856680,
                    "recall_at_01_fpr": 0.9300,
                    "precision_at_01_fpr": 0.9113,
                    "fpr_at_01": 0.001165,
                    "f1_at_01_fpr": 0.9206,
                    "recall_at_10_fpr": 0.9961,
                    "precision_at_10_fpr": 0.8470,
                    "fpr_at_10": 0.002318,
                    "f1_at_10_fpr": 0.9155,
                },
                parent_model_version=None,
                promotion_status=ModelPromotionStatus.DEPLOYED,
                num_trees=4,
                thresholds={
                    "strict_01_fpr": THRESHOLD_STRICT_01_FPR,
                    "standard_10_fpr": THRESHOLD_STANDARD_10_FPR,
                },
                dp_metadata={
                    "dp_enabled": False,
                    "dp_mode": "off",
                    "note": "Centrally trained baseline prior; not differentially private.",
                },
            )
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(baseline_meta.model_dump(), f, indent=2)

        # Also initialize APP_FL_v1 (Round 0 federated seed identical to APP_B_v1)
        fl_v1_dir = os.path.join(self.federated_dir, "APP_FL_v1")
        fl_v1_meta_path = os.path.join(fl_v1_dir, "metadata.json")
        if not os.path.exists(fl_v1_meta_path):
            os.makedirs(fl_v1_dir, exist_ok=True)
            if os.path.exists(txt_dest):
                shutil.copy2(txt_dest, os.path.join(fl_v1_dir, "model.txt"))
            if os.path.exists(pkl_dest):
                shutil.copy2(pkl_dest, os.path.join(fl_v1_dir, "model.pkl"))
            fl_v1_meta = ModelVersionMetadata(
                model_version="APP_FL_v1",
                model_type="LightGBM_GBDT_39F",
                training_method="federated_seed_from_baseline",
                training_round=0,
                training_timestamp=datetime.now(timezone.utc).isoformat(),
                client_count=3,
                training_sample_count=6166013,
                positive_sample_count=6674,
                evaluation_metrics={
                    "roc_auc": 0.996663,
                    "pr_auc": 0.856680,
                    "recall_at_01_fpr": 0.9300,
                    "precision_at_01_fpr": 0.9113,
                },
                parent_model_version="APP_B_v1",
                promotion_status=ModelPromotionStatus.VALIDATED,
                num_trees=4,
                thresholds={
                    "strict_01_fpr": THRESHOLD_STRICT_01_FPR,
                    "standard_10_fpr": THRESHOLD_STANDARD_10_FPR,
                },
                dp_metadata={
                    "dp_enabled": False,
                    "dp_mode": "off",
                    "note": "Round 0 federated seed copied from APP_B_v1; not differentially private.",
                },
            )

            with open(fl_v1_meta_path, "w", encoding="utf-8") as f:
                json.dump(fl_v1_meta.model_dump(), f, indent=2)

        if not os.path.exists(self.index_path):
            self._save_index(
                {
                    "baseline_version": "APP_B_v1",
                    "active_fl_version": "APP_FL_v1",
                    "deployed_inference_version": "APP_B_v1",
                    "versions": ["APP_B_v1", "APP_FL_v1"],
                }
            )

    def _load_index(self) -> Dict[str, Any]:
        with open(self.index_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_index(self, data: Dict[str, Any]) -> None:
        temp_path = os.path.join(
            os.path.dirname(self.index_path),
            f".tmp_{os.path.basename(self.index_path)}_{uuid.uuid4().hex[:8]}"
        )
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(temp_path, self.index_path)
        except Exception:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            raise

    def get_version_dir(self, version: str) -> str:
        clean_v = _validate_safe_model_version(version)
        if clean_v == "APP_B_v1":
            return self.baseline_dir
        return _resolve_and_constrain_path(self.federated_dir, clean_v)

    def get_next_available_version(self, prefix: str = "APP_FL_v") -> str:
        """
        Calculates the next monotonically increasing federated model version.
        Considers both registered versions in registry_index.json and directory
        names present in models/app/federated/.
        Ignores unrelated patterns (e.g., APP_FL_SAMP_v1).
        Fails safely if registry or filesystem inspection encounters unexpected errors.
        """
        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
        found_ints = set()

        # 1. Inspect registry index
        if not os.path.exists(self.index_path):
            pass
        else:
            idx = self._load_index()
            if not isinstance(idx, dict) or "versions" not in idx:
                raise ValueError(
                    f"Corrupted registry index at {self.index_path}: missing 'versions' list."
                )
            for v in idx.get("versions", []):
                match = pattern.match(v)
                if match:
                    found_ints.add(int(match.group(1)))

        # 2. Inspect federated directory on filesystem
        if not os.path.exists(self.federated_dir):
            pass
        else:
            entries = os.listdir(self.federated_dir)
            for entry in entries:
                match = pattern.match(entry)
                if match:
                    found_ints.add(int(match.group(1)))
                # Also check in-flight staging directories (.tmp_APP_FL_v11_...)
                if entry.startswith(".tmp_"):
                    tmp_parts = entry[len(".tmp_"):].split("_")
                    if len(tmp_parts) >= 2:
                        tmp_cand = "_".join(tmp_parts[:-1])
                        match_tmp = pattern.match(tmp_cand)
                        if match_tmp:
                            found_ints.add(int(match_tmp.group(1)))

        max_int = max(found_ints, default=0)
        return f"{prefix}{max_int + 1}"

    def register_federated_model(
        self,
        version: str,
        booster: lgb.Booster,
        training_round: int,
        client_count: int,
        training_sample_count: int,
        positive_sample_count: int,
        evaluation_metrics: Dict[str, Any],
        parent_model_version: str,
        promotion_status: ModelPromotionStatus = ModelPromotionStatus.CANDIDATE,
        thresholds: Optional[Dict[str, float]] = None,
        training_method: str = "FedGBDT-Hybrid (Hessian Leaf Refit + Weighted Residual Trees)",
        dp_metadata: Optional[Dict[str, Any]] = None,
        differential_privacy: Optional[Dict[str, Any]] = None,
    ) -> ModelVersionMetadata:
        """
        Saves and registers a new federated model version without touching the baseline.
        Does NOT automatically activate or deploy the model.
        Protects existing models from duplicate collision.
        Uses atomic directory staging to prevent partial writes.
        Rolls back newly created artifacts if registry index writing fails.
        Validates that a candidate cannot be marked DP-trained when DP was disabled.
        """
        if version == "APP_B_v1":
            raise PermissionError("Cannot overwrite immutable baseline model APP_B_v1!")

        status_enum = (
            promotion_status
            if isinstance(promotion_status, ModelPromotionStatus)
            else ModelPromotionStatus(str(promotion_status).lower())
        )
        if status_enum not in (
            ModelPromotionStatus.CANDIDATE,
            ModelPromotionStatus.VALIDATED,
            ModelPromotionStatus.REJECTED,
        ):
            raise ValueError(
                f"Direct registration of model '{version}' with status '{status_enum.value}' is prohibited. "
                "Initial registration status must be CANDIDATE, VALIDATED, or REJECTED. "
                "Transition to APPROVED or DEPLOYED requires the explicit promote_model() lifecycle."
            )

        raw_dp_meta = dp_metadata if dp_metadata is not None else differential_privacy
        # Validate DP metadata integrity
        if raw_dp_meta is None:
            resolved_dp_metadata: Dict[str, Any] = {
                "dp_enabled": False,
                "dp_mode": "off",
            }
        else:
            resolved_dp_metadata = dict(raw_dp_meta)
            dp_enabled_flag = bool(resolved_dp_metadata.get("dp_enabled", False))
            dp_mode_val = str(resolved_dp_metadata.get("dp_mode", "off"))
            if dp_enabled_flag and dp_mode_val not in ("record_level", "client_level"):
                raise ValueError(
                    f"Cannot mark candidate model '{version}' as DP-trained when dp_mode is '{dp_mode_val}'!"
                )
            if not dp_enabled_flag and dp_mode_val in ("record_level", "client_level"):
                raise ValueError(
                    f"Inconsistent dp_metadata for '{version}': dp_enabled=False but dp_mode='{dp_mode_val}'."
                )
            if dp_enabled_flag:
                required_dp_keys = ("adjacency_model", "noise_multiplier", "delta", "cumulative_epsilon")
                for req_k in required_dp_keys:
                    if req_k not in resolved_dp_metadata or resolved_dp_metadata[req_k] is None:
                        raise ValueError(
                            f"DP-trained model '{version}' is missing required dp_metadata field '{req_k}'."
                        )

        with self._registry_lock():
            target_dir = self.get_version_dir(version)
            idx = self._load_index()

            if version in idx.get("versions", []) or os.path.exists(target_dir):
                raise FileExistsError(
                    f"Model version '{version}' already exists in registry index or filesystem. "
                    "Registration aborted to prevent overwrite."
                )

            if thresholds is None and isinstance(evaluation_metrics, dict):
                vg = evaluation_metrics.get("validation_gate")
                if isinstance(vg, dict) and isinstance(vg.get("candidate_thresholds"), dict):
                    thresholds = dict(vg["candidate_thresholds"])

            if thresholds is None:
                th: Dict[str, float] = {
                    "strict_01_fpr": THRESHOLD_STRICT_01_FPR,
                    "standard_10_fpr": THRESHOLD_STANDARD_10_FPR,
                }
            else:
                th = dict(thresholds)

            # Strictly validate required thresholds (F-07)
            if "strict_01_fpr" not in th:
                th["strict_01_fpr"] = THRESHOLD_STRICT_01_FPR
            if "standard_10_fpr" not in th:
                th["standard_10_fpr"] = THRESHOLD_STANDARD_10_FPR

            for req_key in ("strict_01_fpr", "standard_10_fpr"):
                val = th[req_key]
                if not _is_valid_finite_number(val) or not (0.0 < float(val) <= 1.0):
                    raise ValueError(
                        f"Invalid threshold '{req_key}'={val} during registration of '{version}': "
                        f"must be a finite float in (0.0, 1.0]."
                    )

            th_strict_val = float(th["strict_01_fpr"])
            th_std_val = float(th["standard_10_fpr"])
            if th_std_val >= th_strict_val and promotion_status != ModelPromotionStatus.REJECTED:
                raise ValueError(
                    f"Threshold ordering violation during registration of '{version}': "
                    f"standard_10_fpr ({th_std_val}) >= strict_01_fpr ({th_strict_val})."
                )

            if "calibrated_strict_01_fpr" not in th:
                th["calibrated_strict_01_fpr"] = th_strict_val
            else:
                cal_s = th["calibrated_strict_01_fpr"]
                if not _is_valid_finite_number(cal_s) or not (0.0 < float(cal_s) <= 1.0):
                    raise ValueError(f"Invalid calibrated_strict_01_fpr={cal_s} during registration.")
                if abs(th_strict_val - float(cal_s)) > 1e-6:
                    raise ValueError(
                        f"Threshold mismatch during registration of '{version}': strict_01_fpr ({th_strict_val}) "
                        f"does not match calibrated_strict_01_fpr ({float(cal_s)})."
                    )

            if "calibrated_standard_10_fpr" not in th:
                th["calibrated_standard_10_fpr"] = th_std_val
            else:
                cal_std = th["calibrated_standard_10_fpr"]
                if not _is_valid_finite_number(cal_std) or not (0.0 < float(cal_std) <= 1.0):
                    raise ValueError(f"Invalid calibrated_standard_10_fpr={cal_std} during registration.")
                if abs(th_std_val - float(cal_std)) > 1e-6:
                    raise ValueError(
                        f"Threshold mismatch during registration of '{version}': standard_10_fpr ({th_std_val}) "
                        f"does not match calibrated_standard_10_fpr ({float(cal_std)})."
                    )

            th.setdefault("baseline_strict_01_fpr", THRESHOLD_STRICT_01_FPR)
            th.setdefault("baseline_standard_10_fpr", THRESHOLD_STANDARD_10_FPR)

            # Stage files in a temporary staging directory on the same filesystem
            staging_dir = os.path.join(
                self.federated_dir,
                f".tmp_{version}_{uuid.uuid4().hex[:8]}"
            )
            os.makedirs(staging_dir, exist_ok=True)
            newly_created_target_dir = False
            try:
                wrapper_th = th_strict_val
                save_booster_artifacts(booster, staging_dir, threshold=wrapper_th)

                metadata = ModelVersionMetadata(
                    model_version=version,
                    model_type="LightGBM_GBDT_39F",
                    training_method=training_method,
                    training_round=training_round,
                    training_timestamp=datetime.now(timezone.utc).isoformat(),
                    client_count=client_count,
                    training_sample_count=training_sample_count,
                    positive_sample_count=positive_sample_count,
                    evaluation_metrics=evaluation_metrics,
                    parent_model_version=parent_model_version,
                    promotion_status=status_enum,
                    num_trees=int(booster.num_trees()),
                    thresholds=th,
                    dp_metadata=resolved_dp_metadata,
                )


                meta_path = os.path.join(staging_dir, "metadata.json")
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(metadata.model_dump(), f, indent=2)

                # Atomically move staging directory into place
                os.replace(staging_dir, target_dir)
                newly_created_target_dir = True

                # Update index without modifying active_fl_version or deployed_inference_version
                idx["versions"].append(version)
                self._save_index(idx)
            except Exception:
                # 1. Clean up staging directory if left
                if os.path.exists(staging_dir):
                    shutil.rmtree(staging_dir, ignore_errors=True)
                # 2. Roll back newly created target_dir if index write failed,
                # restoring consistent state without deleting any pre-existing artifacts.
                if newly_created_target_dir and os.path.exists(target_dir):
                    shutil.rmtree(target_dir, ignore_errors=True)
                raise

            logger.info(
                f"Registered model version {version} (status={promotion_status.value}, "
                f"trees={booster.num_trees()}, parent={parent_model_version}). "
                f"Active FL remains {idx.get('active_fl_version')}, Deployed remains {idx.get('deployed_inference_version')}."
            )
            return metadata

    def _write_json_atomically(self, path: str, payload: Dict[str, Any]) -> None:
        """Atomically writes a JSON dictionary to path using a sibling temporary file and os.replace."""
        temp_path = os.path.join(
            os.path.dirname(os.path.abspath(path)),
            f".tmp_{os.path.basename(path)}_{uuid.uuid4().hex[:8]}",
        )
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(temp_path, path)
        except Exception:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            raise

    def get_model_metadata(self, version: str) -> Dict[str, Any]:
        """Reads and returns the parsed metadata.json dictionary for a registered model version."""
        v_dir = self.get_version_dir(version)
        meta_path = os.path.join(v_dir, "metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Model metadata for '{version}' not found at {meta_path}.")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def classify_and_verify_dp(
        self,
        version_or_metadata: Any,
        booster: Optional[lgb.Booster] = None,
        dp_state_path: Optional[str] = None,
        accountant_state_path: Optional[str] = None,
        require_accountant_state: bool = True,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Classifies and verifies DP metadata for a registered version string or metadata dict.
        """
        resolved_state_path = dp_state_path if dp_state_path is not None else accountant_state_path
        if isinstance(version_or_metadata, str):
            try:
                clean_v = _validate_safe_model_version(version_or_metadata)
            except ValueError as ve:
                return DPClassification.INVALID_DP_METADATA.value, {
                    "classification": DPClassification.INVALID_DP_METADATA.value,
                    "valid": False,
                    "dp_enabled": False,
                    "reasons": [str(ve)],
                }
            v_dir = self.get_version_dir(clean_v)
            meta_path = os.path.join(v_dir, "metadata.json")
            txt_path = os.path.join(v_dir, "model.txt")
            if not os.path.exists(meta_path):
                raise FileNotFoundError(f"Model metadata for '{clean_v}' not found at {meta_path}.")
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if booster is None and os.path.exists(txt_path) and os.path.getsize(txt_path) > 0:
                try:
                    booster = lgb.Booster(model_file=txt_path)
                except Exception:
                    booster = None
        else:
            meta = version_or_metadata

        return classify_and_verify_dp_metadata(
            metadata=meta,
            booster=booster,
            models_root=self.models_root,
            dp_state_path=resolved_state_path,
            require_accountant_state=require_accountant_state,
            strict_artifact_check=True,
        )

    def verify_model_for_promotion(
        self,
        version: str,
        target_status: Optional[ModelPromotionStatus] = None,
        require_accountant_state: bool = True,
        dp_state_path: Optional[str] = None,
        accountant_state_path: Optional[str] = None,
        allow_non_dp_promotion: Optional[bool] = None,
        allow_client_level_dp_promotion: Optional[bool] = None,
        require_performance_validation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Phase 3B (Part B): Strict Pre-Promotion Verification Gate.
        Read-only verification of all 12 promotion safety criteria before a model
        can transition to APPROVED or DEPLOYED.
        Never automatically promotes or deploys the model.
        """
        resolved_state_path = dp_state_path if dp_state_path is not None else accountant_state_path

        # 12. Check protected immutable baseline artifact
        if version in self.PROTECTED_IMMUTABLE_VERSIONS:
            raise PermissionError(
                f"Model version '{version}' is a protected immutable baseline artifact and cannot be promoted."
            )

        v_dir = self.get_version_dir(version)
        meta_path = os.path.join(v_dir, "metadata.json")
        txt_path = os.path.join(v_dir, "model.txt")
        pkl_path = os.path.join(v_dir, "model.pkl")

        # 1. Model metadata is readable
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Model version '{version}' not found in registry (missing {meta_path}).")
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable metadata.json for model '{version}': {exc}") from exc

        if not isinstance(meta, dict) or meta.get("model_version") != version:
            raise ValueError(
                f"Invalid metadata schema for '{version}': expected model_version='{version}', "
                f"got '{meta.get('model_version') if isinstance(meta, dict) else type(meta)}'."
            )

        old_status = meta.get("promotion_status")
        valid_statuses = {s.value for s in ModelPromotionStatus}
        if old_status not in valid_statuses:
            raise ValueError(f"Invalid promotion_status '{old_status}' in metadata for '{version}'.")

        # 11. Model is not already rejected
        if old_status == ModelPromotionStatus.REJECTED.value:
            raise ValueError(
                f"Model version '{version}' has promotion_status='rejected' (terminal state) and cannot be promoted."
            )

        # 9. Model lifecycle status permits the requested transition
        resolved_target: Optional[str] = None
        if target_status is not None:
            target_enum = (
                target_status
                if isinstance(target_status, ModelPromotionStatus)
                else ModelPromotionStatus(str(target_status).lower())
            )
            resolved_target = target_enum.value
            if old_status != resolved_target:
                allowed_targets = self.VALID_PROMOTION_TRANSITIONS.get(old_status, set())
                if resolved_target not in allowed_targets:
                    raise ValueError(
                        f"Invalid promotion transition for model {version}: "
                        f"cannot transition from '{old_status}' to '{resolved_target}'. "
                        f"Allowed transitions: {sorted(allowed_targets) if allowed_targets else 'None (terminal state)'}."
                    )

        # 2 & 3 & 4. Model artifact exists, integrity checks pass, and LightGBM can load the model
        if not os.path.exists(txt_path):
            raise FileNotFoundError(
                f"Model artifact 'model.txt' for version '{version}' not found at {txt_path}."
            )
        if os.path.getsize(txt_path) == 0:
            raise ValueError(f"Model artifact 'model.txt' for version '{version}' is empty (0 bytes).")

        try:
            with open(txt_path, "r", encoding="utf-8") as f:
                raw_model_str = f.read()
            parsed_model = parse_lgbm_model_string(raw_model_str)
        except Exception as exc:
            raise ValueError(
                f"Model artifact integrity check failed for '{version}' when parsing LightGBM text structure: {exc}"
            ) from exc

        if len(parsed_model.get("trees", [])) < 1:
            raise ValueError(f"Model artifact for '{version}' contains zero decision trees.")

        try:
            booster = lgb.Booster(model_file=txt_path)
        except Exception as exc:
            raise ValueError(f"LightGBM failed to load model artifact for '{version}': {exc}") from exc

        actual_trees = int(booster.num_trees())
        if actual_trees < 1 or actual_trees != len(parsed_model["trees"]):
            raise ValueError(
                f"Model tree count mismatch for '{version}': Booster reports {actual_trees} trees, "
                f"parsed {len(parsed_model['trees'])} trees."
            )

        meta_trees = meta.get("num_trees")
        if not isinstance(meta_trees, int) or isinstance(meta_trees, bool) or meta_trees != actual_trees:
            raise ValueError(
                f"Metadata num_trees ({meta_trees}) does not match artifact tree count ({actual_trees}) for '{version}'."
            )

        # Phase 3B Stage 2A: Verify model artifact equivalence (F-01) and threshold consistency (F-07)
        consistency_report = _verify_model_artifact_and_threshold_consistency(
            version=version,
            v_dir=v_dir,
            meta=meta,
            booster_txt=booster,
        )

        # 5. Feature count is exactly 39
        num_features = int(booster.num_feature())
        if num_features != len(APP_MODEL_B_FEATURES):
            raise ValueError(
                f"Feature count mismatch for '{version}': expected {len(APP_MODEL_B_FEATURES)}, got {num_features}."
            )

        # 6. Feature names and ordering match the authoritative feature schema
        booster_features = list(booster.feature_name())
        if booster_features != list(APP_MODEL_B_FEATURES):
            raise ValueError(
                f"Feature names or ordering mismatch for '{version}': "
                f"expected authoritative 39 APP_MODEL_B_FEATURES in exact order, got {booster_features}."
            )

        # 7. Categorical feature vocabulary matches the expected schema
        footer_lines = parsed_model.get("footer_block", "").split("\n")
        cat_lines = [line for line in footer_lines if line.startswith("pandas_categorical:")]
        if not cat_lines:
            raise ValueError(
                f"Categorical vocabulary declaration ('pandas_categorical:') missing from model footer for '{version}'."
            )
        raw_cat_payload = cat_lines[0].split("pandas_categorical:", 1)[1].strip()
        try:
            actual_cat_vocabs = json.loads(raw_cat_payload)
        except Exception as exc:
            raise ValueError(
                f"Malformed pandas_categorical JSON in model footer for '{version}': {exc}"
            ) from exc

        if actual_cat_vocabs != EXPECTED_CATEGORICAL_VOCABS:
            raise ValueError(
                f"Categorical vocabulary mismatch for '{version}': "
                f"expected {EXPECTED_CATEGORICAL_VOCABS}, got {actual_cat_vocabs}."
            )

        # 8. Required thresholds exist and are valid
        thresholds = meta.get("thresholds")
        if not isinstance(thresholds, dict):
            raise ValueError(f"Missing or invalid 'thresholds' dictionary in metadata for '{version}'.")

        for req_th_key in ("strict_01_fpr", "standard_10_fpr"):
            if req_th_key not in thresholds:
                raise ValueError(f"Missing required threshold key '{req_th_key}' in metadata for '{version}'.")
            th_val = thresholds[req_th_key]
            if not _is_valid_finite_number(th_val) or not (0.0 < float(th_val) <= 1.0):
                raise ValueError(
                    f"Invalid threshold '{req_th_key}'={th_val} for '{version}': must be finite float in (0.0, 1.0]."
                )

        th_strict = float(thresholds["strict_01_fpr"])
        th_std = float(thresholds["standard_10_fpr"])
        if th_std >= th_strict:
            raise ValueError(
                f"Inconsistent thresholds (Threshold ordering violation) for '{version}': "
                f"standard_10_fpr ({th_std}) >= strict_01_fpr ({th_strict})."
            )

        for opt_th_key in (
            "calibrated_strict_01_fpr",
            "calibrated_standard_10_fpr",
            "baseline_strict_01_fpr",
            "baseline_standard_10_fpr",
        ):
            if opt_th_key in thresholds and thresholds[opt_th_key] is not None:
                opt_val = thresholds[opt_th_key]
                if not _is_valid_finite_number(opt_val) or not (0.0 < float(opt_val) <= 1.0):
                    raise ValueError(
                        f"Invalid optional threshold '{opt_th_key}'={opt_val} for '{version}': must be in (0.0, 1.0]."
                    )

        if "calibrated_strict_01_fpr" in thresholds and thresholds["calibrated_strict_01_fpr"] is not None:
            cal_strict = float(thresholds["calibrated_strict_01_fpr"])
            if abs(th_strict - cal_strict) > 1e-9:
                raise ValueError(
                    f"Threshold mismatch for '{version}': strict_01_fpr ({th_strict}) does not match "
                    f"calibrated_strict_01_fpr ({cal_strict}). Baseline threshold must not overwrite calibrated threshold."
                )

        if "calibrated_standard_10_fpr" in thresholds and thresholds["calibrated_standard_10_fpr"] is not None:
            cal_std = float(thresholds["calibrated_standard_10_fpr"])
            if abs(th_std - cal_std) > 1e-9:
                raise ValueError(
                    f"Threshold mismatch for '{version}': standard_10_fpr ({th_std}) does not match "
                    f"calibrated_standard_10_fpr ({cal_std}). Baseline threshold must not overwrite calibrated threshold."
                )

        # 10. DP classification and evidence are valid
        dp_class, dp_report = classify_and_verify_dp_metadata(
            metadata=meta,
            booster=booster,
            models_root=self.models_root,
            dp_state_path=resolved_state_path,
            require_accountant_state=require_accountant_state,
            strict_artifact_check=True,
        )

        # Phase 3B Stage 2B (F-06 & F-10): Promotion-gate DP eligibility classification and policy enforcement
        should_enforce_dp_policy = (
            target_status is not None
            or resolved_target in (ModelPromotionStatus.APPROVED.value, ModelPromotionStatus.DEPLOYED.value)
        )
        if should_enforce_dp_policy and version not in self.PROTECTED_IMMUTABLE_VERSIONS:
            effective_allow_non_dp = (
                allow_non_dp_promotion
                if allow_non_dp_promotion is not None
                else self.allow_non_dp_promotion
            )
            effective_allow_client_dp = (
                allow_client_level_dp_promotion
                if allow_client_level_dp_promotion is not None
                else self.allow_client_level_dp_promotion
            )

            if dp_class == DPClassification.INVALID_DP_METADATA.value or not dp_report.get("valid", False):
                raise ValueError(
                    f"Model version '{version}' is classified as INVALID_DP_METADATA and is categorically "
                    f"ineligible for promotion: {'; '.join(dp_report.get('reasons', ['Invalid DP metadata']))}."
                )
            elif dp_class == DPClassification.NON_DP.value:
                if not effective_allow_non_dp:
                    raise ValueError(
                        f"Model version '{version}' is classified as NON_DP. Non-DP model promotion to "
                        f"'{resolved_target or 'approved'}' is prohibited by policy (allow_non_dp_promotion=False). "
                        "An explicit intentional override is required."
                    )
            elif dp_class == DPClassification.CLIENT_LEVEL_DP.value:
                if not effective_allow_client_dp:
                    raise ValueError(
                        f"Model version '{version}' is classified as CLIENT_LEVEL_DP. Client-level DP promotion "
                        f"to '{resolved_target or 'approved'}' is not authorized under the active APP verification policy."
                    )
            elif dp_class == DPClassification.RECORD_LEVEL_DP.value:
                if not dp_report.get("valid", False):
                    raise ValueError(
                        f"Record-level DP model '{version}' failed verification: "
                        f"{'; '.join(dp_report.get('reasons', []))}."
                    )
            else:
                raise ValueError(
                    f"Model version '{version}' has unrecognized or contradictory DP classification '{dp_class}' "
                    f"and fails closed."
                )
        elif dp_class == DPClassification.INVALID_DP_METADATA.value or not dp_report.get("valid", False):
            raise ValueError(
                f"DP metadata verification failed for '{version}' (classified as {dp_class}): "
                f"{'; '.join(dp_report.get('reasons', []))}"
            )

        # Phase 3B Stage 2B.1: Strict Performance Validation Gate & Lifecycle Bypass Remediation
        is_target_approved_or_deployed = resolved_target in (
            ModelPromotionStatus.APPROVED.value,
            ModelPromotionStatus.DEPLOYED.value,
        )
        if is_target_approved_or_deployed and require_performance_validation is False:
            raise ValueError(
                f"Performance validation is mandatory and cannot be bypassed when target status is '{resolved_target}'."
            )

        if is_target_approved_or_deployed:
            should_check_perf = True
        elif require_performance_validation is not None:
            should_check_perf = bool(require_performance_validation)
        else:
            should_check_perf = bool(self.require_performance_validation)

        perf_report: Optional[Dict[str, Any]] = None
        if should_check_perf and version not in self.PROTECTED_IMMUTABLE_VERSIONS:
            perf_report = _verify_performance_gate(version=version, meta=meta)

        promotion_eligible = bool(
            should_check_perf and perf_report is not None and perf_report.get("verified", False)
        )

        return {
            "verified": True,
            "passed": True,
            "structural_validity": True,
            "promotion_eligible": promotion_eligible,
            "model_version": version,
            "current_status": old_status,
            "target_status": resolved_target,
            "num_trees": actual_trees,
            "num_features": num_features,
            "thresholds": dict(thresholds),
            "dp_classification": dp_class,
            "dp_report": dp_report,
            "artifact_consistency": consistency_report,
            "performance_report": perf_report,
        }

    def promote_model(
        self,
        version: str,
        new_status: ModelPromotionStatus,
        dp_state_path: Optional[str] = None,
        accountant_state_path: Optional[str] = None,
        allow_non_dp_promotion: Optional[bool] = None,
        allow_client_level_dp_promotion: Optional[bool] = None,
        require_performance_validation: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Phase 11 & Phase 3B: Explicit model promotion workflow:
        candidate -> validated -> approved -> deployed (or rejected).
        - Never modifies APP_B_v1 baseline files.
        - Enforces strict 12-point pre-promotion verification (verify_model_for_promotion)
          before transitioning any model to APPROVED or DEPLOYED.
        - Only explicit APPROVED modifies active_fl_version.
        - Only explicit DEPLOYED modifies deployed_inference_version (and NEVER active_fl_version).
        - When a newer federated model is DEPLOYED, any previously deployed federated model
          is automatically stepped down from DEPLOYED -> APPROVED so it remains eligible for rollback.
        """
        resolved_state_path = dp_state_path if dp_state_path is not None else accountant_state_path
        new_status_enum = (
            new_status
            if isinstance(new_status, ModelPromotionStatus)
            else ModelPromotionStatus(str(new_status).lower())
        )
        with self._registry_lock():
            if version in self.PROTECTED_IMMUTABLE_VERSIONS:
                raise PermissionError(
                    f"Cannot promote, demote, or modify protected immutable baseline model '{version}' "
                    f"(target_status='{new_status_enum.value}'). Use rollback_deployed_model('{version}') "
                    "to restore baseline deployment without modifying baseline files."
                )

            v_dir = self.get_version_dir(version)
            meta_path = os.path.join(v_dir, "metadata.json")
            if not os.path.exists(meta_path):
                raise FileNotFoundError(f"Model version {version} not found in registry.")

            with open(meta_path, "r", encoding="utf-8") as f:
                original_meta_content = f.read()
                meta = json.loads(original_meta_content)

            old_status = meta.get("promotion_status", "candidate")
            current_idx = self._load_index()

            # Validate pointer consistency: cannot mark a model as REJECTED if it is currently
            # referenced by active_fl_version or deployed_inference_version
            if new_status_enum == ModelPromotionStatus.REJECTED:
                if version == current_idx.get("active_fl_version"):
                    raise ValueError(
                        f"Cannot reject active training model '{version}'. "
                        "Roll back or promote another model to active_fl_version before rejecting."
                    )
                if version == current_idx.get("deployed_inference_version"):
                    raise ValueError(
                        f"Cannot reject currently deployed inference model '{version}'. "
                        "Roll back or promote another model to deployed_inference_version before rejecting."
                    )

            # Prevent direct manual demotion of the currently active deployed_inference_version to APPROVED
            if (
                old_status == ModelPromotionStatus.DEPLOYED.value
                and new_status_enum == ModelPromotionStatus.APPROVED
                and version == current_idx.get("deployed_inference_version")
            ):
                raise ValueError(
                    f"Cannot directly demote currently deployed inference model '{version}' to 'approved'. "
                    "Deploy a superseding model or call rollback_deployed_model() instead."
                )

            # Validate lifecycle transition (allow idempotent same-state updates)
            if old_status != new_status_enum.value:
                allowed_targets = self.VALID_PROMOTION_TRANSITIONS.get(old_status, set())
                if new_status_enum.value not in allowed_targets:
                    raise ValueError(
                        f"Invalid promotion transition for model {version}: "
                        f"cannot transition from '{old_status}' to '{new_status_enum.value}'. "
                        f"Allowed transitions: {sorted(allowed_targets) if allowed_targets else 'None (terminal state)'}."
                    )

            # Enforce full 12-point pre-promotion verification before APPROVED or DEPLOYED
            verification: Optional[Dict[str, Any]] = None
            if new_status_enum in (ModelPromotionStatus.APPROVED, ModelPromotionStatus.DEPLOYED):
                if require_performance_validation is False:
                    raise ValueError(
                        f"Performance validation is mandatory and cannot be bypassed when promoting to '{new_status_enum.value}'."
                    )
                verification = self.verify_model_for_promotion(
                    version=version,
                    target_status=new_status_enum,
                    require_accountant_state=True,
                    dp_state_path=resolved_state_path,
                    allow_non_dp_promotion=allow_non_dp_promotion,
                    allow_client_level_dp_promotion=allow_client_level_dp_promotion,
                    require_performance_validation=require_performance_validation,
                )
                meta["last_promotion_verification"] = verification

            meta["promotion_status"] = new_status_enum.value

            idx = dict(current_idx)
            superseded_meta_path: Optional[str] = None
            superseded_original_content: Optional[str] = None
            superseded_meta_updated: Optional[Dict[str, Any]] = None

            if new_status_enum == ModelPromotionStatus.DEPLOYED:
                prev_deployed = idx.get("deployed_inference_version", "APP_B_v1")
                if prev_deployed != version:
                    # Step down previous deployed federated model to APPROVED so it stays rollback-eligible
                    if prev_deployed and prev_deployed not in self.PROTECTED_IMMUTABLE_VERSIONS:
                        prev_dir = self.get_version_dir(prev_deployed)
                        cand_prev_meta_path = os.path.join(prev_dir, "metadata.json")
                        if os.path.exists(cand_prev_meta_path):
                            with open(cand_prev_meta_path, "r", encoding="utf-8") as pf:
                                superseded_original_content = pf.read()
                                prev_meta_obj = json.loads(superseded_original_content)
                            if prev_meta_obj.get("promotion_status") == ModelPromotionStatus.DEPLOYED.value:
                                prev_meta_obj["promotion_status"] = ModelPromotionStatus.APPROVED.value
                                prev_meta_obj["superseded_by"] = version
                                superseded_meta_path = cand_prev_meta_path
                                superseded_meta_updated = prev_meta_obj

                    idx["previous_deployed_inference_version"] = prev_deployed
                    idx["deployed_inference_version"] = version
                    history = list(idx.get("deployment_history", []))
                    history.append(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "action": "deploy",
                            "from_version": prev_deployed,
                            "to_version": version,
                            "dp_classification": (
                                verification["dp_classification"] if verification else DPClassification.NON_DP.value
                            ),
                        }
                    )
                    idx["deployment_history"] = history
            elif new_status_enum == ModelPromotionStatus.APPROVED:
                idx["active_fl_version"] = version
            # VALIDATED, CANDIDATE, and REJECTED update metadata only; index pointers untouched.

            # Phase 3B Stage 3: Durable multi-file transaction with pre-image backups and explicit commit point
            tx = self._tx_manager.begin_transaction(
                action=RegistryTransactionAction.PROMOTE.value,
                target_version=version,
                metadata={
                    "new_status": new_status_enum.value,
                    "previous_status": old_status,
                },
            )
            tx.stage_json(meta_path, meta)
            if superseded_meta_path and superseded_meta_updated is not None:
                tx.stage_json(superseded_meta_path, superseded_meta_updated)
            if new_status_enum in (ModelPromotionStatus.APPROVED, ModelPromotionStatus.DEPLOYED):
                tx.stage_json(self.index_path, idx)

            try:
                self._tx_manager.prepare(tx)
                self._tx_manager.commit(tx)
                self._tx_manager.apply(tx)
            except Exception as exc:
                if not self._tx_manager.is_simulated_crash(exc):
                    self._tx_manager.abort(tx)
                raise

            logger.info(f"Promoted model {version}: {old_status} -> {new_status_enum.value}")
            return meta

    def rollback_deployed_model(
        self,
        target_version: Optional[str] = None,
        reason: str = "manual_rollback",
        dp_state_path: Optional[str] = None,
        accountant_state_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Phase 3B (Part D): Registry-level rollback of deployed_inference_version.
        - Defaults to previous_deployed_inference_version (or APP_B_v1 if none recorded).
        - Verifies rollback target exists, is not rejected/unapproved, and passes integrity & DP checks.
        - Preserves target DP metadata and APP_B_v1 immutability (never modifies APP_B_v1 files).
        - Steps down outgoing federated model from DEPLOYED -> APPROVED.
        - Leaves active_fl_version completely untouched.
        """
        resolved_state_path = dp_state_path if dp_state_path is not None else accountant_state_path
        with self._registry_lock():
            idx = self._load_index()
            current_deployed = idx.get("deployed_inference_version", "APP_B_v1")
            resolved_target = (
                target_version
                if target_version is not None
                else (idx.get("previous_deployed_inference_version") or "APP_B_v1")
            )

            target_dir = self.get_version_dir(resolved_target)
            target_meta_path = os.path.join(target_dir, "metadata.json")
            target_txt_path = os.path.join(target_dir, "model.txt")

            if resolved_target not in idx.get("versions", []) or not os.path.exists(target_meta_path):
                raise FileNotFoundError(
                    f"Rollback target model version '{resolved_target}' not found in registry."
                )
            if not os.path.exists(target_txt_path) or os.path.getsize(target_txt_path) == 0:
                raise FileNotFoundError(
                    f"Rollback target model artifact 'model.txt' missing or empty for '{resolved_target}'."
                )

            try:
                with open(target_meta_path, "r", encoding="utf-8") as tf:
                    target_original_content = tf.read()
                    target_meta = json.loads(target_original_content)
            except Exception as exc:
                raise ValueError(
                    f"Rollback target metadata for '{resolved_target}' is corrupted: {exc}"
                ) from exc

            if resolved_target in self.PROTECTED_IMMUTABLE_VERSIONS:
                # Verify baseline artifact is loadable by LightGBM without modifying baseline files
                try:
                    base_booster = lgb.Booster(model_file=target_txt_path)
                except Exception as exc:
                    raise ValueError(f"Failed to load baseline model '{resolved_target}': {exc}") from exc
                if int(base_booster.num_feature()) != len(APP_MODEL_B_FEATURES):
                    raise ValueError(f"Baseline model '{resolved_target}' feature count mismatch.")
                target_dp_class, target_dp_report = classify_and_verify_dp_metadata(
                    metadata=target_meta,
                    booster=base_booster,
                    models_root=self.models_root,
                    require_accountant_state=False,
                )
                if target_dp_class == DPClassification.INVALID_DP_METADATA.value:
                    raise ValueError(f"Invalid DP metadata on baseline '{resolved_target}'.")
            else:
                target_status = target_meta.get("promotion_status")
                if target_status == ModelPromotionStatus.REJECTED.value:
                    raise ValueError(
                        f"Cannot roll back to rejected model version '{resolved_target}'."
                    )
                if target_status not in (
                    ModelPromotionStatus.APPROVED.value,
                    ModelPromotionStatus.DEPLOYED.value,
                ):
                    raise ValueError(
                        f"Cannot roll back to model '{resolved_target}' with status '{target_status}'. "
                        "Rollback target must be in 'approved' (or 'deployed') status."
                    )
                ver_res = self.verify_model_for_promotion(
                    version=resolved_target,
                    target_status=ModelPromotionStatus.DEPLOYED,
                    require_accountant_state=True,
                    dp_state_path=resolved_state_path,
                )
                target_dp_class = ver_res["dp_classification"]
                target_dp_report = ver_res["dp_report"]

            # Idempotent case: target is already the currently deployed inference version
            if resolved_target == current_deployed:
                return {
                    "rolled_back": False,
                    "rolled_back_from": current_deployed,
                    "deployed_inference_version": current_deployed,
                    "previous_deployed_inference_version": idx.get("previous_deployed_inference_version"),
                    "active_fl_version": idx.get("active_fl_version"),
                    "noop": True,
                    "dp_classification": target_dp_class,
                    "dp_report": target_dp_report,
                    "target_metadata": target_meta,
                }

            # Prepare outgoing model step-down (DEPLOYED -> APPROVED) if outgoing is a federated model
            outgoing_meta_path: Optional[str] = None
            outgoing_original_content: Optional[str] = None
            outgoing_meta_updated: Optional[Dict[str, Any]] = None

            if current_deployed and current_deployed not in self.PROTECTED_IMMUTABLE_VERSIONS:
                out_dir = self.get_version_dir(current_deployed)
                cand_out_meta_path = os.path.join(out_dir, "metadata.json")
                if os.path.exists(cand_out_meta_path):
                    with open(cand_out_meta_path, "r", encoding="utf-8") as of:
                        outgoing_original_content = of.read()
                        out_meta_obj = json.loads(outgoing_original_content)
                    if out_meta_obj.get("promotion_status") == ModelPromotionStatus.DEPLOYED.value:
                        out_meta_obj["promotion_status"] = ModelPromotionStatus.APPROVED.value
                        outgoing_meta_path = cand_out_meta_path
                        outgoing_meta_updated = out_meta_obj

            # Prepare target model promotion to DEPLOYED (only if federated; NEVER touch APP_B_v1 files)
            target_needs_write = False
            if resolved_target not in self.PROTECTED_IMMUTABLE_VERSIONS:
                target_meta["promotion_status"] = ModelPromotionStatus.DEPLOYED.value
                target_needs_write = True

            idx_updated = dict(idx)
            idx_updated["previous_deployed_inference_version"] = current_deployed
            idx_updated["deployed_inference_version"] = resolved_target
            history = list(idx_updated.get("deployment_history", []))
            history.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "action": "rollback",
                    "from_version": current_deployed,
                    "to_version": resolved_target,
                    "dp_classification": target_dp_class,
                    "reason": reason,
                }
            )
            idx_updated["deployment_history"] = history

            # Phase 3B Stage 3: Durable rollback transaction with pre-image backups and explicit commit point
            tx = self._tx_manager.begin_transaction(
                action=RegistryTransactionAction.ROLLBACK.value,
                target_version=resolved_target,
                metadata={
                    "from_version": current_deployed,
                    "to_version": resolved_target,
                    "reason": reason,
                },
            )
            if target_needs_write:
                tx.stage_json(target_meta_path, target_meta)
            if outgoing_meta_path and outgoing_meta_updated is not None:
                tx.stage_json(outgoing_meta_path, outgoing_meta_updated)
            tx.stage_json(self.index_path, idx_updated)

            try:
                self._tx_manager.prepare(tx)
                self._tx_manager.commit(tx)
                self._tx_manager.apply(tx)
            except Exception as exc:
                if not self._tx_manager.is_simulated_crash(exc):
                    self._tx_manager.abort(tx)
                raise

            logger.info(
                f"Rolled back deployed_inference_version: {current_deployed} -> {resolved_target} (reason={reason})"
            )
            return {
                "rolled_back": True,
                "rolled_back_from": current_deployed,
                "deployed_inference_version": resolved_target,
                "previous_deployed_inference_version": current_deployed,
                "active_fl_version": idx_updated.get("active_fl_version"),
                "noop": False,
                "dp_classification": target_dp_class,
                "dp_report": target_dp_report,
                "target_metadata": target_meta,
            }

    def record_post_training_evaluation(
        self,
        version: str,
        evaluation_updates: Optional[Dict[str, Any]] = None,
        calibrated_thresholds: Optional[Dict[str, float]] = None,
        baseline_thresholds: Optional[Dict[str, float]] = None,
        candidate_test_metrics: Optional[Dict[str, Any]] = None,
        baseline_test_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Phase 3B (Part E): Thread-safe, lock-protected update of post-training evaluation
        metrics and thresholds for a registered federated model.
        Preserves the candidate's calibrated thresholds in strict_01_fpr and standard_10_fpr,
        and records fixed baseline reference thresholds separately under baseline_strict_01_fpr
        and baseline_standard_10_fpr. Never overwrites calibrated thresholds with baseline constants.
        """
        with self._registry_lock():
            if version in self.PROTECTED_IMMUTABLE_VERSIONS:
                raise PermissionError(f"Cannot modify metadata of immutable baseline model '{version}'!")

            v_dir = self.get_version_dir(version)
            meta_path = os.path.join(v_dir, "metadata.json")
            if not os.path.exists(meta_path):
                raise FileNotFoundError(f"Model version '{version}' metadata not found at {meta_path}.")

            idx = self._load_index()
            if version not in idx.get("versions", []):
                raise ValueError(f"Model version '{version}' is not registered in registry_index.json.")

            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            eval_metrics = dict(meta.get("evaluation_metrics", {}))
            if evaluation_updates:
                eval_metrics.update(evaluation_updates)
            if candidate_test_metrics is not None or baseline_test_metrics is not None:
                eval_metrics["final_test_evaluation"] = {
                    "candidate": candidate_test_metrics or {},
                    "baseline": baseline_test_metrics or {},
                }
            meta["evaluation_metrics"] = eval_metrics

            existing_th = dict(meta.get("thresholds", {}))

            if baseline_thresholds is not None:
                if not isinstance(baseline_thresholds, dict):
                    raise ValueError(f"Invalid baseline_thresholds for '{version}': expected dict.")
                for b_k in ("strict_01_fpr", "standard_10_fpr"):
                    if b_k in baseline_thresholds:
                        b_v = baseline_thresholds[b_k]
                        if not _is_valid_finite_number(b_v) or not (0.0 < float(b_v) <= 1.0):
                            raise ValueError(f"Invalid baseline threshold '{b_k}'={b_v} for '{version}'.")

            base_strict = float(
                (baseline_thresholds or {}).get("strict_01_fpr", THRESHOLD_STRICT_01_FPR)
            )
            base_std = float(
                (baseline_thresholds or {}).get("standard_10_fpr", THRESHOLD_STANDARD_10_FPR)
            )
            if base_std >= base_strict:
                raise ValueError(
                    f"Threshold ordering violation in baseline_thresholds for '{version}': "
                    f"standard_10_fpr ({base_std}) >= strict_01_fpr ({base_strict})."
                )

            if calibrated_thresholds is not None:
                if not isinstance(calibrated_thresholds, dict):
                    raise ValueError(
                        f"Invalid calibrated_thresholds for '{version}': expected dict, got {type(calibrated_thresholds).__name__}."
                    )
                if "strict_01_fpr" not in calibrated_thresholds or "standard_10_fpr" not in calibrated_thresholds:
                    raise ValueError(
                        f"calibrated_thresholds for '{version}' must contain both 'strict_01_fpr' and 'standard_10_fpr'."
                    )
                cal_strict_val = calibrated_thresholds["strict_01_fpr"]
                cal_std_val = calibrated_thresholds["standard_10_fpr"]
                if not _is_valid_finite_number(cal_strict_val) or not (0.0 < float(cal_strict_val) <= 1.0):
                    raise ValueError(
                        f"Invalid calibrated strict_01_fpr={cal_strict_val} for '{version}': must be in (0.0, 1.0]."
                    )
                if not _is_valid_finite_number(cal_std_val) or not (0.0 < float(cal_std_val) <= 1.0):
                    raise ValueError(
                        f"Invalid calibrated standard_10_fpr={cal_std_val} for '{version}': must be in (0.0, 1.0]."
                    )
                cal_strict = float(cal_strict_val)
                cal_std = float(cal_std_val)
                if cal_std >= cal_strict:
                    raise ValueError(
                        f"Threshold ordering violation in calibrated_thresholds for '{version}': "
                        f"standard_10_fpr ({cal_std}) >= strict_01_fpr ({cal_strict})."
                    )
            else:
                cal_strict = float(
                    existing_th.get("calibrated_strict_01_fpr", existing_th.get("strict_01_fpr", base_strict))
                )
                cal_std = float(
                    existing_th.get("calibrated_standard_10_fpr", existing_th.get("standard_10_fpr", base_std))
                )
                if cal_std >= cal_strict:
                    raise ValueError(
                        f"Threshold ordering violation in existing thresholds for '{version}': "
                        f"standard_10_fpr ({cal_std}) >= strict_01_fpr ({cal_strict})."
                    )

            meta["thresholds"] = {
                "strict_01_fpr": cal_strict,
                "standard_10_fpr": cal_std,
                "calibrated_strict_01_fpr": cal_strict,
                "calibrated_standard_10_fpr": cal_std,
                "baseline_strict_01_fpr": base_strict,
                "baseline_standard_10_fpr": base_std,
            }

            # Phase 3B Stage 2A & Stage 3: Synchronize model.pkl wrapper threshold (F-07) atomically
            pkl_path = os.path.join(v_dir, "model.pkl")
            wrapper_bytes: Optional[bytes] = None
            if os.path.exists(pkl_path) and os.path.getsize(pkl_path) > 0:
                try:
                    with open(pkl_path, "rb") as pf:
                        wrapper_obj = _SafeModelUnpickler(pf).load()
                    if hasattr(wrapper_obj, "threshold"):
                        wrapper_obj.threshold = cal_strict
                        wrapper_bytes = pickle.dumps(wrapper_obj)
                except Exception as exc:
                    raise ValueError(
                        f"Failed to synchronize model.pkl wrapper threshold for '{version}' during post-training evaluation: {exc}"
                    ) from exc

            tx = self._tx_manager.begin_transaction(
                action=RegistryTransactionAction.POST_TRAINING_EVAL.value,
                target_version=version,
                metadata={"thresholds": meta["thresholds"]},
            )
            if wrapper_bytes is not None:
                tx.stage_bytes(pkl_path, wrapper_bytes)
            tx.stage_json(meta_path, meta)

            try:
                self._tx_manager.prepare(tx)
                self._tx_manager.commit(tx)
                self._tx_manager.apply(tx)
            except Exception as exc:
                if not self._tx_manager.is_simulated_crash(exc):
                    self._tx_manager.abort(tx)
                raise

            return meta

    def load_booster(self, version: Optional[str] = None) -> Tuple[lgb.Booster, Dict[str, Any]]:
        """
        Loads a specific model version (or the current active FL version if None).
        Fails safely without silent fallback to the baseline when an explicit
        federated model is requested.
        """
        idx = self._load_index()
        target_version = version or idx.get("active_fl_version", "APP_B_v1")
        v_dir = self.get_version_dir(target_version)
        txt_path = os.path.join(v_dir, "model.txt")
        meta_path = os.path.join(v_dir, "metadata.json")

        if target_version == "APP_B_v1":
            if not os.path.exists(txt_path):
                booster = load_baseline_booster()
            else:
                booster = lgb.Booster(model_file=txt_path)
            meta = {}
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            return booster, meta

        # Federated model: fail clearly if artifact does not exist
        if not os.path.exists(txt_path):
            raise FileNotFoundError(
                f"Model booster file 'model.txt' for requested version '{target_version}' not found at {txt_path}. "
                "Silent fallback to baseline is disabled."
            )
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Metadata file 'metadata.json' for requested version '{target_version}' not found at {meta_path}."
            )

        booster = lgb.Booster(model_file=txt_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        return booster, meta

    def list_versions(self) -> Dict[str, Any]:
        idx = self._load_index()
        details = {}
        for v in idx.get("versions", []):
            v_dir = self.get_version_dir(v)
            meta_path = os.path.join(v_dir, "metadata.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    details[v] = json.load(f)
        return {
            "index": idx,
            "models": details,
        }
