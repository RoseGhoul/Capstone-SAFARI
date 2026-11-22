"""
NPA FL Configuration module.
Contains authoritative feature definitions, paths, split constants, and model hyperparameters.
"""

import errno
import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Project root (dynamically resolved relative to this module)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Raw and historical paths
RAW_APPLICATION_PATH = PROJECT_ROOT / "New_NPA_Dataset" / "NPA" / "application_train.csv"
RAW_BUREAU_PATH = PROJECT_ROOT / "New_NPA_Dataset" / "NPA" / "bureau.csv"
PHASE_B_MANIFEST_DIR = PROJECT_ROOT / "scratch" / "npa_phase_b" / "split_manifests"

# Phase C2.1 output directories
C2_1_ROOT = PROJECT_ROOT / "scratch" / "npa_phase_c2_1"
C2_1_MODELS_DIR = C2_1_ROOT / "models"
C2_1_MANIFESTS_DIR = C2_1_ROOT / "split_manifests"
C2_1_RESULTS_DIR = C2_1_ROOT / "results"
C2_1_REPORTS_DIR = C2_1_ROOT / "reports"

# Phase C2.2 output directories
C2_2_ROOT = PROJECT_ROOT / "scratch" / "npa_phase_c2_2"
C2_2_MODELS_DIR = C2_2_ROOT / "models"
C2_2_RESULTS_DIR = C2_2_ROOT / "results"
C2_2_REPORTS_DIR = C2_2_ROOT / "reports"

# Authoritative 35 Features (in exact serialized order from safari_npa_35_features)
NPA_35_FEATURES: List[str] = [
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "AGE_YEARS",
    "EMPLOYMENT_YEARS",
    "REGISTRATION_YEARS",
    "PHONE_CHANGE_YEARS",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "AMT_INCOME_TOTAL",
    "LOAN_TO_INCOME_RATIO",
    "EMI_TO_INCOME_RATIO",
    "CREDIT_TO_GOODS_RATIO",
    "BUREAU_LAST_CREDIT_DAYS",
    "BUREAU_DEBT_TO_CREDIT_RATIO",
    "BUREAU_TOTAL_CREDIT",
    "BUREAU_TOTAL_DEBT",
    "BUREAU_AVG_CREDIT",
    "BUREAU_AVG_DEBT",
    "BUREAU_ACTIVE_LOANS",
    "BUREAU_CLOSED_LOANS",
    "ORGANIZATION_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_HOUSING_TYPE",
    "BUREAU_TOTAL_LOANS",
    "OCCUPATION_TYPE",
    "BUREAU_CONSUMER_CREDIT_COUNT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "BUREAU_CREDIT_CARD_COUNT",
    "REGION_RATING_CLIENT_W_CITY",
    "REGION_RATING_CLIENT",
    "CODE_GENDER"
]

# Categorical features requiring encoding
CATEGORICAL_FEATURES: List[str] = [
    "ORGANIZATION_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "CODE_GENDER"
]

# Numerical features requiring imputation if missing
NUMERICAL_IMPUTE_FEATURES: List[str] = [
    "DAYS_EMPLOYED_MASKED",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "PHONE_CHANGE_YEARS",
    "CREDIT_TO_GOODS_RATIO",
    "EMI_TO_INCOME_RATIO"
]

# Population and Split constants
TOTAL_CASH_APPLICATIONS: int = 278232
PHASE_B_TRAIN_COUNT: int = 194762
PHASE_B_VAL_COUNT: int = 41735
PHASE_B_TEST_COUNT: int = 41735

REFERENCE_POOL_COUNT: int = 38952   # Exactly 20.00% of Phase B train
REFERENCE_NEG_COUNT: int = 35701    # Non-defaults in Reference pool
REFERENCE_POS_COUNT: int = 3251     # Defaults in Reference pool
REFERENCE_SCALE_POS_WEIGHT: float = REFERENCE_NEG_COUNT / REFERENCE_POS_COUNT  # ~10.981544
PRIVATE_POOL_COUNT: int = 155810    # Exactly 80.00% of Phase B train
NUM_SIMULATED_BANKS: int = 3
RANDOM_SEED: int = 42

# Reference Model Hyperparameter Configurations
LGBM_COMMON_PARAMS = {
    "max_depth": 5,
    "num_leaves": 25,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.80,
    "objective": "binary",
    "random_state": RANDOM_SEED,
    "n_jobs": -1
}

LGBM_50_TREE_PARAMS = {
    **LGBM_COMMON_PARAMS,
    "n_estimators": 50
}

LGBM_100_TREE_PARAMS = {
    **LGBM_COMMON_PARAMS,
    "n_estimators": 100
}

# Federated Contract, Optimization, and Payload Identity Constants (C2.2R Hardening)
NPA_FEATURE_CONTRACT_ID: str = "npa-35-features-v1"
NPA_PAYLOAD_CONTRACT_VERSION: str = "npa-leaf-stats-v2"
NPA_LEGACY_PAYLOAD_CONTRACT_VERSION: str = "npa-leaf-stats-v1"
SIMULATED_CLIENT_IDS = ("client_1", "client_2", "client_3")

# Predetermined Optimization & Numerical Trust-Region Defaults
# Note: DEFAULT_MAX_ABS_LEAF_DELTA is a conservative numerical safety cap to prevent
# extreme-tail Newton overshoot; it is NOT a universal monotonic descent guarantee.
DEFAULT_BASE_ETA: float = 0.5
DEFAULT_L2_REG: float = 10.0
DEFAULT_MAX_ABS_LEAF_DELTA: float = 0.05

# Phase C2.3 Flower Simulation Directories & Federated Runtime Defaults
C2_3_ROOT = PROJECT_ROOT / "scratch" / "npa_phase_c2_3"
C2_3_RESULTS_DIR = C2_3_ROOT / "results"
C2_3_CHECKPOINTS_DIR = C2_3_ROOT / "checkpoints"
C2_3_REPORTS_DIR = C2_3_ROOT / "reports"
C2_3R_REMEDIATION_DIR = C2_3_ROOT / "remediation"

NPA_TRANSPORT_MODE_LEGACY_NONPRIVATE: str = "nonprivate_experimental_full"
NPA_TRANSPORT_MODE_PRIVACY_MINIMAL: str = "privacy_minimal"

DEFAULT_ROUND_TIMEOUT_SEC: float = 120.0
DEFAULT_MAX_CONSECUTIVE_REJECTS: int = 2
DEFAULT_LOSS_INCREASE_TOLERANCE: float = 0.0

# Authoritative Client Bank Ownership Expectations (from C2.1 Split Manifest)
CLIENT_DATA_OWNERSHIP_SPEC = {
    "client_1": {"n_samples": 33270, "n_positives": 2440, "partition_id": 0},
    "client_2": {"n_samples": 38847, "n_positives": 2927, "partition_id": 1},
    "client_3": {"n_samples": 83693, "n_positives": 7637, "partition_id": 2},
}

# Phase C2.4B Differential Privacy Contracts, Mechanism A Constants, and Optimizer Profile
PROTECTED_NPA_COHORT_ID: str = "safari_npa_c2_private_pool_v1"
SYNTHETIC_NPA_COHORT_ID: str = "safari_npa_synthetic_dev_v1"

CANONICAL_DP_MECHANISM: str = "separate_clip_split_gaussian"
DEFAULT_DP_MECHANISM: str = CANONICAL_DP_MECHANISM
DP_MECHANISM_ALIASES: Dict[str, str] = {
    "separate_clip_split_gaussian": CANONICAL_DP_MECHANISM,
    "mechanism_a_gaussian_stats": CANONICAL_DP_MECHANISM,
}

DEFAULT_DP_ACCOUNTANT: str = "rdp_dense_grid_257"
DEFAULT_DP_DELTA: float = 1e-5
DEFAULT_DP_CLIP_GRAD: float = 8.0
DEFAULT_DP_CLIP_HESS: float = REFERENCE_SCALE_POS_WEIGHT / 4.0  # 35701 / 13004 ~= 2.7453860350661335
DEFAULT_DP_GRAD_RDP_SHARE: float = 0.85

DEFAULT_DP_HESS_FLOOR: float = 25.0
DEFAULT_DP_L2_REG: float = 100.0
DEFAULT_DP_BASE_ETA: float = 0.35
DEFAULT_DP_MAX_ABS_LEAF_DELTA: float = 0.025

CANONICAL_DP_ADJACENCY_ADD_REMOVE: str = "add_remove"
CANONICAL_DP_ADJACENCY_REPLACEMENT: str = "replacement"
DEFAULT_DP_PRIVACY_ADJACENCY: str = CANONICAL_DP_ADJACENCY_ADD_REMOVE
VALID_DP_PRIVACY_ADJACENCIES = (
    CANONICAL_DP_ADJACENCY_ADD_REMOVE,
    CANONICAL_DP_ADJACENCY_REPLACEMENT,
)
DP_PRIVACY_ADJACENCY_ALIASES: Dict[str, str] = {
    "add_remove": CANONICAL_DP_ADJACENCY_ADD_REMOVE,
    "replacement": CANONICAL_DP_ADJACENCY_REPLACEMENT,
    "intra_replacement": CANONICAL_DP_ADJACENCY_REPLACEMENT,
}

DEFAULT_DP_RNG_MODE: str = "csprng_os"
VALID_DP_RNG_MODES = ("csprng_os", "reproducible_research_seed")
DEFAULT_DP_MAX_CALIBRATION_ROUND_STEPS: int = 100_000
DEFAULT_DP_EXPERIMENTAL_RUN_CEILING: int = 80

# Sentinel distinguishing an omitted optional parameter from explicit None (F-C24B1-04)
UNSET_CONFIG_VALUE: object = object()


def normalize_dp_mechanism(value: Any) -> str:
    """Normalizes external/historical DP mechanism aliases to CANONICAL_DP_MECHANISM."""
    if not isinstance(value, str):
        raise ValueError(f"Unsupported dp_mechanism type {type(value)}; expected str.")
    key = value.strip()
    if key not in DP_MECHANISM_ALIASES:
        raise ValueError(
            f"Unsupported dp_mechanism {value!r}; expected one of {sorted(DP_MECHANISM_ALIASES)}."
        )
    return DP_MECHANISM_ALIASES[key]


def normalize_dp_privacy_adjacency(value: Any) -> str:
    """Normalizes external/historical adjacency aliases ('intra_replacement' -> 'replacement')."""
    if not isinstance(value, str):
        raise ValueError(f"Unsupported privacy_adjacency type {type(value)}; expected str.")
    key = value.strip()
    if key not in DP_PRIVACY_ADJACENCY_ALIASES:
        raise ValueError(
            f"Unsupported privacy_adjacency {value!r}; expected one of {sorted(DP_PRIVACY_ADJACENCY_ALIASES)}."
        )
    return DP_PRIVACY_ADJACENCY_ALIASES[key]


_TRANSIENT_WINDOWS_WINERRORS = frozenset({5, 32, 33})  # ACCESS_DENIED, SHARING_VIOLATION, LOCK_VIOLATION
_MKDIR_THREAD_LOCK = threading.Lock()


def is_transient_atomic_replace_error(exc: BaseException) -> bool:
    """Returns True only for transient OS/Windows sharing-violation atomic-replace errors."""
    if not isinstance(exc, OSError):
        return False
    winerr = getattr(exc, "winerror", None)
    if winerr is not None:
        return int(winerr) in _TRANSIENT_WINDOWS_WINERRORS
    err_no = getattr(exc, "errno", None)
    if isinstance(exc, PermissionError):
        return err_no in (None, errno.EACCES)
    busy_errnos = {errno.EBUSY}
    if hasattr(errno, "ETXTBSY"):
        busy_errnos.add(getattr(errno, "ETXTBSY"))
    return err_no in busy_errnos


def atomic_replace_with_retry(
    src: Path,
    dst: Path,
    *,
    expected_sha256: Optional[str] = None,
    expected_dir_marker: Optional[str] = None,
    max_attempts: int = 6,
    base_delay_sec: float = 0.015,
) -> None:
    """
    Atomically replaces `dst` with `src` using bounded backoff for transient Windows
    sharing violations, reconciling post-replace state if `src` already moved to `dst`.
    """
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            os.replace(str(src), str(dst))
            return
        except Exception as exc:
            if not src.exists():
                if expected_sha256 is not None and dst.is_file():
                    try:
                        if hashlib.sha256(dst.read_bytes()).hexdigest() == expected_sha256:
                            return
                    except OSError:
                        pass
                if expected_dir_marker is not None and (dst / expected_dir_marker).is_file():
                    return
            if not is_transient_atomic_replace_error(exc) or attempt >= attempts:
                raise
            delay = min(0.15, float(base_delay_sec) * (2.0 ** (attempt - 1)))
            time.sleep(delay)


def ensure_dir_with_retry(
    path: Path,
    *,
    max_attempts: int = 6,
    base_delay_sec: float = 0.015,
) -> Path:
    """
    Safely creates directory `path` (with parents) across concurrent worker threads
    and transient Windows directory-creation sharing/permission contention.
    """
    target = Path(path)
    if target.is_dir():
        return target
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            with _MKDIR_THREAD_LOCK:
                if target.is_dir():
                    return target
                target.mkdir(parents=True, exist_ok=True)
                return target
        except Exception as exc:
            if target.is_dir():
                return target
            if not is_transient_atomic_replace_error(exc) or attempt >= attempts:
                raise
            delay = min(0.15, float(base_delay_sec) * (2.0 ** (attempt - 1)))
            time.sleep(delay)
    return target


def _normalize_path_for_compare(path_obj: Path) -> Path:
    return Path(os.path.normcase(str(path_obj.resolve(strict=False))))


def _is_same_or_within(cand: Path, root: Path) -> bool:
    cand_n = _normalize_path_for_compare(cand)
    root_n = _normalize_path_for_compare(root)
    return cand_n == root_n or cand_n.is_relative_to(root_n)


def is_protected_data_location(data_dir: Path | str, client_id: Optional[str] = None) -> bool:
    """
    Pre-load path and manifest guard returning True if data_dir (directory, file path,
    nonexistent path inside a protected root, relative/symlink alias, or per-client split)
    points to the protected C2.1 / Phase B / raw NPA partition locations or manifest.
    Never reads protected X_client_*.joblib files and never classifies on extension alone.
    """
    raw_str = str(data_dir).strip() if data_dir is not None else ""
    if not raw_str:
        return False

    try:
        raw_path = Path(os.path.expanduser(raw_str))
        protected_roots = (
            C2_1_RESULTS_DIR,
            C2_1_MANIFESTS_DIR,
            PHASE_B_MANIFEST_DIR,
            RAW_APPLICATION_PATH.parent,
        )
        candidates = [raw_path]
        if not raw_path.is_absolute():
            candidates.append(PROJECT_ROOT / raw_path)
    except OSError:
        return True

    def _check_single_candidate(cand: Path) -> bool:
        resolved = cand.resolve(strict=False)
        for root in protected_roots:
            if _is_same_or_within(resolved, root):
                return True

        # Evaluate parent/ancestor directories (handles files, nonexistent files, and nested dirs)
        if resolved.exists() and resolved.is_dir():
            base_dir = resolved
        else:
            base_dir = resolved.parent

        probe_ancestors = [base_dir]
        cur = base_dir
        for _ in range(3):
            parent = cur.parent
            if parent == cur or _normalize_path_for_compare(parent) == _normalize_path_for_compare(PROJECT_ROOT):
                break
            probe_ancestors.append(parent)
            cur = parent

        for anc in probe_ancestors:
            if (anc / "c2_1_split_manifest.json").exists():
                return True
        if not any(a.name.lower() in {"models", "reports"} for a in probe_ancestors[:2]):
            for anc in probe_ancestors[1:]:
                if (anc / "split_manifests" / "c2_1_split_manifest.json").exists():
                    return True
        return False

    try:
        for cand in candidates:
            if _check_single_candidate(cand):
                return True
            if client_id is not None:
                res_cand = cand.resolve(strict=False)
                base_dir = res_cand if (res_cand.exists() and res_cand.is_dir()) else (res_cand.parent if res_cand.suffix else res_cand)
                for fname in (f"X_{client_id}.joblib", f"y_{client_id}.npy", f"y_{client_id}.npz"):
                    if _check_single_candidate(base_dir / fname):
                        return True
    except OSError:
        return True
    return False


def resolve_optimizer_defaults(
    *,
    dp_enabled: bool,
    base_eta: Any = None,
    normalize_by_trees: Any = None,
    l2_reg: Any = None,
    max_abs_leaf_delta_cap: Any = UNSET_CONFIG_VALUE,
    hess_floor: Any = None,
) -> Dict[str, Any]:
    """
    Independently resolves each optimizer parameter for DP vs non-DP mode (F-C24B1-04)
    using None / UNSET_CONFIG_VALUE sentinels and enforces frozen DP run policy bounds.
    """
    import math
    import numbers

    dp_on = bool(dp_enabled)

    if base_eta is None or base_eta is UNSET_CONFIG_VALUE:
        eff_eta = float(DEFAULT_DP_BASE_ETA if dp_on else DEFAULT_BASE_ETA)
    else:
        if isinstance(base_eta, bool) or not isinstance(base_eta, numbers.Real):
            raise ValueError(f"base_eta must be a finite float, got {base_eta!r}.")
        eff_eta = float(base_eta)
    if not math.isfinite(eff_eta) or eff_eta <= 0.0:
        raise ValueError(f"base_eta must be finite and > 0, got {eff_eta!r}.")
    if dp_on and eff_eta > 1.0:
        raise ValueError(f"DP run policy forbids base_eta > 1.0, got {eff_eta!r}.")

    if normalize_by_trees is None or normalize_by_trees is UNSET_CONFIG_VALUE:
        eff_norm = True
    else:
        if not isinstance(normalize_by_trees, bool):
            raise ValueError(f"normalize_by_trees must be bool, got {normalize_by_trees!r}.")
        eff_norm = bool(normalize_by_trees)
    if dp_on and not eff_norm:
        raise ValueError("DP run policy requires normalize_by_trees=True.")

    if l2_reg is None or l2_reg is UNSET_CONFIG_VALUE:
        eff_l2 = float(DEFAULT_DP_L2_REG if dp_on else DEFAULT_L2_REG)
    else:
        if isinstance(l2_reg, bool) or not isinstance(l2_reg, numbers.Real):
            raise ValueError(f"l2_reg must be a finite float, got {l2_reg!r}.")
        eff_l2 = float(l2_reg)
    if not math.isfinite(eff_l2) or eff_l2 < 0.0:
        raise ValueError(f"l2_reg must be finite and >= 0, got {eff_l2!r}.")
    if dp_on and eff_l2 < DEFAULT_DP_L2_REG:
        raise ValueError(
            f"DP run policy requires l2_reg >= {DEFAULT_DP_L2_REG}, got {eff_l2!r}."
        )

    if max_abs_leaf_delta_cap is UNSET_CONFIG_VALUE:
        eff_cap: Optional[float] = float(
            DEFAULT_DP_MAX_ABS_LEAF_DELTA if dp_on else DEFAULT_MAX_ABS_LEAF_DELTA
        )
    elif max_abs_leaf_delta_cap is None:
        if dp_on:
            raise ValueError(
                "DP run policy forbids disabling max_abs_leaf_delta_cap (None)."
            )
        eff_cap = None
    else:
        if isinstance(max_abs_leaf_delta_cap, bool) or not isinstance(
            max_abs_leaf_delta_cap, numbers.Real
        ):
            raise ValueError(
                f"max_abs_leaf_delta_cap must be finite float or None, got {max_abs_leaf_delta_cap!r}."
            )
        eff_cap = float(max_abs_leaf_delta_cap)
        if not math.isfinite(eff_cap) or eff_cap <= 0.0:
            raise ValueError(f"max_abs_leaf_delta_cap must be finite > 0, got {eff_cap!r}.")
        if dp_on and eff_cap > DEFAULT_DP_MAX_ABS_LEAF_DELTA:
            raise ValueError(
                f"DP run policy forbids max_abs_leaf_delta_cap > {DEFAULT_DP_MAX_ABS_LEAF_DELTA}, got {eff_cap!r}."
            )

    if hess_floor is None or hess_floor is UNSET_CONFIG_VALUE:
        eff_floor = float(DEFAULT_DP_HESS_FLOOR if dp_on else 0.0)
    else:
        if isinstance(hess_floor, bool) or not isinstance(hess_floor, numbers.Real):
            raise ValueError(f"hess_floor must be a finite float, got {hess_floor!r}.")
        eff_floor = float(hess_floor)
    if not math.isfinite(eff_floor) or eff_floor < 0.0:
        raise ValueError(f"hess_floor must be finite and >= 0, got {eff_floor!r}.")
    if dp_on and eff_floor < DEFAULT_DP_HESS_FLOOR:
        raise ValueError(
            f"DP run policy requires hess_floor >= {DEFAULT_DP_HESS_FLOOR}, got {eff_floor!r}."
        )

    return {
        "base_eta": eff_eta,
        "normalize_by_trees": eff_norm,
        "l2_reg": eff_l2,
        "max_abs_leaf_delta_cap": eff_cap,
        "hess_floor": eff_floor,
    }


# Phase C2.4B-1 Synthetic-Only Workspace Directories
C2_4B1_ROOT = PROJECT_ROOT / "scratch" / "npa_phase_c2_4b1"
C2_4B1_RESULTS_DIR = C2_4B1_ROOT / "results"
C2_4B1_REPORTS_DIR = C2_4B1_ROOT / "reports"
C2_4B1_CHECKPOINTS_DIR = C2_4B1_ROOT / "checkpoints"
C2_4B1_LEDGERS_DIR = C2_4B1_ROOT / "ledgers"

