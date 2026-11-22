"""
SAFARI — NPA Phase C2.4B-2P-R1: Offline Governance Authorization & Canonical Storage Registry.

Provides:
1. Cryptographic Ed25519 verification of signed Pilot-B protected authorization receipts
   against an externally provisioned governance public key (no private key is ever stored
   or generated inside the repository or runtime harness).
2. Canonical protected policy digest binding (cohort, model hash, split manifest hash,
   delta, campaign caps, profile, run schedule, storage root, and expiry).
3. Durable OS-locked Cohort Authorization & Storage Binding Registry enforcing single
   canonical storage binding, replay prevention, and ISSUED -> ACTIVE -> COMPLETED /
   HALTED / FAILED / RESUMABLE lifecycle transitions.
4. Normalized NTFS, reparse-point/junction, SUBST, ACL, and held-out data-source guards.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import time
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from npa_fl.client.dp_ledger import (
    DPLedgerError,
    PROTECTED_PILOT_B_ADD_REMOVE_CAP,
    PROTECTED_PILOT_B_DELTA,
    PROTECTED_PILOT_B_REPLACEMENT_CAP,
    _acquire_os_lock,
    _atomic_write_json,
    compute_protected_campaign_policy_sha256,
)
from npa_fl.common.config import (
    C2_1_MANIFESTS_DIR,
    C2_1_MODELS_DIR,
    PROJECT_ROOT,
    PROTECTED_NPA_COHORT_ID,
    SIMULATED_CLIENT_IDS,
    SYNTHETIC_NPA_COHORT_ID,
    atomic_replace_with_retry,
    ensure_dir_with_retry,
    is_protected_data_location,
    normalize_dp_privacy_adjacency,
)

PILOT_B_SIGNED_AUTH_SCHEMA_VERSION = "safari-npa-pilot-b-signed-auth-v2"
PILOT_B_SIGNATURE_ALG = "Ed25519"
PILOT_B_REGISTRY_SCHEMA_VERSION = "safari-npa-cohort-registry-v2"
PILOT_B_KEYSTORE_SCHEMA_VERSION = "safari-npa-trusted-root-key-v1"

CAMPAIGN_STATUS_COMPLETED = "COMPLETED"
CAMPAIGN_STATUS_HALTED = "HALTED"
CAMPAIGN_STATUS_FAILED = "FAILED"
CAMPAIGN_STATUS_RESUMABLE = "RESUMABLE"

RELEASE_PHASE_UNINITIALIZED = "UNINITIALIZED"
RELEASE_PHASE_AUTHORIZED_PRE_RELEASE = "AUTHORIZED_PRE_RELEASE"
RELEASE_PHASE_PRE_RELEASE_LEDGERS_READY = "PRE_RELEASE_LEDGERS_READY"
RELEASE_PHASE_RELEASING = "RELEASING"

_GOVERNANCE_CAPABILITY = object()
_CONTEXT_HMAC_KEY: bytes = secrets.token_bytes(32)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PLACEHOLDER_APPROVERS = frozenset({"self", "self_unauthenticated", "unauthorized_agent", "unknown", "test", "none"})

_FORBIDDEN_TRAINING_ROOTS = (
    PROJECT_ROOT / "PHASE_B_TEST",
    PROJECT_ROOT / "scratch" / "npa_phase_b",
    PROJECT_ROOT / "scratch" / "npa_phase_c2_2",
    PROJECT_ROOT / "scratch" / "npa_phase_c2_3",
    PROJECT_ROOT / "scratch" / "npa_phase_c2_4a",
    PROJECT_ROOT / "scratch" / "npa_phase_c2_4b1",
    PROJECT_ROOT / "scratch" / "npa_phase_c2_4b2",
    PROJECT_ROOT / "New_NPA_Dataset",
    PROJECT_ROOT / "New_ATO_Dataset",
    PROJECT_ROOT / "app_fl",
    PROJECT_ROOT / "models" / "app",
)

_FORBIDDEN_PATH_TOKENS = (
    "phase_b_test",
    "x_test_clean",
    "y_test_clean",
    "test_applicant_ids",
)

_REQUIRED_SIGNED_FIELDS = frozenset(
    {
        "schema_version",
        "authorization_id",
        "authorized",
        "authorized_by",
        "approved_at_utc",
        "expires_at_utc",
        "protected_cohort_id",
        "allowed_client_ids",
        "profile",
        "run_id_prefix",
        "allowed_run_indices",
        "runs",
        "single_run_max_attempts",
        "max_total_attempts_campaign",
        "delta",
        "campaign_epsilon_add_remove_cap",
        "campaign_epsilon_replacement_cap",
        "model_name",
        "reference_model_sha256",
        "c2_1_split_manifest_sha256",
        "dataset_partition_lineage",
        "approved_storage_root",
        "phase_b_test_access_allowed",
        "scope_note",
        "key_id",
        "signature_alg",
        "signature_b64",
    }
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _parse_strict_utc_timestamp(value: Any, field_name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Missing or invalid UTC timestamp '{field_name}'.")
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH", f"Malformed ISO-8601 UTC timestamp '{field_name}': {value!r}."
        ) from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH", f"Timestamp '{field_name}' must include timezone offset/UTC: {value!r}."
        )
    return dt.astimezone(timezone.utc)


def get_default_governance_base_dir() -> Path:
    """Returns host governance base directory outside OneDrive & repo workspace."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "SAFARI_NPA" / "governance"
    return Path.home() / "AppData" / "Local" / "SAFARI_NPA" / "governance"


def get_default_trusted_governance_key_path() -> Path:
    """Fixed pinned location where the project owner must provision the Ed25519 root public key."""
    return get_default_governance_base_dir() / "trusted_pilot_b_root_ed25519.json"


def get_default_cohort_registry_dir() -> Path:
    """Canonical host registry directory binding safari_npa_c2_private_pool_v1 to one storage root."""
    return get_default_governance_base_dir() / "cohort_registry"


def _contains_forbidden_token(path: Path, token: str) -> bool:
    low = token.lower()
    return any(low in part.lower() for part in path.parts) or low in str(path).lower()


def _check_windows_drive_and_reparse(path_obj: Path, *, reject_reparse_points: bool) -> None:
    if os.name != "nt":
        return
    # Reject SUBST virtual drives and network/non-fixed drives where detectable
    drive = path_obj.drive
    if not (len(drive) == 2 and drive[1] == ":"):
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Protected path must use a fixed local NTFS drive letter, got '{path_obj}'.",
        )
    try:
        drive_type = ctypes.windll.kernel32.GetDriveTypeW(f"{drive}\\")
        # DRIVE_FIXED == 3; DRIVE_REMOTE == 4
        if drive_type not in (0, 3):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Drive '{drive}' is not a fixed local NTFS disk (GetDriveTypeW={drive_type}).",
            )
        buf = ctypes.create_unicode_buffer(1024)
        ctypes.windll.kernel32.QueryDosDeviceW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        ctypes.windll.kernel32.QueryDosDeviceW.restype = ctypes.c_uint32
        rc = ctypes.windll.kernel32.QueryDosDeviceW(drive, buf, 1024)
        if rc > 0 and buf.value.startswith("\\??\\"):
            raise DPLedgerError(
                "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
                f"SUBST/aliased virtual drive '{drive}' is forbidden for protected paths.",
            )
    except DPLedgerError:
        raise
    except Exception:
        pass

    if not reject_reparse_points:
        return

    reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    # Inspect all existing ancestors for symlinks, NTFS junctions, or reparse points
    to_check: List[Path] = [path_obj]
    to_check.extend(path_obj.parents)
    for anc in to_check:
        try:
            st = os.lstat(anc)
        except OSError:
            continue
        if anc.is_symlink():
            raise DPLedgerError(
                "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
                f"Symlink ancestor forbidden on protected path: '{anc}'.",
            )
        attrs = getattr(st, "st_file_attributes", 0)
        # Allow only root drive directory (e.g. C:\) if OS marks anything, block user junctions/reparse dirs
        if anc != Path(anc.anchor) and (attrs & reparse_attr):
            raise DPLedgerError(
                "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
                f"NTFS reparse-point/junction ancestor forbidden on protected path: '{anc}'.",
            )


def _resolve_canonical_path(path_val: Path | str) -> Path:
    raw = Path(path_val)
    if not raw.is_absolute():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Expected absolute path, got '{path_val}'.")
    return raw.resolve(strict=False)


def normalize_ntfs_path_key(path_val: Path | str) -> str:
    resolved = _resolve_canonical_path(path_val)
    return os.path.normcase(os.path.normpath(str(resolved)))


def validate_persistent_ntfs_storage_root(
    storage_root: Path | str,
    *,
    allow_workspace_or_temp_for_dry_run: bool = False,
) -> Path:
    """
    Validates that persistent storage is an absolute local non-OneDrive NTFS path,
    free of symlinks, NTFS junctions/reparse points, UNC shares, or SUBST aliases.
    """
    if storage_root is None or not str(storage_root).strip():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Persistent storage_root must be non-empty.")
    raw = Path(storage_root)
    if str(raw).startswith("\\\\"):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"UNC paths are forbidden: '{storage_root}'.")
    resolved = _resolve_canonical_path(raw)
    if not allow_workspace_or_temp_for_dry_run:
        if _contains_forbidden_token(raw, "onedrive") or _contains_forbidden_token(resolved, "onedrive"):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Protected storage must reside outside OneDrive synchronization: '{resolved}'.",
            )
        for tok in _FORBIDDEN_PATH_TOKENS:
            if _contains_forbidden_token(raw, tok) or _contains_forbidden_token(resolved, tok):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected storage cannot reference '{tok}': '{resolved}'.",
                )
        for forb in (PROJECT_ROOT, *_FORBIDDEN_TRAINING_ROOTS):
            if os.path.normcase(str(resolved)).startswith(os.path.normcase(str(forb.resolve(strict=False)))):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected storage must reside outside repository workspace '{PROJECT_ROOT}': '{resolved}'.",
                )
        _check_windows_drive_and_reparse(raw, reject_reparse_points=True)
        _check_windows_drive_and_reparse(resolved, reject_reparse_points=True)
    return resolved


def harden_directory_acl(directory: Path) -> None:
    """Applies owner-only restrictive directory permissions (best-effort Windows icacls / POSIX 0o700)."""
    ensure_dir_with_retry(directory)
    if os.name != "nt":  # pragma: no cover - POSIX path
        os.chmod(str(directory), 0o700)
        return
    username = os.environ.get("USERNAME", "").strip()
    if not username:
        return
    res = subprocess.run(
        ["icacls", str(directory), "/inheritance:r", "/grant:r", f"{username}:(OI)(CI)F"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if res.returncode != 0:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Failed to apply restrictive NTFS ACL on '{directory}': {res.stderr.strip() or res.stdout.strip()}",
        )


def _check_forbidden_path_or_tokens(raw_path: Path, resolved_path: Path, label: str) -> None:
    for tok in _FORBIDDEN_PATH_TOKENS:
        if _contains_forbidden_token(raw_path, tok) or _contains_forbidden_token(resolved_path, tok):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Forbidden held-out/test path reference '{tok}' in {label}: '{resolved_path}'.",
            )
    for forb in _FORBIDDEN_TRAINING_ROOTS:
        forb_res = forb.resolve(strict=False)
        forb_norm = os.path.normcase(str(forb_res))
        cand_norm = os.path.normcase(str(resolved_path))
        if cand_norm == forb_norm or cand_norm.startswith(forb_norm + os.sep):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Unauthorized training data location '{resolved_path}' in {label} (inside forbidden root '{forb_res}').",
            )


def validate_authorized_training_data_dir(
    data_dir: Path | str,
    *,
    allow_synthetic_fixture: bool = False,
) -> Path:
    """
    Normalizes and validates `data_dir` and individual client split paths (`X_client_<k>.joblib`,
    `y_client_<k>.npy`) BEFORE any joblib.load / np.load.
    Unconditionally enforces held-out path tokens, forbidden roots (`PHASE_B_TEST`,
    `npa_phase_b`, `npa_phase_c2_2`, `npa_phase_c2_3`, `New_NPA_Dataset`, etc.), and
    Windows symlink / reparse / SUBST checks (`allow_synthetic_fixture` never disables
    provenance or filesystem alias protections).
    """
    _ = allow_synthetic_fixture  # Retained strictly for signature compatibility; never weakens checks.
    if data_dir is None or not str(data_dir).strip():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "data_dir must be non-empty.")
    raw = Path(data_dir)
    if str(raw).startswith("\\\\"):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"UNC training data path forbidden: '{data_dir}'.")
    resolved = _resolve_canonical_path(raw)
    _check_windows_drive_and_reparse(raw, reject_reparse_points=True)
    _check_windows_drive_and_reparse(resolved, reject_reparse_points=True)
    _check_forbidden_path_or_tokens(raw, resolved, "data_dir")
    if resolved.exists() and not resolved.is_dir():
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Training data path '{resolved}' must be a directory, not a file.",
        )

    if resolved.exists() and resolved.is_dir():
        for banned_name in ("X_test_clean.joblib", "y_test_clean.npy", "test_applicant_ids.npy"):
            if (resolved / banned_name).exists() or (resolved / banned_name).is_symlink():
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Data directory '{resolved}' contains forbidden held-out artifact '{banned_name}'.",
                )
        candidate_files = [f"X_{cid}.joblib" for cid in SIMULATED_CLIENT_IDS] + [
            f"y_{cid}.npy" for cid in SIMULATED_CLIENT_IDS
        ] + [f"y_{cid}.npz" for cid in SIMULATED_CLIENT_IDS] + ["X_val.joblib", "y_val.npy"]
        for fname in candidate_files:
            fpath = raw / fname
            fres = fpath.resolve(strict=False)
            if fpath.is_symlink() or fpath.exists():
                _check_windows_drive_and_reparse(fpath, reject_reparse_points=True)
                _check_windows_drive_and_reparse(fres, reject_reparse_points=True)
            _check_forbidden_path_or_tokens(fpath, fres, fname)
    return resolved


def validate_authorized_model_file(
    models_dir: Path | str,
    model_name: str,
    expected_sha256: str,
    *,
    allow_reparse_in_dry_run: bool = False,
) -> Path:
    """Resolves `<models_dir>/<model_name>.joblib`, validates path & SHA-256 against signed receipt."""
    raw_dir = Path(models_dir)
    resolved_dir = _resolve_canonical_path(raw_dir)
    if not allow_reparse_in_dry_run:
        _check_windows_drive_and_reparse(raw_dir, reject_reparse_points=True)
        _check_windows_drive_and_reparse(resolved_dir, reject_reparse_points=True)
    mpath = (resolved_dir / f"{model_name}.joblib").resolve(strict=False)
    if not allow_reparse_in_dry_run:
        _check_windows_drive_and_reparse(raw_dir / f"{model_name}.joblib", reject_reparse_points=True)
    if not mpath.exists() or not mpath.is_file():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Missing reference booster '{mpath}'.")
    actual_sha = _sha256_file(mpath)
    if actual_sha.lower() != str(expected_sha256).strip().lower():
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Reference model SHA-256 mismatch: actual={actual_sha}, authorized={expected_sha256}.",
        )
    return mpath


def load_trusted_governance_public_key(
    *,
    trusted_key_override: Optional[Tuple[str, Ed25519PublicKey]] = None,
    allow_test_key_override: bool = False,
    trusted_key_path: Optional[Path] = None,
) -> Tuple[str, Ed25519PublicKey]:
    """
    Loads the pinned offline Ed25519 governance public key.
    Fails closed when no trusted governance root key is installed on host.
    Test-key override is allowed ONLY when `allow_test_key_override=True` (synthetic test mode).
    """
    if trusted_key_override is not None:
        if not allow_test_key_override:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Test public-key override is strictly forbidden for protected Pilot-B execution.",
            )
        kid, pub = trusted_key_override
        if not str(kid).strip() or not isinstance(pub, Ed25519PublicKey):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Invalid test Ed25519 public key override.")
        return str(kid).strip(), pub

    kpath = Path(trusted_key_path) if trusted_key_path is not None else get_default_trusted_governance_key_path()
    kresolved = kpath.resolve(strict=False)
    if _contains_forbidden_token(kpath, "onedrive") or _contains_forbidden_token(kresolved, "onedrive"):
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Trusted governance key file must reside outside OneDrive: '{kresolved}'.",
        )
    if not kresolved.exists() or not kresolved.is_file():
        raise DPLedgerError(
            "ERR_DP_TRUST_KEY_MISSING",
            f"Protected Pilot-B execution disabled: no trusted governance Ed25519 public key installed at '{kresolved}'.",
        )
    _check_windows_drive_and_reparse(kpath, reject_reparse_points=True)
    _check_windows_drive_and_reparse(kresolved, reject_reparse_points=True)

    try:
        obj = json.loads(kresolved.read_text(encoding="utf-8"))
        if obj.get("schema_version") != PILOT_B_KEYSTORE_SCHEMA_VERSION:
            raise ValueError("Invalid trust keystore schema_version.")
        if obj.get("algorithm") != PILOT_B_SIGNATURE_ALG:
            raise ValueError("Invalid key algorithm; expected Ed25519.")
        if obj.get("purpose") != "safari_npa_pilot_b_governance_root":
            raise ValueError("Invalid key purpose.")
        kid = str(obj.get("key_id", "")).strip()
        if not kid or not _SAFE_TOKEN_RE.match(kid):
            raise ValueError("Invalid key_id.")
        pem_bytes = str(obj["ed25519_public_key_pem"]).encode("utf-8")
        pub = serialization.load_pem_public_key(pem_bytes)
        if not isinstance(pub, Ed25519PublicKey):
            raise ValueError("Public key is not Ed25519.")
        return kid, pub
    except DPLedgerError:
        raise
    except Exception as exc:
        raise DPLedgerError(
            "ERR_DP_TRUST_KEY_MISSING",
            f"Invalid trusted governance key store '{kresolved}': {exc}",
        ) from exc


def build_signed_receipt_body(receipt: Mapping[str, Any]) -> Dict[str, Any]:
    """Extracts deterministic unsigned receipt body for Ed25519 signature verification."""
    return {k: v for k, v in receipt.items() if k != "signature_b64"}


def compute_receipt_contract_digest(receipt: Mapping[str, Any]) -> str:
    body = build_signed_receipt_body(receipt)
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def sign_authorization_receipt_with_key(
    receipt_body: Mapping[str, Any],
    private_key: Any,
) -> Dict[str, Any]:
    """Signs a canonical Pilot-B authorization payload (helper for offline tooling and synthetic tests)."""
    out = dict(build_signed_receipt_body(receipt_body))
    payload_bytes = _canonical_json(out).encode("utf-8")
    sig_bytes = private_key.sign(payload_bytes)
    out["signature_b64"] = base64.b64encode(sig_bytes).decode("ascii")
    return out


def verify_signed_authorization_receipt(
    auth_record: Optional[Mapping[str, Any]],
    *,
    expected_profile: str,
    expected_run_id_prefix: str,
    expected_single_run_max_attempts: int,
    expected_schedule_runs: Sequence[Mapping[str, Any]],
    expected_storage_root: Path,
    expected_model_path: Path,
    expected_manifest_path: Path,
    trusted_key_id: str,
    trusted_public_key: Ed25519PublicKey,
    now_utc: Optional[datetime] = None,
    allow_synthetic_lineage_override: bool = False,
) -> Dict[str, Any]:
    """
    Fail-closed cryptographic & semantic verifier for Pilot-B signed authorization receipts.
    """
    if not isinstance(auth_record, Mapping):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Missing protected authorization receipt.")

    keys = set(auth_record.keys())
    if keys != _REQUIRED_SIGNED_FIELDS:
        missing = sorted(_REQUIRED_SIGNED_FIELDS - keys)
        extra = sorted(keys - _REQUIRED_SIGNED_FIELDS)
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Authorization receipt field-set mismatch: missing={missing}, unexpected={extra}.",
        )

    if str(auth_record["schema_version"]) != PILOT_B_SIGNED_AUTH_SCHEMA_VERSION:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Invalid receipt schema_version: expected {PILOT_B_SIGNED_AUTH_SCHEMA_VERSION!r}.",
        )
    if str(auth_record["signature_alg"]) != PILOT_B_SIGNATURE_ALG:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Unsupported authorization signature_alg.")
    if str(auth_record["key_id"]).strip() != str(trusted_key_id).strip():
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Receipt key_id {auth_record['key_id']!r} does not match pinned trusted key {trusted_key_id!r}.",
        )

    # 1. Verify Ed25519 signature FIRST against pinned trusted public key
    sig_b64 = auth_record["signature_b64"]
    if not isinstance(sig_b64, str) or not sig_b64.strip():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Missing authorization signature_b64.")
    try:
        sig_bytes = base64.b64decode(sig_b64.encode("ascii"), validate=True)
        canonical_bytes = _canonical_json(build_signed_receipt_body(auth_record)).encode("utf-8")
        trusted_public_key.verify(sig_bytes, canonical_bytes)
    except (InvalidSignature, ValueError) as exc:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Authorization receipt Ed25519 signature verification failed: {exc}",
        ) from exc

    # 2. Verify authorization flag, identity, scope note, timestamps, and expiry
    if auth_record["authorized"] is not True:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Authorization receipt authorized != True.")

    auth_id = str(auth_record["authorization_id"]).strip()
    if not auth_id or not _SAFE_TOKEN_RE.match(auth_id):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Invalid authorization_id {auth_id!r}.")

    approver = str(auth_record["authorized_by"]).strip()
    if not approver or approver.lower() in _PLACEHOLDER_APPROVERS:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Invalid approver identity {approver!r}.")

    scope_note = str(auth_record["scope_note"]).strip()
    if not scope_note:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Authorization scope_note must be non-empty.")

    approved_dt = _parse_strict_utc_timestamp(auth_record["approved_at_utc"], "approved_at_utc")
    expires_dt = _parse_strict_utc_timestamp(auth_record["expires_at_utc"], "expires_at_utc")
    now_dt = now_utc or _utc_now()
    if approved_dt > now_dt.replace(microsecond=0) and (approved_dt - now_dt).total_seconds() > 60.0:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Authorization approved_at_utc lies in the future.")
    if expires_dt <= approved_dt:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Authorization expires_at_utc <= approved_at_utc.")
    if now_dt > expires_dt:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Authorization receipt has expired.")

    # 3. Verify cohort, clients, profile, run schedule, and budget constants
    if str(auth_record["protected_cohort_id"]) != PROTECTED_NPA_COHORT_ID:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt protected_cohort_id mismatch.")
    if tuple(auth_record["allowed_client_ids"]) != SIMULATED_CLIENT_IDS:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt allowed_client_ids mismatch.")
    if str(auth_record["profile"]) != str(expected_profile):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt profile mismatch.")
    if str(auth_record["run_id_prefix"]) != str(expected_run_id_prefix):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt run_id_prefix mismatch.")
    if auth_record["phase_b_test_access_allowed"] is not False:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "phase_b_test_access_allowed must be boolean False.")

    if isinstance(auth_record["single_run_max_attempts"], bool) or int(auth_record["single_run_max_attempts"]) != int(
        expected_single_run_max_attempts
    ):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt single_run_max_attempts mismatch.")

    expected_indices = [int(r["run_index"]) for r in expected_schedule_runs]
    if [int(x) for x in auth_record["allowed_run_indices"]] != expected_indices:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt allowed_run_indices mismatch.")

    receipt_runs = auth_record["runs"]
    if not isinstance(receipt_runs, list) or len(receipt_runs) != len(expected_schedule_runs):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt runs schedule length mismatch.")
    total_attempts_expected = 0
    for rec_r, exp_r in zip(receipt_runs, expected_schedule_runs):
        if not isinstance(rec_r, Mapping):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt run entry must be a mapping.")
        if (
            int(rec_r.get("run_index", -1)) != int(exp_r["run_index"])
            or str(rec_r.get("run_id")) != str(exp_r["run_id"])
            or str(rec_r.get("privacy_adjacency")) != str(exp_r["privacy_adjacency"])
            or not math.isclose(float(rec_r.get("target_epsilon", -1.0)), float(exp_r["target_epsilon"]), rel_tol=0.0, abs_tol=1e-12)
            or int(rec_r.get("max_authorized_attempts", -1)) != int(exp_r["max_authorized_attempts"])
            or int(rec_r.get("num_rounds", -1)) != int(exp_r["num_rounds"])
        ):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Receipt run entry mismatch for {exp_r['run_id']}.")
        total_attempts_expected += int(exp_r["max_authorized_attempts"])

    if isinstance(auth_record["max_total_attempts_campaign"], bool) or int(
        auth_record["max_total_attempts_campaign"]
    ) != total_attempts_expected:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt max_total_attempts_campaign mismatch.")

    for fld, target in (
        ("delta", PROTECTED_PILOT_B_DELTA),
        ("campaign_epsilon_add_remove_cap", PROTECTED_PILOT_B_ADD_REMOVE_CAP),
        ("campaign_epsilon_replacement_cap", PROTECTED_PILOT_B_REPLACEMENT_CAP),
    ):
        val = auth_record[fld]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isclose(
            float(val), target, rel_tol=0.0, abs_tol=1e-12
        ):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Receipt field {fld}={val!r} != {target!r}.")

    # 4. Verify immutable artifact SHA-256 bindings and canonical storage root
    if str(auth_record["model_name"]) != "NPA_REF_LGBM_50":
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Receipt model_name must equal 'NPA_REF_LGBM_50'.")

    model_sha_exp = str(auth_record["reference_model_sha256"]).strip().lower()
    if not _SHA256_HEX_RE.match(model_sha_exp):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Invalid reference_model_sha256 format.")
    if not expected_model_path.exists():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Missing reference model file '{expected_model_path}'.")
    model_sha_actual = _sha256_file(expected_model_path).lower()
    if model_sha_actual != model_sha_exp:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Reference model hash mismatch: disk={model_sha_actual}, receipt={model_sha_exp}.",
        )

    man_sha_exp = str(auth_record["c2_1_split_manifest_sha256"]).strip().lower()
    if not _SHA256_HEX_RE.match(man_sha_exp):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Invalid c2_1_split_manifest_sha256 format.")
    if not expected_manifest_path.exists():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Missing C2.1 split manifest '{expected_manifest_path}'.")
    man_sha_actual = _sha256_file(expected_manifest_path).lower()
    if man_sha_actual != man_sha_exp:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"C2.1 split manifest hash mismatch: disk={man_sha_actual}, receipt={man_sha_exp}.",
        )

    lineage = auth_record["dataset_partition_lineage"]
    if not isinstance(lineage, Mapping) or str(lineage.get("protected_cohort_id")) != PROTECTED_NPA_COHORT_ID:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Invalid dataset_partition_lineage in receipt.")
    if not allow_synthetic_lineage_override:
        banks_lin = lineage.get("client_ownership_counts")
        expected_counts = {"client_1": [33270, 2440], "client_2": [38847, 2927], "client_3": [83693, 7637]}
        if banks_lin != expected_counts:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Receipt dataset_partition_lineage client_ownership_counts mismatch: {banks_lin!r}.",
            )

    approved_root_norm = normalize_ntfs_path_key(str(auth_record["approved_storage_root"]))
    requested_root_norm = normalize_ntfs_path_key(expected_storage_root)
    if approved_root_norm != requested_root_norm:
        raise DPLedgerError(
            "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
            f"Storage root '{expected_storage_root}' does not match signed receipt approved_storage_root "
            f"'{auth_record['approved_storage_root']}'.",
        )

    return dict(auth_record)


def _read_json_file_with_retry(path: Path, *, max_attempts: int = 24) -> Any:
    """
    Reads and parses a JSON file, retrying only transient Windows sharing/access
    violations (`PermissionError`) that occur while another process/thread executes
    `atomic_replace_with_retry` on the target path. Never masks JSON corruption.
    """
    delay = 0.015
    for attempt in range(int(max_attempts)):
        try:
            raw = path.read_text(encoding="utf-8")
            return json.loads(raw)
        except PermissionError:
            if attempt + 1 >= int(max_attempts):
                raise
            time.sleep(delay)
            delay = min(delay * 1.15, 0.06)
    raise AssertionError("Unreachable")


def _registry_entry_hash_body(entry: Mapping[str, Any]) -> Dict[str, Any]:
    body = {
        "seq_no": int(entry["seq_no"]),
        "event_type": str(entry["event_type"]),
        "authorization_id": str(entry["authorization_id"]),
        "contract_digest": str(entry["contract_digest"]),
        "status_after": str(entry["status_after"]),
        "storage_root_key": str(entry["storage_root_key"]),
        "recorded_at_utc": str(entry["recorded_at_utc"]),
        "prev_event_sha256": str(entry["prev_event_sha256"]),
    }
    if "release_phase_after" in entry:
        body["release_phase_after"] = str(entry["release_phase_after"])
    return body


_PHASE_RANK = {
    RELEASE_PHASE_UNINITIALIZED: 0,
    RELEASE_PHASE_AUTHORIZED_PRE_RELEASE: 1,
    RELEASE_PHASE_PRE_RELEASE_LEDGERS_READY: 2,
    RELEASE_PHASE_RELEASING: 3,
}


class CohortAuthorizationRegistry:
    """
    Durable OS-locked governance registry binding a protected cohort to a single canonical
    NTFS storage root, maintaining an explicit 3-client Layer B ledger inventory, and
    enforcing single-use / pre-release-recoverable / safe-resume authorization lifecycle.
    """

    def __init__(
        self,
        *,
        protected_cohort_id: str,
        ledger_cohort_id: Optional[str] = None,
        registry_dir: Optional[Path | str] = None,
        lock_timeout_sec: float = 5.0,
        enforce_acl: bool = True,
    ) -> None:
        self.protected_cohort_id = str(protected_cohort_id).strip()
        if not self.protected_cohort_id or not _SAFE_TOKEN_RE.match(self.protected_cohort_id):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Invalid protected_cohort_id {protected_cohort_id!r}.")
        self.ledger_cohort_id = str(ledger_cohort_id or self.protected_cohort_id).strip()
        self.registry_dir = Path(registry_dir) if registry_dir is not None else get_default_cohort_registry_dir()
        self.lock_timeout_sec = float(lock_timeout_sec)
        self.enforce_acl = bool(enforce_acl)
        self.registry_path = self.registry_dir / f"cohort_registry__{self.protected_cohort_id}.json"
        self.lock_path = self.registry_dir / f".cohort_registry__{self.protected_cohort_id}.lock"

    @contextmanager
    def _locked(self) -> Iterator[None]:
        ensure_dir_with_retry(self.registry_dir)
        with _acquire_os_lock(self.lock_path, self.lock_timeout_sec):
            yield

    def _expected_ledger_paths(self, campaign_ledger_dir: Path) -> Dict[str, Path]:
        base = Path(campaign_ledger_dir)
        return {
            cid: base / f"cohort_{self.ledger_cohort_id}_{cid}_dp_ledger.json"
            for cid in SIMULATED_CLIENT_IDS
        }

    def _new_state(self, canonical_root: Path, campaign_ledger_dir: Path, vol_dev: int) -> Dict[str, Any]:
        expected_paths = self._expected_ledger_paths(campaign_ledger_dir)
        return {
            "schema_version": PILOT_B_REGISTRY_SCHEMA_VERSION,
            "protected_cohort_id": self.protected_cohort_id,
            "ledger_cohort_id": self.ledger_cohort_id,
            "expected_client_ids": list(SIMULATED_CLIENT_IDS),
            "campaign_policy_sha256": compute_protected_campaign_policy_sha256(),
            "canonical_storage_root": str(canonical_root),
            "canonical_storage_root_key": normalize_ntfs_path_key(canonical_root),
            "canonical_campaign_ledger_dir": str(Path(campaign_ledger_dir).resolve(strict=False)),
            "storage_volume_dev": int(vol_dev),
            "release_phase": RELEASE_PHASE_AUTHORIZED_PRE_RELEASE,
            "client_ledger_inventory": {
                cid: {
                    "initialized": False,
                    "release_admitted_or_committed": False,
                    "last_known_disclosed_attempts": 0,
                    "last_known_head_entry_sha256": "GENESIS",
                    "ledger_path": str(expected_paths[cid]),
                }
                for cid in SIMULATED_CLIENT_IDS
            },
            "authorizations": {},
            "completed_run_indices": [],
            "head_event_sha256": "GENESIS",
            "events": [],
        }

    def _verify_integrity(self, state: Dict[str, Any]) -> None:
        if state.get("schema_version") != PILOT_B_REGISTRY_SCHEMA_VERSION:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry schema_version mismatch.")
        if state.get("protected_cohort_id") != self.protected_cohort_id:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry cohort_id mismatch.")
        if list(state.get("expected_client_ids", [])) != list(SIMULATED_CLIENT_IDS):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry expected_client_ids mismatch.")
        if state.get("campaign_policy_sha256") != compute_protected_campaign_policy_sha256():
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry policy digest mismatch.")
        if state.get("canonical_storage_root_key") != normalize_ntfs_path_key(state.get("canonical_storage_root", "")):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry canonical_storage_root key mismatch.")
        inv = state.get("client_ledger_inventory")
        if not isinstance(inv, dict) or set(inv.keys()) != set(SIMULATED_CLIENT_IDS):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry missing 3-client ledger inventory.")
        rphase = state.get("release_phase")
        if rphase not in _PHASE_RANK:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Cohort registry invalid release_phase {rphase!r}.")

        events = state.get("events")
        if not isinstance(events, list):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry events must be a list.")
        prev = "GENESIS"
        reconstructed_status: Dict[str, str] = {}
        activated_digests: Dict[str, str] = {}
        reconstructed_phase = RELEASE_PHASE_UNINITIALIZED
        for idx, ev in enumerate(events, start=1):
            if int(ev.get("seq_no", -1)) != idx:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Cohort registry invalid seq_no at {idx}.")
            if str(ev.get("prev_event_sha256")) != prev:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Cohort registry broken prev_event_sha256 at {idx}.")
            exp = hashlib.sha256(_canonical_json(_registry_entry_hash_body(ev)).encode("utf-8")).hexdigest()
            if str(ev.get("entry_sha256")) != exp:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Cohort registry tamper detected at event {idx}.")
            aid = str(ev.get("authorization_id", ""))
            if str(ev.get("event_type")) == "AUTHORIZATION_ACTIVATED":
                activated_digests[aid] = str(ev.get("contract_digest"))
            reconstructed_status[aid] = str(ev.get("status_after"))
            ev_phase = str(ev.get("release_phase_after", RELEASE_PHASE_AUTHORIZED_PRE_RELEASE))
            if ev_phase not in _PHASE_RANK or _PHASE_RANK[ev_phase] < _PHASE_RANK[reconstructed_phase]:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Cohort registry release_phase regression at event {idx}.")
            reconstructed_phase = ev_phase
            prev = exp
        if str(state.get("head_event_sha256")) != prev:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry head_event_sha256 mismatch.")
        if events and str(rphase) != reconstructed_phase:
            raise DPLedgerError(
                "ERR_DP_LEDGER_CORRUPTED",
                f"Cohort registry release_phase '{rphase}' inconsistent with event chain '{reconstructed_phase}'.",
            )
        auths = state.get("authorizations")
        if not isinstance(auths, dict) or set(auths.keys()) != set(reconstructed_status.keys()):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Cohort registry authorizations inconsistent with event log.")
        for aid, aobj in auths.items():
            if (
                str(aobj.get("status")) != reconstructed_status.get(aid)
                or str(aobj.get("contract_digest")) != activated_digests.get(aid)
            ):
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Cohort registry tamper detected in authorization '{aid}'.",
                )

    def _append_event(
        self,
        state: Dict[str, Any],
        *,
        event_type: str,
        authorization_id: str,
        contract_digest: str,
        status_after: str,
        storage_root_key: str,
        release_phase_after: Optional[str] = None,
    ) -> None:
        events = state["events"]
        phase_val = str(release_phase_after or state.get("release_phase", RELEASE_PHASE_AUTHORIZED_PRE_RELEASE))
        ev = {
            "seq_no": len(events) + 1,
            "event_type": str(event_type),
            "authorization_id": str(authorization_id),
            "contract_digest": str(contract_digest),
            "status_after": str(status_after),
            "release_phase_after": phase_val,
            "storage_root_key": str(storage_root_key),
            "recorded_at_utc": _utc_now_iso(),
            "prev_event_sha256": str(state["head_event_sha256"]),
        }
        ehash = hashlib.sha256(_canonical_json(_registry_entry_hash_body(ev)).encode("utf-8")).hexdigest()
        ev["entry_sha256"] = ehash
        events.append(ev)
        state["head_event_sha256"] = ehash
        state["release_phase"] = phase_val

    def _existing_ledger_files(self, campaign_ledger_dir: Path) -> List[Path]:
        if not campaign_ledger_dir.exists():
            return []
        return sorted(campaign_ledger_dir.glob(f"cohort_{self.ledger_cohort_id}_*_dp_ledger.json"))

    def _inspect_disk_ledger_summary(self, path: Path, expected_client_id: str) -> Dict[str, Any]:
        try:
            obj = _read_json_file_with_retry(path)
        except Exception as exc:
            raise DPLedgerError(
                "ERR_DP_LEDGER_CORRUPTED",
                f"Corrupted Layer B ledger '{path.name}': {exc}",
            ) from exc
        if not isinstance(obj, dict) or obj.get("schema_version") != "npa-dp-cohort-ledger-v1":
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Invalid Layer B ledger schema in '{path.name}'.")
        if obj.get("protected_cohort_id") != self.ledger_cohort_id or obj.get("client_id") != expected_client_id:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B identity mismatch in '{path.name}'.")
        if self.ledger_cohort_id == PROTECTED_NPA_COHORT_ID:
            if str(obj.get("campaign_policy_sha256")) != compute_protected_campaign_policy_sha256():
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Protected policy digest mismatch in '{path.name}'.")
        return {
            "total_disclosed_attempts": int(obj.get("total_disclosed_attempts", -1)),
            "head_entry_sha256": str(obj.get("head_entry_sha256", "")),
            "journal_len": len(obj.get("release_journal") or []),
        }

    def _verify_ledger_inventory_locked(
        self,
        state: Dict[str, Any],
        campaign_ledger_dir: Path,
        *,
        require_all_initialized: bool = False,
    ) -> None:
        """
        Enforces Invariant A & Invariant B over all three bank Layer B ledgers:
        - After any private release has been admitted/committed (`RELEASING`, `completed_run_indices`,
          `release_admitted_or_committed`, or `last_known_disclosed_attempts > 0`), ALL 3 ledgers
          MUST exist on disk and must never regress below last recorded disclosed attempts.
        - Before first release admission (`AUTHORIZED_PRE_RELEASE`), partial/empty disk files are
          permitted ONLY when zero releases were admitted and every existing ledger has 0 attempts
          and `head_entry_sha256 == 'GENESIS'`.
        """
        expected_paths = self._expected_ledger_paths(campaign_ledger_dir)
        inv = state["client_ledger_inventory"]
        rphase = str(state["release_phase"])
        any_release_possible = (
            rphase == RELEASE_PHASE_RELEASING
            or bool(state.get("completed_run_indices"))
            or any(
                bool(inv[cid].get("release_admitted_or_committed"))
                or int(inv[cid].get("last_known_disclosed_attempts", 0)) > 0
                for cid in SIMULATED_CLIENT_IDS
            )
        )

        missing_clients: List[str] = []
        nonzero_clients: List[str] = []
        for cid in SIMULATED_CLIENT_IDS:
            lp = expected_paths[cid]
            c_inv = inv[cid]
            if not lp.exists():
                missing_clients.append(cid)
                continue
            summary = self._inspect_disk_ledger_summary(lp, cid)
            att = summary["total_disclosed_attempts"]
            if att < 0 or att != summary["journal_len"]:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B journal count mismatch on '{cid}'.")
            prev_att = int(c_inv.get("last_known_disclosed_attempts", 0))
            if att < prev_att:
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Layer B rollback/truncation detected on '{cid}': disk={att} < recorded={prev_att}.",
                )
            prev_head = str(c_inv.get("last_known_head_entry_sha256", ""))
            if prev_att > 0 and att == prev_att and prev_head not in ("", "GENESIS"):
                if summary["head_entry_sha256"] != prev_head:
                    raise DPLedgerError(
                        "ERR_DP_LEDGER_CORRUPTED",
                        f"Layer B head digest mismatch at attempt {att} on '{cid}'.",
                    )
            if att > 0 or summary["head_entry_sha256"] != "GENESIS":
                nonzero_clients.append(cid)

        if rphase in (RELEASE_PHASE_AUTHORIZED_PRE_RELEASE, RELEASE_PHASE_PRE_RELEASE_LEDGERS_READY):
            if any_release_possible:
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Inconsistent registry release history flags under pre-release phase {rphase!r}.",
                )
            if nonzero_clients:
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Non-zero privacy releases found on {nonzero_clients} while registry claims {rphase!r}. "
                    "Possible pre-release snapshot rollback; independent forensic recovery required.",
                )
            if (rphase == RELEASE_PHASE_PRE_RELEASE_LEDGERS_READY or require_all_initialized) and missing_clients:
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Missing authoritative Layer B ledger(s) for {missing_clients} under release_phase={rphase!r}. "
                    "Automatic recreation is forbidden; independent forensic recovery required.",
                )
        else:
            if missing_clients:
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Missing authoritative Layer B ledger(s) for {missing_clients} under release_phase={rphase!r}. "
                    "Automatic recreation is forbidden; independent forensic recovery required.",
                )

    def activate_or_resume_authorization(
        self,
        *,
        verified_receipt: Mapping[str, Any],
        storage_root: Path,
        campaign_ledger_dir: Path,
        resume_from_checkpoint: bool,
        start_from_run_index: Optional[int],
    ) -> Dict[str, Any]:
        """
        Atomically verifies canonical storage binding, 3-client Layer B ledger inventory invariants,
        enforces authorization lifecycle (ISSUED -> ACTIVE -> COMPLETED/HALTED/FAILED/RESUMABLE),
        and transitions authorization state BEFORE protected data loading or ledger disclosure.
        """
        root_resolved = _resolve_canonical_path(storage_root)
        root_key = normalize_ntfs_path_key(root_resolved)
        auth_id = str(verified_receipt["authorization_id"]).strip()
        contract_digest = compute_receipt_contract_digest(verified_receipt)
        allowed_indices = [int(x) for x in verified_receipt["allowed_run_indices"]]

        with self._locked():
            if self.enforce_acl:
                harden_directory_acl(self.registry_dir)

            existing_ledgers = self._existing_ledger_files(campaign_ledger_dir)
            ensure_dir_with_retry(root_resolved)
            try:
                vol_dev = int(os.stat(root_resolved).st_dev)
            except OSError:
                vol_dev = 0

            if not self.registry_path.exists():
                if existing_ledgers:
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        f"Existing Layer B ledgers found at '{campaign_ledger_dir}' without authoritative registry.",
                    )
                if resume_from_checkpoint or (start_from_run_index is not None and int(start_from_run_index) > 1):
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        "Cannot resume or continue campaign: no prior authoritative cohort registry exists.",
                    )
                state = self._new_state(root_resolved, campaign_ledger_dir, vol_dev)
            else:
                state = _read_json_file_with_retry(self.registry_path)
                self._verify_integrity(state)
                if state["canonical_storage_root_key"] != root_key:
                    raise DPLedgerError(
                        "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
                        f"Storage root substitution blocked: cohort '{self.protected_cohort_id}' is "
                        f"permanently bound to '{state['canonical_storage_root']}', got '{root_resolved}'.",
                    )
                self._verify_ledger_inventory_locked(state, campaign_ledger_dir)

            auths = state["authorizations"]
            completed_runs = sorted(set(int(x) for x in state.get("completed_run_indices", [])))
            existing_auth = auths.get(auth_id)

            if existing_auth is not None:
                if existing_auth["contract_digest"] != contract_digest:
                    raise DPLedgerError(
                        "ERR_DP_AUTHORIZATION_REPLAYED",
                        f"Authorization '{auth_id}' cannot be reused with modified contract parameters.",
                    )
                st = existing_auth["status"]
                if st == CAMPAIGN_STATUS_COMPLETED:
                    raise DPLedgerError(
                        "ERR_DP_AUTHORIZATION_REPLAYED",
                        f"Authorization '{auth_id}' is already COMPLETED and cannot be replayed.",
                    )
                if st == CAMPAIGN_STATUS_FAILED:
                    raise DPLedgerError(
                        "ERR_DP_AUTHORIZATION_REPLAYED",
                        f"Authorization '{auth_id}' previously FAILED closed and cannot be replayed automatically.",
                    )
                if not resume_from_checkpoint:
                    raise DPLedgerError(
                        "ERR_DP_AUTHORIZATION_REPLAYED",
                        f"Authorization '{auth_id}' is already '{st}'; pass --resume-from-checkpoint to recover cleanly.",
                    )
                existing_auth["status"] = "ACTIVE"
                existing_auth["updated_at_utc"] = _utc_now_iso()
                self._append_event(
                    state,
                    event_type="AUTHORIZATION_RESUMED",
                    authorization_id=auth_id,
                    contract_digest=contract_digest,
                    status_after="ACTIVE",
                    storage_root_key=root_key,
                    release_phase_after=str(state["release_phase"]),
                )
            else:
                if resume_from_checkpoint and not any(
                    a.get("status") in ("ACTIVE", CAMPAIGN_STATUS_HALTED, CAMPAIGN_STATUS_RESUMABLE)
                    for a in auths.values()
                ):
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        "Cannot resume with a new authorization_id when no matching resumable run exists.",
                    )
                overlap = [idx for idx in allowed_indices if idx in completed_runs]
                if overlap:
                    raise DPLedgerError(
                        "ERR_DP_AUTHORIZATION_REPLAYED",
                        f"Authorization '{auth_id}' covers run indices {overlap} already COMPLETED in cohort history; "
                        "issue a continuation receipt covering only uncompleted runs.",
                    )
                min_allowed = min(allowed_indices) if allowed_indices else 1
                effective_start = int(start_from_run_index) if start_from_run_index is not None else min_allowed
                missing_prereqs = [i for i in range(1, effective_start) if i not in completed_runs]
                if missing_prereqs:
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        f"Cannot start from run_index={effective_start}: prerequisite run(s) {missing_prereqs} not completed.",
                    )
                if effective_start not in allowed_indices:
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        f"start_from_run_index={effective_start} not authorized by receipt indices {allowed_indices}.",
                    )
                auths[auth_id] = {
                    "authorization_id": auth_id,
                    "contract_digest": contract_digest,
                    "status": "ACTIVE",
                    "profile": str(verified_receipt["profile"]),
                    "authorized_by": str(verified_receipt["authorized_by"]),
                    "key_id": str(verified_receipt["key_id"]),
                    "allowed_run_indices": allowed_indices,
                    "activated_at_utc": _utc_now_iso(),
                    "updated_at_utc": _utc_now_iso(),
                }
                self._append_event(
                    state,
                    event_type="AUTHORIZATION_ACTIVATED",
                    authorization_id=auth_id,
                    contract_digest=contract_digest,
                    status_after="ACTIVE",
                    storage_root_key=root_key,
                    release_phase_after=str(state["release_phase"]),
                )

            _atomic_write_json(self.registry_path, state)
            return dict(state)

    def initialize_coordinated_zero_spend_ledgers(
        self,
        *,
        authorization_id: str,
        key_id: str,
        campaign_ledger_dir: Path,
        test_crash_after_n_clients: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Coordinated pre-release initialization of all 3 zero-spend client Layer B ledgers BEFORE
        permitting any client release. Recoverable ONLY when `release_phase == AUTHORIZED_PRE_RELEASE`
        and zero privacy disclosures could have occurred.
        """
        from npa_fl.client.dp_ledger import build_initial_zero_spend_layer_b_state

        with self._locked():
            if not self.registry_path.exists():
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Missing cohort registry prior to ledger initialization.")
            state = _read_json_file_with_retry(self.registry_path)
            self._verify_integrity(state)
            auth = state["authorizations"].get(str(authorization_id))
            if auth is None or auth.get("status") != "ACTIVE":
                raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Authorization '{authorization_id}' is not ACTIVE.")

            rphase = str(state["release_phase"])
            self._verify_ledger_inventory_locked(state, campaign_ledger_dir)
            if rphase in (RELEASE_PHASE_PRE_RELEASE_LEDGERS_READY, RELEASE_PHASE_RELEASING):
                self._verify_ledger_inventory_locked(state, campaign_ledger_dir, require_all_initialized=True)
                return dict(state)

            if self.enforce_acl:
                harden_directory_acl(campaign_ledger_dir)
            else:
                ensure_dir_with_retry(campaign_ledger_dir)

            expected_paths = self._expected_ledger_paths(campaign_ledger_dir)
            inv = state["client_ledger_inventory"]
            for idx, cid in enumerate(SIMULATED_CLIENT_IDS, start=1):
                lp = expected_paths[cid]
                if not lp.exists():
                    b_state = build_initial_zero_spend_layer_b_state(
                        protected_cohort_id=self.ledger_cohort_id,
                        client_id=cid,
                        authorization_id=str(authorization_id),
                        authorization_key_id=str(key_id),
                        delta=PROTECTED_PILOT_B_DELTA,
                        campaign_epsilon_add_remove_cap=PROTECTED_PILOT_B_ADD_REMOVE_CAP,
                        campaign_epsilon_replacement_cap=PROTECTED_PILOT_B_REPLACEMENT_CAP,
                    )
                    _atomic_write_json(lp, b_state)
                else:
                    summary = self._inspect_disk_ledger_summary(lp, cid)
                    if summary["total_disclosed_attempts"] != 0 or summary["head_entry_sha256"] != "GENESIS":
                        raise DPLedgerError(
                            "ERR_DP_LEDGER_CORRUPTED",
                            f"Pre-release ledger '{cid}' already contains releases under AUTHORIZED_PRE_RELEASE.",
                        )
                inv[cid]["initialized"] = True
                inv[cid]["ledger_path"] = str(lp)
                _atomic_write_json(self.registry_path, state)
                if test_crash_after_n_clients is not None and idx >= int(test_crash_after_n_clients):
                    raise RuntimeError(f"SIMULATED_CRASH_AFTER_PRE_RELEASE_INIT_{idx}_CLIENTS")

            self._append_event(
                state,
                event_type="COORDINATED_LEDGERS_READY",
                authorization_id=str(authorization_id),
                contract_digest=str(auth["contract_digest"]),
                status_after="ACTIVE",
                storage_root_key=str(state["canonical_storage_root_key"]),
                release_phase_after=RELEASE_PHASE_PRE_RELEASE_LEDGERS_READY,
            )
            _atomic_write_json(self.registry_path, state)
            return dict(state)

    def begin_protected_release(
        self,
        *,
        authorization_id: str,
        client_id: str,
        campaign_ledger_dir: Path,
    ) -> Dict[str, Any]:
        """
        Enforces pre-release inventory completeness and transitions registry to RELEASING BEFORE
        any protected Gaussian noise draw or Layer B release commit is admitted.
        """
        if client_id not in SIMULATED_CLIENT_IDS:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Unauthorized client_id {client_id!r}.")
        with self._locked():
            if not self.registry_path.exists():
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Missing cohort registry before release admission.")
            state = _read_json_file_with_retry(self.registry_path)
            self._verify_integrity(state)
            auth = state["authorizations"].get(str(authorization_id))
            if auth is None or auth.get("status") != "ACTIVE":
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected release denied: authorization '{authorization_id}' is not ACTIVE.",
                )
            self._verify_ledger_inventory_locked(state, campaign_ledger_dir, require_all_initialized=True)
            if state["release_phase"] == RELEASE_PHASE_AUTHORIZED_PRE_RELEASE:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    "Protected release denied before coordinated 3-client ledger initialization.",
                )
            state["client_ledger_inventory"][client_id]["release_admitted_or_committed"] = True
            if state["release_phase"] != RELEASE_PHASE_RELEASING:
                self._append_event(
                    state,
                    event_type="RELEASE_ADMISSION_STARTED",
                    authorization_id=str(authorization_id),
                    contract_digest=str(auth["contract_digest"]),
                    status_after="ACTIVE",
                    storage_root_key=str(state["canonical_storage_root_key"]),
                    release_phase_after=RELEASE_PHASE_RELEASING,
                )
            _atomic_write_json(self.registry_path, state)
            return dict(state)

    def confirm_protected_release(
        self,
        *,
        authorization_id: str,
        client_id: str,
        total_disclosed_attempts: int,
        head_entry_sha256: str,
    ) -> None:
        if client_id not in SIMULATED_CLIENT_IDS:
            return
        with self._locked():
            if not self.registry_path.exists():
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Missing cohort registry on release confirmation.")
            state = _read_json_file_with_retry(self.registry_path)
            self._verify_integrity(state)
            auth = state["authorizations"].get(str(authorization_id))
            if auth is None or auth.get("status") != "ACTIVE":
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Release confirmation denied: authorization '{authorization_id}' is not ACTIVE.",
                )
            if str(state.get("release_phase")) != RELEASE_PHASE_RELEASING:
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Release confirmation denied under non-releasing phase {state.get('release_phase')!r}.",
                )
            c_inv = state["client_ledger_inventory"][client_id]
            prev_att = int(c_inv.get("last_known_disclosed_attempts", 0))
            prev_head = str(c_inv.get("last_known_head_entry_sha256", ""))
            new_att = int(total_disclosed_attempts)
            new_head = str(head_entry_sha256)
            if new_att < prev_att:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Client '{client_id}' attempts regressed.")
            if prev_att > 0 and new_att == prev_att and prev_head not in ("", "GENESIS") and new_head != prev_head:
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Client '{client_id}' confirmation head mismatch at attempt {new_att}.",
                )
            if (
                bool(c_inv.get("initialized"))
                and bool(c_inv.get("release_admitted_or_committed"))
                and new_att == prev_att
                and prev_head == new_head
            ):
                return
            c_inv["initialized"] = True
            c_inv["release_admitted_or_committed"] = True
            c_inv["last_known_disclosed_attempts"] = new_att
            c_inv["last_known_head_entry_sha256"] = new_head
            _atomic_write_json(self.registry_path, state)

    def verify_active_campaign_state(
        self,
        *,
        authorization_id: str,
        expected_contract_digest: str,
        expected_storage_root: Path,
        campaign_ledger_dir: Path,
        require_ledgers_ready: bool = True,
    ) -> Dict[str, Any]:
        with self._locked():
            if not self.registry_path.exists():
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Authoritative cohort registry is missing.")
            state = _read_json_file_with_retry(self.registry_path)
            self._verify_integrity(state)
            root_key = normalize_ntfs_path_key(expected_storage_root)
            if state["canonical_storage_root_key"] != root_key:
                raise DPLedgerError("ERR_DP_STORAGE_ALIAS_FORBIDDEN", "Storage root differs from registry binding.")
            auth = state["authorizations"].get(str(authorization_id))
            if auth is None or auth.get("contract_digest") != expected_contract_digest:
                raise DPLedgerError("ERR_DP_AUTHORIZATION_REPLAYED", "Authorization digest mismatch against registry.")
            if auth.get("status") != "ACTIVE":
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Authorization '{authorization_id}' status is {auth.get('status')!r}, expected 'ACTIVE'.",
                )
            self._verify_ledger_inventory_locked(
                state,
                campaign_ledger_dir,
                require_all_initialized=bool(require_ledgers_ready),
            )
            return dict(state)

    def record_outcome(
        self,
        *,
        authorization_id: str,
        final_status: str,
        newly_completed_run_indices: Sequence[int],
    ) -> Dict[str, Any]:
        with self._locked():
            if not self.registry_path.exists():
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Missing cohort registry during outcome commit.")
            state = _read_json_file_with_retry(self.registry_path)
            self._verify_integrity(state)
            auth = state["authorizations"].get(str(authorization_id))
            if auth is None:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Unknown authorization '{authorization_id}'.")
            auth["status"] = str(final_status)
            auth["updated_at_utc"] = _utc_now_iso()
            comp = sorted(set(int(x) for x in state.get("completed_run_indices", [])) | {int(x) for x in newly_completed_run_indices})
            state["completed_run_indices"] = comp
            self._append_event(
                state,
                event_type=f"CAMPAIGN_{final_status}",
                authorization_id=str(authorization_id),
                contract_digest=str(auth["contract_digest"]),
                status_after=str(final_status),
                storage_root_key=str(state["canonical_storage_root_key"]),
                release_phase_after=str(state["release_phase"]),
            )
            _atomic_write_json(self.registry_path, state)
            return dict(state)


def _compute_context_hmac_seal(ctx: "VerifiedProtectedExecutionContext") -> str:
    """
    Computes an in-process per-runtime HMAC-SHA256 integrity seal binding every field of
    `VerifiedProtectedExecutionContext` (preventing `dataclasses.replace`, `copy`, or
    in-place field mutation from reusing `_capability` across altered bindings).
    """
    try:
        pub = ctx.trusted_public_key
        if not isinstance(pub, Ed25519PublicKey):
            raise TypeError("trusted_public_key must be Ed25519PublicKey.")
        pub_raw_hex = pub.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()
        payload = {
            "authorization_record": dict(ctx.authorization_record),
            "authorization_id": str(ctx.authorization_id),
            "key_id": str(ctx.key_id),
            "contract_digest": str(ctx.contract_digest),
            "campaign_policy_sha256": str(ctx.campaign_policy_sha256),
            "protected_cohort_id": str(ctx.protected_cohort_id),
            "registry_cohort_id": str(ctx.registry_cohort_id),
            "ledger_cohort_id": str(ctx.ledger_cohort_id),
            "allowed_client_ids": list(ctx.allowed_client_ids),
            "profile": str(ctx.profile),
            "run_id_prefix": str(ctx.run_id_prefix),
            "allowed_run_indices": [int(i) for i in ctx.allowed_run_indices],
            "runs_schedule": [dict(r) for r in ctx.runs_schedule],
            "single_run_max_attempts": int(ctx.single_run_max_attempts),
            "max_total_attempts_campaign": int(ctx.max_total_attempts_campaign),
            "delta": float(ctx.delta),
            "campaign_epsilon_add_remove_cap": float(ctx.campaign_epsilon_add_remove_cap),
            "campaign_epsilon_replacement_cap": float(ctx.campaign_epsilon_replacement_cap),
            "model_name": str(ctx.model_name),
            "reference_model_sha256": str(ctx.reference_model_sha256),
            "c2_1_split_manifest_sha256": str(ctx.c2_1_split_manifest_sha256),
            "storage_root": normalize_ntfs_path_key(ctx.storage_root),
            "campaign_ledger_dir": normalize_ntfs_path_key(ctx.campaign_ledger_dir),
            "registry_dir": normalize_ntfs_path_key(ctx.registry_dir),
            "models_dir": normalize_ntfs_path_key(ctx.models_dir),
            "manifest_path": normalize_ntfs_path_key(ctx.manifest_path),
            "data_dir": normalize_ntfs_path_key(ctx.data_dir),
            "real_protected_mode": bool(ctx.real_protected_mode),
            "enforce_acl": bool(ctx.enforce_acl),
            "lock_timeout_sec": float(ctx.lock_timeout_sec),
            "trusted_public_key_raw_hex": pub_raw_hex,
        }
        canonical_bytes = _canonical_json(payload).encode("utf-8")
    except Exception as exc:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"VerifiedProtectedExecutionContext integrity seal computation failed: {exc}",
        ) from exc
    return hmac.new(_CONTEXT_HMAC_KEY, canonical_bytes, hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class VerifiedProtectedExecutionContext:
    """
    Capability-sealed, cryptographically verified protected-execution contract.
    Can ONLY be constructed inside `authorize_protected_execution(...)` after Ed25519
    signature verification, immutable artifact hash validation, and registry verification.
    """

    authorization_record: Dict[str, Any]
    authorization_id: str
    key_id: str
    contract_digest: str
    campaign_policy_sha256: str
    protected_cohort_id: str
    registry_cohort_id: str
    ledger_cohort_id: str
    allowed_client_ids: Tuple[str, ...]
    profile: str
    run_id_prefix: str
    allowed_run_indices: Tuple[int, ...]
    runs_schedule: Tuple[Dict[str, Any], ...]
    single_run_max_attempts: int
    max_total_attempts_campaign: int
    delta: float
    campaign_epsilon_add_remove_cap: float
    campaign_epsilon_replacement_cap: float
    model_name: str
    reference_model_sha256: str
    c2_1_split_manifest_sha256: str
    storage_root: Path
    campaign_ledger_dir: Path
    registry_dir: Path
    models_dir: Path
    manifest_path: Path
    data_dir: Path
    real_protected_mode: bool
    enforce_acl: bool
    lock_timeout_sec: float
    trusted_public_key: Ed25519PublicKey
    _capability: object
    _context_seal: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if self._capability is not _GOVERNANCE_CAPABILITY:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "VerifiedProtectedExecutionContext must be obtained via authorize_protected_execution().",
            )
        expected_seal = _compute_context_hmac_seal(self)
        if not isinstance(self._context_seal, str) or not self._context_seal or not hmac.compare_digest(
            self._context_seal, expected_seal
        ):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "VerifiedProtectedExecutionContext integrity seal invalid or mutated (dataclasses.replace forbidden).",
            )


def authorize_protected_execution(
    *,
    authorization_record: Optional[Mapping[str, Any]],
    profile: str,
    storage_root: Path | str,
    models_dir: Optional[Path | str] = None,
    manifest_path: Optional[Path | str] = None,
    data_dir: Optional[Path | str] = None,
    registry_dir: Optional[Path | str] = None,
    run_id_prefix: str = "pilot_b",
    single_run_max_attempts: int = 3,
    expected_schedule_runs: Optional[Sequence[Mapping[str, Any]]] = None,
    real_protected_mode: bool = True,
    activate_in_registry: bool = True,
    initialize_ledgers: bool = True,
    resume_from_checkpoint: bool = False,
    start_from_run_index: Optional[int] = None,
    lock_timeout_sec: float = 5.0,
    trusted_key_override: Optional[Tuple[str, Ed25519PublicKey]] = None,
    allow_test_key_override: bool = False,
    allow_synthetic_lineage_override: bool = False,
    ledger_cohort_id_override: Optional[str] = None,
    test_crash_after_n_clients: Optional[int] = None,
) -> VerifiedProtectedExecutionContext:
    """
    Centralized governance authorization boundary:
    1. Enforces fail-closed trusted key lookup (never allows test keys on real protected data/mode).
    2. Verifies Ed25519 receipt signature and all immutable contract/artifact/schedule bindings.
    3. Activates/resumes `CohortAuthorizationRegistry` and initializes all 3 zero-spend ledgers.
    4. Returns a capability-sealed `VerifiedProtectedExecutionContext`.
    """
    if data_dir is not None and is_protected_data_location(data_dir):
        real_protected_mode = True

    if real_protected_mode:
        if allow_test_key_override or trusted_key_override is not None or allow_synthetic_lineage_override:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Real protected execution permanently forbids synthetic/test key or lineage overrides.",
            )
        if registry_dir is not None or ledger_cohort_id_override is not None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Real protected execution requires canonical host registry directory and protected cohort ID.",
            )
        validated_root = validate_persistent_ntfs_storage_root(storage_root, allow_workspace_or_temp_for_dry_run=False)
        resolved_models_dir = Path(models_dir).resolve(strict=False) if models_dir is not None else C2_1_MODELS_DIR
        resolved_manifest_path = (
            Path(manifest_path).resolve(strict=False)
            if manifest_path is not None
            else C2_1_MANIFESTS_DIR / "c2_1_split_manifest.json"
        )
        resolved_data_dir = validate_authorized_training_data_dir(
            data_dir if data_dir is not None else (PROJECT_ROOT / "scratch" / "npa_phase_c2_1" / "results"),
            allow_synthetic_fixture=False,
        )
        eff_registry_dir = get_default_cohort_registry_dir()
        eff_ledger_cohort = PROTECTED_NPA_COHORT_ID
        eff_registry_cohort = PROTECTED_NPA_COHORT_ID
        eff_enforce_acl = True
    else:
        validated_root = validate_persistent_ntfs_storage_root(storage_root, allow_workspace_or_temp_for_dry_run=True)
        resolved_models_dir = Path(models_dir).resolve(strict=False) if models_dir is not None else C2_1_MODELS_DIR
        resolved_manifest_path = (
            Path(manifest_path).resolve(strict=False)
            if manifest_path is not None
            else C2_1_MANIFESTS_DIR / "c2_1_split_manifest.json"
        )
        resolved_data_dir = (
            validate_authorized_training_data_dir(data_dir, allow_synthetic_fixture=False)
            if data_dir is not None
            else (validated_root / "synthetic_unused_data_dir")
        )
        eff_registry_dir = Path(registry_dir) if registry_dir is not None else (validated_root / "registry")
        eff_ledger_cohort = str(ledger_cohort_id_override or SYNTHETIC_NPA_COHORT_ID)
        eff_registry_cohort = f"dryrun_{eff_ledger_cohort}"
        eff_enforce_acl = False

    if expected_schedule_runs is None:
        from npa_fl.simulation.pilot_b_harness import build_pilot_b_run_schedule

        sched_specs = build_pilot_b_run_schedule(
            profile,
            single_run_max_attempts=single_run_max_attempts,
            run_id_prefix=run_id_prefix,
            start_from_run_index=start_from_run_index,
        )
        expected_schedule_runs = [s.to_receipt_dict() for s in sched_specs]

    trusted_kid, trusted_pub = load_trusted_governance_public_key(
        trusted_key_override=trusted_key_override,
        allow_test_key_override=bool((not real_protected_mode) and allow_test_key_override),
    )

    verified_rec = verify_signed_authorization_receipt(
        authorization_record,
        expected_profile=profile,
        expected_run_id_prefix=run_id_prefix,
        expected_single_run_max_attempts=single_run_max_attempts,
        expected_schedule_runs=expected_schedule_runs,
        expected_storage_root=validated_root,
        expected_model_path=resolved_models_dir / "NPA_REF_LGBM_50.joblib",
        expected_manifest_path=resolved_manifest_path,
        trusted_key_id=trusted_kid,
        trusted_public_key=trusted_pub,
        allow_synthetic_lineage_override=bool((not real_protected_mode) and allow_synthetic_lineage_override),
    )
    validate_authorized_model_file(
        resolved_models_dir,
        "NPA_REF_LGBM_50",
        str(verified_rec["reference_model_sha256"]),
        allow_reparse_in_dry_run=not real_protected_mode,
    )

    campaign_ledger_dir = validated_root / "campaign_ledgers" / eff_ledger_cohort
    contract_digest = compute_receipt_contract_digest(verified_rec)
    reg = CohortAuthorizationRegistry(
        protected_cohort_id=eff_registry_cohort,
        ledger_cohort_id=eff_ledger_cohort,
        registry_dir=eff_registry_dir,
        lock_timeout_sec=float(lock_timeout_sec),
        enforce_acl=eff_enforce_acl,
    )
    if activate_in_registry:
        reg.activate_or_resume_authorization(
            verified_receipt=verified_rec,
            storage_root=validated_root,
            campaign_ledger_dir=campaign_ledger_dir,
            resume_from_checkpoint=bool(resume_from_checkpoint),
            start_from_run_index=start_from_run_index,
        )
        if initialize_ledgers:
            reg.initialize_coordinated_zero_spend_ledgers(
                authorization_id=str(verified_rec["authorization_id"]),
                key_id=str(verified_rec["key_id"]),
                campaign_ledger_dir=campaign_ledger_dir,
                test_crash_after_n_clients=test_crash_after_n_clients,
            )
    else:
        reg.verify_active_campaign_state(
            authorization_id=str(verified_rec["authorization_id"]),
            expected_contract_digest=contract_digest,
            expected_storage_root=validated_root,
            campaign_ledger_dir=campaign_ledger_dir,
            require_ledgers_ready=bool(initialize_ledgers),
        )

    ctx_kwargs: Dict[str, Any] = {
        "authorization_record": dict(verified_rec),
        "authorization_id": str(verified_rec["authorization_id"]),
        "key_id": str(verified_rec["key_id"]),
        "contract_digest": contract_digest,
        "campaign_policy_sha256": compute_protected_campaign_policy_sha256(),
        "protected_cohort_id": str(verified_rec["protected_cohort_id"]),
        "registry_cohort_id": eff_registry_cohort,
        "ledger_cohort_id": eff_ledger_cohort,
        "allowed_client_ids": tuple(str(c) for c in verified_rec["allowed_client_ids"]),
        "profile": str(verified_rec["profile"]),
        "run_id_prefix": str(verified_rec["run_id_prefix"]),
        "allowed_run_indices": tuple(int(i) for i in verified_rec["allowed_run_indices"]),
        "runs_schedule": tuple(dict(r) for r in verified_rec["runs"]),
        "single_run_max_attempts": int(verified_rec["single_run_max_attempts"]),
        "max_total_attempts_campaign": int(verified_rec["max_total_attempts_campaign"]),
        "delta": float(verified_rec["delta"]),
        "campaign_epsilon_add_remove_cap": float(verified_rec["campaign_epsilon_add_remove_cap"]),
        "campaign_epsilon_replacement_cap": float(verified_rec["campaign_epsilon_replacement_cap"]),
        "model_name": str(verified_rec["model_name"]),
        "reference_model_sha256": str(verified_rec["reference_model_sha256"]),
        "c2_1_split_manifest_sha256": str(verified_rec["c2_1_split_manifest_sha256"]),
        "storage_root": validated_root,
        "campaign_ledger_dir": campaign_ledger_dir,
        "registry_dir": eff_registry_dir,
        "models_dir": resolved_models_dir,
        "manifest_path": resolved_manifest_path,
        "data_dir": resolved_data_dir,
        "real_protected_mode": bool(real_protected_mode),
        "enforce_acl": eff_enforce_acl,
        "lock_timeout_sec": float(lock_timeout_sec),
        "trusted_public_key": trusted_pub,
        "_capability": _GOVERNANCE_CAPABILITY,
    }
    proto = object.__new__(VerifiedProtectedExecutionContext)
    for k, v in ctx_kwargs.items():
        object.__setattr__(proto, k, v)
    seal = _compute_context_hmac_seal(proto)
    return VerifiedProtectedExecutionContext(**ctx_kwargs, _context_seal=seal)


def verify_protected_execution_context(
    ctx: Any,
    *,
    expected_client_id: Optional[str] = None,
    expected_run_id: Optional[str] = None,
    expected_round_id: Optional[int] = None,
    expected_attempt_id: Optional[int] = None,
    expected_num_trees: Optional[int] = None,
    expected_model_name: Optional[str] = None,
    expected_dp_adjacency: Optional[str] = None,
    expected_target_epsilon: Optional[float] = None,
    expected_delta: Optional[float] = None,
    expected_campaign_ledger_dir: Optional[Path | str] = None,
    expected_data_path: Optional[Path | str] = None,
    expected_ledger_cohort_id: Optional[str] = None,
    require_ledgers_ready: bool = True,
    verify_registry: bool = True,
) -> VerifiedProtectedExecutionContext:
    """
    Fail-closed boundary validator invoked at every lower-level protected execution step.
    Rejects None, dicts (including fabricated `signature_verified=True`), non-capability or
    mutated/`dataclasses.replace` contexts, expired/invalid Ed25519 signatures, absent host
    keys on real data, canonical path/cohort deviations, or inactive/mismatched
    `CohortAuthorizationRegistry` states.
    """
    if not isinstance(ctx, VerifiedProtectedExecutionContext) or ctx._capability is not _GOVERNANCE_CAPABILITY:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            "Protected execution denied: missing capability-sealed VerifiedProtectedExecutionContext.",
        )
    expected_seal = _compute_context_hmac_seal(ctx)
    if not isinstance(ctx._context_seal, str) or not ctx._context_seal or not hmac.compare_digest(
        ctx._context_seal, expected_seal
    ):
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            "Protected execution denied: VerifiedProtectedExecutionContext integrity seal invalid or mutated.",
        )

    is_prot_disk = bool(expected_data_path is not None and is_protected_data_location(expected_data_path))
    if is_prot_disk and not ctx.real_protected_mode:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            "Synthetic/dry-run VerifiedProtectedExecutionContext cannot be used on protected disk paths.",
        )

    if ctx.real_protected_mode or is_prot_disk:
        kid, pub = load_trusted_governance_public_key(allow_test_key_override=False)
        allow_syn_lin = False
        try:
            host_pub_bytes = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
            ctx_pub_bytes = ctx.trusted_public_key.public_bytes(
                serialization.Encoding.Raw, serialization.PublicFormat.Raw
            )
        except Exception as exc:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Invalid context public key: {exc}") from exc
        if not hmac.compare_digest(host_pub_bytes, ctx_pub_bytes) or str(ctx.key_id).strip() != str(kid).strip():
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "VerifiedProtectedExecutionContext trusted key differs from host governance root key.",
            )
        if normalize_ntfs_path_key(ctx.registry_dir) != normalize_ntfs_path_key(get_default_cohort_registry_dir()):
            raise DPLedgerError(
                "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
                f"Real protected mode requires canonical host registry directory, got '{ctx.registry_dir}'.",
            )
        if ctx.registry_cohort_id != PROTECTED_NPA_COHORT_ID or ctx.ledger_cohort_id != PROTECTED_NPA_COHORT_ID:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Real protected mode requires canonical protected registry and ledger cohort IDs.",
            )
        if ctx.enforce_acl is not True:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Real protected mode requires enforce_acl=True.")
    else:
        kid, pub = ctx.key_id, ctx.trusted_public_key
        allow_syn_lin = True
        if ctx.registry_cohort_id != f"dryrun_{ctx.ledger_cohort_id}":
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Dry-run context registry_cohort_id {ctx.registry_cohort_id!r} invalid for ledger cohort {ctx.ledger_cohort_id!r}.",
            )
        if (
            is_protected_data_location(ctx.data_dir)
            or is_protected_data_location(ctx.storage_root)
            or is_protected_data_location(ctx.campaign_ledger_dir)
            or normalize_ntfs_path_key(ctx.storage_root)
            == normalize_ntfs_path_key(get_default_governance_base_dir().parent / "c2_4b2_protected")
        ):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Dry-run context cannot reference protected disk paths or canonical protected storage root.",
            )

    verify_signed_authorization_receipt(
        ctx.authorization_record,
        expected_profile=ctx.profile,
        expected_run_id_prefix=ctx.run_id_prefix,
        expected_single_run_max_attempts=ctx.single_run_max_attempts,
        expected_schedule_runs=list(ctx.runs_schedule),
        expected_storage_root=ctx.storage_root,
        expected_model_path=ctx.models_dir / f"{ctx.model_name}.joblib",
        expected_manifest_path=ctx.manifest_path,
        trusted_key_id=kid,
        trusted_public_key=pub,
        allow_synthetic_lineage_override=allow_syn_lin,
    )

    rec = ctx.authorization_record
    if str(ctx.authorization_id).strip() != str(rec.get("authorization_id", "")).strip():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context authorization_id mismatches signed receipt.")
    if str(ctx.key_id).strip() != str(rec.get("key_id", "")).strip():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context key_id mismatches signed receipt.")
    if str(ctx.contract_digest) != compute_receipt_contract_digest(rec):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context contract_digest mismatches signed receipt.")
    if str(ctx.campaign_policy_sha256) != compute_protected_campaign_policy_sha256():
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context campaign_policy_sha256 mismatches frozen policy.")
    if str(ctx.protected_cohort_id) != PROTECTED_NPA_COHORT_ID:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context protected_cohort_id mismatches canonical protected cohort.")
    if tuple(ctx.allowed_client_ids) != SIMULATED_CLIENT_IDS or tuple(str(c) for c in rec["allowed_client_ids"]) != SIMULATED_CLIENT_IDS:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context allowed_client_ids mismatches signed receipt.")
    if tuple(int(i) for i in ctx.allowed_run_indices) != tuple(int(i) for i in rec["allowed_run_indices"]):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context allowed_run_indices mismatches signed receipt.")
    if int(ctx.max_total_attempts_campaign) != int(rec["max_total_attempts_campaign"]):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context max_total_attempts_campaign mismatches signed receipt.")
    if (
        not math.isclose(float(ctx.delta), PROTECTED_PILOT_B_DELTA, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(float(ctx.campaign_epsilon_add_remove_cap), PROTECTED_PILOT_B_ADD_REMOVE_CAP, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(float(ctx.campaign_epsilon_replacement_cap), PROTECTED_PILOT_B_REPLACEMENT_CAP, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context delta/caps deviate from frozen Pilot-B contract.")
    if (
        str(ctx.model_name) != "NPA_REF_LGBM_50"
        or str(ctx.reference_model_sha256).lower() != str(rec["reference_model_sha256"]).strip().lower()
        or str(ctx.c2_1_split_manifest_sha256).lower() != str(rec["c2_1_split_manifest_sha256"]).strip().lower()
    ):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Context model/manifest digests mismatch signed receipt.")
    expected_canonical_ledger_dir = ctx.storage_root / "campaign_ledgers" / ctx.ledger_cohort_id
    if normalize_ntfs_path_key(ctx.campaign_ledger_dir) != normalize_ntfs_path_key(expected_canonical_ledger_dir):
        raise DPLedgerError(
            "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
            f"Context campaign_ledger_dir '{ctx.campaign_ledger_dir}' deviates from '{expected_canonical_ledger_dir}'.",
        )
    if expected_ledger_cohort_id is not None and str(ctx.ledger_cohort_id) != str(expected_ledger_cohort_id):
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Context ledger_cohort_id {ctx.ledger_cohort_id!r} mismatches requested cohort {expected_ledger_cohort_id!r}.",
        )

    if expected_model_name is not None and str(expected_model_name) != "NPA_REF_LGBM_50":
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Protected mode forbids model {expected_model_name!r}.")
    if expected_num_trees is not None and int(expected_num_trees) != 50:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Protected mode forbids num_trees={expected_num_trees}.")
    if expected_client_id is not None and str(expected_client_id) not in ctx.allowed_client_ids:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH", f"Client {expected_client_id!r} not in authorized set {ctx.allowed_client_ids}."
        )
    if expected_delta is not None and not math.isclose(float(expected_delta), PROTECTED_PILOT_B_DELTA, rel_tol=0.0, abs_tol=1e-12):
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Protected delta mismatch: {expected_delta!r}.")
    if expected_campaign_ledger_dir is not None:
        if normalize_ntfs_path_key(Path(expected_campaign_ledger_dir)) != normalize_ntfs_path_key(ctx.campaign_ledger_dir):
            raise DPLedgerError(
                "ERR_DP_STORAGE_ALIAS_FORBIDDEN",
                f"Campaign ledger dir '{expected_campaign_ledger_dir}' does not match authorized '{ctx.campaign_ledger_dir}'.",
            )

    matched_run: Optional[Dict[str, Any]] = None
    if expected_run_id is not None:
        for rspec in ctx.runs_schedule:
            if str(rspec.get("run_id")) == str(expected_run_id):
                matched_run = rspec
                break
        if matched_run is None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Run '{expected_run_id}' is not authorized by receipt '{ctx.authorization_id}'.",
            )
        if expected_round_id is not None and not (1 <= int(expected_round_id) <= int(matched_run["num_rounds"])):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Round {expected_round_id} outside authorized range 1..{matched_run['num_rounds']}.",
            )
        if expected_attempt_id is not None and not (1 <= int(expected_attempt_id) <= int(matched_run["max_authorized_attempts"])):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Attempt {expected_attempt_id} outside authorized horizon 1..{matched_run['max_authorized_attempts']}.",
            )
        if expected_dp_adjacency is not None:
            norm_exp = normalize_dp_privacy_adjacency(expected_dp_adjacency)
            norm_run = normalize_dp_privacy_adjacency(str(matched_run["privacy_adjacency"]))
            if norm_exp != norm_run:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Adjacency {expected_dp_adjacency!r} does not match authorized {matched_run['privacy_adjacency']!r}.",
                )
        if expected_target_epsilon is not None and not math.isclose(
            float(expected_target_epsilon), float(matched_run["target_epsilon"]), rel_tol=0.0, abs_tol=1e-12
        ):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Target epsilon {expected_target_epsilon} does not match authorized {matched_run['target_epsilon']}.",
            )

    if verify_registry:
        reg = CohortAuthorizationRegistry(
            protected_cohort_id=ctx.registry_cohort_id,
            ledger_cohort_id=ctx.ledger_cohort_id,
            registry_dir=ctx.registry_dir,
            lock_timeout_sec=ctx.lock_timeout_sec,
            enforce_acl=ctx.enforce_acl,
        )
        reg.verify_active_campaign_state(
            authorization_id=ctx.authorization_id,
            expected_contract_digest=ctx.contract_digest,
            expected_storage_root=ctx.storage_root,
            campaign_ledger_dir=ctx.campaign_ledger_dir,
            require_ledgers_ready=require_ledgers_ready,
        )
    return ctx
