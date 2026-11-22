from __future__ import annotations

"""
NPA Phase C2.4B Durable Two-Tier Client Privacy Release Ledger.

Implements the frozen C2.4A-R2 / C2.4B-0 dual-ledger contract:
- Layer B (Cohort / Campaign Ledger, survives across independent runs):
    <campaign_ledger_dir>/cohort_<protected_cohort_id>_client_<k>_dp_ledger.json
- Layer A (Run-Local Replay & Progress Ledger):
    <run_ledger_dir>/client_<k>_run_ledger.json

Guarantees:
1. Strict OS lock order: Campaign Lock (Layer B) -> Run Lock (Layer A), released in
   reverse order via msvcrt.locking (Windows) or fcntl.flock (POSIX) with bounded timeouts.
2. Atomic write-ahead commits via sibling temp file + flush + os.fsync + os.replace
   (+ POSIX directory fsync).
3. Fail-closed pre-flight budget authorization against BOTH Layer A run caps and Layer B
   campaign caps (when campaign_mode='capped_campaign').
4. Phase 1 commits Layer B with status='COMMITTED_DISCLOSURE' and run_sync_state='PENDING_RUN_SYNC'
   prior to returning/disclosing any noisy statistics; Phase 2 updates Layer A and marks
   Layer B run_sync_state='SYNCED'.
5. Crash recovery heals any PENDING_RUN_SYNC entries on startup or matching release_tx_id,
   preserving exact cached noisy payloads so crash-before-reply never double-draws noise
   or double-charges Layer B. Duplicate replays after SYNCED (or mismatched tokens) fail
   closed with ERR_DP_REPLAY_BLOCKED.
6. Cryptographic SHA-256 hash chaining on both journals; tampering/truncation raises
   ERR_DP_LEDGER_CORRUPTED. Dataset fingerprint changes within a cohort fail closed with
   ERR_DP_CONTRACT_MISMATCH unless allow_cohort_lineage_continuation=True.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - POSIX path
    import fcntl

from npa_fl.common.config import (
    DEFAULT_DP_DELTA,
    PROTECTED_NPA_COHORT_ID,
    SYNTHETIC_NPA_COHORT_ID,
    atomic_replace_with_retry,
    ensure_dir_with_retry,
    is_protected_data_location,
    normalize_dp_mechanism,
    normalize_dp_privacy_adjacency,
)
from npa_fl.common.dp_accountant import DENSE_RDP_ORDERS, rdp_to_dp

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VALID_CAMPAIGN_MODES = ("capped_campaign", "research_benchmark_cumulative")
PROTECTED_PILOT_B_ADD_REMOVE_CAP: float = 5.25
PROTECTED_PILOT_B_REPLACEMENT_CAP: float = 11.30
PROTECTED_PILOT_B_DELTA: float = 1e-5


class DPLedgerError(RuntimeError):
    """Fail-closed DP ledger exception carrying a static sanitized ERR_DP_* code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        super().__init__(f"{self.code}: {message}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_protected_campaign_policy_sha256() -> str:
    """Canonical SHA-256 digest of the frozen Pilot-B protected campaign cap policy."""
    return _sha256_text(
        _canonical_json(
            {
                "protected_cohort_id": PROTECTED_NPA_COHORT_ID,
                "campaign_mode": "capped_campaign",
                "campaign_epsilon_add_remove_cap": float(PROTECTED_PILOT_B_ADD_REMOVE_CAP),
                "campaign_epsilon_replacement_cap": float(PROTECTED_PILOT_B_REPLACEMENT_CAP),
                "delta": float(PROTECTED_PILOT_B_DELTA),
            }
        )
    )


def _is_protected_amendment_target(
    *,
    protected_cohort_id: str,
    campaign_ledger_dir: Path,
    run_ledger_dir: Path,
    b_state: Optional[Dict[str, Any]] = None,
) -> bool:
    cid = str(protected_cohort_id).strip()
    if cid == PROTECTED_NPA_COHORT_ID:
        return True
    low = cid.lower()
    if "private_pool" in low or "safari_npa_c2" in low:
        return True
    if is_protected_data_location(campaign_ledger_dir) or is_protected_data_location(run_ledger_dir):
        return True
    if b_state is not None:
        if str(b_state.get("protected_cohort_id", "")) == PROTECTED_NPA_COHORT_ID:
            return True
        if str(b_state.get("campaign_policy_sha256", "")) == compute_protected_campaign_policy_sha256():
            return True
    return False


def build_initial_zero_spend_layer_b_state(
    *,
    protected_cohort_id: str,
    client_id: str,
    authorization_id: str,
    authorization_key_id: str,
    delta: float = PROTECTED_PILOT_B_DELTA,
    campaign_epsilon_add_remove_cap: Optional[float] = PROTECTED_PILOT_B_ADD_REMOVE_CAP,
    campaign_epsilon_replacement_cap: Optional[float] = PROTECTED_PILOT_B_REPLACEMENT_CAP,
    campaign_mode: str = "capped_campaign",
) -> Dict[str, Any]:
    """Builds canonical zero-spend Layer B cohort ledger schema for coordinated pre-release initialization."""
    now = _utc_now_iso()
    policy_sha = (
        compute_protected_campaign_policy_sha256()
        if protected_cohort_id == PROTECTED_NPA_COHORT_ID
        else _sha256_text(
            _canonical_json(
                {
                    "protected_cohort_id": protected_cohort_id,
                    "campaign_mode": campaign_mode,
                    "cap_add": campaign_epsilon_add_remove_cap,
                    "cap_rep": campaign_epsilon_replacement_cap,
                    "delta": float(delta),
                }
            )
        )
    )
    return {
        "schema_version": "npa-dp-cohort-ledger-v1",
        "protected_cohort_id": str(protected_cohort_id),
        "client_id": str(client_id),
        "initial_dataset_fingerprint": "PRE_RELEASE_UNBOUND",
        "current_dataset_fingerprint": "PRE_RELEASE_UNBOUND",
        "dataset_lineage": [
            {
                "seq": 1,
                "dataset_fingerprint": "PRE_RELEASE_UNBOUND",
                "recorded_at": now,
                "reason": "coordinated_zero_spend_pre_release_init",
                "allow_continuation": False,
            }
        ],
        "campaign_mode": str(campaign_mode),
        "campaign_epsilon_add_remove_cap": campaign_epsilon_add_remove_cap,
        "campaign_epsilon_replacement_cap": campaign_epsilon_replacement_cap,
        "initial_campaign_mode": str(campaign_mode),
        "initial_campaign_epsilon_add_remove_cap": campaign_epsilon_add_remove_cap,
        "initial_campaign_epsilon_replacement_cap": campaign_epsilon_replacement_cap,
        "campaign_policy_sha256": policy_sha,
        "authorization_id": str(authorization_id),
        "authorization_key_id": str(authorization_key_id),
        "budget_amendments": [],
        "head_budget_amendment_sha256": "GENESIS",
        "delta": float(delta),
        "total_disclosed_attempts": 0,
        "cum_s_add_remove": 0.0,
        "cum_s_intra_replacement": 0.0,
        "cum_epsilon_add_remove": 0.0,
        "cum_epsilon_intra_replacement": 0.0,
        "head_entry_sha256": "GENESIS",
        "release_journal": [],
    }


_ACTIVE_RELEASE_TX = threading.local()
_ACTIVE_RELEASE_TOKEN = object()


def assert_active_protected_release_tx(
    *,
    protected_cohort_id: Optional[str],
    client_id: str,
    round_id: int,
    attempt_id: int,
    protected_execution_context: Any,
) -> None:
    """
    Verifies that protected DP statistics computation is executing strictly inside an active
    `NPAClientPrivacyLedger.execute_durable_release()` Layer B commit window bound to the
    exact verified `VerifiedProtectedExecutionContext`.
    """
    stack: List[Dict[str, Any]] = getattr(_ACTIVE_RELEASE_TX, "stack", [])
    if not stack:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            "Protected DP statistics computation refused outside an active Layer B execute_durable_release() transaction.",
        )
    top = stack[-1]
    if top.get("seal") is not _ACTIVE_RELEASE_TOKEN:
        raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Invalid active protected release transaction seal.")
    if (
        str(top.get("protected_cohort_id")) != str(protected_cohort_id)
        or str(top.get("client_id")) != str(client_id)
        or int(top.get("round_id", -1)) != int(round_id)
        or int(top.get("attempt_id", -1)) != int(attempt_id)
        or top.get("context") is not protected_execution_context
    ):
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            "Active protected release transaction binding mismatch (cohort/client/round/attempt/context).",
        )


def compute_payload_sha256(grad_sums: np.ndarray, hess_sums: np.ndarray) -> str:
    g = np.ascontiguousarray(np.asarray(grad_sums, dtype=np.float64))
    h = np.ascontiguousarray(np.asarray(hess_sums, dtype=np.float64))
    h_obj = hashlib.sha256()
    h_obj.update(str(g.shape).encode("ascii"))
    h_obj.update(g.tobytes())
    h_obj.update(str(h.shape).encode("ascii"))
    h_obj.update(h.tobytes())
    return h_obj.hexdigest()


def _validate_safe_component(value: str, field_name: str) -> str:
    val = str(value).strip()
    if not val or not _SAFE_TOKEN_RE.match(val):
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"Invalid {field_name} component {value!r}; must match {_SAFE_TOKEN_RE.pattern}.",
        )
    return val


def _fsync_parent_dir(path: Path) -> None:
    if os.name == "nt":
        return
    try:  # pragma: no cover - POSIX only
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> None:
    ensure_dir_with_retry(target.parent)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}")
    raw = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True)
    raw_bytes = raw.encode("utf-8")
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
            f.flush()
            os.fsync(f.fileno())
        atomic_replace_with_retry(tmp_path, target, expected_sha256=expected_sha)
        _fsync_parent_dir(target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _read_json_strict(path: Path, expected_schema: str) -> Dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise DPLedgerError(
            "ERR_DP_LEDGER_CORRUPTED",
            f"Failed to parse ledger file '{path.name}': {exc}",
        ) from exc
    if not isinstance(data, dict) or data.get("schema_version") != expected_schema:
        raise DPLedgerError(
            "ERR_DP_LEDGER_CORRUPTED",
            f"Ledger '{path.name}' schema mismatch: expected {expected_schema!r}.",
        )
    return data


def _layer_b_entry_hash_body(entry: Dict[str, Any]) -> Dict[str, Any]:
    body = {
        "seq_no": int(entry["seq_no"]),
        "release_tx_id": str(entry["release_tx_id"]),
        "run_id": str(entry["run_id"]),
        "round_id": int(entry["round_id"]),
        "attempt_id": int(entry["attempt_id"]),
        "attempt_token": str(entry["attempt_token"]),
        "dataset_fingerprint": str(entry["dataset_fingerprint"]),
        "num_trees": int(entry["num_trees"]),
        "total_leaves": int(entry["total_leaves"]),
        "privacy_adjacency": str(entry["privacy_adjacency"]),
        "rng_mode": str(entry["rng_mode"]),
        "sigma_grad": float(entry["sigma_grad"]),
        "sigma_hess": float(entry["sigma_hess"]),
        "rho_add_remove": float(entry["rho_add_remove"]),
        "rho_intra_replacement": float(entry["rho_intra_replacement"]),
        "cum_s_add_remove_after": float(entry["cum_s_add_remove_after"]),
        "cum_s_intra_replacement_after": float(entry["cum_s_intra_replacement_after"]),
        "status": str(entry["status"]),
        "payload_sha256": str(entry["payload_sha256"]),
        "committed_at": str(entry["committed_at"]),
        "prev_entry_sha256": str(entry["prev_entry_sha256"]),
    }
    if "request_digest" in entry:
        body["request_digest"] = str(entry["request_digest"])
    return body


def _layer_a_entry_hash_body(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "seq_no": int(entry["seq_no"]),
        "release_tx_id": str(entry["release_tx_id"]),
        "round_id": int(entry["round_id"]),
        "attempt_id": int(entry["attempt_id"]),
        "attempt_token": str(entry["attempt_token"]),
        "rho_add_remove": float(entry["rho_add_remove"]),
        "rho_intra_replacement": float(entry["rho_intra_replacement"]),
        "run_s_add_remove_after": float(entry["run_s_add_remove_after"]),
        "run_s_intra_replacement_after": float(entry["run_s_intra_replacement_after"]),
        "payload_sha256": str(entry["payload_sha256"]),
        "recorded_at": str(entry["recorded_at"]),
        "prev_entry_sha256": str(entry["prev_entry_sha256"]),
    }


@contextmanager
def _acquire_os_lock(lock_path: Path, timeout_sec: float) -> Iterator[None]:
    ensure_dir_with_retry(lock_path.parent)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    try:
        # Ensure at least 1 byte exists for Windows byte-range locking.
        if os.fstat(fd).st_size == 0:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b"\0")

        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while True:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover - POSIX path
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise DPLedgerError(
                        "ERR_DP_LOCK_TIMEOUT",
                        f"Timed out acquiring DP ledger lock '{lock_path.name}' after {timeout_sec}s: {exc}",
                    ) from exc
                time.sleep(0.01)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:  # pragma: no cover - POSIX path
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def build_release_tx_id(
    protected_cohort_id: str,
    client_id: str,
    run_id: str,
    round_id: int,
    attempt_id: int,
    attempt_token: str,
) -> str:
    raw = f"{protected_cohort_id}|{client_id}|{run_id}|{int(round_id)}|{int(attempt_id)}|{attempt_token}"
    return _sha256_text(raw)[:32]


def _validate_positive_cap(cap: Any, name: str) -> Optional[float]:
    if cap is None:
        return None
    if isinstance(cap, bool) or not isinstance(cap, (int, float, np.number)):
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"{name} must be a finite positive float when provided, got {cap!r}.",
        )
    fval = float(cap)
    if not math.isfinite(fval) or fval <= 0.0:
        raise DPLedgerError(
            "ERR_DP_CONTRACT_MISMATCH",
            f"{name} must be finite and > 0, got {cap!r}.",
        )
    return fval


def _normalize_contract_dict(contract: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(contract)
    if "mechanism" in out and out["mechanism"] is not None:
        try:
            out["mechanism"] = normalize_dp_mechanism(out["mechanism"])
        except ValueError as exc:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", str(exc)) from exc
    if "privacy_adjacency" in out and out["privacy_adjacency"] is not None:
        try:
            out["privacy_adjacency"] = normalize_dp_privacy_adjacency(out["privacy_adjacency"])
        except ValueError as exc:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", str(exc)) from exc
    return out


def build_contract_hash(contract: Dict[str, Any]) -> str:
    return _sha256_text(_canonical_json(_normalize_contract_dict(contract)))


def _caps_equal(a: Optional[float], b: Optional[float]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-15))


def _layer_b_budget_amendment_hash_body(
    entry: Dict[str, Any],
    *,
    protected_cohort_id: str,
    client_id: str,
) -> Dict[str, Any]:
    return {
        "protected_cohort_id": str(protected_cohort_id),
        "client_id": str(client_id),
        "amendment_seq_no": int(entry["amendment_seq_no"]),
        "amendment_id": str(entry["amendment_id"]),
        "amended_at_utc": str(entry["amended_at_utc"]),
        "authorized_by": str(entry["authorized_by"]),
        "reason": str(entry["reason"]),
        "authorization_ref": str(entry.get("authorization_ref", "")),
        "prev_campaign_mode": str(entry["prev_campaign_mode"]),
        "new_campaign_mode": str(entry["new_campaign_mode"]),
        "prev_epsilon_add_remove_cap": (
            None if entry.get("prev_epsilon_add_remove_cap") is None else float(entry["prev_epsilon_add_remove_cap"])
        ),
        "new_epsilon_add_remove_cap": (
            None if entry.get("new_epsilon_add_remove_cap") is None else float(entry["new_epsilon_add_remove_cap"])
        ),
        "prev_epsilon_replacement_cap": (
            None if entry.get("prev_epsilon_replacement_cap") is None else float(entry["prev_epsilon_replacement_cap"])
        ),
        "new_epsilon_replacement_cap": (
            None if entry.get("new_epsilon_replacement_cap") is None else float(entry["new_epsilon_replacement_cap"])
        ),
        "cum_s_add_remove_at_amendment": float(entry["cum_s_add_remove_at_amendment"]),
        "cum_s_intra_replacement_at_amendment": float(entry["cum_s_intra_replacement_at_amendment"]),
        "cum_epsilon_add_remove_at_amendment": float(entry["cum_epsilon_add_remove_at_amendment"]),
        "cum_epsilon_intra_replacement_at_amendment": float(entry["cum_epsilon_intra_replacement_at_amendment"]),
        "total_disclosed_attempts_at_amendment": int(entry["total_disclosed_attempts_at_amendment"]),
        "prev_amendment_sha256": str(entry["prev_amendment_sha256"]),
    }


@dataclass
class NPAClientPrivacyLedger:
    """
    Durable two-tier client privacy release manager with OS file locking, hash-chained
    journals, write-ahead PENDING_RUN_SYNC recovery, and cached payload idempotency.
    """

    client_id: str
    protected_cohort_id: str
    run_id: str
    dataset_fingerprint: str
    campaign_ledger_dir: Path
    run_ledger_dir: Path
    contract: Dict[str, Any]
    delta: float = DEFAULT_DP_DELTA
    campaign_mode: str = "capped_campaign"
    campaign_epsilon_add_remove_cap: Optional[float] = None
    campaign_epsilon_replacement_cap: Optional[float] = None
    allow_cohort_lineage_continuation: bool = False
    lock_timeout_sec: float = 5.0
    enforce_campaign_cap_immutability: Optional[bool] = None
    authenticated_policy_attestation: Optional[Dict[str, Any]] = None
    require_authenticated_policy: Optional[bool] = None
    protected_execution_context: Optional[Any] = None

    def _is_protected_ledger_context(self) -> bool:
        return bool(
            self.protected_cohort_id == PROTECTED_NPA_COHORT_ID
            or is_protected_data_location(self.campaign_ledger_dir)
            or is_protected_data_location(self.run_ledger_dir)
        )

    def _verify_protected_governance_context(
        self,
        *,
        round_id: Optional[int] = None,
        attempt_id: Optional[int] = None,
        num_trees: Optional[int] = None,
        require_ledgers_ready: bool = False,
    ) -> Optional[Any]:
        if self.authenticated_policy_attestation is not None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Unsigned authenticated_policy_attestation dicts are forbidden; pass VerifiedProtectedExecutionContext.",
            )
        needs_auth = bool(self.require_authenticated_policy) or self._is_protected_ledger_context() or (
            self.protected_execution_context is not None
        )
        if not needs_auth:
            return None
        from npa_fl.common.governance import verify_protected_execution_context

        return verify_protected_execution_context(
            self.protected_execution_context,
            expected_client_id=self.client_id,
            expected_run_id=self.run_id,
            expected_round_id=round_id,
            expected_attempt_id=attempt_id,
            expected_num_trees=num_trees,
            expected_dp_adjacency=self.contract.get("privacy_adjacency"),
            expected_target_epsilon=self.contract.get("target_epsilon"),
            expected_delta=self.delta,
            expected_campaign_ledger_dir=self.campaign_ledger_dir,
            expected_ledger_cohort_id=self.protected_cohort_id,
            require_ledgers_ready=require_ledgers_ready,
            verify_registry=True,
        )

    def __post_init__(self) -> None:
        self.client_id = _validate_safe_component(self.client_id, "client_id")
        self.protected_cohort_id = _validate_safe_component(self.protected_cohort_id, "protected_cohort_id")
        self.run_id = _validate_safe_component(self.run_id, "run_id")
        self.dataset_fingerprint = str(self.dataset_fingerprint).strip()
        if not self.dataset_fingerprint:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "dataset_fingerprint must be non-empty.")
        if self.campaign_mode not in _VALID_CAMPAIGN_MODES:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Unsupported campaign_mode {self.campaign_mode!r}; expected one of {_VALID_CAMPAIGN_MODES}.",
            )
        self.campaign_ledger_dir = Path(self.campaign_ledger_dir)
        self.run_ledger_dir = Path(self.run_ledger_dir)
        self.contract = _normalize_contract_dict(self.contract)
        self.contract_hash = build_contract_hash(self.contract)

        self.campaign_epsilon_add_remove_cap = _validate_positive_cap(
            self.campaign_epsilon_add_remove_cap, "campaign_epsilon_add_remove_cap"
        )
        self.campaign_epsilon_replacement_cap = _validate_positive_cap(
            self.campaign_epsilon_replacement_cap, "campaign_epsilon_replacement_cap"
        )
        if self.authenticated_policy_attestation is not None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Unsigned authenticated_policy_attestation dicts are forbidden; pass VerifiedProtectedExecutionContext.",
            )
        if self._is_protected_ledger_context() and self.protected_cohort_id != PROTECTED_NPA_COHORT_ID:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                f"Protected ledger directory cannot run under cohort_id={self.protected_cohort_id!r}.",
            )
        if self.protected_cohort_id == PROTECTED_NPA_COHORT_ID and self.campaign_mode != "capped_campaign":
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Protected cohort requires explicit campaign_mode='capped_campaign' budget authorization.",
            )
        if self.protected_cohort_id == PROTECTED_NPA_COHORT_ID and (
            self.campaign_epsilon_add_remove_cap is None or self.campaign_epsilon_replacement_cap is None
        ):
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Protected cohort requires BOTH campaign_epsilon_add_remove_cap and campaign_epsilon_replacement_cap.",
            )
        if self.protected_cohort_id == PROTECTED_NPA_COHORT_ID:
            if not _caps_equal(self.campaign_epsilon_add_remove_cap, PROTECTED_PILOT_B_ADD_REMOVE_CAP):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected cohort add_remove cap must equal frozen Pilot-B cap "
                    f"{PROTECTED_PILOT_B_ADD_REMOVE_CAP}, got {self.campaign_epsilon_add_remove_cap!r}.",
                )
            if not _caps_equal(self.campaign_epsilon_replacement_cap, PROTECTED_PILOT_B_REPLACEMENT_CAP):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected cohort replacement cap must equal frozen Pilot-B cap "
                    f"{PROTECTED_PILOT_B_REPLACEMENT_CAP}, got {self.campaign_epsilon_replacement_cap!r}.",
                )
            if not math.isclose(float(self.delta), PROTECTED_PILOT_B_DELTA, rel_tol=0.0, abs_tol=1e-12):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Protected cohort delta must equal frozen {PROTECTED_PILOT_B_DELTA}, got {self.delta!r}.",
                )
            if self.require_authenticated_policy is False:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    "require_authenticated_policy=False is forbidden for protected cohort safari_npa_c2_private_pool_v1.",
                )
            self.require_authenticated_policy = True
        else:
            self.require_authenticated_policy = bool(self.require_authenticated_policy)

        if self.require_authenticated_policy or self._is_protected_ledger_context() or (
            self.protected_execution_context is not None
        ):
            self._verify_protected_governance_context(require_ledgers_ready=False)
        if self.enforce_campaign_cap_immutability is None:
            self.enforce_campaign_cap_immutability = self.protected_cohort_id != SYNTHETIC_NPA_COHORT_ID
        else:
            self.enforce_campaign_cap_immutability = bool(self.enforce_campaign_cap_immutability)
        active_adj = str(self.contract.get("privacy_adjacency", "add_remove"))
        if self.campaign_mode == "capped_campaign":
            if active_adj == "add_remove" and self.campaign_epsilon_add_remove_cap is None:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    "campaign_mode='capped_campaign' with add_remove requires non-null positive campaign_epsilon_add_remove_cap.",
                )
            if active_adj == "replacement" and self.campaign_epsilon_replacement_cap is None:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    "campaign_mode='capped_campaign' with replacement requires non-null positive campaign_epsilon_replacement_cap.",
                )
        if not math.isfinite(float(self.delta)) or not (0.0 < float(self.delta) < 1.0):
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", f"Invalid delta {self.delta!r}.")

        # Authoritative Layer B path keyed strictly by (protected_cohort_id, client_id)
        self.layer_b_path = self.campaign_ledger_dir / (
            f"cohort_{self.protected_cohort_id}_{self.client_id}_dp_ledger.json"
        )
        self.layer_b_lock_path = self.campaign_ledger_dir / (
            f".cohort_{self.protected_cohort_id}_{self.client_id}_dp_ledger.lock"
        )
        # Authoritative Layer A path keyed by (run_ledger_dir, client_id)
        self.layer_a_path = self.run_ledger_dir / f"{self.client_id}_run_ledger.json"
        self.layer_a_lock_path = self.run_ledger_dir / f".{self.client_id}_run_ledger.lock"
        self.tx_cache_dir = (
            self.campaign_ledger_dir / ".tx_cache" / f"{self.protected_cohort_id}_{self.client_id}"
        )
        self.tx_quarantine_dir = (
            self.campaign_ledger_dir / ".tx_cache_quarantine" / f"{self.protected_cohort_id}_{self.client_id}"
        )

    @contextmanager
    def _locked_both(self) -> Iterator[None]:
        """Strict Campaign Lock (Layer B) -> Run Lock (Layer A) order."""
        with _acquire_os_lock(self.layer_b_lock_path, self.lock_timeout_sec):
            with _acquire_os_lock(self.layer_a_lock_path, self.lock_timeout_sec):
                yield

    def _new_layer_b_state(self) -> Dict[str, Any]:
        now = _utc_now_iso()
        policy_sha = (
            compute_protected_campaign_policy_sha256()
            if self.protected_cohort_id == PROTECTED_NPA_COHORT_ID
            else _sha256_text(
                _canonical_json(
                    {
                        "protected_cohort_id": self.protected_cohort_id,
                        "campaign_mode": self.campaign_mode,
                        "cap_add": self.campaign_epsilon_add_remove_cap,
                        "cap_rep": self.campaign_epsilon_replacement_cap,
                        "delta": float(self.delta),
                    }
                )
            )
        )
        att_ctx = self.protected_execution_context
        return {
            "schema_version": "npa-dp-cohort-ledger-v1",
            "protected_cohort_id": self.protected_cohort_id,
            "client_id": self.client_id,
            "initial_dataset_fingerprint": self.dataset_fingerprint,
            "current_dataset_fingerprint": self.dataset_fingerprint,
            "dataset_lineage": [
                {
                    "seq": 1,
                    "dataset_fingerprint": self.dataset_fingerprint,
                    "recorded_at": now,
                    "reason": "initial_cohort_binding",
                    "allow_continuation": False,
                }
            ],
            "campaign_mode": self.campaign_mode,
            "campaign_epsilon_add_remove_cap": self.campaign_epsilon_add_remove_cap,
            "campaign_epsilon_replacement_cap": self.campaign_epsilon_replacement_cap,
            "initial_campaign_mode": self.campaign_mode,
            "initial_campaign_epsilon_add_remove_cap": self.campaign_epsilon_add_remove_cap,
            "initial_campaign_epsilon_replacement_cap": self.campaign_epsilon_replacement_cap,
            "campaign_policy_sha256": policy_sha,
            "authorization_id": str(getattr(att_ctx, "authorization_id", "") if att_ctx is not None else ""),
            "authorization_key_id": str(getattr(att_ctx, "key_id", "") if att_ctx is not None else ""),
            "budget_amendments": [],
            "head_budget_amendment_sha256": "GENESIS",
            "delta": float(self.delta),
            "total_disclosed_attempts": 0,
            "cum_s_add_remove": 0.0,
            "cum_s_intra_replacement": 0.0,
            "cum_epsilon_add_remove": 0.0,
            "cum_epsilon_intra_replacement": 0.0,
            "head_entry_sha256": "GENESIS",
            "release_journal": [],
        }

    def _new_layer_a_state(self) -> Dict[str, Any]:
        return {
            "schema_version": "npa-dp-run-ledger-v1",
            "run_id": self.run_id,
            "client_id": self.client_id,
            "protected_cohort_id": self.protected_cohort_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "contract_hash": self.contract_hash,
            "max_authorized_attempts": int(self.contract["max_authorized_attempts"]),
            "attempts_spent": 0,
            "run_s_add_remove": 0.0,
            "run_s_intra_replacement": 0.0,
            "run_epsilon_add_remove": 0.0,
            "run_epsilon_intra_replacement": 0.0,
            "processed_attempts": {},
            "release_tx_ids": [],
            "head_entry_sha256": "GENESIS",
            "entries": [],
        }

    def _verify_layer_b_integrity(self, b_state: Dict[str, Any], allow_lineage_update: bool) -> bool:
        if b_state.get("protected_cohort_id") != self.protected_cohort_id:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B protected_cohort_id mismatch.")
        if b_state.get("client_id") != self.client_id:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B client_id mismatch.")

        journal = b_state.get("release_journal")
        if not isinstance(journal, list):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B release_journal must be a list.")

        prev_hash = "GENESIS"
        s_add_running = 0.0
        s_rep_running = 0.0
        for idx, entry in enumerate(journal, start=1):
            if not isinstance(entry, dict) or int(entry.get("seq_no", -1)) != idx:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B invalid seq_no at index {idx}.")
            if str(entry.get("prev_entry_sha256")) != prev_hash:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B broken prev_entry_sha256 at seq {idx}.")
            expected_hash = _sha256_text(_canonical_json(_layer_b_entry_hash_body(entry)))
            if str(entry.get("entry_sha256")) != expected_hash:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B hash tamper detected at seq {idx}.")
            if entry.get("status") != "COMMITTED_DISCLOSURE":
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B invalid status at seq {idx}.")
            rho_add = float(entry["rho_add_remove"])
            rho_rep = float(entry["rho_intra_replacement"])
            if rho_add < 0.0 or rho_rep < 0.0:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B negative RDP charge at seq {idx}.")
            s_add_running += rho_add
            s_rep_running += rho_rep
            if not np.isclose(float(entry["cum_s_add_remove_after"]), s_add_running, rtol=1e-12, atol=1e-15):
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B cum_s_add_remove mismatch at seq {idx}.")
            if not np.isclose(float(entry["cum_s_intra_replacement_after"]), s_rep_running, rtol=1e-12, atol=1e-15):
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer B cum_s_intra_replacement mismatch at seq {idx}.")
            prev_hash = expected_hash

        if int(b_state.get("total_disclosed_attempts", -1)) != len(journal):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B total_disclosed_attempts count mismatch.")
        if str(b_state.get("head_entry_sha256")) != prev_hash:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B head_entry_sha256 mismatch.")
        if not np.isclose(float(b_state.get("cum_s_add_remove", -1.0)), s_add_running, rtol=1e-12, atol=1e-15):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B top-level cum_s_add_remove mismatch.")
        if not np.isclose(float(b_state.get("cum_s_intra_replacement", -1.0)), s_rep_running, rtol=1e-12, atol=1e-15):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B top-level cum_s_intra_replacement mismatch.")
        stored_delta = b_state.get("delta")
        if stored_delta is None or not np.isclose(float(stored_delta), float(self.delta), rtol=1e-12, atol=1e-15):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B delta mismatch.")

        # Recompute and verify recorded epsilon fields against authoritative cumulative RDP (F-C24B1-05)
        exp_eps_add, _ = rdp_to_dp(s_add_running, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
        exp_eps_rep, _ = rdp_to_dp(s_rep_running, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
        stored_eps_add = b_state.get("cum_epsilon_add_remove")
        stored_eps_rep = b_state.get("cum_epsilon_intra_replacement")
        if (
            stored_eps_add is None
            or not math.isfinite(float(stored_eps_add))
            or not np.isclose(float(stored_eps_add), float(exp_eps_add), rtol=1e-10, atol=1e-12)
        ):
            raise DPLedgerError(
                "ERR_DP_LEDGER_CORRUPTED",
                "Layer B cum_epsilon_add_remove inconsistent with cumulative RDP total.",
            )
        if (
            stored_eps_rep is None
            or not math.isfinite(float(stored_eps_rep))
            or not np.isclose(float(stored_eps_rep), float(exp_eps_rep), rtol=1e-10, atol=1e-12)
        ):
            raise DPLedgerError(
                "ERR_DP_LEDGER_CORRUPTED",
                "Layer B cum_epsilon_intra_replacement inconsistent with cumulative RDP total.",
            )

        if b_state.get("campaign_mode") not in _VALID_CAMPAIGN_MODES:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B invalid campaign_mode.")
        stored_add_cap = _validate_positive_cap(
            b_state.get("campaign_epsilon_add_remove_cap"), "Layer B campaign_epsilon_add_remove_cap"
        )
        stored_rep_cap = _validate_positive_cap(
            b_state.get("campaign_epsilon_replacement_cap"), "Layer B campaign_epsilon_replacement_cap"
        )

        # Verify immutable initial caps and auditable budget amendment chain when present
        if "initial_campaign_mode" in b_state or "budget_amendments" in b_state:
            init_mode = b_state.get("initial_campaign_mode")
            if init_mode not in _VALID_CAMPAIGN_MODES:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B invalid initial_campaign_mode.")
            init_add_cap = _validate_positive_cap(
                b_state.get("initial_campaign_epsilon_add_remove_cap"),
                "Layer B initial_campaign_epsilon_add_remove_cap",
            )
            init_rep_cap = _validate_positive_cap(
                b_state.get("initial_campaign_epsilon_replacement_cap"),
                "Layer B initial_campaign_epsilon_replacement_cap",
            )
            amendments = b_state.get("budget_amendments")
            if not isinstance(amendments, list):
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B budget_amendments must be a list.")

            cur_mode = str(init_mode)
            cur_add = init_add_cap
            cur_rep = init_rep_cap
            prev_amend_hash = "GENESIS"
            for idx, a_entry in enumerate(amendments, start=1):
                if not isinstance(a_entry, dict) or int(a_entry.get("amendment_seq_no", -1)) != idx:
                    raise DPLedgerError(
                        "ERR_DP_LEDGER_CORRUPTED", f"Layer B invalid amendment_seq_no at index {idx}."
                    )
                if str(a_entry.get("prev_amendment_sha256")) != prev_amend_hash:
                    raise DPLedgerError(
                        "ERR_DP_LEDGER_CORRUPTED", f"Layer B broken prev_amendment_sha256 at seq {idx}."
                    )
                if str(a_entry.get("prev_campaign_mode")) != cur_mode:
                    raise DPLedgerError(
                        "ERR_DP_LEDGER_CORRUPTED", f"Layer B amendment prev_campaign_mode mismatch at seq {idx}."
                    )
                prev_add = _validate_positive_cap(
                    a_entry.get("prev_epsilon_add_remove_cap"), f"amendment[{idx}].prev_epsilon_add_remove_cap"
                )
                prev_rep = _validate_positive_cap(
                    a_entry.get("prev_epsilon_replacement_cap"), f"amendment[{idx}].prev_epsilon_replacement_cap"
                )
                if not _caps_equal(prev_add, cur_add) or not _caps_equal(prev_rep, cur_rep):
                    raise DPLedgerError(
                        "ERR_DP_LEDGER_CORRUPTED", f"Layer B amendment previous caps mismatch at seq {idx}."
                    )
                new_mode = a_entry.get("new_campaign_mode")
                if new_mode not in _VALID_CAMPAIGN_MODES:
                    raise DPLedgerError(
                        "ERR_DP_LEDGER_CORRUPTED", f"Layer B amendment invalid new_campaign_mode at seq {idx}."
                    )
                if self.protected_cohort_id == PROTECTED_NPA_COHORT_ID and new_mode != "capped_campaign":
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH", "Protected cohort amendment cannot disable capped_campaign."
                    )
                new_add = _validate_positive_cap(
                    a_entry.get("new_epsilon_add_remove_cap"), f"amendment[{idx}].new_epsilon_add_remove_cap"
                )
                new_rep = _validate_positive_cap(
                    a_entry.get("new_epsilon_replacement_cap"), f"amendment[{idx}].new_epsilon_replacement_cap"
                )
                exp_ahash = _sha256_text(
                    _canonical_json(
                        _layer_b_budget_amendment_hash_body(
                            a_entry,
                            protected_cohort_id=self.protected_cohort_id,
                            client_id=self.client_id,
                        )
                    )
                )
                if str(a_entry.get("entry_sha256")) != exp_ahash:
                    raise DPLedgerError(
                        "ERR_DP_LEDGER_CORRUPTED", f"Layer B amendment hash tamper detected at seq {idx}."
                    )
                cur_mode = str(new_mode)
                cur_add = new_add
                cur_rep = new_rep
                prev_amend_hash = exp_ahash

            if str(b_state.get("head_budget_amendment_sha256")) != prev_amend_hash:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer B head_budget_amendment_sha256 mismatch.")
            if (
                str(b_state.get("campaign_mode")) != cur_mode
                or not _caps_equal(stored_add_cap, cur_add)
                or not _caps_equal(stored_rep_cap, cur_rep)
            ):
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    "Layer B active campaign caps or mode differ from immutable initial caps and amendment chain.",
                )

        if self.protected_cohort_id == PROTECTED_NPA_COHORT_ID:
            if "initial_campaign_mode" not in b_state or "campaign_policy_sha256" not in b_state:
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    "Protected Layer B ledger missing immutable initial policy or policy digest.",
                )
            if str(b_state.get("campaign_policy_sha256")) != compute_protected_campaign_policy_sha256():
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    "Protected Layer B campaign_policy_sha256 mismatch.",
                )
            if (
                str(b_state.get("initial_campaign_mode")) != "capped_campaign"
                or not _caps_equal(b_state.get("initial_campaign_epsilon_add_remove_cap"), PROTECTED_PILOT_B_ADD_REMOVE_CAP)
                or not _caps_equal(b_state.get("initial_campaign_epsilon_replacement_cap"), PROTECTED_PILOT_B_REPLACEMENT_CAP)
                or str(b_state.get("campaign_mode")) != "capped_campaign"
                or not _caps_equal(stored_add_cap, PROTECTED_PILOT_B_ADD_REMOVE_CAP)
                or not _caps_equal(stored_rep_cap, PROTECTED_PILOT_B_REPLACEMENT_CAP)
            ):
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    "Protected Layer B stored caps/mode deviate from canonical frozen Pilot-B policy (5.25 / 11.30).",
                )
            if list(b_state.get("budget_amendments") or []) or str(b_state.get("head_budget_amendment_sha256")) != "GENESIS":
                raise DPLedgerError(
                    "ERR_DP_PROTECTED_BUDGET_AMENDMENT_FORBIDDEN",
                    "Protected Layer B ledger contains unauthorized budget amendments.",
                )

        if self.enforce_campaign_cap_immutability:
            stored_delta = b_state.get("delta")
            if (
                stored_delta is None
                or not math.isfinite(float(stored_delta))
                or not math.isclose(float(stored_delta), float(self.delta), rel_tol=1e-12, abs_tol=1e-15)
            ):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Campaign delta mismatch: ledger={stored_delta!r}, requested={self.delta!r}.",
                )
            if str(b_state.get("campaign_mode")) != str(self.campaign_mode):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Campaign mode immutable: ledger={b_state.get('campaign_mode')!r}, "
                    f"requested={self.campaign_mode!r}.",
                )
            if not _caps_equal(stored_add_cap, self.campaign_epsilon_add_remove_cap):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Campaign add_remove cap mismatch (omission/expansion/reduction blocked without explicit amendment): "
                    f"ledger={stored_add_cap!r}, requested={self.campaign_epsilon_add_remove_cap!r}.",
                )
            if not _caps_equal(stored_rep_cap, self.campaign_epsilon_replacement_cap):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Campaign replacement cap mismatch (omission/expansion/reduction blocked without explicit amendment): "
                    f"ledger={stored_rep_cap!r}, requested={self.campaign_epsilon_replacement_cap!r}.",
                )

        lineage_updated = False
        cur_fp = str(b_state.get("current_dataset_fingerprint", ""))
        if cur_fp != self.dataset_fingerprint:
            if (
                cur_fp == "PRE_RELEASE_UNBOUND"
                and int(b_state.get("total_disclosed_attempts", 0)) == 0
                and len(journal) == 0
                and self.dataset_fingerprint != "PRE_RELEASE_UNBOUND"
            ):
                b_state["initial_dataset_fingerprint"] = self.dataset_fingerprint
                b_state["current_dataset_fingerprint"] = self.dataset_fingerprint
                b_state["dataset_lineage"] = [
                    {
                        "seq": 1,
                        "dataset_fingerprint": self.dataset_fingerprint,
                        "recorded_at": _utc_now_iso(),
                        "reason": f"initial_cohort_binding_run_{self.run_id}",
                        "allow_continuation": False,
                    }
                ]
                lineage_updated = True
                return lineage_updated
            if not self.allow_cohort_lineage_continuation:
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    "Cohort dataset_fingerprint changed without allow_cohort_lineage_continuation=True.",
                )
            if allow_lineage_update:
                lineage = list(b_state.get("dataset_lineage", []))
                lineage.append(
                    {
                        "seq": len(lineage) + 1,
                        "dataset_fingerprint": self.dataset_fingerprint,
                        "recorded_at": _utc_now_iso(),
                        "reason": f"lineage_continuation_run_{self.run_id}",
                        "allow_continuation": True,
                    }
                )
                b_state["dataset_lineage"] = lineage
                b_state["current_dataset_fingerprint"] = self.dataset_fingerprint
                lineage_updated = True
        return lineage_updated

    def _verify_layer_a_integrity(self, a_state: Dict[str, Any]) -> None:
        if a_state.get("run_id") != self.run_id:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer A run_id mismatch.")
        if a_state.get("client_id") != self.client_id:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer A client_id mismatch.")
        if a_state.get("protected_cohort_id") != self.protected_cohort_id:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Layer A protected_cohort_id mismatch.")
        if a_state.get("contract_hash") != self.contract_hash:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Layer A immutable run DP contract changed.")

        entries = a_state.get("entries")
        if not isinstance(entries, list):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer A entries must be a list.")

        prev_hash = "GENESIS"
        s_add_running = 0.0
        s_rep_running = 0.0
        for idx, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict) or int(entry.get("seq_no", -1)) != idx:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer A invalid seq_no at index {idx}.")
            if str(entry.get("prev_entry_sha256")) != prev_hash:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer A broken prev_entry_sha256 at seq {idx}.")
            expected_hash = _sha256_text(_canonical_json(_layer_a_entry_hash_body(entry)))
            if str(entry.get("entry_sha256")) != expected_hash:
                raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", f"Layer A hash tamper detected at seq {idx}.")
            s_add_running += float(entry["rho_add_remove"])
            s_rep_running += float(entry["rho_intra_replacement"])
            prev_hash = expected_hash

        if int(a_state.get("attempts_spent", -1)) != len(entries):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer A attempts_spent mismatch.")
        if str(a_state.get("head_entry_sha256")) != prev_hash:
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer A head_entry_sha256 mismatch.")
        if not np.isclose(float(a_state.get("run_s_add_remove", -1.0)), s_add_running, rtol=1e-12, atol=1e-15):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer A run_s_add_remove mismatch.")
        if not np.isclose(float(a_state.get("run_s_intra_replacement", -1.0)), s_rep_running, rtol=1e-12, atol=1e-15):
            raise DPLedgerError("ERR_DP_LEDGER_CORRUPTED", "Layer A run_s_intra_replacement mismatch.")

        # Recompute and verify recorded Layer A run_epsilon_* fields (F-C24B1-05)
        exp_run_eps_add, _ = rdp_to_dp(s_add_running, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
        exp_run_eps_rep, _ = rdp_to_dp(s_rep_running, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
        stored_run_eps_add = a_state.get("run_epsilon_add_remove")
        stored_run_eps_rep = a_state.get("run_epsilon_intra_replacement")
        if (
            stored_run_eps_add is None
            or not math.isfinite(float(stored_run_eps_add))
            or not np.isclose(float(stored_run_eps_add), float(exp_run_eps_add), rtol=1e-10, atol=1e-12)
        ):
            raise DPLedgerError(
                "ERR_DP_LEDGER_CORRUPTED",
                "Layer A run_epsilon_add_remove inconsistent with run RDP total.",
            )
        if (
            stored_run_eps_rep is None
            or not math.isfinite(float(stored_run_eps_rep))
            or not np.isclose(float(stored_run_eps_rep), float(exp_run_eps_rep), rtol=1e-10, atol=1e-12)
        ):
            raise DPLedgerError(
                "ERR_DP_LEDGER_CORRUPTED",
                "Layer A run_epsilon_intra_replacement inconsistent with run RDP total.",
            )

    def _load_or_init_states_locked(
        self,
        *,
        persist_new: bool,
        allow_lineage_update: bool,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        b_exists = self.layer_b_path.exists()
        a_exists = self.layer_a_path.exists()

        if b_exists:
            b_state = _read_json_strict(self.layer_b_path, "npa-dp-cohort-ledger-v1")
            lineage_updated = self._verify_layer_b_integrity(b_state, allow_lineage_update=allow_lineage_update)
            if lineage_updated:
                _atomic_write_json(self.layer_b_path, b_state)
        else:
            b_state = self._new_layer_b_state()
            if persist_new:
                _atomic_write_json(self.layer_b_path, b_state)

        if a_exists:
            a_state = _read_json_strict(self.layer_a_path, "npa-dp-run-ledger-v1")
            self._verify_layer_a_integrity(a_state)
        else:
            a_state = self._new_layer_a_state()
            if persist_new:
                _atomic_write_json(self.layer_a_path, a_state)

        return b_state, a_state

    def _sync_entry_into_layer_a(self, a_state: Dict[str, Any], b_entry: Dict[str, Any]) -> None:
        tx_id = str(b_entry["release_tx_id"])
        if tx_id in a_state["release_tx_ids"]:
            return
        attempt_key = f"{int(b_entry['round_id'])}:{int(b_entry['attempt_id'])}"
        existing_att = a_state["processed_attempts"].get(attempt_key)
        if existing_att is not None and str(existing_att.get("attempt_token")) != str(b_entry["attempt_token"]):
            raise DPLedgerError(
                "ERR_DP_REPLAY_BLOCKED",
                f"Replay/token conflict for round={b_entry['round_id']} attempt={b_entry['attempt_id']}.",
            )

        new_s_add = float(a_state["run_s_add_remove"]) + float(b_entry["rho_add_remove"])
        new_s_rep = float(a_state["run_s_intra_replacement"]) + float(b_entry["rho_intra_replacement"])
        eps_add, _ = rdp_to_dp(new_s_add, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
        eps_rep, _ = rdp_to_dp(new_s_rep, orders=DENSE_RDP_ORDERS, delta=float(self.delta))

        seq_no = len(a_state["entries"]) + 1
        prev_hash = str(a_state["head_entry_sha256"])
        a_entry = {
            "seq_no": seq_no,
            "release_tx_id": tx_id,
            "round_id": int(b_entry["round_id"]),
            "attempt_id": int(b_entry["attempt_id"]),
            "attempt_token": str(b_entry["attempt_token"]),
            "rho_add_remove": float(b_entry["rho_add_remove"]),
            "rho_intra_replacement": float(b_entry["rho_intra_replacement"]),
            "run_s_add_remove_after": new_s_add,
            "run_s_intra_replacement_after": new_s_rep,
            "payload_sha256": str(b_entry["payload_sha256"]),
            "recorded_at": _utc_now_iso(),
            "prev_entry_sha256": prev_hash,
        }
        entry_hash = _sha256_text(_canonical_json(_layer_a_entry_hash_body(a_entry)))
        a_entry["entry_sha256"] = entry_hash

        a_state["entries"].append(a_entry)
        a_state["attempts_spent"] = len(a_state["entries"])
        a_state["run_s_add_remove"] = new_s_add
        a_state["run_s_intra_replacement"] = new_s_rep
        a_state["run_epsilon_add_remove"] = float(eps_add)
        a_state["run_epsilon_intra_replacement"] = float(eps_rep)
        a_state["head_entry_sha256"] = entry_hash
        a_state["release_tx_ids"].append(tx_id)
        a_state["processed_attempts"][attempt_key] = {
            "release_tx_id": tx_id,
            "attempt_token": str(b_entry["attempt_token"]),
            "payload_sha256": str(b_entry["payload_sha256"]),
            "status": "SYNCED",
        }

    def _prune_orphan_tx_cache_locked(self, b_state: Dict[str, Any]) -> int:
        """
        Quarantines orphan .tx_cache files lacking a matching committed entry in Layer B
        release_journal (e.g. crash before atomic Layer B os.replace), while NEVER touching
        cached payloads belonging to committed Layer B transactions (F-C24B1-08).
        """
        if not self.tx_cache_dir.exists():
            return 0
        committed_tx_ids = {str(e["release_tx_id"]) for e in b_state.get("release_journal", [])}
        quarantined = 0
        for item in sorted(self.tx_cache_dir.iterdir()):
            if not item.is_file():
                continue
            if ".tmp." in item.name:
                try:
                    item.unlink()
                except OSError:
                    pass
                continue
            if item.suffix != ".json":
                continue
            tx_id = item.stem
            if tx_id not in committed_tx_ids:
                ensure_dir_with_retry(self.tx_quarantine_dir)
                dest = self.tx_quarantine_dir / item.name
                if dest.exists():
                    dest = self.tx_quarantine_dir / f"{item.stem}.{time.time_ns()}.json"
                shutil.move(str(item), str(dest))
                quarantined += 1
        return quarantined

    def _reconcile_pending_for_run_locked(self, b_state: Dict[str, Any], a_state: Dict[str, Any]) -> int:
        healed = 0
        a_dirty = False
        b_dirty = False
        for b_entry in b_state["release_journal"]:
            if str(b_entry.get("run_id")) != self.run_id:
                continue
            tx_id = str(b_entry["release_tx_id"])
            needs_layer_a = tx_id not in a_state["release_tx_ids"]
            needs_layer_b_flip = b_entry.get("run_sync_state") != "SYNCED"
            if needs_layer_a:
                self._sync_entry_into_layer_a(a_state, b_entry)
                a_dirty = True
            if needs_layer_b_flip:
                b_entry["run_sync_state"] = "SYNCED"
                b_dirty = True
            if needs_layer_a or needs_layer_b_flip:
                healed += 1
        if a_dirty:
            _atomic_write_json(self.layer_a_path, a_state)
        if b_dirty:
            _atomic_write_json(self.layer_b_path, b_state)
        return healed

    def _save_tx_payload_cache(
        self,
        release_tx_id: str,
        grad_sums: np.ndarray,
        hess_sums: np.ndarray,
        payload_sha256: str,
    ) -> None:
        ensure_dir_with_retry(self.tx_cache_dir)
        cache_path = self.tx_cache_dir / f"{release_tx_id}.json"
        g = np.ascontiguousarray(np.asarray(grad_sums, dtype=np.float64))
        h = np.ascontiguousarray(np.asarray(hess_sums, dtype=np.float64))
        _atomic_write_json(
            cache_path,
            {
                "schema_version": "npa-dp-tx-cache-v1",
                "release_tx_id": str(release_tx_id),
                "payload_sha256": str(payload_sha256),
                "shape": list(g.shape),
                "grad_b64": base64.b64encode(g.tobytes()).decode("ascii"),
                "hess_b64": base64.b64encode(h.tobytes()).decode("ascii"),
            },
        )

    def _load_tx_payload_cache(self, release_tx_id: str, expected_sha256: str) -> Tuple[np.ndarray, np.ndarray]:
        cache_path = self.tx_cache_dir / f"{release_tx_id}.json"
        if not cache_path.exists():
            raise DPLedgerError(
                "ERR_DP_LEDGER_CORRUPTED",
                f"Committed transaction '{release_tx_id}' missing cached recovery payload.",
            )
        obj = _read_json_strict(cache_path, "npa-dp-tx-cache-v1")
        shape = tuple(int(x) for x in obj["shape"])
        g = np.frombuffer(base64.b64decode(obj["grad_b64"]), dtype=np.float64).reshape(shape).copy()
        h = np.frombuffer(base64.b64decode(obj["hess_b64"]), dtype=np.float64).reshape(shape).copy()
        actual_sha = compute_payload_sha256(g, h)
        if actual_sha != str(expected_sha256) or actual_sha != str(obj.get("payload_sha256")):
            raise DPLedgerError(
                "ERR_DP_LEDGER_CORRUPTED",
                f"Cached payload digest mismatch for transaction '{release_tx_id}'.",
            )
        return g, h

    def _check_budget_headroom(
        self,
        b_state: Dict[str, Any],
        a_state: Dict[str, Any],
        rho_add_remove: float,
        rho_intra_replacement: float,
    ) -> None:
        max_attempts = int(self.contract["max_authorized_attempts"])
        next_attempts = int(a_state["attempts_spent"]) + 1
        if next_attempts > max_attempts:
            raise DPLedgerError(
                "ERR_DP_BUDGET_EXHAUSTED",
                f"Run attempt horizon {max_attempts} already reached for {self.client_id}.",
            )

        next_run_s_add = float(a_state["run_s_add_remove"]) + float(rho_add_remove)
        next_run_s_rep = float(a_state["run_s_intra_replacement"]) + float(rho_intra_replacement)
        eps_run_add, _ = rdp_to_dp(next_run_s_add, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
        eps_run_rep, _ = rdp_to_dp(next_run_s_rep, orders=DENSE_RDP_ORDERS, delta=float(self.delta))

        target_eps = float(self.contract["target_epsilon"])
        active_adj = str(self.contract["privacy_adjacency"])
        active_eps = eps_run_add if active_adj == "add_remove" else eps_run_rep
        if active_eps > target_eps:
            raise DPLedgerError(
                "ERR_DP_BUDGET_EXHAUSTED",
                f"Projected run epsilon={active_eps:.6f} exceeds target={target_eps:.6f}.",
            )

        if self.campaign_mode == "capped_campaign":
            next_camp_s_add = float(b_state["cum_s_add_remove"]) + float(rho_add_remove)
            next_camp_s_rep = float(b_state["cum_s_intra_replacement"]) + float(rho_intra_replacement)
            eps_camp_add, _ = rdp_to_dp(next_camp_s_add, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
            eps_camp_rep, _ = rdp_to_dp(next_camp_s_rep, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
            if active_adj == "add_remove":
                if self.campaign_epsilon_add_remove_cap is None:
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        "capped_campaign requires non-null campaign_epsilon_add_remove_cap.",
                    )
            elif active_adj == "replacement":
                if self.campaign_epsilon_replacement_cap is None:
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        "capped_campaign requires non-null campaign_epsilon_replacement_cap.",
                    )
            if self.campaign_epsilon_add_remove_cap is not None and eps_camp_add > float(self.campaign_epsilon_add_remove_cap):
                raise DPLedgerError(
                    "ERR_DP_BUDGET_EXHAUSTED",
                    f"Campaign add_remove epsilon={eps_camp_add:.6f} exceeds cap={float(self.campaign_epsilon_add_remove_cap):.6f}.",
                )
            if self.campaign_epsilon_replacement_cap is not None and eps_camp_rep > float(self.campaign_epsilon_replacement_cap):
                raise DPLedgerError(
                    "ERR_DP_BUDGET_EXHAUSTED",
                    f"Campaign replacement epsilon={eps_camp_rep:.6f} exceeds cap={float(self.campaign_epsilon_replacement_cap):.6f}.",
                )

    def reconcile_on_startup(self) -> Dict[str, Any]:
        """Verifies integrity of Layer B/A, heals PENDING_RUN_SYNC entries, and prunes orphan tx caches."""
        gov_ctx = self._verify_protected_governance_context(require_ledgers_ready=False)
        with self._locked_both():
            b_state, a_state = self._load_or_init_states_locked(persist_new=True, allow_lineage_update=True)
            healed = self._reconcile_pending_for_run_locked(b_state, a_state)
            pruned_orphans = self._prune_orphan_tx_cache_locked(b_state)
            if gov_ctx is not None and int(b_state["total_disclosed_attempts"]) > 0:
                from npa_fl.common.governance import CohortAuthorizationRegistry

                CohortAuthorizationRegistry(
                    protected_cohort_id=gov_ctx.registry_cohort_id,
                    ledger_cohort_id=gov_ctx.ledger_cohort_id,
                    registry_dir=gov_ctx.registry_dir,
                    lock_timeout_sec=gov_ctx.lock_timeout_sec,
                    enforce_acl=gov_ctx.enforce_acl,
                ).confirm_protected_release(
                    authorization_id=gov_ctx.authorization_id,
                    client_id=self.client_id,
                    total_disclosed_attempts=int(b_state["total_disclosed_attempts"]),
                    head_entry_sha256=str(b_state["head_entry_sha256"]),
                )
            return {
                "healed_pending_count": int(healed),
                "pruned_orphan_cache_count": int(pruned_orphans),
                "attempts_spent": int(a_state["attempts_spent"]),
                "total_disclosed_attempts": int(b_state["total_disclosed_attempts"]),
                "cum_epsilon_add_remove": float(b_state["cum_epsilon_add_remove"]),
                "cum_epsilon_intra_replacement": float(b_state["cum_epsilon_intra_replacement"]),
            }

    def amend_campaign_budget(
        self,
        *,
        new_epsilon_add_remove_cap: float,
        new_epsilon_replacement_cap: float,
        authorized_by: str,
        reason: str,
        amendment_id: str,
        authorization_ref: str = "",
        expected_prev_add_remove_cap: Optional[float] = None,
        expected_prev_replacement_cap: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Applies an explicit, hash-chained campaign budget amendment to a NON-PROTECTED
        research cohort ledger under OS lock without resetting cumulative privacy spend,
        sequence numbers, or release history.

        Permanently FORBIDDEN for protected cohort `safari_npa_c2_private_pool_v1`
        and protected partition locations (`ERR_DP_PROTECTED_BUDGET_AMENDMENT_FORBIDDEN`).
        """
        if _is_protected_amendment_target(
            protected_cohort_id=self.protected_cohort_id,
            campaign_ledger_dir=self.campaign_ledger_dir,
            run_ledger_dir=self.run_ledger_dir,
            b_state=None,
        ):
            raise DPLedgerError(
                "ERR_DP_PROTECTED_BUDGET_AMENDMENT_FORBIDDEN",
                f"Campaign budget amendments are permanently disabled for protected cohort '{self.protected_cohort_id}'.",
            )
        auth_by = str(authorized_by).strip()
        why = str(reason).strip()
        amend_id = str(amendment_id).strip()
        if not auth_by or not why or not amend_id:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Budget amendment requires non-empty authorized_by, reason, and amendment_id.",
            )
        new_add = _validate_positive_cap(new_epsilon_add_remove_cap, "new_epsilon_add_remove_cap")
        new_rep = _validate_positive_cap(new_epsilon_replacement_cap, "new_epsilon_replacement_cap")
        if new_add is None or new_rep is None:
            raise DPLedgerError(
                "ERR_DP_CONTRACT_MISMATCH",
                "Budget amendment requires non-null positive new_epsilon_add_remove_cap and new_epsilon_replacement_cap.",
            )

        with self._locked_both():
            if not self.layer_b_path.exists():
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Cannot amend campaign budget: Layer B ledger does not exist at '{self.layer_b_path}'.",
                )
            b_state = _read_json_strict(self.layer_b_path, "npa-dp-cohort-ledger-v1")
            if _is_protected_amendment_target(
                protected_cohort_id=self.protected_cohort_id,
                campaign_ledger_dir=self.campaign_ledger_dir,
                run_ledger_dir=self.run_ledger_dir,
                b_state=b_state,
            ):
                raise DPLedgerError(
                    "ERR_DP_PROTECTED_BUDGET_AMENDMENT_FORBIDDEN",
                    "Campaign budget amendments are permanently disabled for protected Layer B ledgers.",
                )
            lineage_updated = self._verify_layer_b_integrity(b_state, allow_lineage_update=False)
            if lineage_updated:
                _atomic_write_json(self.layer_b_path, b_state)

            cur_add = _validate_positive_cap(
                b_state.get("campaign_epsilon_add_remove_cap"), "Layer B campaign_epsilon_add_remove_cap"
            )
            cur_rep = _validate_positive_cap(
                b_state.get("campaign_epsilon_replacement_cap"), "Layer B campaign_epsilon_replacement_cap"
            )
            if expected_prev_add_remove_cap is not None and not _caps_equal(cur_add, expected_prev_add_remove_cap):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Amendment expected_prev_add_remove_cap={expected_prev_add_remove_cap!r} "
                    f"does not match ledger cap={cur_add!r}.",
                )
            if expected_prev_replacement_cap is not None and not _caps_equal(cur_rep, expected_prev_replacement_cap):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Amendment expected_prev_replacement_cap={expected_prev_replacement_cap!r} "
                    f"does not match ledger cap={cur_rep!r}.",
                )

            cum_eps_add = float(b_state["cum_epsilon_add_remove"])
            cum_eps_rep = float(b_state["cum_epsilon_intra_replacement"])
            if float(new_add) + 1e-12 < cum_eps_add:
                raise DPLedgerError(
                    "ERR_DP_BUDGET_EXHAUSTED",
                    f"Cannot lower add_remove cap to {new_add:.6f} below already-consumed spend {cum_eps_add:.6f}.",
                )
            if float(new_rep) + 1e-12 < cum_eps_rep:
                raise DPLedgerError(
                    "ERR_DP_BUDGET_EXHAUSTED",
                    f"Cannot lower replacement cap to {new_rep:.6f} below already-consumed spend {cum_eps_rep:.6f}.",
                )

            amendments = list(b_state.get("budget_amendments", []))
            if any(str(item.get("amendment_id")) == amend_id for item in amendments):
                raise DPLedgerError(
                    "ERR_DP_CONTRACT_MISMATCH",
                    f"Duplicate budget amendment_id '{amend_id}' already recorded in Layer B.",
                )

            prev_amend_hash = str(b_state.get("head_budget_amendment_sha256", "GENESIS"))
            next_seq = len(amendments) + 1
            cur_mode = str(b_state["campaign_mode"])
            amend_entry: Dict[str, Any] = {
                "amendment_seq_no": next_seq,
                "amendment_id": amend_id,
                "amended_at_utc": _utc_now_iso(),
                "authorized_by": auth_by,
                "reason": why,
                "authorization_ref": str(authorization_ref).strip(),
                "prev_campaign_mode": cur_mode,
                "new_campaign_mode": cur_mode,
                "prev_epsilon_add_remove_cap": cur_add,
                "new_epsilon_add_remove_cap": float(new_add),
                "prev_epsilon_replacement_cap": cur_rep,
                "new_epsilon_replacement_cap": float(new_rep),
                "cum_s_add_remove_at_amendment": float(b_state["cum_s_add_remove"]),
                "cum_s_intra_replacement_at_amendment": float(b_state["cum_s_intra_replacement"]),
                "cum_epsilon_add_remove_at_amendment": cum_eps_add,
                "cum_epsilon_intra_replacement_at_amendment": cum_eps_rep,
                "total_disclosed_attempts_at_amendment": int(b_state["total_disclosed_attempts"]),
                "prev_amendment_sha256": prev_amend_hash,
            }
            amend_hash = _sha256_text(
                _canonical_json(
                    _layer_b_budget_amendment_hash_body(
                        amend_entry,
                        protected_cohort_id=self.protected_cohort_id,
                        client_id=self.client_id,
                    )
                )
            )
            amend_entry["entry_sha256"] = amend_hash

            if "initial_campaign_mode" not in b_state:
                b_state["initial_campaign_mode"] = cur_mode
                b_state["initial_campaign_epsilon_add_remove_cap"] = cur_add
                b_state["initial_campaign_epsilon_replacement_cap"] = cur_rep
            amendments.append(amend_entry)
            b_state["budget_amendments"] = amendments
            b_state["head_budget_amendment_sha256"] = amend_hash
            b_state["campaign_epsilon_add_remove_cap"] = float(new_add)
            b_state["campaign_epsilon_replacement_cap"] = float(new_rep)

            _atomic_write_json(self.layer_b_path, b_state)
            self.campaign_epsilon_add_remove_cap = float(new_add)
            self.campaign_epsilon_replacement_cap = float(new_rep)
            return dict(amend_entry)

    def execute_durable_release(
        self,
        *,
        round_id: int,
        attempt_id: int,
        attempt_token: str,
        num_trees: int,
        total_leaves: int,
        sigma_grad: float,
        sigma_hess: float,
        rho_add_remove: float,
        rho_intra_replacement: float,
        compute_noisy_fn: Callable[[], Tuple[np.ndarray, np.ndarray]],
        model_version: Optional[str] = None,
        server_last_accepted_round_id: Optional[int] = None,
        simulate_crash_before_layer_b: bool = False,
        simulate_crash_after_phase1: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes the two-phase atomic privacy disclosure protocol under OS locks:
        1. Acquire Campaign Lock (Layer B) -> Run Lock (Layer A).
        2. Verify integrity, heal PENDING_RUN_SYNC records, and prune orphan caches.
        3. Enforce crash-safe idempotent replay & anti-replay supersession for
           (round_id, attempt_id, attempt_token, release_tx_id).
        4. Pre-flight check run and campaign privacy caps BEFORE sampling Gaussian noise.
        5. Run `compute_noisy_fn()` to produce privatized (grad_sums, hess_sums).
        6. Phase 1: Atomically append Layer B journal (`PENDING_RUN_SYNC`) + payload recovery cache.
        7. Phase 2: Atomically update Layer A and mark Layer B entry `SYNCED`.
        """
        r_id = int(round_id)
        a_id = int(attempt_id)
        tok = str(attempt_token).strip()
        if not tok:
            raise DPLedgerError("ERR_DP_CONTRACT_MISMATCH", "Empty attempt_token.")
        release_tx_id = build_release_tx_id(
            self.protected_cohort_id,
            self.client_id,
            self.run_id,
            r_id,
            a_id,
            tok,
        )
        req_digest = _sha256_text(
            _canonical_json(
                {
                    "contract_hash": self.contract_hash,
                    "dataset_fingerprint": self.dataset_fingerprint,
                    "num_trees": int(num_trees),
                    "total_leaves": int(total_leaves),
                    "sigma_grad": float(sigma_grad),
                    "sigma_hess": float(sigma_hess),
                    "rho_add_remove": float(rho_add_remove),
                    "rho_intra_replacement": float(rho_intra_replacement),
                    "model_version": str(model_version or ""),
                }
            )
        )
        gov_ctx = self._verify_protected_governance_context(
            round_id=r_id,
            attempt_id=a_id,
            num_trees=int(num_trees),
            require_ledgers_ready=True,
        )
        gov_reg = None
        if gov_ctx is not None:
            from npa_fl.common.governance import CohortAuthorizationRegistry

            gov_reg = CohortAuthorizationRegistry(
                protected_cohort_id=gov_ctx.registry_cohort_id,
                ledger_cohort_id=gov_ctx.ledger_cohort_id,
                registry_dir=gov_ctx.registry_dir,
                lock_timeout_sec=gov_ctx.lock_timeout_sec,
                enforce_acl=gov_ctx.enforce_acl,
            )

        with self._locked_both():
            b_state, a_state = self._load_or_init_states_locked(
                persist_new=(gov_ctx is None),
                allow_lineage_update=True,
            )
            if gov_ctx is not None and not self.layer_b_path.exists():
                raise DPLedgerError(
                    "ERR_DP_LEDGER_CORRUPTED",
                    f"Missing coordinated pre-release Layer B ledger '{self.layer_b_path.name}' prior to disclosure.",
                )

            # Determine highest committed (round_id, attempt_id) in this run's transaction history
            latest_ra: Optional[Tuple[int, int]] = None
            for e in a_state.get("entries", []):
                ra = (int(e["round_id"]), int(e["attempt_id"]))
                if latest_ra is None or ra > latest_ra:
                    latest_ra = ra
            for e in b_state.get("release_journal", []):
                if str(e.get("run_id")) == self.run_id:
                    ra = (int(e["round_id"]), int(e["attempt_id"]))
                    if latest_ra is None or ra > latest_ra:
                        latest_ra = ra

            # Check if this exact release_tx_id already exists in Layer B
            existing_b_entry: Optional[Dict[str, Any]] = None
            for entry in b_state["release_journal"]:
                if str(entry["release_tx_id"]) == release_tx_id:
                    existing_b_entry = entry
                    break

            attempt_key = f"{r_id}:{a_id}"
            existing_a_att = a_state["processed_attempts"].get(attempt_key)

            if existing_b_entry is not None:
                # Validate immutable request match before allowing idempotent recovery
                if str(existing_b_entry.get("dataset_fingerprint")) != self.dataset_fingerprint:
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        f"Transaction '{release_tx_id}' replay dataset_fingerprint mismatch.",
                    )
                stored_digest = existing_b_entry.get("request_digest")
                if stored_digest is not None and str(stored_digest) != req_digest:
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        f"Transaction '{release_tx_id}' replay request parameter mismatch.",
                    )
                if (
                    int(existing_b_entry["num_trees"]) != int(num_trees)
                    or int(existing_b_entry["total_leaves"]) != int(total_leaves)
                    or not math.isclose(float(existing_b_entry["sigma_grad"]), float(sigma_grad), rel_tol=1e-12, abs_tol=1e-15)
                    or not math.isclose(float(existing_b_entry["sigma_hess"]), float(sigma_hess), rel_tol=1e-12, abs_tol=1e-15)
                    or not math.isclose(float(existing_b_entry["rho_add_remove"]), float(rho_add_remove), rel_tol=1e-12, abs_tol=1e-15)
                    or not math.isclose(float(existing_b_entry["rho_intra_replacement"]), float(rho_intra_replacement), rel_tol=1e-12, abs_tol=1e-15)
                ):
                    raise DPLedgerError(
                        "ERR_DP_CONTRACT_MISMATCH",
                        f"Transaction '{release_tx_id}' replay parameter mismatch.",
                    )

                # Lifecycle check: superseded by newer attempt/round or server accepted round -> BLOCK replay!
                if latest_ra is not None and latest_ra > (r_id, a_id):
                    raise DPLedgerError(
                        "ERR_DP_REPLAY_BLOCKED",
                        f"Transaction '{release_tx_id}' superseded by newer round/attempt {latest_ra}.",
                    )
                if server_last_accepted_round_id is not None and int(server_last_accepted_round_id) >= r_id:
                    raise DPLedgerError(
                        "ERR_DP_REPLAY_BLOCKED",
                        f"Transaction '{release_tx_id}' superseded by accepted round {server_last_accepted_round_id}.",
                    )

                # Crash-safe idempotent replay (after Layer B commit, reconcile_on_startup, or Layer A commit)
                grad_sums, hess_sums = self._load_tx_payload_cache(
                    release_tx_id, str(existing_b_entry["payload_sha256"])
                )
                was_pending = (
                    existing_b_entry.get("run_sync_state") == "PENDING_RUN_SYNC"
                    or release_tx_id not in a_state["release_tx_ids"]
                )
                if was_pending:
                    self._reconcile_pending_for_run_locked(b_state, a_state)
                self._prune_orphan_tx_cache_locked(b_state)
                if gov_reg is not None and gov_ctx is not None:
                    gov_reg.confirm_protected_release(
                        authorization_id=gov_ctx.authorization_id,
                        client_id=self.client_id,
                        total_disclosed_attempts=int(b_state["total_disclosed_attempts"]),
                        head_entry_sha256=str(b_state["head_entry_sha256"]),
                    )
                return {
                    "release_tx_id": release_tx_id,
                    "recovered_from_pending_sync": bool(was_pending),
                    "idempotent_cache_replay": True,
                    "grad_sums": grad_sums,
                    "hess_sums": hess_sums,
                    "attempts_spent": int(a_state["attempts_spent"]),
                    "total_disclosed_attempts": int(b_state["total_disclosed_attempts"]),
                    "run_epsilon_add_remove": float(a_state["run_epsilon_add_remove"]),
                    "run_epsilon_intra_replacement": float(a_state["run_epsilon_intra_replacement"]),
                    "cum_epsilon_add_remove": float(b_state["cum_epsilon_add_remove"]),
                    "cum_epsilon_intra_replacement": float(b_state["cum_epsilon_intra_replacement"]),
                }

            # New release_tx_id: reject if (r_id, a_id) was already consumed with another token or out-of-order
            if existing_a_att is not None:
                raise DPLedgerError(
                    "ERR_DP_REPLAY_BLOCKED",
                    f"Attempt ({r_id}, {a_id}) already completed in Layer A with a different token for {self.client_id}.",
                )
            for entry in b_state["release_journal"]:
                if (
                    str(entry.get("run_id")) == self.run_id
                    and int(entry.get("round_id", -1)) == r_id
                    and int(entry.get("attempt_id", -1)) == a_id
                ):
                    raise DPLedgerError(
                        "ERR_DP_REPLAY_BLOCKED",
                        f"Attempt ({r_id}, {a_id}) already recorded in Layer B with a different token.",
                    )
            if latest_ra is not None and (r_id, a_id) <= latest_ra:
                raise DPLedgerError(
                    "ERR_DP_REPLAY_BLOCKED",
                    f"Non-monotonic round/attempt ({r_id}, {a_id}) <= committed {latest_ra}.",
                )

            # Heal any prior pending entries, prune orphans, and verify remaining headroom
            self._reconcile_pending_for_run_locked(b_state, a_state)
            self._prune_orphan_tx_cache_locked(b_state)
            self._check_budget_headroom(b_state, a_state, rho_add_remove, rho_intra_replacement)

            # Transition registry to RELEASING & mark release admitted BEFORE noise draw
            if gov_reg is not None and gov_ctx is not None:
                gov_reg.begin_protected_release(
                    authorization_id=gov_ctx.authorization_id,
                    client_id=self.client_id,
                    campaign_ledger_dir=self.campaign_ledger_dir,
                )

            # Authorized: sample mechanism noise and compute privatized arrays within bound TX context
            stack = getattr(_ACTIVE_RELEASE_TX, "stack", None)
            if stack is None:
                stack = []
                _ACTIVE_RELEASE_TX.stack = stack
            stack.append(
                {
                    "seal": _ACTIVE_RELEASE_TOKEN,
                    "protected_cohort_id": self.protected_cohort_id,
                    "client_id": self.client_id,
                    "round_id": r_id,
                    "attempt_id": a_id,
                    "context": gov_ctx,
                }
            )
            try:
                grad_sums, hess_sums = compute_noisy_fn()
            finally:
                stack.pop()
            grad_arr = np.asarray(grad_sums, dtype=np.float64)
            hess_arr = np.asarray(hess_sums, dtype=np.float64)
            payload_sha = compute_payload_sha256(grad_arr, hess_arr)

            # Save recovery cache before Layer B commit so Phase 1 never leaves an unrecoverable tx
            self._save_tx_payload_cache(release_tx_id, grad_arr, hess_arr, payload_sha)
            if simulate_crash_before_layer_b:
                raise RuntimeError("SIMULATED_CRASH_BEFORE_LAYER_B_COMMIT")

            # Phase 1: Durable Write-Ahead Cohort Ledger (Layer B) commit
            new_b_s_add = float(b_state["cum_s_add_remove"]) + float(rho_add_remove)
            new_b_s_rep = float(b_state["cum_s_intra_replacement"]) + float(rho_intra_replacement)
            eps_b_add, _ = rdp_to_dp(new_b_s_add, orders=DENSE_RDP_ORDERS, delta=float(self.delta))
            eps_b_rep, _ = rdp_to_dp(new_b_s_rep, orders=DENSE_RDP_ORDERS, delta=float(self.delta))

            seq_b = len(b_state["release_journal"]) + 1
            prev_b_hash = str(b_state["head_entry_sha256"])
            b_entry = {
                "seq_no": seq_b,
                "release_tx_id": release_tx_id,
                "run_id": self.run_id,
                "round_id": r_id,
                "attempt_id": a_id,
                "attempt_token": tok,
                "dataset_fingerprint": self.dataset_fingerprint,
                "num_trees": int(num_trees),
                "total_leaves": int(total_leaves),
                "privacy_adjacency": str(self.contract["privacy_adjacency"]),
                "rng_mode": str(self.contract["rng_mode"]),
                "sigma_grad": float(sigma_grad),
                "sigma_hess": float(sigma_hess),
                "rho_add_remove": float(rho_add_remove),
                "rho_intra_replacement": float(rho_intra_replacement),
                "cum_s_add_remove_after": new_b_s_add,
                "cum_s_intra_replacement_after": new_b_s_rep,
                "status": "COMMITTED_DISCLOSURE",
                "run_sync_state": "PENDING_RUN_SYNC",
                "payload_sha256": payload_sha,
                "request_digest": req_digest,
                "committed_at": _utc_now_iso(),
                "prev_entry_sha256": prev_b_hash,
            }
            b_hash = _sha256_text(_canonical_json(_layer_b_entry_hash_body(b_entry)))
            b_entry["entry_sha256"] = b_hash

            b_state["release_journal"].append(b_entry)
            b_state["total_disclosed_attempts"] = len(b_state["release_journal"])
            b_state["cum_s_add_remove"] = new_b_s_add
            b_state["cum_s_intra_replacement"] = new_b_s_rep
            b_state["cum_epsilon_add_remove"] = float(eps_b_add)
            b_state["cum_epsilon_intra_replacement"] = float(eps_b_rep)
            b_state["head_entry_sha256"] = b_hash
            _atomic_write_json(self.layer_b_path, b_state)
            if gov_reg is not None and gov_ctx is not None:
                gov_reg.confirm_protected_release(
                    authorization_id=gov_ctx.authorization_id,
                    client_id=self.client_id,
                    total_disclosed_attempts=int(b_state["total_disclosed_attempts"]),
                    head_entry_sha256=str(b_state["head_entry_sha256"]),
                )

            if simulate_crash_after_phase1:
                raise RuntimeError("SIMULATED_CRASH_AFTER_PHASE1_LAYER_B_COMMIT")

            # Phase 2: Sync Layer A and flip Layer B run_sync_state to SYNCED
            self._sync_entry_into_layer_a(a_state, b_entry)
            _atomic_write_json(self.layer_a_path, a_state)
            b_entry["run_sync_state"] = "SYNCED"
            _atomic_write_json(self.layer_b_path, b_state)

            return {
                "release_tx_id": release_tx_id,
                "recovered_from_pending_sync": False,
                "idempotent_cache_replay": False,
                "grad_sums": grad_arr,
                "hess_sums": hess_arr,
                "attempts_spent": int(a_state["attempts_spent"]),
                "total_disclosed_attempts": int(b_state["total_disclosed_attempts"]),
                "run_epsilon_add_remove": float(a_state["run_epsilon_add_remove"]),
                "run_epsilon_intra_replacement": float(a_state["run_epsilon_intra_replacement"]),
                "cum_epsilon_add_remove": float(b_state["cum_epsilon_add_remove"]),
                "cum_epsilon_intra_replacement": float(b_state["cum_epsilon_intra_replacement"]),
            }

    def read_states(self) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Read-only snapshot under locks."""
        with self._locked_both():
            b = _read_json_strict(self.layer_b_path, "npa-dp-cohort-ledger-v1") if self.layer_b_path.exists() else None
            a = _read_json_strict(self.layer_a_path, "npa-dp-run-ledger-v1") if self.layer_a_path.exists() else None
            return b, a
