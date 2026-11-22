"""
SAFARI — NPA Phase C2.3 Atomic Checkpointing & Restart-Safe Recovery.

Manages NON-PRIVATE EXPERIMENTAL checkpoints exclusively under
scratch/npa_phase_c2_3/checkpoints/, ensuring accepted checkpoints are written
atomically, rejected candidates never overwrite accepted state, and model_version /
SHA-256 digests are verified before resuming.
"""

import hashlib
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import lightgbm as lgb

from npa_fl.common.config import atomic_replace_with_retry, ensure_dir_with_retry
from npa_fl.common.leaf_interface import (
    compute_booster_topology_fingerprint,
    compute_model_version,
    extract_booster,
)


def _atomic_write_text(target_path: Path, text: str) -> str:
    """Atomically writes UTF-8 text via a temporary sibling file and returns SHA-256."""
    ensure_dir_with_retry(target_path.parent)
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    tmp_path = target_path.parent / f".{target_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(tmp_path, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        atomic_replace_with_retry(tmp_path, target_path, expected_sha256=digest)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return digest


def _atomic_write_json(target_path: Path, obj: Dict[str, Any]) -> str:
    return _atomic_write_text(target_path, json.dumps(obj, indent=2, sort_keys=False))


_ROUND_DIR_RE = re.compile(r"^round_(\d+)_accepted$")


class NPACheckpointManager:
    """
    Durable, crash-consistent checkpoint manager for experimental NPA FL runs.

    Maintains strict separation between:
      - last_accepted_round / last_accepted_model_version
      - next_expected_round_id (= last_accepted_round + 1 on failure or acceptance)
      - last_attempted_round & per-round attempt counts (round_attempt_counts)
      - active_reservation & attempt_journal (pre-broadcast durable attempt allocation)
      - rejected_attempts history (preserving audit trail without advancing round ID)
    """

    STATE_FILENAME = "checkpoint_state.json"

    def __init__(self, checkpoint_dir: Path | str):
        self.checkpoint_dir = Path(checkpoint_dir)
        ensure_dir_with_retry(self.checkpoint_dir)
        self.state_path = self.checkpoint_dir / self.STATE_FILENAME

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _default_state() -> Dict[str, Any]:
        return {
            "notice": "NON-PRIVATE EXPERIMENTAL CHECKPOINT STATE",
            "last_accepted_round": None,
            "last_accepted_model_version": None,
            "last_accepted_topology_fingerprint": None,
            "last_accepted_model_path": None,
            "last_accepted_meta_path": None,
            "last_accepted_commit_path": None,
            "next_expected_round_id": 1,
            "last_attempted_round": None,
            "round_attempt_counts": {},
            "consecutive_rejections": 0,
            "active_reservation": None,
            "attempt_journal": [],
            "rejected_attempts": [],
            "round_records": [],
            "reconciled_rounds": [],
        }

    def has_accepted_checkpoint(self) -> bool:
        state = self.reconcile_committed_checkpoints(finalize_abandoned_reservations=False)
        return state.get("last_accepted_model_path") is not None

    def read_state(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return self._default_state()
        try:
            raw_text = self.state_path.read_text(encoding="utf-8")
            state = json.loads(raw_text)
        except Exception as exc:
            raise RuntimeError(
                f"Corrupted checkpoint state file '{self.state_path}': {exc}"
            ) from exc
        if not isinstance(state, dict):
            raise RuntimeError(
                f"Corrupted checkpoint state file '{self.state_path}': expected JSON object, got {type(state).__name__}."
            )
        for k, default_val in self._default_state().items():
            if isinstance(default_val, (dict, list)):
                state.setdefault(k, type(default_val)(default_val))
            else:
                state.setdefault(k, default_val)
        return state

    def _validate_committed_round_dir(
        self,
        round_dir: Path,
        expected_round_id: Optional[int] = None,
        return_booster: bool = False,
    ) -> Dict[str, Any]:
        """Strictly verifies model.txt, checkpoint_meta.json, commit_marker.json, SHA-256, and Booster identity."""
        model_path = round_dir / "model.txt"
        meta_path = round_dir / "checkpoint_meta.json"
        commit_path = round_dir / "commit_marker.json"
        if not commit_path.exists():
            raise RuntimeError(f"Missing required commit marker for checkpoint '{round_dir}'.")
        if not model_path.exists() or not meta_path.exists():
            raise RuntimeError(
                f"Committed checkpoint files missing in '{round_dir}': "
                f"model={model_path.exists()}, meta={meta_path.exists()}."
            )

        try:
            commit_bytes = commit_path.read_bytes()
            commit = json.loads(commit_bytes.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Corrupted commit_marker.json in '{round_dir}': {exc}") from exc
        if not isinstance(commit, dict):
            raise RuntimeError(f"Corrupted commit_marker.json in '{round_dir}': expected JSON object.")
        if commit.get("status") != "COMMITTED":
            raise RuntimeError(
                f"Checkpoint '{round_dir}' has non-committed marker status: {commit.get('status')!r}."
            )

        try:
            meta_bytes = meta_path.read_bytes()
            meta = json.loads(meta_bytes.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Corrupted checkpoint_meta.json in '{round_dir}': {exc}") from exc
        if not isinstance(meta, dict):
            raise RuntimeError(f"Corrupted checkpoint_meta.json in '{round_dir}': expected JSON object.")

        raw_rid = meta.get("round_id")
        commit_rid = commit.get("round_id")
        if isinstance(raw_rid, bool) or not isinstance(raw_rid, int) or isinstance(commit_rid, bool) or not isinstance(commit_rid, int):
            raise RuntimeError(f"Invalid round_id in checkpoint metadata for '{round_dir}'.")
        if raw_rid != commit_rid:
            raise RuntimeError(
                f"Checkpoint commit_marker round_id mismatch in '{round_dir}': meta={raw_rid}, commit={commit_rid}."
            )
        if expected_round_id is not None and raw_rid != int(expected_round_id):
            raise RuntimeError(
                f"Checkpoint directory name/round_id mismatch: dir='{round_dir.name}', meta={raw_rid}, expected={int(expected_round_id)}."
            )

        raw_model_bytes = model_path.read_bytes()
        actual_model_sha = hashlib.sha256(raw_model_bytes).hexdigest()
        actual_meta_sha = hashlib.sha256(meta_bytes).hexdigest()
        if actual_model_sha != meta.get("artifact_sha256"):
            raise RuntimeError(
                f"Checkpoint SHA-256 mismatch for {model_path}: expected={meta.get('artifact_sha256')}, actual={actual_model_sha}."
            )
        if commit.get("artifact_sha256") != actual_model_sha:
            raise RuntimeError(f"Checkpoint commit_marker artifact_sha256 mismatch in '{round_dir}'.")
        if commit.get("meta_sha256") != actual_meta_sha:
            raise RuntimeError(f"Checkpoint commit_marker meta_sha256 mismatch in '{round_dir}'.")

        try:
            booster = lgb.Booster(model_str=raw_model_bytes.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Corrupted LightGBM model in '{model_path}': {exc}") from exc

        actual_mv = compute_model_version(booster)
        actual_fp = compute_booster_topology_fingerprint(booster)
        if actual_mv != meta.get("model_version") or actual_mv != commit.get("model_version"):
            raise RuntimeError(
                f"Restored model_version mismatch in '{round_dir}': meta={meta.get('model_version')}, "
                f"commit={commit.get('model_version')}, actual={actual_mv}."
            )
        if actual_fp != meta.get("topology_fingerprint") or actual_fp != commit.get("topology_fingerprint"):
            raise RuntimeError(
                f"Restored topology_fingerprint mismatch in '{round_dir}': meta={meta.get('topology_fingerprint')}, "
                f"commit={commit.get('topology_fingerprint')}, actual={actual_fp}."
            )
        if str(commit.get("parent_model_version", "")) != str(meta.get("parent_model_version", "")):
            raise RuntimeError(
                f"Restored parent_model_version mismatch between meta and commit_marker in '{round_dir}'."
            )

        result = {
            "round_id": raw_rid,
            "dir": round_dir,
            "meta": meta,
            "commit": commit,
            "model_path": model_path,
            "meta_path": meta_path,
            "commit_path": commit_path,
        }
        if return_booster:
            result["booster"] = booster
        return result

    def reconcile_committed_checkpoints(
        self,
        finalize_abandoned_reservations: bool = True,
    ) -> Dict[str, Any]:
        """
        Reconciles committed round_XX_accepted directories on disk against checkpoint_state.json.

        - Ignores .staging_* directories (never treats staging data as committed).
        - Fails closed if checkpoint_state.json is corrupt, if any committed directory has a
          missing/corrupt commit_marker.json or hash/version/lineage violation, or if there
          is a round sequence gap or parent_model_version break.
        - Rolls forward checkpoint_state.json atomically when committed round_XX_accepted
          directories are ahead of checkpoint_state.json (or rebuilds missing state file).
        - Optionally marks unclosed RESERVED_IN_FLIGHT attempt reservations as ABANDONED_UNRESOLVED
          so crashed mid-attempt runs never reuse numeric attempt_id values.
        """
        state = self.read_state()
        claimed_accepted: Dict[int, Dict[str, Any]] = {}
        if state.get("last_accepted_round") is not None:
            claimed_accepted[int(state["last_accepted_round"])] = {
                "round_id": int(state["last_accepted_round"]),
                "model_version": state.get("last_accepted_model_version"),
            }
        for rec in state.get("round_records", []):
            if rec.get("status") == "ACCEPTED":
                claimed_accepted[int(rec["round_id"])] = rec

        discovered: List[Tuple[int, Path]] = []
        for entry in self.checkpoint_dir.iterdir():
            if not entry.is_dir():
                continue
            m = _ROUND_DIR_RE.match(entry.name)
            if m:
                discovered.append((int(m.group(1)), entry))
        discovered.sort(key=lambda pair: pair[0])

        validated_dirs: List[Dict[str, Any]] = []
        for r_id, r_dir in discovered:
            has_commit = (r_dir / "commit_marker.json").exists()
            has_meta = (r_dir / "checkpoint_meta.json").exists()
            if has_commit:
                validated_dirs.append(
                    self._validate_committed_round_dir(r_dir, expected_round_id=r_id, return_booster=False)
                )
            elif r_id in claimed_accepted or has_meta:
                raise RuntimeError(
                    f"Checkpoint directory '{r_dir}' is referenced or contains metadata without commit_marker.json."
                )

        dir_by_rid = {d["round_id"]: d for d in validated_dirs}
        missing_claimed = sorted(set(claimed_accepted.keys()) - set(dir_by_rid.keys()))
        if missing_claimed:
            raise RuntimeError(
                f"checkpoint_state.json references accepted rounds missing on disk: {missing_claimed}."
            )

        if validated_dirs:
            first_rid = validated_dirs[0]["round_id"]
            if first_rid not in (0, 1):
                raise RuntimeError(
                    f"Committed checkpoint round sequence gap: earliest committed round is {first_rid}, expected 0 or 1."
                )
            for idx in range(1, len(validated_dirs)):
                prev = validated_dirs[idx - 1]
                curr = validated_dirs[idx]
                if curr["round_id"] != prev["round_id"] + 1:
                    raise RuntimeError(
                        f"Committed checkpoint round sequence gap between round {prev['round_id']} and {curr['round_id']}."
                    )
                if str(curr["meta"].get("parent_model_version")) != str(prev["meta"]["model_version"]):
                    raise RuntimeError(
                        f"Committed checkpoint parent_model_version lineage break at round {curr['round_id']}: "
                        f"expected {prev['meta']['model_version']!r}, got {curr['meta'].get('parent_model_version')!r}."
                    )
                p_rid = curr["meta"].get("parent_round_id")
                if p_rid is not None and int(p_rid) != int(prev["round_id"]):
                    raise RuntimeError(
                        f"Committed checkpoint parent_round_id mismatch at round {curr['round_id']}: "
                        f"expected {prev['round_id']}, got {p_rid}."
                    )
                if str(curr["meta"]["topology_fingerprint"]) != str(prev["meta"]["topology_fingerprint"]):
                    raise RuntimeError(
                        f"Committed checkpoint topology_fingerprint drift at round {curr['round_id']}."
                    )

        if state.get("last_accepted_round") is not None:
            st_rid = int(state["last_accepted_round"])
            d_st = dir_by_rid[st_rid]
            if str(state.get("last_accepted_model_version")) != str(d_st["meta"]["model_version"]):
                raise RuntimeError(
                    f"checkpoint_state.json model_version conflict for round {st_rid}: "
                    f"state={state.get('last_accepted_model_version')!r}, disk={d_st['meta']['model_version']!r}."
                )
            st_fp = state.get("last_accepted_topology_fingerprint")
            if st_fp is not None and str(st_fp) != str(d_st["meta"]["topology_fingerprint"]):
                raise RuntimeError(
                    f"checkpoint_state.json topology_fingerprint conflict for round {st_rid}."
                )

        for r_id, rec in claimed_accepted.items():
            rec_mv = rec.get("model_version")
            if rec_mv is not None and str(rec_mv) != str(dir_by_rid[r_id]["meta"]["model_version"]):
                raise RuntimeError(
                    f"checkpoint_state.json round_records conflict for round {r_id}: "
                    f"record={rec_mv!r}, disk={dir_by_rid[r_id]['meta']['model_version']!r}."
                )

        dirty = False
        st_last_round = (
            -1 if state.get("last_accepted_round") is None else int(state["last_accepted_round"])
        )
        head = validated_dirs[-1] if validated_dirs else None

        if head is not None and (head["round_id"] > st_last_round or not self.state_path.exists()):
            now_utc = self._utc_now()
            counts = dict(state.get("round_attempt_counts", {}))
            history = list(state.get("round_records", []))
            existing_acc = {
                int(r["round_id"]) for r in history if r.get("status") == "ACCEPTED"
            }
            reconciled_log = list(state.get("reconciled_rounds", []))
            active_res = state.get("active_reservation")
            journal = list(state.get("attempt_journal", []))

            for d in validated_dirs:
                r_id = d["round_id"]
                m = d["meta"]
                att_id = int(m.get("attempt_id", 1))
                if r_id > 0:
                    counts[str(r_id)] = max(int(counts.get(str(r_id), 0)), att_id)
                if r_id > st_last_round:
                    reconciled_log.append(
                        {
                            "round_id": r_id,
                            "attempt_id": att_id,
                            "model_version": m["model_version"],
                            "reconciled_at_utc": now_utc,
                            "reason": "Reconciled committed directory missing from stale or deleted checkpoint_state.json",
                        }
                    )
                    if r_id > 0:
                        state["last_attempted_round"] = max(
                            int(state.get("last_attempted_round") or 0), r_id
                        )
                if r_id not in existing_acc:
                    history.append(
                        {
                            "round_id": r_id,
                            "attempt_id": att_id,
                            "attempt_token": str(m.get("attempt_token", "")),
                            "status": "ACCEPTED",
                            "model_version": m["model_version"],
                            "parent_model_version": str(m.get("parent_model_version", "")),
                            "meta_path": str(d["meta_path"].relative_to(self.checkpoint_dir)),
                            "commit_path": str(d["commit_path"].relative_to(self.checkpoint_dir)),
                        }
                    )
                if (
                    isinstance(active_res, dict)
                    and active_res.get("status") == "RESERVED_IN_FLIGHT"
                    and int(active_res.get("round_id", -1)) == r_id
                    and int(active_res.get("attempt_id", -1)) == att_id
                ):
                    journal.append(
                        {
                            "reservation_id": active_res.get("reservation_id"),
                            "round_id": r_id,
                            "attempt_id": att_id,
                            "status": "ACCEPTED_COMMITTED",
                            "resolved_at_utc": now_utc,
                            "reconciled": True,
                        }
                    )
                    state["active_reservation"] = None
                    active_res = None

            state["round_attempt_counts"] = counts
            state["round_records"] = history
            state["reconciled_rounds"] = reconciled_log
            state["attempt_journal"] = journal
            state["last_accepted_round"] = head["round_id"]
            state["last_accepted_model_version"] = head["meta"]["model_version"]
            state["last_accepted_topology_fingerprint"] = head["meta"]["topology_fingerprint"]
            state["last_accepted_model_path"] = str(head["model_path"].relative_to(self.checkpoint_dir))
            state["last_accepted_meta_path"] = str(head["meta_path"].relative_to(self.checkpoint_dir))
            state["last_accepted_commit_path"] = str(head["commit_path"].relative_to(self.checkpoint_dir))
            state["next_expected_round_id"] = head["round_id"] + 1
            state["consecutive_rejections"] = 0
            dirty = True

        active_res = state.get("active_reservation")
        if finalize_abandoned_reservations and isinstance(active_res, dict) and active_res.get("status") == "RESERVED_IN_FLIGHT":
            now_utc = self._utc_now()
            res_rid = int(active_res["round_id"])
            res_att = int(active_res["attempt_id"])
            counts = dict(state.get("round_attempt_counts", {}))
            counts[str(res_rid)] = max(int(counts.get(str(res_rid), 0)), res_att)
            state["round_attempt_counts"] = counts
            state["last_attempted_round"] = res_rid
            last_acc = state.get("last_accepted_round")
            state["next_expected_round_id"] = int(last_acc) + 1 if last_acc is not None else 1

            abandoned_entry = {
                "reservation_id": active_res.get("reservation_id"),
                "round_id": res_rid,
                "attempt_id": res_att,
                "status": "ABANDONED_UNRESOLVED",
                "incoming_model_version": active_res.get("incoming_model_version"),
                "resolved_at_utc": now_utc,
                "privacy_accounting_note": (
                    "Attempt was durably reserved before broadcast and did not commit or reject cleanly. "
                    "Numeric attempt_id is permanently retired; C2.4 DP accountant must assume worst-case "
                    "client evaluation/release unless cryptographic non-execution is proven."
                ),
            }
            journal = list(state.get("attempt_journal", []))
            journal.append(abandoned_entry)
            state["attempt_journal"] = journal

            rejected_attempts = list(state.get("rejected_attempts", []))
            rejected_attempts.append(abandoned_entry)
            state["rejected_attempts"] = rejected_attempts
            state["active_reservation"] = None
            dirty = True

        if dirty:
            _atomic_write_json(self.state_path, state)
        return state

    def reserve_round_attempt(
        self,
        round_id: int,
        incoming_model_version: str,
        expected_client_ids: Sequence[str] = (),
        client_token_digests: Optional[Dict[str, str]] = None,
        optimizer_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Durably allocates and persists a unique attempt_id BEFORE dispatching TRAIN messages,
        preventing numeric attempt_id reuse after a mid-attempt crash while never advancing
        last_accepted_round or next_expected_round_id.
        """
        r_id = int(round_id)
        if r_id < 1:
            raise ValueError(f"reserve_round_attempt requires round_id >= 1, got {r_id}.")

        state = self.reconcile_committed_checkpoints(finalize_abandoned_reservations=True)
        last_acc = state.get("last_accepted_round")
        if last_acc is not None and r_id <= int(last_acc):
            raise RuntimeError(
                f"Cannot reserve attempt for round {r_id}: checkpoint_state already committed round {last_acc}."
            )
        last_mv = state.get("last_accepted_model_version")
        if last_mv is not None and str(incoming_model_version) != str(last_mv):
            raise RuntimeError(
                f"Cannot reserve round {r_id} attempt for incoming_model_version={incoming_model_version!r}; "
                f"last accepted model_version={last_mv!r}."
            )

        counts = dict(state.get("round_attempt_counts", {}))
        attempt_id = int(counts.get(str(r_id), 0)) + 1
        reservation_id = f"res_r{r_id:02d}_a{attempt_id:02d}_{uuid.uuid4().hex[:12]}"
        reservation = {
            "reservation_id": reservation_id,
            "status": "RESERVED_IN_FLIGHT",
            "round_id": r_id,
            "attempt_id": attempt_id,
            "incoming_model_version": str(incoming_model_version),
            "expected_client_ids": [str(c) for c in expected_client_ids],
            "client_token_digests": dict(client_token_digests or {}),
            "optimizer_config": dict(optimizer_config or {}),
            "created_at_utc": self._utc_now(),
        }
        counts[str(r_id)] = attempt_id
        state["round_attempt_counts"] = counts
        state["last_attempted_round"] = r_id
        state["active_reservation"] = reservation
        journal = list(state.get("attempt_journal", []))
        journal.append(dict(reservation))
        state["attempt_journal"] = journal
        _atomic_write_json(self.state_path, state)
        return reservation

    def get_next_attempt_id(self, round_id: int) -> int:
        state = self.reconcile_committed_checkpoints(finalize_abandoned_reservations=False)
        counts = state.get("round_attempt_counts", {})
        return int(counts.get(str(int(round_id)), 0)) + 1

    def save_accepted_checkpoint(
        self,
        booster_or_model: Any,
        round_id: int,
        parent_model_version: str,
        optimizer_config: Dict[str, Any],
        validation_metrics: Dict[str, Any],
        acceptance_reason: str,
        attempt_id: int = 1,
        attempt_token: str = "",
        reset_consecutive_rejections: bool = True,
        reservation_id: Optional[str] = None,
        client_token_digests: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Prepares, stages, cryptographically verifies, publishes with commit_marker.json,
        and atomically updates checkpoint_state.json for an accepted round.

        Idempotent if the target round directory is already validly committed with matching
        model_version, parent_model_version, topology_fingerprint, and optimizer_config;
        fails closed on any conflicting committed artifact.
        """
        r_id = int(round_id)
        att_id = int(attempt_id)
        booster = extract_booster(booster_or_model)
        model_str = booster.model_to_string()
        model_version = compute_model_version(booster)
        topo_fp = compute_booster_topology_fingerprint(booster)

        round_dir = self.checkpoint_dir / f"round_{r_id:02d}_accepted"
        state = self.reconcile_committed_checkpoints(finalize_abandoned_reservations=False)

        if round_dir.exists() and (round_dir / "commit_marker.json").exists():
            committed = self._validate_committed_round_dir(round_dir, expected_round_id=r_id, return_booster=False)
            c_meta = committed["meta"]
            same_mv = str(c_meta.get("model_version")) == str(model_version)
            same_parent = str(c_meta.get("parent_model_version")) == str(parent_model_version)
            same_fp = str(c_meta.get("topology_fingerprint")) == str(topo_fp)
            same_opt = dict(c_meta.get("optimizer_config", {})) == dict(optimizer_config)
            if same_mv and same_parent and same_fp and same_opt:
                self.reconcile_committed_checkpoints(finalize_abandoned_reservations=True)
                return c_meta
            raise RuntimeError(
                f"Accepted checkpoint directory '{round_dir}' is already committed with conflicting model/lineage "
                f"(existing mv={c_meta.get('model_version')!r}, candidate mv={model_version!r})."
            )

        prev_round = state.get("last_accepted_round")
        prev_mv = state.get("last_accepted_model_version")
        if r_id == 0:
            if prev_round is not None:
                raise RuntimeError(
                    f"Cannot overwrite initial Round 0 checkpoint when round {prev_round} is already accepted."
                )
        else:
            if prev_round is not None:
                if r_id != int(prev_round) + 1:
                    raise RuntimeError(
                        f"Accepted checkpoint round lineage error: attempted round {r_id}, "
                        f"expected {int(prev_round) + 1} (last_accepted_round={prev_round})."
                    )
                if str(parent_model_version) != str(prev_mv):
                    raise RuntimeError(
                        f"Accepted checkpoint parent_model_version lineage error: got {parent_model_version!r}, "
                        f"expected {prev_mv!r}."
                    )

        if round_dir.exists():
            shutil.rmtree(round_dir)

        staging_dir = self.checkpoint_dir / f".staging_round_{r_id:02d}_accepted_{uuid.uuid4().hex}"
        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            staged_model = staging_dir / "model.txt"
            staged_meta = staging_dir / "checkpoint_meta.json"
            staged_commit = staging_dir / "commit_marker.json"

            artifact_sha256 = _atomic_write_text(staged_model, model_str)
            dp_notice = (
                "APPLICANT-LEVEL DP (MECHANISM A, CONDITIONAL ON FIXED M0/SCHEMA)"
                if bool(optimizer_config.get("dp_enabled", False))
                else "NON-PRIVATE EXPERIMENTAL CHECKPOINT"
            )
            meta = {
                "notice": dp_notice,
                "status": "ACCEPTED",
                "round_id": r_id,
                "attempt_id": att_id,
                "attempt_token": str(attempt_token),
                "reservation_id": reservation_id,
                "client_token_digests": dict(client_token_digests or {}),
                "model_version": model_version,
                "parent_round_id": prev_round,
                "parent_model_version": str(parent_model_version),
                "topology_fingerprint": topo_fp,
                "artifact_path": str(Path(round_dir.name) / "model.txt"),
                "artifact_sha256": artifact_sha256,
                "optimizer_config": dict(optimizer_config),
                "validation_metrics": dict(validation_metrics),
                "acceptance_reason": str(acceptance_reason),
            }
            meta_sha256 = _atomic_write_json(staged_meta, meta)

            commit_marker = {
                "status": "COMMITTED",
                "round_id": r_id,
                "attempt_id": att_id,
                "attempt_token": str(attempt_token),
                "model_version": model_version,
                "parent_model_version": str(parent_model_version),
                "topology_fingerprint": topo_fp,
                "artifact_sha256": artifact_sha256,
                "meta_sha256": meta_sha256,
            }
            _atomic_write_json(staged_commit, commit_marker)

            # Verify staged artifacts before publishing
            reloaded = lgb.Booster(model_str=staged_model.read_bytes().decode("utf-8"))
            if compute_model_version(reloaded) != model_version:
                raise RuntimeError("Staged checkpoint model_version verification failed before commit.")

            atomic_replace_with_retry(staging_dir, round_dir, expected_dir_marker="commit_marker.json")
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        # Post-publish durable verification BEFORE advancing checkpoint_state.json
        pub_model = round_dir / "model.txt"
        pub_meta = round_dir / "checkpoint_meta.json"
        pub_commit = round_dir / "commit_marker.json"
        if (
            hashlib.sha256(pub_model.read_bytes()).hexdigest() != artifact_sha256
            or hashlib.sha256(pub_meta.read_bytes()).hexdigest() != meta_sha256
            or not pub_commit.exists()
        ):
            raise RuntimeError(f"Post-publish checkpoint verification failed for '{round_dir}'.")

        state["last_accepted_round"] = r_id
        state["last_accepted_model_version"] = model_version
        state["last_accepted_topology_fingerprint"] = topo_fp
        state["last_accepted_model_path"] = str(pub_model.relative_to(self.checkpoint_dir))
        state["last_accepted_meta_path"] = str(pub_meta.relative_to(self.checkpoint_dir))
        state["last_accepted_commit_path"] = str(pub_commit.relative_to(self.checkpoint_dir))
        state["next_expected_round_id"] = r_id + 1
        if r_id > 0:
            state["last_attempted_round"] = r_id
            counts = dict(state.get("round_attempt_counts", {}))
            counts[str(r_id)] = max(int(counts.get(str(r_id), 0)), att_id)
            state["round_attempt_counts"] = counts
        state["consecutive_rejections"] = (
            0 if reset_consecutive_rejections else int(state.get("consecutive_rejections", 0))
        )

        history: List[Dict[str, Any]] = list(state.get("round_records", []))
        history.append(
            {
                "round_id": r_id,
                "attempt_id": att_id,
                "attempt_token": str(attempt_token),
                "status": "ACCEPTED",
                "model_version": model_version,
                "parent_model_version": str(parent_model_version),
                "meta_path": str(pub_meta.relative_to(self.checkpoint_dir)),
                "commit_path": str(pub_commit.relative_to(self.checkpoint_dir)),
            }
        )
        state["round_records"] = history

        active_res = state.get("active_reservation")
        if isinstance(active_res, dict) and active_res.get("status") == "RESERVED_IN_FLIGHT":
            matches_res = (
                (reservation_id is not None and active_res.get("reservation_id") == reservation_id)
                or (
                    int(active_res.get("round_id", -1)) == r_id
                    and int(active_res.get("attempt_id", -1)) == att_id
                )
            )
            if matches_res:
                journal = list(state.get("attempt_journal", []))
                journal.append(
                    {
                        "reservation_id": active_res.get("reservation_id"),
                        "round_id": r_id,
                        "attempt_id": att_id,
                        "status": "ACCEPTED_COMMITTED",
                        "resolved_at_utc": self._utc_now(),
                    }
                )
                state["attempt_journal"] = journal
                state["active_reservation"] = None

        _atomic_write_json(self.state_path, state)
        return meta

    def save_rejected_round(
        self,
        round_id: int,
        status: str,
        current_accepted_model_version: str,
        topology_fingerprint: str,
        rejection_reasons: List[str],
        attempt_id: int = 1,
        attempt_token: str = "",
        details: Optional[Dict[str, Any]] = None,
        reservation_id: Optional[str] = None,
        client_token_digests: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Records a rejected or aborted attempt WITHOUT modifying or replacing the
        last accepted checkpoint pointers and WITHOUT advancing next_expected_round_id
        past last_accepted_round + 1.
        """
        r_id = int(round_id)
        att_id = int(attempt_id)
        state = self.reconcile_committed_checkpoints(finalize_abandoned_reservations=False)
        last_acc = state.get("last_accepted_round")
        preserved_next_round = int(last_acc) + 1 if last_acc is not None else 1

        rej_dir = self.checkpoint_dir / f"round_{r_id:02d}_attempt_{att_id:02d}_rejected"
        rej_path = rej_dir / "rejection_record.json"
        record = {
            "notice": "NON-PRIVATE EXPERIMENTAL REJECTION RECORD",
            "status": str(status),
            "round_id": r_id,
            "attempt_id": att_id,
            "attempt_token": str(attempt_token),
            "reservation_id": reservation_id,
            "client_token_digests": dict(client_token_digests or {}),
            "preserved_accepted_round": last_acc,
            "preserved_accepted_model_version": str(current_accepted_model_version),
            "next_expected_round_id": preserved_next_round,
            "topology_fingerprint": str(topology_fingerprint),
            "rejection_reasons": list(rejection_reasons),
            "privacy_accounting_note": (
                "C2.4 DP accountant MUST charge privacy budget for all released client DP "
                "responses in this attempt even though the candidate/round was rejected."
            ),
            "details": dict(details or {}),
        }
        _atomic_write_json(rej_path, record)

        state["next_expected_round_id"] = preserved_next_round
        state["last_attempted_round"] = r_id
        counts = dict(state.get("round_attempt_counts", {}))
        counts[str(r_id)] = max(int(counts.get(str(r_id), 0)), att_id)
        state["round_attempt_counts"] = counts
        state["consecutive_rejections"] = int(state.get("consecutive_rejections", 0)) + 1

        rejected_attempts: List[Dict[str, Any]] = list(state.get("rejected_attempts", []))
        rej_summary = {
            "round_id": r_id,
            "attempt_id": att_id,
            "attempt_token": str(attempt_token),
            "reservation_id": reservation_id,
            "status": str(status),
            "preserved_accepted_model_version": str(current_accepted_model_version),
            "rejection_path": str(rej_path.relative_to(self.checkpoint_dir)),
        }
        rejected_attempts.append(rej_summary)
        state["rejected_attempts"] = rejected_attempts

        history: List[Dict[str, Any]] = list(state.get("round_records", []))
        history.append(rej_summary)
        state["round_records"] = history

        active_res = state.get("active_reservation")
        if isinstance(active_res, dict) and active_res.get("status") == "RESERVED_IN_FLIGHT":
            matches_res = (
                (reservation_id is not None and active_res.get("reservation_id") == reservation_id)
                or (
                    int(active_res.get("round_id", -1)) == r_id
                    and int(active_res.get("attempt_id", -1)) == att_id
                )
            )
            if matches_res:
                journal = list(state.get("attempt_journal", []))
                journal.append(
                    {
                        "reservation_id": active_res.get("reservation_id"),
                        "round_id": r_id,
                        "attempt_id": att_id,
                        "status": str(status),
                        "resolved_at_utc": self._utc_now(),
                    }
                )
                state["attempt_journal"] = journal
                state["active_reservation"] = None

        _atomic_write_json(self.state_path, state)
        return record

    def load_latest_accepted_checkpoint(self) -> Tuple[lgb.Booster, Dict[str, Any], Dict[str, Any]]:
        """
        Reconciles committed round_XX_accepted directories against checkpoint_state.json,
        finalizes any abandoned in-flight attempt reservations, restores the latest committed
        accepted Booster, and verifies commit marker, SHA-256 integrity, topology, and lineage.
        Ignores incomplete .staging_* directories left by crashes.
        """
        state = self.reconcile_committed_checkpoints(finalize_abandoned_reservations=True)
        if state.get("last_accepted_model_path") is None:
            raise FileNotFoundError(f"No accepted checkpoint state found at '{self.state_path}'.")

        model_path = self.checkpoint_dir / state["last_accepted_model_path"]
        validated = self._validate_committed_round_dir(
            model_path.parent,
            expected_round_id=int(state["last_accepted_round"]) if state.get("last_accepted_round") is not None else None,
            return_booster=True,
        )
        meta = validated["meta"]
        booster = validated["booster"]
        if str(meta["model_version"]) != str(state["last_accepted_model_version"]):
            raise RuntimeError(
                f"Restored model_version mismatch: meta={meta['model_version']}, state={state['last_accepted_model_version']}."
            )
        state["next_expected_round_id"] = int(meta["round_id"]) + 1
        return booster, meta, state
