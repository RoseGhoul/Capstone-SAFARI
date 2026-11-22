"""SAFARI Recovery Phase R4 — Deterministic Simulated Verification Clock.

Manages a monotonically non-decreasing UTC simulation clock persisted separately from
ground-truth labels and live routing. Advancing the clock is reproducible and idempotent,
and never moves backwards.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schemas import APP_DELAY_TIMING_NOTE, APP_SIMULATED_VERIFICATION_DELAY_DAYS

DEFAULT_INITIAL_CLOCK_ISO = "2026-11-01T12:00:00Z"


def parse_utc(ts: str) -> datetime:
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class SimulatedVerificationClock:
    """Deterministic, monotonically non-decreasing simulated clock for R4 delayed verification."""

    def __init__(self, state_path: Path, *, initial_time_utc: str = DEFAULT_INITIAL_CLOCK_ISO) -> None:
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._initial_time_utc = format_utc(parse_utc(initial_time_utc))
        if not self.state_path.is_file():
            self._save_state(
                {
                    "current_time_utc": self._initial_time_utc,
                    "initial_time_utc": self._initial_time_utc,
                    "advancement_count": 0,
                    "app_verification_delay_days": APP_SIMULATED_VERIFICATION_DELAY_DAYS,
                    "timing_semantics_note": APP_DELAY_TIMING_NOTE,
                    "history": [
                        {
                            "action": "INITIALIZE",
                            "time_utc": self._initial_time_utc,
                            "delta_hours": 0.0,
                            "note": "Initialized deterministic R4 simulated verification clock.",
                        }
                    ],
                }
            )

    def _load_state(self) -> Dict[str, Any]:
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _save_state(self, state: Dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def current_time_iso(self) -> str:
        return str(self._load_state()["current_time_utc"])

    def current_datetime(self) -> datetime:
        return parse_utc(self.current_time_iso())

    def get_state(self) -> Dict[str, Any]:
        return self._load_state()

    def advance_by(
        self,
        *,
        days: int = 0,
        hours: int = 0,
        minutes: int = 0,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Advances simulated time monotonically. Zero delta is a safe idempotent no-op."""
        if days < 0 or hours < 0 or minutes < 0:
            raise ValueError("Simulated verification clock cannot move backwards.")
        state = self._load_state()
        cur_dt = parse_utc(state["current_time_utc"])
        delta = timedelta(days=days, hours=hours, minutes=minutes)
        if delta.total_seconds() == 0:
            return state
        new_dt = cur_dt + delta
        new_iso = format_utc(new_dt)
        state["current_time_utc"] = new_iso
        state["advancement_count"] = int(state.get("advancement_count", 0)) + 1
        history: List[Dict[str, Any]] = list(state.get("history", []))
        history.append(
            {
                "action": "ADVANCE",
                "from_time_utc": format_utc(cur_dt),
                "time_utc": new_iso,
                "delta_hours": round(delta.total_seconds() / 3600.0, 4),
                "note": note or f"Advanced simulated clock by {days}d {hours}h {minutes}m.",
            }
        )
        state["history"] = history
        self._save_state(state)
        return state

    def advance_to(self, target_time_utc: str, *, note: Optional[str] = None) -> Dict[str, Any]:
        """Advances clock to target_time_utc (idempotent if already at target; rejects backwards jump)."""
        target_dt = parse_utc(target_time_utc)
        state = self._load_state()
        cur_dt = parse_utc(state["current_time_utc"])
        if target_dt < cur_dt:
            raise ValueError(
                f"Cannot move simulated verification clock backwards ({format_utc(target_dt)} < {format_utc(cur_dt)})."
            )
        if target_dt == cur_dt:
            return state
        delta_h = round((target_dt - cur_dt).total_seconds() / 3600.0, 4)
        new_iso = format_utc(target_dt)
        state["current_time_utc"] = new_iso
        state["advancement_count"] = int(state.get("advancement_count", 0)) + 1
        history: List[Dict[str, Any]] = list(state.get("history", []))
        history.append(
            {
                "action": "ADVANCE_TO",
                "from_time_utc": format_utc(cur_dt),
                "time_utc": new_iso,
                "delta_hours": delta_h,
                "note": note or f"Advanced simulated clock to {new_iso}.",
            }
        )
        state["history"] = history
        self._save_state(state)
        return state
