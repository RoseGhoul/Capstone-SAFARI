"""Reusable Temporal Causality Policy & Verification Delay Rules for SAFARI APP & NPA.

Provides deterministic ISO-8601 timestamp normalization, domain verification delay
schedules (7 days for APP payment fraud review; 90 days assumed maturity schedule for
NPA credit default), and causality labels without AgentDS-specific bindings.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict

# Domain verification delays (simulation schedule; not real-world bank SLAs)
APP_VERIFICATION_DELAY_DAYS = 7
NPA_VERIFICATION_DELAY_DAYS = 90

# Default allowed replay partition tag for post-baseline delayed-feedback simulation
ALLOWED_REPLAY_PARTITION = "post_baseline_feedback"
PROHIBITED_REPLAY_PARTITIONS = frozenset(
    {"baseline_train", "validation", "protected_final_test", "external_unlabeled_test"}
)

MODEL_DELAY_DAYS: Dict[str, int] = {
    "APP": APP_VERIFICATION_DELAY_DAYS,
    "NPA": NPA_VERIFICATION_DELAY_DAYS,
}

CAUSALITY_PROSPECTIVE = "CAUSALLY_PROSPECTIVE"
CAUSALITY_RETROSPECTIVE = "RETROSPECTIVE_SIMULATION_REPLAY"


def parse_iso_timestamp(ts: str) -> datetime:
    """Parses naive or UTC ISO-8601 timestamp deterministically into a naive UTC-aligned datetime."""
    cleaned = str(ts).strip()
    if not cleaned:
        raise ValueError("Timestamp cannot be empty.")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1]
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    return dt


def format_iso_timestamp(dt: datetime) -> str:
    return dt.replace(tzinfo=None, microsecond=0).isoformat()


def get_verification_delay_days(model_id: str) -> int:
    if model_id not in MODEL_DELAY_DAYS:
        raise ValueError(f"Unsupported SAFARI model_id for verification delay: {model_id!r}")
    return MODEL_DELAY_DAYS[model_id]


def compute_verification_due_at(model_id: str, event_timestamp: str) -> str:
    """Computes verification_due_at = event_timestamp + configured domain delay."""
    dt = parse_iso_timestamp(event_timestamp)
    due = dt + timedelta(days=get_verification_delay_days(model_id))
    return format_iso_timestamp(due)
