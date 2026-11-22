"""Reusable Bank-Isolated Simulation Storage, State Machine & Verification Delay Utilities.

AgentDS-specific replay engine, verifier, and /api/v1/soc/research/simulation endpoints
were retired in Recovery Phase R1 and archived under archive/retired_agentds_synsepa/.
"""

from .causality import (
    ALLOWED_REPLAY_PARTITION,
    APP_VERIFICATION_DELAY_DAYS,
    CAUSALITY_PROSPECTIVE,
    CAUSALITY_RETROSPECTIVE,
    MODEL_DELAY_DAYS,
    NPA_VERIFICATION_DELAY_DAYS,
    PROHIBITED_REPLAY_PARTITIONS,
    compute_verification_due_at,
    format_iso_timestamp,
    get_verification_delay_days,
    parse_iso_timestamp,
)
from .state_machine import (
    ClassificationOutcome,
    FeedbackLifecycleState,
    InvalidStateTransitionError,
    compute_classification_outcome,
    validate_transition,
)
from .storage import (
    BankLocalFeedbackStore,
    DEFAULT_SIMULATION_STORAGE_ROOT,
    OrchestratorStateStore,
)

__all__ = [
    "ALLOWED_REPLAY_PARTITION",
    "APP_VERIFICATION_DELAY_DAYS",
    "BankLocalFeedbackStore",
    "CAUSALITY_PROSPECTIVE",
    "CAUSALITY_RETROSPECTIVE",
    "ClassificationOutcome",
    "DEFAULT_SIMULATION_STORAGE_ROOT",
    "FeedbackLifecycleState",
    "InvalidStateTransitionError",
    "MODEL_DELAY_DAYS",
    "NPA_VERIFICATION_DELAY_DAYS",
    "OrchestratorStateStore",
    "PROHIBITED_REPLAY_PARTITIONS",
    "compute_classification_outcome",
    "compute_verification_due_at",
    "format_iso_timestamp",
    "get_verification_delay_days",
    "parse_iso_timestamp",
    "validate_transition",
]
