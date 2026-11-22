"""SAFARI Recovery Phase R4 — Three-Bank Delayed Verification & Original-Model Feedback Package."""

from .api import r4_verification_router
from .bank_store import BankVerificationStore
from .clock import DEFAULT_INITIAL_CLOCK_ISO, SimulatedVerificationClock
from .engine import (
    DEFAULT_R4_ROOT,
    BankScopedVerificationService,
    R4VerificationPipelineService,
    configure_r4_verification_service,
    get_r4_verification_service,
)
from .schemas import (
    APP_DELAY_TIMING_NOTE,
    APP_SIMULATED_VERIFICATION_DELAY_DAYS,
    BankIsolationViolationError,
    InvalidLifecycleTransitionError,
    NPA_NO_GROUND_TRUTH_NOTE,
    NPA_SIMULATED_MATURITY_WINDOW_DAYS,
    R4_CONTRACT_VERSION,
    VALID_LIFECYCLE_TRANSITIONS,
    VerificationLifecycleStatus,
    assert_valid_transition,
    compute_classification_outcome,
)

__all__ = [
    "APP_DELAY_TIMING_NOTE",
    "APP_SIMULATED_VERIFICATION_DELAY_DAYS",
    "BankIsolationViolationError",
    "BankScopedVerificationService",
    "BankVerificationStore",
    "DEFAULT_INITIAL_CLOCK_ISO",
    "DEFAULT_R4_ROOT",
    "InvalidLifecycleTransitionError",
    "NPA_NO_GROUND_TRUTH_NOTE",
    "NPA_SIMULATED_MATURITY_WINDOW_DAYS",
    "R4VerificationPipelineService",
    "R4_CONTRACT_VERSION",
    "SimulatedVerificationClock",
    "VALID_LIFECYCLE_TRANSITIONS",
    "VerificationLifecycleStatus",
    "assert_valid_transition",
    "compute_classification_outcome",
    "configure_r4_verification_service",
    "get_r4_verification_service",
    "r4_verification_router",
]
