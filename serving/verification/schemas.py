"""SAFARI Recovery Phase R4 — Lifecycle State Machine & Typed Schemas for Three-Bank Delayed Verification.

Enforces valid prediction-first state transitions, strict separation of APP vs NPA
verification semantics, bank-isolation exceptions, and explicit simulated-clock provenance.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, Literal

APP_SIMULATED_VERIFICATION_DELAY_DAYS = 7
NPA_SIMULATED_MATURITY_WINDOW_DAYS = 90
R4_CONTRACT_VERSION = "safari-r4-verification-feedback-v1"

APP_DELAY_TIMING_NOTE = (
    "SIMULATED_ILLUSTRATIVE_7_DAY_APP_VERIFICATION_DELAY: Illustrative 7-day simulated delay "
    "for APP scam confirmation; NOT a true observed PaySim confirmation timestamp."
)
NPA_NO_GROUND_TRUTH_NOTE = (
    "NO_AUTHORIZED_GROUND_TRUTH: NPA stream entries are synthetic 35-feature contract fixtures "
    "while Home Credit dataset-use authorization remains UNCONFIRMED. Simulated 90-day maturity "
    "NEVER converts synthetic fixtures into verified defaults or FL feedback."
)


class VerificationLifecycleStatus(str, Enum):
    """Required R4 prediction-first verification & feedback lifecycle statuses."""

    PREDICTION_RECORDED = "PREDICTION_RECORDED"
    AWAITING_VERIFICATION = "AWAITING_VERIFICATION"
    VERIFICATION_DUE = "VERIFICATION_DUE"
    VERIFIED = "VERIFIED"
    FEEDBACK_CANDIDATE = "FEEDBACK_CANDIDATE"
    TRAINING_INELIGIBLE = "TRAINING_INELIGIBLE"
    RESERVED_FOR_FL = "RESERVED_FOR_FL"
    CONSUMED_BY_FL = "CONSUMED_BY_FL"
    NO_AUTHORIZED_GROUND_TRUTH = "NO_AUTHORIZED_GROUND_TRUTH"


# Explicit legal state-machine transitions (any illegal jump raises InvalidLifecycleTransitionError)
VALID_LIFECYCLE_TRANSITIONS: Dict[VerificationLifecycleStatus, FrozenSet[VerificationLifecycleStatus]] = {
    VerificationLifecycleStatus.PREDICTION_RECORDED: frozenset(
        {
            VerificationLifecycleStatus.AWAITING_VERIFICATION,
            VerificationLifecycleStatus.TRAINING_INELIGIBLE,
            VerificationLifecycleStatus.NO_AUTHORIZED_GROUND_TRUTH,
        }
    ),
    VerificationLifecycleStatus.AWAITING_VERIFICATION: frozenset(
        {
            VerificationLifecycleStatus.VERIFICATION_DUE,
            VerificationLifecycleStatus.TRAINING_INELIGIBLE,
        }
    ),
    VerificationLifecycleStatus.VERIFICATION_DUE: frozenset(
        {
            VerificationLifecycleStatus.VERIFIED,
            VerificationLifecycleStatus.TRAINING_INELIGIBLE,
        }
    ),
    VerificationLifecycleStatus.VERIFIED: frozenset(
        {
            VerificationLifecycleStatus.FEEDBACK_CANDIDATE,
            VerificationLifecycleStatus.TRAINING_INELIGIBLE,
        }
    ),
    VerificationLifecycleStatus.FEEDBACK_CANDIDATE: frozenset(
        {
            VerificationLifecycleStatus.RESERVED_FOR_FL,
            VerificationLifecycleStatus.TRAINING_INELIGIBLE,
        }
    ),
    VerificationLifecycleStatus.RESERVED_FOR_FL: frozenset(
        {
            VerificationLifecycleStatus.CONSUMED_BY_FL,
            VerificationLifecycleStatus.FEEDBACK_CANDIDATE,
        }
    ),
    VerificationLifecycleStatus.TRAINING_INELIGIBLE: frozenset(),
    VerificationLifecycleStatus.CONSUMED_BY_FL: frozenset(),
    VerificationLifecycleStatus.NO_AUTHORIZED_GROUND_TRUTH: frozenset(),
}

ClassificationOutcome = Literal["TP", "TN", "FP", "FN"]
FLConsumptionStatus = Literal["NOT_CONSUMED", "RESERVED_FOR_FL", "CONSUMED_BY_FL"]


class InvalidLifecycleTransitionError(ValueError):
    """Raised when an invalid R4 lifecycle state transition is attempted."""


class BankIsolationViolationError(PermissionError):
    """Raised when a bank-scoped service attempts cross-bank raw record access."""


def assert_valid_transition(
    current: VerificationLifecycleStatus,
    target: VerificationLifecycleStatus,
    *,
    event_id: str,
) -> None:
    allowed = VALID_LIFECYCLE_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise InvalidLifecycleTransitionError(
            f"Illegal R4 lifecycle transition for event '{event_id}': "
            f"{current.value} -> {target.value} (allowed: {sorted(s.value for s in allowed)})"
        )


def compute_classification_outcome(*, predicted_class: int, verified_label: int) -> ClassificationOutcome:
    """Computes genuine TP / TN / FP / FN outcome from persisted binary prediction and verified target."""
    if predicted_class == 1 and verified_label == 1:
        return "TP"
    if predicted_class == 0 and verified_label == 0:
        return "TN"
    if predicted_class == 1 and verified_label == 0:
        return "FP"
    if predicted_class == 0 and verified_label == 1:
        return "FN"
    raise ValueError(f"Invalid binary values: predicted_class={predicted_class}, verified_label={verified_label}")
