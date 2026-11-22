"""Phase 4: Controlled Feedback Lifecycle State Machine & Classification Outcomes.

Enforces valid monotonic transitions for every model-specific prediction, blocks
duplicate label releases, prevents unauthorized Phase 4 CONSUMED_BY_FL transitions,
and computes TP/TN/FP/FN strictly after simulated label release.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, Optional


class FeedbackLifecycleState(str, Enum):
    EVENT_RECEIVED = "EVENT_RECEIVED"
    ROUTED = "ROUTED"
    PREDICTED = "PREDICTED"
    AWAITING_VERIFICATION = "AWAITING_VERIFICATION"
    SIMULATED_LABEL_RELEASED = "SIMULATED_LABEL_RELEASED"
    ELIGIBLE_FOR_FUTURE_FL = "ELIGIBLE_FOR_FUTURE_FL"
    CONSUMED_BY_FL = "CONSUMED_BY_FL"

    # Alternative terminal / non-trainable states
    INFERENCE_ABSTAINED = "INFERENCE_ABSTAINED"
    VERIFICATION_UNAVAILABLE = "VERIFICATION_UNAVAILABLE"
    INELIGIBLE_FOR_TRAINING = "INELIGIBLE_FOR_TRAINING"


class ClassificationOutcome(str, Enum):
    TRUE_POSITIVE = "TRUE_POSITIVE"
    TRUE_NEGATIVE = "TRUE_NEGATIVE"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    FALSE_NEGATIVE = "FALSE_NEGATIVE"


class InvalidStateTransitionError(ValueError):
    """Raised when an invalid or duplicate feedback lifecycle state transition is attempted."""


ALLOWED_TRANSITIONS: Dict[Optional[FeedbackLifecycleState], FrozenSet[FeedbackLifecycleState]] = {
    None: frozenset({FeedbackLifecycleState.EVENT_RECEIVED}),
    FeedbackLifecycleState.EVENT_RECEIVED: frozenset({FeedbackLifecycleState.ROUTED}),
    FeedbackLifecycleState.ROUTED: frozenset(
        {
            FeedbackLifecycleState.PREDICTED,
            FeedbackLifecycleState.INFERENCE_ABSTAINED,
        }
    ),
    FeedbackLifecycleState.PREDICTED: frozenset(
        {
            FeedbackLifecycleState.AWAITING_VERIFICATION,
            FeedbackLifecycleState.VERIFICATION_UNAVAILABLE,
        }
    ),
    FeedbackLifecycleState.AWAITING_VERIFICATION: frozenset(
        {
            FeedbackLifecycleState.SIMULATED_LABEL_RELEASED,
            FeedbackLifecycleState.VERIFICATION_UNAVAILABLE,
        }
    ),
    FeedbackLifecycleState.SIMULATED_LABEL_RELEASED: frozenset(
        {
            FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL,
            FeedbackLifecycleState.INELIGIBLE_FOR_TRAINING,
        }
    ),
    FeedbackLifecycleState.ELIGIBLE_FOR_FUTURE_FL: frozenset(
        {
            FeedbackLifecycleState.CONSUMED_BY_FL,
            FeedbackLifecycleState.INELIGIBLE_FOR_TRAINING,
        }
    ),
    # Terminal states — zero outgoing transitions
    FeedbackLifecycleState.CONSUMED_BY_FL: frozenset(),
    FeedbackLifecycleState.INFERENCE_ABSTAINED: frozenset(),
    FeedbackLifecycleState.VERIFICATION_UNAVAILABLE: frozenset(),
    FeedbackLifecycleState.INELIGIBLE_FOR_TRAINING: frozenset(),
}


def validate_transition(
    from_state: Optional[FeedbackLifecycleState],
    to_state: FeedbackLifecycleState,
    *,
    allow_fl_consumption: bool = False,
) -> None:
    """Validates a lifecycle state transition and enforces Phase 4 FL-consumption lock."""
    if to_state == FeedbackLifecycleState.CONSUMED_BY_FL and not allow_fl_consumption:
        raise InvalidStateTransitionError(
            "Transition to CONSUMED_BY_FL is prohibited in Phase 4 (no FL training round may execute)."
        )
    allowed = ALLOWED_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        prev_label = from_state.value if from_state is not None else "NONE"
        raise InvalidStateTransitionError(
            f"Invalid feedback lifecycle transition: {prev_label} -> {to_state.value}. "
            f"Allowed next states: {sorted(s.value for s in allowed)}"
        )


def compute_classification_outcome(predicted_class: int, observed_label: int) -> ClassificationOutcome:
    """Computes TP/TN/FP/FN strictly from binary predicted_class and released observed_label."""
    if predicted_class not in (0, 1) or observed_label not in (0, 1):
        raise ValueError(
            f"Binary predicted_class and observed_label required; got pred={predicted_class!r}, obs={observed_label!r}"
        )
    if predicted_class == 1 and observed_label == 1:
        return ClassificationOutcome.TRUE_POSITIVE
    if predicted_class == 0 and observed_label == 0:
        return ClassificationOutcome.TRUE_NEGATIVE
    if predicted_class == 1 and observed_label == 0:
        return ClassificationOutcome.FALSE_POSITIVE
    return ClassificationOutcome.FALSE_NEGATIVE
