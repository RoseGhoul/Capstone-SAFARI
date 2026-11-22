"""SAFARI Recovery Phase R4 — Delayed Verification & Three-Bank Feedback API (/api/v1/verification/r4/*).

Strict access-control guarantees:
  - Public operational endpoints (/clock, /summary, /pending, /banks/{bank_id}/summary) expose
    ONLY label-free operational counts and simulated clock state.
  - Privileged verification operations (/verify, /results, /banks/{bank_id}/results,
    /banks/{bank_id}/feedback/export-readiness) fail closed with HTTP 403 unless the
    `X-Safari-Verifier-Token` header matches `VERIFIER_PRIVILEGED_TOKEN`.
  - Bank-scoped isolation enforced via BankScopedVerificationService.
  - Pure local Python/FastAPI (zero Kafka, zero FL execution).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Header, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field

from serving.stream.label_store import VerifierAccessDeniedError
from serving.stream.schemas import BANK_IDS

from .engine import get_r4_verification_service
from .schemas import BankIsolationViolationError

r4_verification_router = APIRouter(
    prefix="/api/v1/verification/r4",
    tags=["SAFARI R4 Three-Bank Delayed Verification & Feedback"],
)


class ClockAdvanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    days: int = Field(default=0, ge=0, le=365)
    hours: int = Field(default=0, ge=0, le=8760)
    minutes: int = Field(default=0, ge=0, le=525600)
    target_time_utc: Optional[str] = Field(default=None)
    note: Optional[str] = Field(default=None, max_length=256)


@r4_verification_router.get("/clock")
def inspect_simulated_clock() -> Dict[str, Any]:
    """Returns current deterministic simulated verification clock state (strictly label-free)."""
    return get_r4_verification_service().clock.get_state()


@r4_verification_router.post("/clock/advance")
def advance_simulated_clock(req: ClockAdvanceRequest) -> Dict[str, Any]:
    """Deterministically advances the simulated verification clock and marks due APP records VERIFICATION_DUE."""
    try:
        return get_r4_verification_service().advance_clock_and_refresh_due(
            days=req.days,
            hours=req.hours,
            minutes=req.minutes,
            target_time_utc=req.target_time_utc,
            note=req.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@r4_verification_router.post("/ingest")
def ingest_persisted_r3_predictions(
    bank_id: str = Query(default="ALL", description="ALL or one simulated bank (client_1, client_2, client_3)"),
) -> Dict[str, Any]:
    """Prediction-first ingestion of persisted R3 predictions into isolated bank-local verification stores."""
    target = None if bank_id.upper() == "ALL" else bank_id
    if target is not None and target not in BANK_IDS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown bank_id '{bank_id}'.")
    return get_r4_verification_service().ingest_r3_predictions(bank_id=target)


@r4_verification_router.get("/summary")
def get_r4_public_summary() -> Dict[str, Any]:
    """Returns strictly label-free operational verification & eligibility summary across all 3 banks."""
    return get_r4_verification_service().get_public_summary()


@r4_verification_router.get("/pending")
def get_pending_verification_counts() -> Dict[str, Any]:
    """Returns strictly label-free pending and due verification counts per bank."""
    summary = get_r4_verification_service().get_public_summary()
    return {
        "simulated_clock_utc": summary["simulated_clock"]["current_time_utc"],
        "labels_exposed": False,
        "total_app_pending_verification": summary["totals"]["app_pending_verification"],
        "total_app_verification_due": summary["totals"]["app_verification_due"],
        "per_bank": {
            b: {
                "app_pending_verification": summary["banks"][b]["APP"]["pending_verification"],
                "app_verification_due": summary["banks"][b]["APP"]["verification_due"],
                "npa_no_authorized_ground_truth": summary["banks"][b]["NPA"]["total_events"],
            }
            for b in BANK_IDS
        },
    }


@r4_verification_router.get("/banks/{bank_id}/summary")
def get_bank_public_summary(bank_id: str) -> Dict[str, Any]:
    """Returns strictly label-free bank-local verification & eligibility summary."""
    if bank_id not in BANK_IDS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown bank_id '{bank_id}'.")
    return get_r4_verification_service().get_bank_service(bank_id).get_public_summary()


@r4_verification_router.post("/verify")
def verify_due_events_privileged(
    bank_id: str = Query(default="ALL"),
    x_safari_verifier_token: Optional[str] = Header(default=None, alias="X-Safari-Verifier-Token"),
) -> Dict[str, Any]:
    """Privileged endpoint releasing original APP labels ONLY for VERIFICATION_DUE records."""
    target = None if bank_id.upper() == "ALL" else bank_id
    if target is not None and target not in BANK_IDS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown bank_id '{bank_id}'.")
    try:
        return get_r4_verification_service().verify_due_events(
            verifier_token=x_safari_verifier_token or "",
            bank_id=target,
        )
    except VerifierAccessDeniedError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))


@r4_verification_router.get("/results")
def get_privileged_verification_results(
    bank_id: str = Query(default="ALL"),
    x_safari_verifier_token: Optional[str] = Header(default=None, alias="X-Safari-Verifier-Token"),
) -> Dict[str, Any]:
    """Privileged report returning genuine APP TP/TN/FP/FN outcomes and metrics (fail-closed without verifier token)."""
    target = None if bank_id.upper() == "ALL" else bank_id
    if target is not None and target not in BANK_IDS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown bank_id '{bank_id}'.")
    try:
        return get_r4_verification_service().get_privileged_verification_report(
            verifier_token=x_safari_verifier_token or "",
            bank_id=target,
        )
    except VerifierAccessDeniedError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))


@r4_verification_router.get("/banks/{bank_id}/feedback/export-readiness")
def get_bank_feedback_export_readiness(
    bank_id: str,
    x_safari_verifier_token: Optional[str] = Header(default=None, alias="X-Safari-Verifier-Token"),
) -> Dict[str, Any]:
    """Privileged bank-scoped audit verifying read-only compatibility with app_fl/client/feedback_loader.py."""
    if bank_id not in BANK_IDS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown bank_id '{bank_id}'.")
    try:
        _, _, meta = get_r4_verification_service().get_bank_service(bank_id).export_readonly_app_fl_feedback(
            verifier_token=x_safari_verifier_token or "",
        )
        return meta
    except (VerifierAccessDeniedError, BankIsolationViolationError) as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
