"""SAFARI Recovery Phase R3 — Stream-to-Router Batch Execution & Query API (/api/v1/routing/r3/*).

Strictly label-free: NEVER imports VerifierLabelStore or verifier_audit.
Separates routing correctness from model accuracy and supports per-event,
per-bank, and full-stream processing with version-aware idempotency.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query, status

from serving.stream.schemas import BANK_IDS

from .stream_runner import get_r3_routing_service

r3_routing_router = APIRouter(
    prefix="/api/v1/routing/r3",
    tags=["SAFARI R3 Intelligent Routing & Original-Model Inference"],
)


@r3_routing_router.post("/process/event/{event_id}")
def process_single_stream_event(
    event_id: str,
    allow_npa_fixture_inference: bool = Query(
        default=True,
        description="Allow genuine NPA_REF_LGBM_50 execution on permitted non-sensitive synthetic contract fixtures only (never real Home Credit data).",
    ),
) -> Dict[str, Any]:
    """Routes and executes genuine original-model inference for one stream event (version-aware idempotent)."""
    res = get_r3_routing_service().process_event(
        event_id,
        allow_npa_fixture_inference=allow_npa_fixture_inference,
    )
    if res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stream event '{event_id}' not found.",
        )
    return res


@r3_routing_router.post("/process/bank/{bank_id}")
def process_bank_stream(
    bank_id: str,
    allow_npa_fixture_inference: bool = Query(default=True),
) -> Dict[str, Any]:
    """Independently processes one simulated bank's mixed event queue (client_1, client_2, or client_3)."""
    if bank_id not in BANK_IDS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown bank_id '{bank_id}'. Expected one of {list(BANK_IDS)}.",
        )
    return get_r3_routing_service().process_bank(
        bank_id,
        allow_npa_fixture_inference=allow_npa_fixture_inference,
    )


@r3_routing_router.post("/process/stream")
def process_entire_mixed_stream(
    bank_id: str = Query(default="ALL", description="ALL or one bank_id (client_1, client_2, client_3)"),
    allow_npa_fixture_inference: bool = Query(default=True),
) -> Dict[str, Any]:
    """Processes the full R2.1 mixed event stream (or a single bank) through Policy V2 and original models."""
    target_bank = None if bank_id.upper() == "ALL" else bank_id
    if target_bank is not None and target_bank not in BANK_IDS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown bank_id '{bank_id}'. Expected ALL or one of {list(BANK_IDS)}.",
        )
    return get_r3_routing_service().process_stream(
        bank_id=target_bank,
        allow_npa_fixture_inference=allow_npa_fixture_inference,
    )


@r3_routing_router.get("/decisions")
def list_routing_decisions(
    bank_id: str = Query(default="ALL"),
    model_family: str = Query(default="ALL", description="ALL, APP, NPA, or NONE"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
) -> Dict[str, Any]:
    """Queries persisted R3 routing decisions (label-free)."""
    return get_r3_routing_service().store.query_records(
        bank_id=bank_id,
        model_family=model_family,
        page=page,
        page_size=page_size,
    )


@r3_routing_router.get("/predictions")
def list_executed_predictions(
    bank_id: str = Query(default="ALL"),
    model_family: str = Query(default="ALL", description="ALL, APP, or NPA (never combined into cross-task scores)"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
) -> Dict[str, Any]:
    """Queries persisted genuine model predictions (APP and NPA kept strictly separate)."""
    return get_r3_routing_service().store.query_records(
        bank_id=bank_id,
        model_family=model_family,
        executed_only=True,
        page=page,
        page_size=page_size,
    )


@r3_routing_router.get("/abstentions")
def list_abstentions(
    bank_id: str = Query(default="ALL"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
) -> Dict[str, Any]:
    """Queries persisted abstentions with explicit reason codes and failed eligibility gates."""
    return get_r3_routing_service().store.query_records(
        bank_id=bank_id,
        abstained_only=True,
        page=page,
        page_size=page_size,
    )


@r3_routing_router.get("/summary")
def get_r3_routing_summary() -> Dict[str, Any]:
    """Returns label-free routing and execution summary by bank and original model family."""
    return get_r3_routing_service().store.get_summary()
