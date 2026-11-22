"""SAFARI Recovery Phase R2.1 — Read-Only Label-Free Mixed Event Stream API (/api/v1/stream/*).

Strict guarantees:
  - Exposes ONLY label-free event envelopes, configuration, previews, per-bank queues, and provenance.
  - NEVER imports or queries VerifierLabelStore.
  - Keeps retired AgentDS/SynSEPA endpoints inactive and original APP/NPA serving unchanged.
  - Pure local Python/FastAPI implementation (no Kafka).
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query, status

from .builder import get_stream_service
from .schemas import BANK_IDS, PaginatedStreamEventsResponse, UnifiedEventEnvelope

stream_router = APIRouter(
    prefix="/api/v1/stream",
    tags=["SAFARI R2.1 Test-Origin Mixed APP/NPA Banking Event Stream"],
)


@stream_router.get("/config")
def get_stream_config() -> Dict[str, Any]:
    """Returns deterministic mixed-stream configuration, seed, NPA authorization posture, and disclosures."""
    return get_stream_service().get_config_summary()


@stream_router.get("/summary")
def get_stream_summary() -> Dict[str, Any]:
    """Returns schema, partition-provenance, per-bank distribution, and FL exposure counts (strictly label-free)."""
    return get_stream_service().get_summary()


@stream_router.get("/banks")
def get_stream_banks() -> Dict[str, Any]:
    """Returns label-free per-bank APP/NPA/negative-control distribution across client_1, client_2, client_3."""
    return get_stream_service().get_bank_summary()


@stream_router.get("/banks/{bank_id}/events", response_model=PaginatedStreamEventsResponse)
def list_bank_stream_events(
    bank_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=250),
    domain: str = Query(default="ALL"),
    include_negative_controls: bool = Query(default=True),
) -> PaginatedStreamEventsResponse:
    """Returns paginated label-free event queue for one simulated bank (client_1, client_2, or client_3)."""
    if bank_id not in BANK_IDS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown simulated bank '{bank_id}'. Expected one of {list(BANK_IDS)}.",
        )
    res = get_stream_service().list_events(
        page=page,
        page_size=page_size,
        domain=domain,
        bank_id=bank_id,
        include_negative_controls=include_negative_controls,
    )
    return PaginatedStreamEventsResponse(**res)


@stream_router.get("/partitions")
def get_stream_partitions() -> Dict[str, Any]:
    """Returns strictly label-free experiment partition allocations and disjointness verification."""
    return get_stream_service().get_partition_summary()


@stream_router.get("/preview")
def get_stream_preview(
    limit: int = Query(default=12, ge=1, le=100, description="Number of interleaved preview events to return"),
) -> Dict[str, Any]:
    """Returns a compact label-free preview of the interleaved APP/NPA/negative-control queue."""
    return get_stream_service().get_preview(limit=limit)


@stream_router.get("/events", response_model=PaginatedStreamEventsResponse)
def list_stream_events(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=250),
    domain: str = Query(default="ALL", description="ALL, PAYMENT_TRANSACTION, CREDIT_RISK_APPLICATION, UNSUPPORTED_DOMAIN"),
    partition_role: str = Query(default="ALL", description="Filter by original PartitionRole or ALL"),
    experiment_partition_role: str = Query(default="ALL", description="Filter by R2.1 ExperimentPartitionRole or ALL"),
    bank_id: str = Query(default="ALL", description="ALL, client_1, client_2, client_3"),
    include_negative_controls: bool = Query(default=True),
) -> PaginatedStreamEventsResponse:
    """Returns paginated label-free UnifiedEventEnvelope records from the deterministic mixed queue."""
    res = get_stream_service().list_events(
        page=page,
        page_size=page_size,
        domain=domain,
        partition_role=partition_role,
        experiment_partition_role=experiment_partition_role,
        bank_id=bank_id,
        include_negative_controls=include_negative_controls,
    )
    return PaginatedStreamEventsResponse(**res)


@stream_router.get("/events/{event_id}", response_model=UnifiedEventEnvelope)
def get_stream_event(event_id: str) -> UnifiedEventEnvelope:
    """Retrieves one label-free UnifiedEventEnvelope by its stable event_id."""
    ev = get_stream_service().get_event(event_id)
    if ev is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stream event '{event_id}' not found.",
        )
    return ev


@stream_router.get("/events/{event_id}/provenance")
def get_stream_event_provenance(event_id: str) -> Dict[str, Any]:
    """Returns partition provenance, schema validation state, and permitted future uses (label-free)."""
    prov = get_stream_service().get_event_provenance(event_id)
    if prov is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Stream event '{event_id}' not found.",
        )
    return prov
