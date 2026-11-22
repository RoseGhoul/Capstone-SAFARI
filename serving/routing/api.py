"""SAFARI Intelligent Bidirectional Routing Endpoints (/api/v1/soc/route/*).

Serves Policy V2 bidirectional routing strictly for the original SAFARI model families
(APP 39-feature and NPA 35-feature), with ATO and Mule excluded as NOT_INTEGRATED.
AgentDS and SynSEPA research endpoints (/api/v1/soc/research/*) were retired in
Recovery Phase R1 and archived non-destructively.

Endpoints:
  - GET  /api/v1/soc/route/policy
  - GET  /api/v1/soc/route/samples
  - POST /api/v1/soc/route/preview  (side-effect-free)
  - POST /api/v1/soc/route/analyze  (authorized live inference only; zero fabricated scores)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter

from .concept_catalog import export_concept_catalog_summary
from .feature_catalog import (
    APP_MANDATORY_FEATURES,
    NPA_MANDATORY_FEATURES,
    summarize_schema_compatibility,
)
from .router_engine import IntelligentModelRouter
from .schemas import (
    CANDIDATE_CATALOG_VERSION,
    DEFAULT_BANK_ENTRY_THRESHOLD,
    DEFAULT_COVERAGE_THRESHOLD,
    ROUTING_POLICY_VERSION,
    RouteAnalyzeRequest,
    RouteAnalyzeResponse,
    RoutePreviewRequest,
    RoutingDecisionResponse,
    ShortlistingMode,
)

SAMPLES_PATH = Path(__file__).resolve().parent / "native_samples.json"

router = APIRouter(prefix="/api/v1/soc/route", tags=["SAFARI Bidirectional Intelligent Routing"])

_app_predictor_getter: Optional[Callable[[], Any]] = None
_npa_health_getter: Optional[Callable[[], Dict[str, Any]]] = None
_npa_adapter_getter: Optional[Callable[[], Any]] = None


def configure_routing_runtime(
    *,
    app_predictor_getter: Optional[Callable[[], Any]] = None,
    npa_health_getter: Optional[Callable[[], Dict[str, Any]]] = None,
    npa_adapter_getter: Optional[Callable[[], Any]] = None,
) -> None:
    """Connects the Policy V2 router to the unified backend's live read-only model providers."""
    global _app_predictor_getter, _npa_health_getter, _npa_adapter_getter
    if app_predictor_getter is not None:
        _app_predictor_getter = app_predictor_getter
    if npa_health_getter is not None:
        _npa_health_getter = npa_health_getter
    if npa_adapter_getter is not None:
        _npa_adapter_getter = npa_adapter_getter


def get_intelligent_router(*, npa_inference_authorized: bool = False) -> IntelligentModelRouter:
    """Instantiates a read-only IntelligentModelRouter bound to live runtime providers."""
    return IntelligentModelRouter(
        app_predictor_getter=_app_predictor_getter,
        npa_health_getter=_npa_health_getter,
        npa_adapter_getter=_npa_adapter_getter,
        npa_inference_authorized=npa_inference_authorized,
    )


@router.get("/policy")
def get_routing_policy() -> Dict[str, Any]:
    """Read-only Policy V2 metadata, bidirectional thresholds, canonical concept catalog, and compatibility ceilings."""
    return {
        "routing_policy_version": ROUTING_POLICY_VERSION,
        "candidate_catalog_version": CANDIDATE_CATALOG_VERSION,
        "default_coverage_threshold": DEFAULT_COVERAGE_THRESHOLD,
        "default_bank_entry_threshold": DEFAULT_BANK_ENTRY_THRESHOLD,
        "default_shortlisting_mode": ShortlistingMode.HYBRID_ENTRY.value,
        "supported_shortlisting_modes": [m.value for m in ShortlistingMode],
        "weighted_coverage_policy": {
            "shap_weighted_coverage": "UNAVAILABLE for frozen APP/NPA baselines",
            "gain_weighted_coverage": "Informational normalized split-gain from LightGBM boosters (never hard gate, never mislabeled as SHAP)",
        },
        "models": {
            "APP": {
                "status": "LIVE_AUTHORIZED_FOR_NATIVE_SCHEMA_ONLY",
                "mandatory_features": APP_MANDATORY_FEATURES,
                "required_feature_count": 39,
            },
            "NPA": {
                "status": "RESTRICTED_ELIGIBILITY_PREVIEW_ONLY",
                "mandatory_features": NPA_MANDATORY_FEATURES,
                "required_feature_count": 35,
            },
            "ATO": {"status": "NOT_INTEGRATED", "enabled": False},
            "MULE": {"status": "NOT_INTEGRATED", "enabled": False},
        },
        "canonical_concept_catalog": export_concept_catalog_summary(),
        "schema_compatibility_ceilings": summarize_schema_compatibility(),
    }


@router.get("/samples")
def get_routing_samples() -> Dict[str, Any]:
    """Returns sanitized, strictly label-free native APP/NPA and sparse control sample events."""
    samples: List[Dict[str, Any]] = []
    if SAMPLES_PATH.is_file():
        try:
            samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
        except Exception:
            samples = []
    return {
        "routing_policy_version": ROUTING_POLICY_VERSION,
        "dataset_source": "safari_native_schema_controls (APP 39-feature & NPA 35-feature)",
        "labels_stripped": True,
        "samples": samples,
    }


@router.post("/preview", response_model=RoutingDecisionResponse)
def preview_routing(req: RoutePreviewRequest) -> RoutingDecisionResponse:
    """Side-effect-free Policy V2 bidirectional routing eligibility and shortlisting preview."""
    engine = get_intelligent_router()
    return engine.route(
        req.event,
        coverage_threshold=req.coverage_threshold,
        bank_entry_threshold=req.bank_entry_threshold,
        shortlisting_mode=req.shortlisting_mode,
    )


@router.post("/analyze", response_model=RouteAnalyzeResponse)
def analyze_with_routing(req: RouteAnalyzeRequest) -> RouteAnalyzeResponse:
    """Runs Policy V2 routing and invokes live inference ONLY for eligible, compatible,
    READY, and governance-authorized models. Never returns synthetic scores.
    """
    engine = get_intelligent_router()
    return engine.analyze(
        req.event,
        coverage_threshold=req.coverage_threshold,
        bank_entry_threshold=req.bank_entry_threshold,
        shortlisting_mode=req.shortlisting_mode,
    )
