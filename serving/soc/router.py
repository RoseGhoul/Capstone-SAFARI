"""
SAFARI Stage D1-C through D1-J — FastAPI SOC MVP Router (/api/v1/soc/*).

Strictly read-only with respect to model registry administration (registry
promotion and rollback endpoints are never invoked by any SOC route).
Zero access to Home Credit raw CSVs, protected NPA partitions, PHASE_B_TEST,
governance signing keys, or protected DP privacy ledgers.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, status

from .database import SOCDatabase, compute_total_pages, utc_now_iso
from .demo_generator import (
    DEMO_SCENARIO_CATALOG,
    NPA_DATA_RIGHTS_NOTICE,
    SYNTHETIC_APP_PRESETS,
    SYNTHETIC_NPA_PRESETS,
    classify_app_severity,
    generate_scenario_records,
    score_synthetic_npa_demo,
    seed_demo_dataset,
)
from .schemas import (
    AddNoteRequest,
    AlertDetailResponse,
    AlertSeverity,
    AlertStatus,
    AnalystFeedbackRequest,
    CaseDetailResponse,
    CaseNote,
    CreateCaseRequest,
    DemoReplayRequest,
    DemoSeedRequest,
    EvaluationStatus,
    EventDomain,
    FLGovernanceResponse,
    InvestigationCase,
    ModelHealthCard,
    ModelMonitoringResponse,
    ModelPrediction,
    PaginatedAlertsResponse,
    PaginatedCasesResponse,
    PaginatedEventsResponse,
    PaginatedIncidentsResponse,
    SOCAlert,
    SOCEvent,
    SOCIncidentSummary,
    SOCOverviewKPIs,
    SOCOverviewResponse,
    UpdateAlertRequest,
    UpdateCaseRequest,
    WorkbenchAPPRequest,
    WorkbenchAPPResponse,
    WorkbenchNPADemoRequest,
    WorkbenchNPADemoResponse,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

router = APIRouter(prefix="/api/v1/soc", tags=["SAFARI SOC MVP"])

_soc_db: Optional[SOCDatabase] = None
_live_app_predictor_getter: Optional[Callable[[], Any]] = None
_live_npa_health_getter: Optional[Callable[[], Dict[str, Any]]] = None


def configure_soc_runtime(
    *,
    app_predictor_getter: Optional[Callable[[], Any]] = None,
    npa_health_getter: Optional[Callable[[], Dict[str, Any]]] = None,
    db: Optional[SOCDatabase] = None,
) -> None:
    """Wires live runtime read-only providers from serving/main.py."""
    global _live_app_predictor_getter, _live_npa_health_getter, _soc_db
    if app_predictor_getter is not None:
        _live_app_predictor_getter = app_predictor_getter
    if npa_health_getter is not None:
        _live_npa_health_getter = npa_health_getter
    if db is not None:
        _soc_db = db


def get_soc_db() -> SOCDatabase:
    global _soc_db
    if _soc_db is None:
        _soc_db = SOCDatabase()
    return _soc_db


def _safe_load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def _get_live_app_state() -> Dict[str, Any]:
    """Inspects live APP predictor & registry metadata read-only."""
    reg_index = _safe_load_json(PROJECT_ROOT / "models" / "app" / "registry_index.json") or {}
    app_b_meta = _safe_load_json(PROJECT_ROOT / "models" / "app" / "baseline" / "APP_B_v1" / "metadata.json") or {}
    app_fl1_meta = _safe_load_json(PROJECT_ROOT / "models" / "app" / "federated" / "APP_FL_v1" / "metadata.json") or {}

    deployed_ver = reg_index.get("deployed_inference_version") or "APP_B_v1"
    active_fl_cand = reg_index.get("active_fl_version") or ("APP_FL_v1" if app_fl1_meta else None)
    ready = False
    error_msg: Optional[str] = None
    thresholds: Dict[str, float] = {"strict_01_fpr": 0.998786, "standard_10_fpr": 0.001162}

    if _live_app_predictor_getter is not None:
        try:
            pred = _live_app_predictor_getter()
            if pred is not None and getattr(pred, "model", None) is not None:
                ready = True
                deployed_ver = str(getattr(pred, "model_version", deployed_ver) or deployed_ver)
                if getattr(pred, "thresholds", None):
                    thresholds = {k: float(v) for k, v in pred.thresholds.items() if isinstance(v, (int, float))}
            else:
                error_msg = "APP predictor model not currently loaded."
        except Exception as exc:
            ready = False
            error_msg = f"APP predictor unavailable: {exc}"
    else:
        error_msg = "APP predictor provider not attached."

    return {
        "ready": ready,
        "deployed_version": deployed_ver,
        "available_fl_candidate": active_fl_cand,
        "fl_candidate_deployed": bool(active_fl_cand and deployed_ver == active_fl_cand),
        "thresholds": thresholds,
        "error": error_msg,
        "registry_index": reg_index,
        "app_b_meta": app_b_meta,
        "app_fl1_meta": app_fl1_meta,
    }


def _invoke_live_app_scorer(txn_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Scores a synthetic APP transaction via the live local APPFraudPredictor."""
    if _live_app_predictor_getter is None:
        raise RuntimeError("APP predictor service is not initialized.")
    pred = _live_app_predictor_getter()
    if pred is None or getattr(pred, "model", None) is None:
        raise RuntimeError("APP predictor model is not loaded.")

    try:
        from serving.schema import TransactionInput
    except ImportError:
        from schema import TransactionInput  # type: ignore

    allowed = set(TransactionInput.model_fields.keys())
    filtered = {k: v for k, v in txn_payload.items() if k in allowed and v is not None}
    if "amount" not in filtered:
        raise ValueError("Synthetic transaction payload requires 'amount'.")
    txn_obj = TransactionInput(**filtered)
    res = pred.predict(txn_obj)
    thresholds = getattr(pred, "thresholds", None) or {}
    strict_thr = float(thresholds.get("strict_01_fpr", 0.998786))
    std_thr = float(thresholds.get("standard_10_fpr", 0.001162))
    return {
        "model_version": res.model_version,
        "fraud_probability": float(res.fraud_probability),
        "risk_level": res.risk_level,
        "decision": res.decision,
        "flagged_strict_01_fpr": bool(res.flagged_strict_01_fpr),
        "flagged_standard_10_fpr": bool(res.flagged_standard_10_fpr),
        "threshold_strict_01_fpr": strict_thr,
        "threshold_standard_10_fpr": std_thr,
        "key_risk_drivers": list(res.key_risk_drivers or []),
    }


def _build_model_cards(db: SOCDatabase) -> List[ModelHealthCard]:
    app_state = _get_live_app_state()
    last_inf = db.get_last_inference_by_model()

    npa_demo_only = os.environ.get("SAFARI_SOC_DEMO_ONLY", "false").lower() in ("1", "true", "yes")
    npa_ref_health: Dict[str, Any] = {"ready": False, "status": "disabled"}
    if not npa_demo_only and _live_npa_health_getter is not None:
        try:
            npa_ref_health = _live_npa_health_getter() or {}
        except Exception as exc:
            npa_ref_health = {"ready": False, "status": "unavailable", "error": str(exc)}

    npa_ref_ready = bool(npa_ref_health.get("ready", False)) and not npa_demo_only

    app_b_metrics = (app_state["app_b_meta"].get("evaluation_metrics") or {})
    app_fl1_eval = (app_state["app_fl1_meta"].get("evaluation_metrics") or {})
    app_fl1_test_cal = app_fl1_eval.get("untouched_test_calibrated_thresholds") or {}
    app_fl1_at01 = app_fl1_test_cal.get("at_01_fpr") or {}

    app_card = ModelHealthCard(
        model_id="APP",
        model_name="Authorized Push Payment Fraud Detector",
        domain="Payment Fraud (39 Features, LightGBM)",
        model_version=app_state["deployed_version"],
        deployed_inference_version=app_state["deployed_version"],
        available_fl_candidate=app_state["available_fl_candidate"],
        fl_candidate_deployed=app_state["fl_candidate_deployed"],
        integration_status="ONLINE_ACTIVE" if app_state["ready"] else "DEGRADED_UNAVAILABLE",
        serving_ready=app_state["ready"],
        dashboard_demo_ready=True,
        provenance=(
            "LIVE_LOCAL_BASELINE_INFERENCE"
            if app_state["deployed_version"] == "APP_B_v1"
            else f"LIVE_LOCAL_INFERENCE ({app_state['deployed_version']})"
        ),
        last_successful_inference=last_inf.get("APP"),
        availability_error=app_state["error"],
        metrics_scope_notice=(
            "Historical offline validation/test metrics shown below — NOT real-time production accuracy. "
            f"Currently deployed for inference: {app_state['deployed_version']} "
            f"(FL candidate {app_state['available_fl_candidate'] or 'None'} is registered, "
            f"{'DEPLOYED' if app_state['fl_candidate_deployed'] else 'NOT DEPLOYED'})."
        ),
        verified_historical_metrics={
            "deployed_baseline_APP_B_v1": {
                "roc_auc": app_b_metrics.get("roc_auc", 0.996663),
                "pr_auc": app_b_metrics.get("pr_auc", 0.85668),
                "recall_at_01_fpr": app_b_metrics.get("recall_at_01_fpr", 0.93),
                "precision_at_01_fpr": app_b_metrics.get("precision_at_01_fpr", 0.9113),
                "f1_at_01_fpr": app_b_metrics.get("f1_at_01_fpr", 0.9206),
            },
            "registered_candidate_APP_FL_v1_not_deployed": {
                "val_roc_auc": app_fl1_eval.get("val_roc_auc"),
                "val_pr_auc": app_fl1_eval.get("val_pr_auc"),
                "test_calibrated_recall_at_01_fpr": app_fl1_at01.get("recall"),
                "test_calibrated_precision_at_01_fpr": app_fl1_at01.get("precision"),
                "test_calibrated_f1_at_01_fpr": app_fl1_at01.get("f1"),
                "promotion_status": app_state["app_fl1_meta"].get("promotion_status", "validated"),
            },
        },
        federated_learning_status=(
            f"Candidate {app_state['available_fl_candidate']} validated (3 simulated banks); "
            f"deployed inference remains {app_state['deployed_version']}."
        ),
        endpoint="/predict/app",
    )

    npa_card = ModelHealthCard(
        model_id="NPA",
        model_name="Non-Performing Asset Credit Risk Detector",
        domain="Credit Default Risk (35 Features, LightGBM)",
        model_version="NPA_REF_LGBM_50",
        deployed_inference_version="NPA_SYNTHETIC_DEMO_ADAPTER_v1 (SOC Demo) / NPA_REF_LGBM_50 (Local Reference)",
        available_fl_candidate="PENDING (Protected DP-FL Run 1 NOT EXECUTED)",
        fl_candidate_deployed=False,
        integration_status="SYNTHETIC_DEMO_ADAPTER_ONLY" if npa_demo_only else "REFERENCE_READY_SOC_DEMO_MOCKED",
        serving_ready=npa_ref_ready,
        dashboard_demo_ready=True,
        provenance="NON_PRIVATE_REFERENCE (Backend Reference) | SYNTHETIC_DEMONSTRATION_ONLY (SOC Dashboard)",
        last_successful_inference=last_inf.get("NPA"),
        availability_error=(
            "Public demo container excludes Home Credit-derived reference artifacts by policy."
            if npa_demo_only
            else npa_ref_health.get("error")
        ),
        metrics_scope_notice=(
            "Historical validation metrics on PHASE_B_VAL (n=41,735) belong strictly to archived "
            "reference / non-private C2.3 runs — NOT live performance and NOT a trained DP-FL model. "
            "SOC dashboard workbench uses the isolated synthetic demonstration adapter."
        ),
        verified_historical_metrics={
            "reference_NPA_REF_LGBM_50_historical_val": {
                "roc_auc": 0.738877,
                "pr_auc": 0.224853,
                "weighted_log_loss": 0.608930,
                "calibrated": False,
            },
            "historical_nonprivate_C2_3_stage_b_3r_val": {
                "roc_auc": 0.740559,
                "pr_auc": 0.226510,
                "weighted_log_loss": 0.601008,
                "privacy": "NON_PRIVATE_EXPERIMENTAL",
            },
            "dp_fl_final_candidate": "NOT_TRAINED_PENDING_AUTHORIZATION_AND_DATA_RIGHTS",
        },
        federated_learning_status=(
            "DP-FL Mechanism A verified synthetically; Final Protected DP-FL Run 1: PENDING (NOT EXECUTED)."
        ),
        data_rights_notice=NPA_DATA_RIGHTS_NOTICE,
        endpoint="/api/v1/soc/workbench/npa-demo (Synthetic Demo) | /api/v1/npa/predict (Local Reference)",
    )

    ato_artifact_exists = (
        PROJECT_ROOT / "New_ATO_Dataset" / "New_ATO_Dataset" / "trained_models_v2" / "xgboost_improved_fraud_model.json"
    ).is_file()
    ato_card = ModelHealthCard(
        model_id="ATO",
        model_name="Account Takeover Detector",
        domain="Session & Credential Takeover (34 Features, XGBoost Offline Artifact)",
        model_version=None,
        deployed_inference_version=None,
        available_fl_candidate=None,
        fl_candidate_deployed=False,
        integration_status="OFFLINE_ARTIFACT_ONLY" if ato_artifact_exists else "PENDING_INTEGRATION",
        serving_ready=False,
        dashboard_demo_ready=False,
        provenance="OFFLINE_ARTIFACT_NOT_INTEGRATED",
        last_successful_inference=None,
        availability_error="No live /predict/ato serving adapter or verified preprocessing contract is integrated.",
        metrics_scope_notice=(
            "ATO live inference is NOT connected. Offline XGBoost artifacts exist in repository storage "
            "only and have not passed live serving integration checks. No live scores are generated."
        ),
        verified_historical_metrics={},
        federated_learning_status="NOT_STARTED",
        endpoint="/predict/ato (NOT IMPLEMENTED)",
    )

    mule_script_exists = (PROJECT_ROOT / "fodder" / "graph_ring_detection.py").is_file()
    mule_card = ModelHealthCard(
        model_id="MULE",
        model_name="Mule-Account & Transaction-Network Detector",
        domain="Graph / Ring Detection (Offline Behavioral Similarity Script)",
        model_version=None,
        deployed_inference_version=None,
        available_fl_candidate=None,
        fl_candidate_deployed=False,
        integration_status="OFFLINE_ARTIFACT_ONLY" if mule_script_exists else "PENDING_INTEGRATION",
        serving_ready=False,
        dashboard_demo_ready=False,
        provenance="OFFLINE_ARTIFACT_NOT_INTEGRATED",
        last_successful_inference=None,
        availability_error="No callable Mule graph inference API or validated transaction-ledger schema is integrated.",
        metrics_scope_notice=(
            "Mule live inference is NOT connected. Offline behavioral-similarity graph script exists only "
            "as a research prototype; no live predictions or validated serving metrics exist."
        ),
        verified_historical_metrics={},
        federated_learning_status="NOT_STARTED",
        endpoint="/predict/mule (NOT IMPLEMENTED)",
    )

    return [app_card, npa_card, ato_card, mule_card]


# =====================================================================
# Overview & Analytics
# =====================================================================
@router.get("/overview", response_model=SOCOverviewResponse)
def get_soc_overview(
    window: str = Query(default="all", description="Time window: 1h, 6h, 24h, 7d, 30d, all"),
    model: str = Query(default="ALL", description="Model filter: ALL, APP, NPA, ATO, MULE, SYSTEM"),
    severity: str = Query(default="ALL", description="Severity filter"),
    status_filter: str = Query(default="ALL", alias="status", description="Alert status filter"),
    bank_id: str = Query(default="ALL", description="Simulated bank filter: ALL, client_1, client_2, client_3"),
) -> SOCOverviewResponse:
    db = get_soc_db()
    agg = db.compute_overview(
        window=window,
        model=model,
        severity=severity,
        status=status_filter,
        bank_id=bank_id,
    )
    cards = _build_model_cards(db)
    models_online_live = sum(1 for c in cards if c.model_id == "APP" and c.serving_ready)
    models_demo_only = sum(1 for c in cards if c.model_id == "NPA" and c.dashboard_demo_ready)
    models_pending = sum(1 for c in cards if c.integration_status in ("OFFLINE_ARTIFACT_ONLY", "PENDING_INTEGRATION"))

    kpis = SOCOverviewKPIs(
        total_analyzed_events=agg["total_analyzed_events"],
        total_generated_alerts=agg["total_generated_alerts"],
        open_alerts=agg["open_alerts"],
        high_critical_alerts=agg["high_critical_alerts"],
        active_investigations=agg["active_investigations"],
        resolved_cases=agg["resolved_cases"],
        models_online_live=models_online_live,
        models_demo_only=models_demo_only,
        models_pending_integration=models_pending,
        models_total=len(cards),
    )

    return SOCOverviewResponse(
        generated_at=utc_now_iso(),
        filters_applied={
            "window": window,
            "model": model,
            "severity": severity,
            "status": status_filter,
            "bank_id": bank_id,
        },
        kpis=kpis,
        data_source_breakdown=agg["data_source_breakdown"],
        events_over_time=agg["events_over_time"],
        alerts_over_time=agg["alerts_over_time"],
        severity_distribution=agg["severity_distribution"],
        events_by_model=agg["events_by_model"],
        alerts_by_model=agg["alerts_by_model"],
        status_distribution=agg["status_distribution"],
        bank_distribution=agg["bank_distribution"],
        recent_alerts=agg["recent_alerts"],
    )


# =====================================================================
# Events
# =====================================================================
@router.get("/events", response_model=PaginatedEventsResponse)
def list_soc_events(
    model: str = Query(default="ALL"),
    event_type: str = Query(default="ALL"),
    bank_id: str = Query(default="ALL"),
    window: str = Query(default="all"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> PaginatedEventsResponse:
    db = get_soc_db()
    items, total = db.list_events(
        model=model,
        event_type=event_type,
        bank_id=bank_id,
        window=window,
        page=page,
        page_size=page_size,
    )
    return PaginatedEventsResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=compute_total_pages(total, page_size),
    )


@router.get("/events/{event_id}", response_model=SOCEvent)
def get_soc_event(event_id: str) -> SOCEvent:
    ev = get_soc_db().get_event(event_id)
    if ev is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"SOC event '{event_id}' not found.")
    return ev


# =====================================================================
# Grouped Incidents (Preserving All Underlying Alerts & Events)
# =====================================================================
@router.get("/incidents", response_model=PaginatedIncidentsResponse)
def list_soc_incidents(
    search: Optional[str] = Query(default=None),
    model: str = Query(default="ALL"),
    severity: str = Query(default="ALL"),
    status_filter: str = Query(default="ALL", alias="status"),
    bank_id: str = Query(default="ALL"),
    window: str = Query(default="all"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=1, le=100),
) -> PaginatedIncidentsResponse:
    items, total_inc, total_alerts = get_soc_db().list_incidents(
        search=search,
        model=model,
        severity=severity,
        status=status_filter,
        bank_id=bank_id,
        window=window,
        page=page,
        page_size=page_size,
    )
    return PaginatedIncidentsResponse(
        items=items,
        total=total_inc,
        total_underlying_alerts=total_alerts,
        page=page,
        page_size=page_size,
        total_pages=compute_total_pages(total_inc, page_size),
    )


@router.get("/incidents/{incident_id}", response_model=SOCIncidentSummary)
def get_soc_incident_detail(incident_id: str) -> SOCIncidentSummary:
    inc = get_soc_db().get_incident_detail(incident_id)
    if inc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"SOC incident '{incident_id}' not found.",
        )
    return inc


# =====================================================================
# Alerts
# =====================================================================
@router.get("/alerts", response_model=PaginatedAlertsResponse)
def list_soc_alerts(
    search: Optional[str] = Query(default=None),
    model: str = Query(default="ALL"),
    severity: str = Query(default="ALL"),
    status_filter: str = Query(default="ALL", alias="status"),
    bank_id: str = Query(default="ALL"),
    window: str = Query(default="all"),
    sort_by: str = Query(default="timestamp"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=15, ge=1, le=100),
) -> PaginatedAlertsResponse:
    db = get_soc_db()
    items, total = db.list_alerts(
        search=search,
        model=model,
        severity=severity,
        status=status_filter,
        bank_id=bank_id,
        window=window,
        sort_by=sort_by,
        sort_dir=sort_dir,
        page=page,
        page_size=page_size,
    )
    return PaginatedAlertsResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=compute_total_pages(total, page_size),
    )


@router.get("/alerts/{alert_id}", response_model=AlertDetailResponse)
def get_soc_alert_detail(alert_id: str) -> AlertDetailResponse:
    detail = get_soc_db().get_alert_detail(alert_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"SOC alert '{alert_id}' not found.")
    return AlertDetailResponse(**detail)


@router.patch("/alerts/{alert_id}", response_model=SOCAlert)
def patch_soc_alert(alert_id: str, req: UpdateAlertRequest) -> SOCAlert:
    updated = get_soc_db().update_alert(
        alert_id,
        status=req.status,
        assigned_analyst=req.assigned_analyst,
        reason=req.reason,
        changed_by=req.changed_by,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"SOC alert '{alert_id}' not found.")
    return updated


# =====================================================================
# Investigation Cases & Notes
# =====================================================================
@router.get("/cases", response_model=PaginatedCasesResponse)
def list_soc_cases(
    status_filter: str = Query(default="ALL", alias="status"),
    assigned_to: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> PaginatedCasesResponse:
    items, total = get_soc_db().list_cases(
        status=status_filter,
        assigned_to=assigned_to,
        page=page,
        page_size=page_size,
    )
    return PaginatedCasesResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=compute_total_pages(total, page_size),
    )


@router.post("/cases", response_model=InvestigationCase, status_code=status.HTTP_201_CREATED)
def create_soc_case(req: CreateCaseRequest) -> InvestigationCase:
    try:
        case_obj, _ = get_soc_db().create_case(
            alert_id=req.alert_id,
            assigned_to=req.assigned_to,
            initial_note=req.initial_note,
            created_by=req.created_by,
        )
        return case_obj
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@router.get("/cases/{case_id}", response_model=CaseDetailResponse)
def get_soc_case_detail(case_id: str) -> CaseDetailResponse:
    detail = get_soc_db().get_case_detail(case_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Investigation case '{case_id}' not found.")
    return CaseDetailResponse(**detail)


@router.patch("/cases/{case_id}", response_model=InvestigationCase)
def patch_soc_case(case_id: str, req: UpdateCaseRequest) -> InvestigationCase:
    updated = get_soc_db().update_case(
        case_id,
        status=req.status,
        assigned_to=req.assigned_to,
        disposition=req.disposition,
        reason=req.reason,
        changed_by=req.changed_by,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Investigation case '{case_id}' not found.")
    return updated


@router.post("/cases/{case_id}/notes", response_model=CaseNote, status_code=status.HTTP_201_CREATED)
def add_soc_case_note(case_id: str, req: AddNoteRequest) -> CaseNote:
    note = get_soc_db().add_case_note(case_id, author=req.author, content=req.content)
    if note is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Investigation case '{case_id}' not found.")
    return note


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
def submit_soc_analyst_feedback(req: AnalystFeedbackRequest) -> Dict[str, Any]:
    """Records analyst triage feedback strictly inside the isolated SOC demo SQLite DB."""
    try:
        return get_soc_db().record_analyst_feedback(
            event_id=req.event_id,
            alert_id=req.alert_id,
            case_id=req.case_id,
            model_id=req.model_id,
            verdict=req.verdict,
            analyst_id=req.analyst_id,
            notes=req.notes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


# =====================================================================
# Model Monitoring & FL Governance (Strictly Read-Only)
# =====================================================================
@router.get("/models", response_model=ModelMonitoringResponse)
def get_soc_models() -> ModelMonitoringResponse:
    db = get_soc_db()
    return ModelMonitoringResponse(
        generated_at=utc_now_iso(),
        demo_mode_banner=(
            "LOCAL SOC DEMO MODE — Registry promotion/rollback is disabled in the dashboard. "
            "Historical validation metrics are explicitly separated from live inference."
        ),
        models=_build_model_cards(db),
    )


@router.get("/governance", response_model=FLGovernanceResponse)
def get_fl_governance() -> FLGovernanceResponse:
    app_state = _get_live_app_state()
    app_fl1 = app_state["app_fl1_meta"] or {}
    eval_m = app_fl1.get("evaluation_metrics") or {}
    agg_details = eval_m.get("aggregation_details") or {}
    test_cal = eval_m.get("untouched_test_calibrated_thresholds") or {}
    test_fixed = eval_m.get("untouched_test_fixed_thresholds") or {}

    return FLGovernanceResponse(
        generated_at=utc_now_iso(),
        read_only_notice=(
            "READ-ONLY GOVERNANCE VIEW — Signing keys, trusted-key installation, protected authorization "
            "receipts, privacy-ledger mutations, and model registry promotions are NOT exposed in the SOC UI."
        ),
        app_federation={
            "deployed_inference_version": app_state["deployed_version"],
            "active_fl_candidate": app_state["available_fl_candidate"] or "APP_FL_v1",
            "fl_candidate_deployed": app_state["fl_candidate_deployed"],
            "deployment_distinction_notice": (
                f"Trained FL candidate {app_state['available_fl_candidate'] or 'APP_FL_v1'} is validated in the registry, "
                f"but actual deployed inference remains {app_state['deployed_version']}."
            ),
            "federation_topology": "Three-client non-IID simulated bank federation (client_1, client_2, client_3)",
            "training_method": app_fl1.get("training_method", "FedGBDT-Hybrid (Hessian Leaf Refit + Weighted Residual Trees)"),
            "training_round": app_fl1.get("training_round", 1),
            "client_count": app_fl1.get("client_count", 3),
            "training_sample_count": app_fl1.get("training_sample_count", 159567),
            "positive_sample_count": app_fl1.get("positive_sample_count", 8127),
            "promotion_status": app_fl1.get("promotion_status", "validated"),
            "aggregation_details": agg_details,
            "verified_historical_metrics": {
                "scope": "Historical offline validation & held-out test evaluation (NOT live telemetry)",
                "val_roc_auc": eval_m.get("val_roc_auc", 0.998221),
                "val_pr_auc": eval_m.get("val_pr_auc", 0.961052),
                "test_roc_auc": test_cal.get("roc_auc", 0.997645),
                "test_pr_auc": test_cal.get("pr_auc", 0.848497),
                "test_calibrated_01_fpr": test_cal.get("at_01_fpr", {}),
                "test_fixed_01_fpr": test_fixed.get("at_01_fpr", {}),
            },
        },
        npa_federation={
            "simulation_topology": "Three simulated non-IID banks (client_1, client_2, client_3 — NOT independent real banks)",
            "architecture": "Fixed-topology 50-tree (1,248-leaf) LightGBM + Flower 1.39 Message API sufficient-statistics aggregation",
            "reference_model": {
                "model_id": "NPA_REF_LGBM_50",
                "provenance": "NON_PRIVATE_REFERENCE",
                "calibrated": False,
                "scale_pos_weight": "35701 / 3251 (≈ 10.981544)",
                "historical_val_roc_auc": 0.738877,
                "historical_val_pr_auc": 0.224853,
                "historical_val_weighted_log_loss": 0.608930,
            },
            "historical_nonprivate_fl_result": {
                "experiment": "C2.3 Stage B (3-round non-private FL)",
                "provenance": "NON-PRIVATE EXPERIMENTAL",
                "val_roc_auc": 0.740559,
                "val_pr_auc": 0.226510,
                "val_weighted_log_loss": 0.601008,
            },
            "dp_verification_status": {
                "mechanism": "separate_clip_split_gaussian",
                "dp_clip_grad": 8.0,
                "dp_clip_hess": "35701 / 13004 (≈ 2.745386)",
                "dp_grad_rdp_share": 0.85,
                "dp_hess_rdp_share": 0.15,
                "accountant": "rdp_dense_grid_257",
                "delta": 1e-5,
                "rng_mode": "csprng_os",
                "synthetic_rehearsal_status": "VERIFIED (C2.4B-2P-R3 / C2.4B-2H / C2.4B-3A)",
            },
            "protected_run_1_status": "NOT_EXECUTED (PENDING HUMAN AUTHORIZATION & DATASET-RIGHTS RESOLUTION)",
            "projected_privacy_expenditure_not_spent": {
                "is_projection_only": True,
                "actual_privacy_spent": 0.0,
                "profile": "single_run_1_only (pilot_b_run_01, M_max=3 attempts)",
                "projected_add_remove_epsilon": 4.0,
                "campaign_add_remove_cap": 5.25,
                "projected_replacement_epsilon": 8.572739,
                "campaign_replacement_cap": 11.30,
                "delta": 1e-5,
                "caveats": [
                    "PROJECTION ONLY — Zero real DP privacy budget has been expended.",
                    "Conditional on fixed non-private NPA_REF_LGBM_50 and ReferencePreprocessor (not end-to-end DP).",
                    "Finite-precision float64 Box-Muller OS CSPRNG qualification applies.",
                    "Clients are simulated non-IID splits, not independent real banking institutions.",
                ],
            },
            "dataset_rights_status": "UNRESOLVED — Kaggle Home Credit Default Risk competition rules restrict reuse outside competition scope.",
        },
        governance_posture={
            "model_lineage": "APP_B_v1 (Deployed) -> APP_FL_v1 (Validated Candidate); NPA_REF_LGBM_50 (Reference Only, DP-FL Pending)",
            "validation_state": "APP S4 & NPA S1-R1 serving verified; ATO & Mule offline artifacts unintegrated",
            "approved_deployment_state": f"APP={app_state['deployed_version']} (Live Local), NPA=Synthetic Demo Adapter in SOC UI",
            "data_provenance_notes": NPA_DATA_RIGHTS_NOTICE,
            "privacy_accounting_status": "ZERO_PROTECTED_BUDGET_SPENT (C:\\Users\\...\\SAFARI_NPA protected ledgers uninitialized)",
            "administrative_controls": "DISABLED_IN_SOC_MVP (Read-Only)",
        },
    )


# =====================================================================
# Prediction & Explainability Workbench
# =====================================================================
@router.get("/workbench/presets")
def get_workbench_presets() -> Dict[str, Any]:
    return {
        "demo_mode": True,
        "app_presets": SYNTHETIC_APP_PRESETS,
        "npa_demo_presets": SYNTHETIC_NPA_PRESETS,
        "ato_status": "PENDING_INTEGRATION (OFFLINE_ARTIFACT_ONLY)",
        "mule_status": "PENDING_INTEGRATION (OFFLINE_ARTIFACT_ONLY)",
    }


@router.post("/workbench/app", response_model=WorkbenchAPPResponse)
def run_workbench_app(req: WorkbenchAPPRequest) -> WorkbenchAPPResponse:
    """Invokes live local APP predictor on synthetic inputs with graceful failure isolation."""
    db = get_soc_db()
    ts = utc_now_iso()
    try:
        out = _invoke_live_app_scorer(req.transaction)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"Invalid APP input: {exc}")
    except Exception as exc:
        # Isolate APP service failure gracefully without crashing SOC dashboard
        ev_id = None
        al_id = None
        if req.record_to_soc:
            ev_id = f"EVT-{uuid.uuid4().hex[:10].upper()}"
            al_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
            fail_event = SOCEvent(
                event_id=ev_id,
                event_type=EventDomain.SYSTEM_EVENT,
                timestamp=ts,
                source="LIVE_APP_WORKBENCH",
                bank_id=req.bank_id,
                model_id="APP",
                model_version="UNAVAILABLE",
                model_provenance="LIVE_APP_SERVICE_ERROR",
                demo_mode=True,
                evaluation_status=EvaluationStatus.SERVICE_DEGRADED,
                summary=f"APP live inference failed during workbench request: {exc}",
                payload_preview={"amount": req.transaction.get("amount"), "error": str(exc)},
                prediction=ModelPrediction(
                    model_id="APP",
                    model_version="UNAVAILABLE",
                    provenance="LIVE_APP_SERVICE_ERROR",
                    prediction_type="APP_FRAUD_PROBABILITY",
                    raw_model_score=None,
                    score_semantics="APP inference unavailable",
                    calibrated=False,
                    threshold=None,
                    threshold_source="APP_SERVICE_HEALTH",
                    prediction_status="ERROR",
                    explainability_status="UNAVAILABLE",
                ),
                created_at=ts,
            )
            db.insert_event(fail_event)
            db.insert_alert(
                SOCAlert(
                    alert_id=al_id,
                    event_id=ev_id,
                    source_model="APP",
                    timestamp=ts,
                    severity=AlertSeverity.MEDIUM,
                    reason=f"APP inference failure isolated in workbench: {exc}",
                    policy_id="DEMO_SYSTEM_AVAILABILITY_POLICY_v1",
                    policy_label="DEMONSTRATION_POLICY",
                    model_score=None,
                    score_semantics="Operational availability telemetry",
                    status=AlertStatus.NEW,
                    bank_id=req.bank_id,
                    demo_mode=True,
                    updated_at=ts,
                )
            )
        return WorkbenchAPPResponse(
            demo_mode=True,
            live_api_invoked=False,
            service_status="SERVICE_DEGRADED",
            model_version="UNAVAILABLE",
            provenance="LIVE_APP_SERVICE_ERROR",
            explainability_status="UNAVAILABLE",
            explainability_notice="APP inference unavailable; error isolated.",
            recorded_event_id=ev_id,
            recorded_alert_id=al_id,
            error=str(exc),
        )

    prob = out["fraud_probability"]
    strict_thr = out["threshold_strict_01_fpr"]
    std_thr = out["threshold_standard_10_fpr"]
    sev, pol_id, pol_label, reason = classify_app_severity(prob, strict_thr=strict_thr, std_thr=std_thr)

    recorded_ev_id: Optional[str] = None
    recorded_al_id: Optional[str] = None
    if req.record_to_soc:
        recorded_ev_id = f"EVT-{uuid.uuid4().hex[:10].upper()}"
        ev = SOCEvent(
            event_id=recorded_ev_id,
            event_type=EventDomain.APP_TRANSACTION,
            timestamp=ts,
            source="LIVE_APP_WORKBENCH",
            bank_id=req.bank_id,
            model_id="APP",
            model_version=out["model_version"],
            model_provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT",
            demo_mode=True,
            evaluation_status=EvaluationStatus.EVALUATED,
            scenario_key=req.preset_id or "workbench_custom_app",
            summary=f"Workbench live APP evaluation: INR {float(req.transaction.get('amount', 0)):,.2f} -> {out['decision']} (p={prob:.4f}).",
            payload_preview={
                k: req.transaction[k]
                for k in ("amount", "type", "cop_result", "cop_override", "call_before_transaction", "transfer_percentage_of_balance")
                if k in req.transaction
            },
            prediction=ModelPrediction(
                model_id="APP",
                model_version=out["model_version"],
                provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT",
                prediction_type="APP_FRAUD_PROBABILITY",
                raw_model_score=round(prob, 6),
                score_semantics="APP LightGBM fraud probability score (0..1, class-imbalance scaled)",
                calibrated=False,
                threshold=strict_thr,
                threshold_source=f"{out['model_version']} strict_01_fpr ({strict_thr:.6f}) / standard_10_fpr ({std_thr:.6f})",
                prediction_status="FLAGGED" if sev is not None else "CLEARED",
                explainability_status="RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP",
                decision=out["decision"],
                risk_drivers=out["key_risk_drivers"],
            ),
            created_at=ts,
        )
        db.insert_event(ev)
        if sev is not None:
            recorded_al_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
            db.insert_alert(
                SOCAlert(
                    alert_id=recorded_al_id,
                    event_id=recorded_ev_id,
                    source_model="APP",
                    timestamp=ts,
                    severity=sev,
                    reason=reason,
                    policy_id=pol_id,
                    policy_label=pol_label,
                    model_score=round(prob, 6),
                    score_semantics=ev.prediction.score_semantics,
                    status=AlertStatus.NEW,
                    bank_id=req.bank_id,
                    demo_mode=True,
                    updated_at=ts,
                )
            )

    return WorkbenchAPPResponse(
        demo_mode=True,
        live_api_invoked=True,
        service_status="ONLINE_ACTIVE",
        model_version=out["model_version"],
        provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT",
        fraud_score=round(prob, 6),
        risk_level=out["risk_level"],
        decision=out["decision"],
        threshold_strict_01_fpr=strict_thr,
        threshold_standard_10_fpr=std_thr,
        calibrated=False,
        explainability_status="RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP",
        explainability_notice=(
            "These drivers are generated by deterministic behavioral rules (identify_risk_drivers) "
            "in serving/predictor.py — they are NOT TreeSHAP feature attributions."
        ),
        risk_drivers=out["key_risk_drivers"],
        recorded_event_id=recorded_ev_id,
        recorded_alert_id=recorded_al_id,
    )


@router.post("/workbench/npa-demo", response_model=WorkbenchNPADemoResponse)
def run_workbench_npa_demo(req: WorkbenchNPADemoRequest) -> WorkbenchNPADemoResponse:
    """Synthetic NPA demonstration endpoint — NEVER touches Home Credit records or real NPA weights."""
    db = get_soc_db()
    ts = utc_now_iso()
    demo_out = score_synthetic_npa_demo(req.features, threshold=req.threshold)
    score = demo_out["raw_score"]

    recorded_ev_id: Optional[str] = None
    recorded_al_id: Optional[str] = None
    if req.record_to_soc:
        recorded_ev_id = f"EVT-{uuid.uuid4().hex[:10].upper()}"
        ev = SOCEvent(
            event_id=recorded_ev_id,
            event_type=EventDomain.NPA_APPLICATION,
            timestamp=ts,
            source="SYNTHETIC_NPA_DEMO_WORKBENCH",
            bank_id=req.bank_id,
            model_id="NPA",
            model_version="NPA_SYNTHETIC_DEMO_ADAPTER_v1",
            model_provenance="SYNTHETIC_DEMONSTRATION_ONLY",
            demo_mode=True,
            evaluation_status=EvaluationStatus.SYNTHETIC_DEMO,
            scenario_key=req.preset_id or "workbench_synthetic_npa",
            summary=f"SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE (score={score:.4f}, band={demo_out['operating_band']}).",
            payload_preview={
                "demo_banner": "SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE",
                **{k: req.features[k] for k in list(req.features.keys())[:8]},
            },
            prediction=ModelPrediction(
                model_id="NPA",
                model_version="NPA_SYNTHETIC_DEMO_ADAPTER_v1",
                provenance="SYNTHETIC_DEMONSTRATION_ONLY",
                prediction_type="NPA_CREDIT_RISK_SYNTHETIC_SCORE",
                raw_model_score=score,
                score_semantics=demo_out["score_semantics"],
                calibrated=False,
                threshold=req.threshold,
                threshold_source=f"DEMO_NPA_SYNTHETIC_THRESHOLD_{req.threshold:.2f}",
                prediction_status="SYNTHETIC_DEMO_FLAGGED" if demo_out["prediction"] == 1 else "SYNTHETIC_DEMO_CLEARED",
                explainability_status="SYNTHETIC_DEMO_DRIVERS_NOT_SHAP",
                operating_band=demo_out["operating_band"],
                risk_drivers=demo_out["synthetic_drivers"],
            ),
            created_at=ts,
        )
        db.insert_event(ev)
        if demo_out["prediction"] == 1:
            recorded_al_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
            db.insert_alert(
                SOCAlert(
                    alert_id=recorded_al_id,
                    event_id=recorded_ev_id,
                    source_model="NPA",
                    timestamp=ts,
                    severity=AlertSeverity.HIGH if score >= 0.65 else AlertSeverity.MEDIUM,
                    reason=f"SYNTHETIC NPA DEMO: score {score:.4f} >= threshold {req.threshold:.2f} (NOT real NPA model inference).",
                    policy_id="DEMO_NPA_CREDIT_REVIEW_v1",
                    policy_label="DEMONSTRATION_POLICY (SYNTHETIC_NPA_ADAPTER)",
                    model_score=score,
                    score_semantics=demo_out["score_semantics"],
                    status=AlertStatus.NEW,
                    bank_id=req.bank_id,
                    demo_mode=True,
                    updated_at=ts,
                )
            )

    return WorkbenchNPADemoResponse(
        demo_mode=True,
        banner="SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE",
        raw_score=score,
        score_semantics=demo_out["score_semantics"],
        calibrated=False,
        threshold_used=req.threshold,
        prediction=demo_out["prediction"],
        operating_band=demo_out["operating_band"],
        explainability_status="SYNTHETIC_DEMO_DRIVERS_NOT_SHAP",
        explainability_notice=(
            "Heuristic demonstration drivers from the synthetic NPA adapter — NOT SHAP values "
            "and NOT derived from Home Credit data or NPA_REF_LGBM_50."
        ),
        synthetic_drivers=demo_out["synthetic_drivers"],
        data_rights_notice=NPA_DATA_RIGHTS_NOTICE,
        recorded_event_id=recorded_ev_id,
        recorded_alert_id=recorded_al_id,
    )


# =====================================================================
# Synthetic Demo Event Playback & Reset Controls
# =====================================================================
@router.get("/demo/scenarios")
def list_demo_scenarios() -> Dict[str, Any]:
    return {"demo_mode": True, "scenarios": DEMO_SCENARIO_CATALOG}


@router.get("/demo/history")
def get_demo_history(limit: int = Query(default=20, ge=1, le=100)) -> Dict[str, Any]:
    return {"items": get_soc_db().get_demo_history(limit=limit)}


@router.post("/demo/seed")
def seed_soc_demo(req: DemoSeedRequest = DemoSeedRequest()) -> Dict[str, Any]:
    db = get_soc_db()
    app_state = _get_live_app_state()
    scorer = _invoke_live_app_scorer if app_state["ready"] else None
    return seed_demo_dataset(
        db,
        reset_first=req.reset_first,
        seed=req.seed,
        seed_namespace=req.seed_namespace,
        live_app_scorer=scorer,
    )


@router.post("/demo/replay")
def replay_soc_scenario(req: DemoReplayRequest) -> Dict[str, Any]:
    db = get_soc_db()
    scorer = None
    if req.invoke_live_app_if_available and _get_live_app_state()["ready"]:
        scorer = _invoke_live_app_scorer
    try:
        res = generate_scenario_records(
            db,
            req.scenario_key,
            bank_id=req.bank_id,
            live_app_scorer=scorer,
            source_namespace="soc_demo_replay",
            replay_run_id=req.replay_run_id,
            customer_ref=req.customer_ref,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    db.record_demo_action(
        "REPLAY",
        scenario_key=req.scenario_key,
        details={
            "event_id": res["event"].event_id,
            "alert_id": res["alert"].alert_id if res["alert"] else None,
            "case_id": res["case"].case_id if res["case"] else None,
            "replay_run_id": res.get("replay_run_id"),
            "deduplicated": not res.get("alert_created", True) if res["alert"] else not res.get("event_created", True),
        },
    )
    return {
        "status": "replayed",
        "demo_mode": True,
        "scenario_key": req.scenario_key,
        "replay_run_id": res.get("replay_run_id"),
        "deduplicated": not res.get("alert_created", True) if res["alert"] else not res.get("event_created", True),
        "event": res["event"],
        "alert": res["alert"],
        "case": res["case"],
    }


@router.post("/demo/reset")
def reset_soc_demo() -> Dict[str, Any]:
    """Resets ONLY the isolated synthetic SOC SQLite database (safari_soc_demo.db)."""
    db = get_soc_db()
    counts = db.reset_demo_data()
    return {
        "status": "reset_complete",
        "demo_mode": True,
        "scope": "isolated_soc_demo_sqlite_only",
        "db_filename": db.db_path.name,
        **counts,
    }
