"""
serving/npa_router.py
=====================
FastAPI router exposing NPA reference model inference and metadata endpoints
with strict failure isolation, sanitized public error codes, and zero raw-feature logging.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

from fastapi import APIRouter, HTTPException, status

if __package__:
    from .npa_adapter import (
        ERR_DP_FL_PROMOTION_DISABLED,
        ERR_MODEL_DISABLED,
        ERR_MODEL_INCOMPATIBLE,
        ERR_MODEL_INTEGRITY_FAILED,
        ERR_MODEL_UNAVAILABLE,
        NPAInputValidationError,
        NPAModelAdapter,
        NPAModelError,
        NPAModelUnavailableError,
    )
    from .npa_schema import (
        NPABatchPredictRequest,
        NPABatchPredictResponse,
        NPAModelInfoResponse,
        NPAPredictRequest,
        NPAPredictResponse,
    )
else:
    from npa_adapter import (
        ERR_DP_FL_PROMOTION_DISABLED,
        ERR_MODEL_DISABLED,
        ERR_MODEL_INCOMPATIBLE,
        ERR_MODEL_INTEGRITY_FAILED,
        ERR_MODEL_UNAVAILABLE,
        NPAInputValidationError,
        NPAModelAdapter,
        NPAModelError,
        NPAModelUnavailableError,
    )
    from npa_schema import (
        NPABatchPredictRequest,
        NPABatchPredictResponse,
        NPAModelInfoResponse,
        NPAPredictRequest,
        NPAPredictResponse,
    )

HTTP_422_STATUS = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)

logger = logging.getLogger("serving.npa")

_npa_lock = threading.RLock()
_npa_adapter: Optional[NPAModelAdapter] = None
_npa_init_error_code: Optional[str] = None
_npa_init_public_error: Optional[str] = None

router = APIRouter(tags=["NPA Credit Risk"])


def is_npa_enabled() -> bool:
    return os.environ.get("NPA_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}


def init_npa_adapter(force_reload: bool = False) -> Optional[NPAModelAdapter]:
    """
    Initializes the NPA adapter safely. Stores only sanitized public error codes
    for client responses while keeping full operational diagnostics server-side.
    """
    global _npa_adapter, _npa_init_error_code, _npa_init_public_error
    with _npa_lock:
        if not is_npa_enabled():
            _npa_adapter = None
            _npa_init_error_code = ERR_MODEL_DISABLED
            _npa_init_public_error = "NPA serving is disabled by configuration."
            return None
        if _npa_adapter is not None and _npa_adapter.ready and not force_reload:
            return _npa_adapter
        try:
            _npa_adapter = NPAModelAdapter(auto_load=True)
            _npa_init_error_code = None
            _npa_init_public_error = None
            return _npa_adapter
        except NPAModelError as exc:
            _npa_adapter = None
            _npa_init_error_code = exc.error_code
            _npa_init_public_error = exc.public_message
            logger.error("Isolated NPA startup failure (APP unaffected, code=%s): %s", exc.error_code, exc)
            return None
        except Exception as exc:
            _npa_adapter = None
            _npa_init_error_code = ERR_MODEL_UNAVAILABLE
            _npa_init_public_error = "NPA reference model is currently unavailable."
            logger.error("Isolated NPA unexpected startup failure (APP unaffected): %s", exc)
            return None


def get_npa_adapter() -> Optional[NPAModelAdapter]:
    """Returns active NPA adapter, attempting lazy init once if uninitialized."""
    with _npa_lock:
        if _npa_adapter is not None:
            return _npa_adapter
        if _npa_init_error_code is not None:
            return None
    return init_npa_adapter()


def get_npa_health() -> dict:
    """Non-throwing, sanitized NPA health block for /health and /models."""
    with _npa_lock:
        adapter = _npa_adapter
        err_code = _npa_init_error_code
        pub_err = _npa_init_public_error
    if adapter is None and err_code is None:
        adapter = init_npa_adapter()
        with _npa_lock:
            err_code = _npa_init_error_code
            pub_err = _npa_init_public_error
    if adapter is None:
        if not is_npa_enabled() or err_code == ERR_MODEL_DISABLED:
            health_state = "disabled"
        elif err_code in {ERR_MODEL_INTEGRITY_FAILED, ERR_MODEL_INCOMPATIBLE, ERR_DP_FL_PROMOTION_DISABLED}:
            health_state = "integrity_failed"
        else:
            health_state = "unavailable"
        return {
            "ready": False,
            "status": health_state,
            "model_id": None,
            "model_version": None,
            "provenance": "NON_PRIVATE_REFERENCE",
            "error_code": err_code or ERR_MODEL_UNAVAILABLE,
            "error": pub_err or "NPA reference model is currently unavailable.",
        }
    return adapter.health_status()


def _sanitized_503_detail(error_code: str, message: str) -> dict:
    return {"error_code": error_code, "message": message}


def _require_ready_npa_adapter() -> NPAModelAdapter:
    adapter = get_npa_adapter()
    if adapter is None or not adapter.ready:
        with _npa_lock:
            err_code = _npa_init_error_code or (adapter.last_error_code if adapter else ERR_MODEL_UNAVAILABLE)
            pub_err = _npa_init_public_error or (adapter.last_error if adapter else "NPA reference model is currently unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_sanitized_503_detail(err_code or ERR_MODEL_UNAVAILABLE, pub_err),
        )
    return adapter


@router.post("/api/v1/npa/predict", response_model=NPAPredictResponse)
@router.post("/predict/npa", response_model=NPAPredictResponse, include_in_schema=True)
def predict_npa(req: NPAPredictRequest) -> NPAPredictResponse:
    """Executes single-applicant NPA credit-risk scoring."""
    adapter = _require_ready_npa_adapter()
    try:
        result = adapter.predict_one(
            features=req.features,
            input_mode=req.input_mode,
            threshold=req.threshold,
            request_id=req.request_id,
        )
        return NPAPredictResponse(**result)
    except NPAInputValidationError as exc:
        logger.warning("NPA validation error for request_id=%s: %s", req.request_id, exc)
        raise HTTPException(status_code=HTTP_422_STATUS, detail=str(exc))
    except NPAModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_sanitized_503_detail(exc.error_code, exc.public_message),
        )
    except NPAModelError as exc:
        logger.error("NPA inference engine error for request_id=%s (code=%s): %s", req.request_id, exc.error_code, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_sanitized_503_detail(exc.error_code, exc.public_message),
        )


@router.post("/api/v1/npa/predict/batch", response_model=NPABatchPredictResponse)
def predict_npa_batch(req: NPABatchPredictRequest) -> NPABatchPredictResponse:
    """Executes batch applicant NPA credit-risk scoring."""
    adapter = _require_ready_npa_adapter()
    try:
        results = adapter.predict_batch(
            records=req.records,
            input_mode=req.input_mode,
            threshold=req.threshold,
            request_id=req.request_id,
        )
        flagged = sum(1 for item in results if item["prediction"] == 1)
        return NPABatchPredictResponse(
            request_id=req.request_id or results[0]["request_id"],
            total_records=len(results),
            flagged_count=flagged,
            model_version=results[0]["model_version"],
            provenance=results[0]["provenance"],
            predictions=[NPAPredictResponse(**item) for item in results],
        )
    except NPAInputValidationError as exc:
        logger.warning("NPA batch validation error for request_id=%s: %s", req.request_id, exc)
        raise HTTPException(status_code=HTTP_422_STATUS, detail=str(exc))
    except NPAModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_sanitized_503_detail(exc.error_code, exc.public_message),
        )
    except NPAModelError as exc:
        logger.error("NPA batch inference engine error (code=%s): %s", exc.error_code, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_sanitized_503_detail(exc.error_code, exc.public_message),
        )


@router.get("/api/v1/npa/model/info", response_model=NPAModelInfoResponse)
@router.get("/model/info", response_model=NPAModelInfoResponse, include_in_schema=True)
def get_npa_model_info() -> NPAModelInfoResponse:
    """Returns active NPA model metadata, provenance, SHA-256 digests, and feature schema."""
    adapter = _require_ready_npa_adapter()
    try:
        return NPAModelInfoResponse(**adapter.get_model_info())
    except NPAModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_sanitized_503_detail(exc.error_code, exc.public_message),
        )
