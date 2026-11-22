import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger("serving")

# Add project root to sys.path so app_fl modules are accessible when running locally
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SERVING_DIR = os.path.dirname(os.path.abspath(__file__))
if SERVING_DIR not in sys.path:
    sys.path.insert(0, SERVING_DIR)

try:
    from serving.schema import (
        TransactionInput,
        AnalyzeRequest,
        PredictionResponse,
        BatchPredictionRequest,
        BatchPredictionResponse,
        AnalyzeResponse,
        HealthResponse,
        FeedbackRequest,
        ModelPromotionRequest,
        ModelRollbackRequest,
    )
except ImportError:
    from schema import (
        TransactionInput,
        AnalyzeRequest,
        PredictionResponse,
        BatchPredictionRequest,
        BatchPredictionResponse,
        AnalyzeResponse,
        HealthResponse,
        FeedbackRequest,
        ModelPromotionRequest,
        ModelRollbackRequest,
    )
from predictor import APPFraudPredictor

if __package__:
    from .npa_adapter import (
        ERR_MODEL_UNAVAILABLE,
        NPAInputValidationError,
        NPAModelError,
    )
    from .npa_router import (
        HTTP_422_STATUS,
        get_npa_adapter,
        get_npa_health,
        init_npa_adapter,
        router as npa_api_router,
    )
    from .soc.router import (
        configure_soc_runtime,
        router as soc_api_router,
    )
    from .routing.api import (
        configure_routing_runtime,
        router as routing_api_router,
    )
    from .routing.r3_api import r3_routing_router as r3_routing_api_router
    from .soc.recovery_api import recovery_router as r6_recovery_api_router
    from .stream.api import stream_router as stream_api_router
    from .verification.api import r4_verification_router as r4_verification_api_router
else:
    from npa_adapter import (
        ERR_MODEL_UNAVAILABLE,
        NPAInputValidationError,
        NPAModelError,
    )
    from npa_router import (
        HTTP_422_STATUS,
        get_npa_adapter,
        get_npa_health,
        init_npa_adapter,
        router as npa_api_router,
    )
    from soc.router import (
        configure_soc_runtime,
        router as soc_api_router,
    )
    from soc.recovery_api import recovery_router as r6_recovery_api_router
    from routing.api import (
        configure_routing_runtime,
        router as routing_api_router,
    )
    from routing.r3_api import r3_routing_router as r3_routing_api_router
    from stream.api import stream_router as stream_api_router
    from verification.api import r4_verification_router as r4_verification_api_router

try:
    from app_fl.client.feedback_loader import FeedbackDatabase
    from app_fl.common.schemas import (
        GroundTruthLabel,
        HumanFeedbackSubmission,
        ModelPromotionStatus,
        ReviewStatus,
    )
    from app_fl.server.model_registry import APPModelRegistry
    FL_MODULES_AVAILABLE = True
except ImportError:
    FL_MODULES_AVAILABLE = False

predictor: Optional[APPFraudPredictor] = None


def get_registry() -> APPModelRegistry:
    """Returns the authoritative registry, using predictor's registry or creating one with MODELS_ROOT."""
    global predictor
    if predictor is not None and predictor.registry is not None:
        return predictor.registry
    models_root = os.environ.get("MODELS_ROOT", None)
    return APPModelRegistry(models_root=models_root) if models_root else APPModelRegistry()


def get_or_init_predictor() -> Optional[APPFraudPredictor]:
    """Ensures predictor instance is created with MODELS_ROOT if available."""
    global predictor
    if predictor is None:
        models_root = os.environ.get("MODELS_ROOT", None)
        model_dir = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "model"))
        try:
            predictor = APPFraudPredictor(models_root=models_root, model_dir=model_dir)
        except Exception as e:
            logger.warning(f"Could not initialize predictor: {e}")
    return predictor


def ensure_predictor_ready():
    """Ensures the predictor is initialized and refreshed with the authoritative registry state."""
    global predictor
    models_root = os.environ.get("MODELS_ROOT", None)
    model_dir = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "model"))
    if predictor is None:
        try:
            predictor = APPFraudPredictor(models_root=models_root, model_dir=model_dir)
        except Exception as e:
            logger.error(f"Failed on-demand predictor initialization: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model serving unavailable: {str(e)}"
            )

    try:
        predictor.check_and_refresh()
    except Exception as e:
        logger.error(f"Error refreshing deployed model: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Deployed model unavailable: {str(e)}"
        )

    if predictor.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready or failed to load"
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    models_root = os.environ.get("MODELS_ROOT", None)
    model_dir = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "model"))
    print(f"[*] Starting SAFARI Unified Serving Engine. Models root: {models_root}, APP Model dir: {model_dir}")
    predictor = APPFraudPredictor(models_root=models_root, model_dir=model_dir)
    npa_inst = init_npa_adapter(force_reload=True)
    configure_soc_runtime(
        app_predictor_getter=get_or_init_predictor,
        npa_health_getter=get_npa_health,
    )
    configure_routing_runtime(
        app_predictor_getter=get_or_init_predictor,
        npa_health_getter=get_npa_health,
        npa_adapter_getter=get_npa_adapter,
    )
    npa_ver = npa_inst.get_model_info()["model_version"] if (npa_inst and npa_inst.ready) else "UNAVAILABLE"
    print(
        f"[*] Serving engine initialized. APP deployed={predictor.model_version}, "
        f"NPA={npa_ver}, SOC_MVP=ENABLED, R1_ROUTING=ENABLED, R3_STREAM_ROUTING=ENABLED"
    )
    yield
    print("[*] Shutting down SAFARI Unified Serving Engine.")


app = FastAPI(
    title="Bank of India - SAFARI Real-Time Fraud Detection, NPA & SOC MVP API",
    description="Unified local microservice serving the 39-feature APP LightGBM model, 35-feature NPA Reference API, Stage D1 Synthetic-Demo SOC Dashboard API, and Stage R1 Intelligent Routing API.",
    version="1.4.0",
    lifespan=lifespan
)

configure_soc_runtime(
    app_predictor_getter=get_or_init_predictor,
    npa_health_getter=get_npa_health,
)
configure_routing_runtime(
    app_predictor_getter=get_or_init_predictor,
    npa_health_getter=get_npa_health,
    npa_adapter_getter=get_npa_adapter,
)

app.include_router(npa_api_router)
app.include_router(soc_api_router)
app.include_router(routing_api_router)
app.include_router(r3_routing_api_router)
app.include_router(stream_api_router)
app.include_router(r4_verification_api_router)
app.include_router(r6_recovery_api_router)

_DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_cors_env = os.environ.get("SAFARI_CORS_ORIGINS", "").strip()
_allowed_cors_origins = (
    [o.strip() for o in _cors_env.split(",") if o.strip()] if _cors_env else _DEFAULT_CORS_ORIGINS
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/", tags=["Info"])
def root():
    ensure_predictor_ready()
    return {
        "service": "Bank of India APP Fraud Detection Engine",
        "version": "1.1.0",
        "active_model_version": predictor.model_version if (predictor and predictor.model is not None) else "APP_B_v1",
        "documentation": "/docs",
        "health_check": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    ensure_predictor_ready()
    npa_health = get_npa_health()
    npa_ok_or_disabled = bool(npa_health.get("ready")) or npa_health.get("status") == "disabled"
    overall_status = "healthy" if npa_ok_or_disabled else "degraded"
    return HealthResponse(
        status=overall_status,
        service="APP_Fraud_Detection_Service",
        model_name="APP_Fraud_Model_B_Ablated",
        model_version=predictor.model_version,
        features_count=len(predictor.features),
        ready=True,
        models={
            "APP": {
                "ready": True,
                "status": "healthy",
                "model_name": "APP_Fraud_Model_B_Ablated",
                "model_version": predictor.model_version,
                "features_count": len(predictor.features),
            },
            "NPA": npa_health,
        },
    )


@app.get("/models", tags=["Registry"])
def list_models():
    ensure_predictor_ready()
    npa_health = get_npa_health()
    npa_ready = bool(npa_health.get("ready"))
    return {
        "models": {
            "APP": {
                "name": "Authorized Push Payment Detector (Model B)",
                "status": "ONLINE_ACTIVE",
                "active_version": predictor.model_version if (predictor and predictor.model is not None) else "APP_B_v1",
                "features_count": 39,
                "algorithm": "LightGBM Classifier",
                "endpoint": "/predict/app"
            },
            "ATO": {
                "name": "Account Takeover Detector",
                "status": "PENDING_TEAMPACKAGE",
                "endpoint": "/predict/ato"
            },
            "MULE": {
                "name": "Mule Account Detector",
                "status": "PENDING_TEAMPACKAGE",
                "endpoint": "/predict/mule"
            },
            "NPA": {
                "name": "Non-Performing Asset Credit Risk Detector (Reference)",
                "status": "ONLINE_REFERENCE" if npa_ready else npa_health.get("status", "UNAVAILABLE").upper(),
                "active_version": npa_health.get("model_version"),
                "model_id": npa_health.get("model_id"),
                "provenance": npa_health.get("provenance", "NON_PRIVATE_REFERENCE"),
                "calibrated": False,
                "features_count": 35,
                "algorithm": "LightGBM Booster (50 trees, 1248 leaves)",
                "endpoint": "/api/v1/npa/predict",
                "aliases": ["/predict/npa"],
                "info_endpoint": "/api/v1/npa/model/info",
            }
        }
    }


@app.get("/models/app/features", tags=["Registry"])
def get_features():
    ensure_predictor_ready()
    return {
        "model": "APP_MODEL_B_ABLATED",
        "feature_count": len(predictor.features),
        "categoricals": predictor.categoricals,
        "features": predictor.schema.get("features", predictor.features)
    }


@app.get("/models/app/status", tags=["Registry"])
def get_model_status():
    ensure_predictor_ready()
    return {
        "model": "APP_MODEL_B_ABLATED",
        "active_version": predictor.model_version if (predictor and predictor.model is not None) else "APP_B_v1",
        "loaded": predictor is not None and predictor.model is not None,
        "is_native_booster": predictor.is_booster if predictor else False,
        "thresholds": predictor.thresholds if predictor else {},
        "metrics": predictor.schema.get("metrics", {})
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
@app.post("/predict/app", response_model=PredictionResponse, tags=["Inference"])
def predict_single(transaction: TransactionInput):
    ensure_predictor_ready()
    try:
        result = predictor.predict(transaction)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Feature validation error: {str(e)}")
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Model serving error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference error: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(batch: BatchPredictionRequest):
    ensure_predictor_ready()
    try:
        results = [predictor.predict(txn) for txn in batch.transactions]
        flagged = sum(1 for r in results if r.flagged_strict_01_fpr)
        return BatchPredictionResponse(
            total_transactions=len(results),
            flagged_count=flagged,
            clean_count=len(results) - flagged,
            predictions=results
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Batch feature validation error: {str(e)}")
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Model serving error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch inference error: {str(e)}")


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Analysis"])
def analyze_transaction(transaction: AnalyzeRequest):
    has_txn = getattr(transaction, "amount", None) is not None
    npa_features = getattr(transaction, "npa_features", None)
    has_npa = npa_features is not None

    if not has_txn and not has_npa:
        raise HTTPException(
            status_code=HTTP_422_STATUS,
            detail="At least one valid domain payload is required: transaction ('amount') and/or 'npa_features'.",
        )

    ato_result = {"status": "PENDING_INTEGRATION", "eligible": False, "fraud_probability": None, "weight": 0.0}
    mule_result = {"status": "PENDING_INTEGRATION", "eligible": False, "fraud_probability": None, "weight": 0.0}

    # --- Applicant-only pathway: evaluate NPA without invoking APP or fabricating transaction features ---
    if not has_txn and has_npa:
        corr_id = getattr(transaction, "request_id", None) or getattr(transaction, "transaction_id", None) or "NPA_APPLICANT_ONLY"
        app_result = {
            "status": "INSUFFICIENT_DATA",
            "eligible": False,
            "fraud_probability": None,
            "weight": 0.0,
            "reason": "No payment transaction payload provided; APP not invoked.",
        }
        npa_health = get_npa_health()
        npa_adapter = get_npa_adapter()
        if npa_adapter is None or not npa_adapter.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": npa_health.get("error_code", ERR_MODEL_UNAVAILABLE),
                    "message": npa_health.get("error", "NPA reference model is currently unavailable."),
                },
            )
        try:
            npa_out = npa_adapter.predict_one(
                features=npa_features,
                input_mode=getattr(transaction, "npa_input_mode", "auto") or "auto",
                threshold=getattr(transaction, "npa_threshold", 0.50) if getattr(transaction, "npa_threshold", None) is not None else 0.50,
                request_id=corr_id,
            )
        except NPAInputValidationError as exc:
            raise HTTPException(status_code=HTTP_422_STATUS, detail=str(exc))
        except NPAModelError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"error_code": exc.error_code, "message": exc.public_message},
            )

        npa_result = {
            "status": "EVALUATED",
            "eligible": True,
            "score_type": "UNCALIBRATED_CLASS_WEIGHTED_CREDIT_SCORE",
            "model_id": npa_out["model_id"],
            "model_version": npa_out["model_version"],
            "provenance": npa_out["provenance"],
            "is_differentially_private": npa_out["is_differentially_private"],
            "calibrated": npa_out["calibrated"],
            "raw_score": npa_out["raw_score"],
            "prediction": npa_out["prediction"],
            "operating_band": npa_out["operating_band"],
            "threshold_used": npa_out["threshold_used"],
            "fraud_probability": None,
            "weight": 0.0,
        }
        return AnalyzeResponse(
            transaction_id=npa_out["request_id"],
            overall_risk_score=None,
            risk_level="NOT_APPLICABLE_TRANSACTION_RISK",
            primary_fraud_type="NONE",
            models={
                "APP": app_result,
                "ATO": ato_result,
                "MULE": mule_result,
                "NPA": npa_result,
            },
            recommendation=(
                "NPA_CREDIT_REVIEW_ONLY: Evaluated by NPA reference credit-risk model "
                "(uncalibrated class-weighted score); payment APP model was not invoked."
            ),
        )

    # --- Transaction-only or combined pathway: evaluate APP via strict TransactionInput ---
    ensure_predictor_ready()
    if isinstance(transaction, TransactionInput):
        txn_input = transaction
    else:
        txn_fields = {
            k: v
            for k, v in transaction.model_dump(exclude_none=True).items()
            if k in TransactionInput.model_fields
        }
        try:
            txn_input = TransactionInput(**txn_fields)
        except Exception as exc:
            raise HTTPException(status_code=HTTP_422_STATUS, detail=f"Invalid transaction payload: {exc}")

    try:
        res = predictor.predict(txn_input)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Feature validation error: {str(e)}")
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Model serving error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Analysis inference error: {str(e)}")

    app_result = {
        "status": "EVALUATED",
        "eligible": True,
        "model_version": res.model_version,
        "fraud_probability": res.fraud_probability,
        "risk_level": res.risk_level,
        "decision": res.decision,
        "feature_coverage": res.feature_coverage,
        "key_drivers": res.key_risk_drivers,
        "weight": 0.85
    }

    if not has_npa:
        npa_health = get_npa_health()
        npa_result = {
            "status": "INSUFFICIENT_DATA",
            "eligible": False,
            "fraud_probability": None,
            "weight": 0.0,
            "provenance": npa_health.get("provenance", "NON_PRIVATE_REFERENCE"),
            "model_version": npa_health.get("model_version"),
            "reason": "Applicant 35-feature credit payload not provided in transaction-only request.",
        }
    else:
        npa_health = get_npa_health()
        npa_adapter = get_npa_adapter()
        if npa_adapter is None or not npa_adapter.ready:
            npa_result = {
                "status": "UNAVAILABLE" if npa_health.get("status") != "disabled" else "DISABLED",
                "eligible": False,
                "fraud_probability": None,
                "weight": 0.0,
                "provenance": "NON_PRIVATE_REFERENCE",
                "error_code": npa_health.get("error_code", ERR_MODEL_UNAVAILABLE),
                "error": npa_health.get("error", "NPA reference model is currently unavailable."),
            }
        else:
            try:
                npa_out = npa_adapter.predict_one(
                    features=npa_features,
                    input_mode=getattr(transaction, "npa_input_mode", "auto") or "auto",
                    threshold=getattr(transaction, "npa_threshold", 0.50) if getattr(transaction, "npa_threshold", None) is not None else 0.50,
                    request_id=f"{res.transaction_id}_npa",
                )
                npa_result = {
                    "status": "EVALUATED",
                    "eligible": True,
                    "score_type": "UNCALIBRATED_CLASS_WEIGHTED_CREDIT_SCORE",
                    "model_id": npa_out["model_id"],
                    "model_version": npa_out["model_version"],
                    "provenance": npa_out["provenance"],
                    "is_differentially_private": npa_out["is_differentially_private"],
                    "calibrated": npa_out["calibrated"],
                    "raw_score": npa_out["raw_score"],
                    "prediction": npa_out["prediction"],
                    "operating_band": npa_out["operating_band"],
                    "threshold_used": npa_out["threshold_used"],
                    "fraud_probability": None,
                    "weight": 0.0,
                }
            except NPAInputValidationError as exc:
                npa_result = {
                    "status": "VALIDATION_ERROR",
                    "eligible": False,
                    "fraud_probability": None,
                    "weight": 0.0,
                    "provenance": "NON_PRIVATE_REFERENCE",
                    "error": str(exc),
                }
            except NPAModelError as exc:
                logger.error("Isolated NPA model error inside /analyze for %s (code=%s): %s", res.transaction_id, exc.error_code, exc)
                npa_result = {
                    "status": "ERROR",
                    "eligible": False,
                    "fraud_probability": None,
                    "weight": 0.0,
                    "provenance": "NON_PRIVATE_REFERENCE",
                    "error_code": exc.error_code,
                    "error": exc.public_message,
                }
            except Exception as exc:
                logger.error("Isolated NPA failure inside /analyze for %s: %s", res.transaction_id, exc)
                npa_result = {
                    "status": "ERROR",
                    "eligible": False,
                    "fraud_probability": None,
                    "weight": 0.0,
                    "provenance": "NON_PRIVATE_REFERENCE",
                    "error_code": ERR_MODEL_UNAVAILABLE,
                    "error": "NPA scoring error isolated; APP evaluation unaffected.",
                }

    recommendation = (
        "IMMEDIATE ACTION: Block transfer and trigger high-priority fraud alert to customer operations."
        if res.flagged_strict_01_fpr
        else (
            "CHALLENGE: Trigger two-factor authentication or interactive voice confirmation call."
            if res.flagged_standard_10_fpr
            else "NORMAL: Transaction cleared by behavioral risk engine."
        )
    )

    return AnalyzeResponse(
        transaction_id=res.transaction_id,
        overall_risk_score=res.fraud_probability,
        risk_level=res.risk_level,
        primary_fraud_type="APP" if res.fraud_probability > 0.5 else "NONE",
        models={
            "APP": app_result,
            "ATO": ato_result,
            "MULE": mule_result,
            "NPA": npa_result
        },
        recommendation=recommendation
    )


@app.post("/feedback", tags=["Federated Learning & Human Review"])
def submit_human_feedback(req: FeedbackRequest):
    """
    Phase 1, 2, 11: Records human ground-truth feedback into the site's local SQLite FeedbackDatabase.
    Never modifies model weights directly and excludes UNCERTAIN labels from training.
    """
    if not FL_MODULES_AVAILABLE:
        raise HTTPException(status_code=501, detail="FL modules not mounted in this environment")
    try:
        gt_enum = GroundTruthLabel(req.ground_truth.upper())
        sub = HumanFeedbackSubmission(
            transaction_id=req.transaction_id,
            model_name=req.model_name,
            model_version=req.model_version,
            prediction=req.prediction,
            fraud_probability=req.fraud_probability,
            risk_level=req.risk_level,
            review_status=ReviewStatus.REVIEWED,
            ground_truth=gt_enum,
            reviewer_id=req.reviewer_id,
            reviewer_notes=req.reviewer_notes,
            step=req.step,
            features=req.features,
        )
        fb_db = FeedbackDatabase(site_id=req.site_id)
        review_id = fb_db.add_review(sub)
        return {
            "status": "recorded",
            "review_id": review_id,
            "site_id": req.site_id,
            "transaction_id": sub.transaction_id,
            "ground_truth": sub.ground_truth.value,
            "error_type": sub.error_type.value if sub.error_type else None,
            "eligible_for_training": sub.eligible_for_training,
            "site_summary": fb_db.get_feedback_summary(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid feedback submission: {str(e)}")


@app.get("/feedback/summary", tags=["Federated Learning & Human Review"])
def get_feedback_summary(site_id: str = Query(default="client_1")):
    if not FL_MODULES_AVAILABLE:
        raise HTTPException(status_code=501, detail="FL modules not mounted in this environment")
    fb_db = FeedbackDatabase(site_id=site_id)
    return fb_db.get_feedback_summary()


@app.get("/registry/models", tags=["Federated Learning & Human Review"])
def list_registry_models():
    if not FL_MODULES_AVAILABLE:
        raise HTTPException(status_code=501, detail="FL modules not mounted in this environment")
    reg = get_registry()
    return reg.list_versions()


@app.post("/registry/promote", tags=["Federated Learning & Human Review"])
def promote_registry_model(req: ModelPromotionRequest):
    """
    Phase 11: Explicit model promotion: candidate -> validated -> approved -> deployed.
    Does NOT automatically hot-swap inference unless target_status == 'deployed'.
    """
    if not FL_MODULES_AVAILABLE:
        raise HTTPException(status_code=501, detail="FL modules not mounted in this environment")
    try:
        target_enum = ModelPromotionStatus(req.target_status.lower())
        reg = get_registry()
        updated_meta = reg.promote_model(req.model_version, target_enum)

        deployed_now = False
        serving_ready = True
        serving_error = None

        if target_enum == ModelPromotionStatus.DEPLOYED:
            pred = get_or_init_predictor()
            if pred is not None:
                try:
                    pred.sync_with_registry(force_reload=True)
                    deployed_now = True
                except Exception as e:
                    logger.error(f"Serving refresh failed after deployment of {req.model_version}: {e}")
                    serving_ready = False
                    serving_error = str(e)
            else:
                serving_ready = False
                serving_error = "Predictor engine unavailable for serving refresh"

        return {
            "model_version": req.model_version,
            "new_status": target_enum.value,
            "deployed_to_active_inference": deployed_now,
            "serving_ready": serving_ready,
            "serving_error": serving_error,
            "active_inference_version": predictor.model_version if (predictor and predictor.model is not None) else None,
            "metadata": updated_meta,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Internal error during model promotion: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during model promotion.")


@app.post("/registry/rollback", tags=["Federated Learning & Human Review"])
def rollback_registry_model(req: ModelRollbackRequest):
    """
    Rolls back the deployed model version in the registry to target_version (e.g. APP_B_v1 or APP_FL_v2).
    Immediately refreshes the serving engine to score requests with the rolled-back model.
    """
    if not FL_MODULES_AVAILABLE:
        raise HTTPException(status_code=501, detail="FL modules not mounted in this environment")
    try:
        reg = get_registry()
        rollback_result = reg.rollback_deployed_model(target_version=req.target_version, reason=req.reason)

        serving_ready = True
        serving_error = None
        pred = get_or_init_predictor()
        if pred is not None:
            try:
                pred.sync_with_registry(force_reload=True)
            except Exception as e:
                logger.error(f"Serving refresh failed after rollback to {req.target_version}: {e}")
                serving_ready = False
                serving_error = str(e)
        else:
            serving_ready = False
            serving_error = "Predictor engine unavailable for serving refresh"

        return {
            "status": "rolled_back",
            "target_version": req.target_version,
            "deployed_inference_version": req.target_version,
            "previous_deployed_inference_version": rollback_result.get("previous_deployed_inference_version"),
            "serving_ready": serving_ready,
            "serving_error": serving_error,
            "active_inference_version": predictor.model_version if (predictor and predictor.model is not None) else None,
            "reason": req.reason,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        logger.error(f"Internal error during model rollback: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during model rollback.")


if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("SAFARI_HOST", "127.0.0.1")
    port = int(os.environ.get("SAFARI_PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
