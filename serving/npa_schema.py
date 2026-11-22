"""
serving/npa_schema.py
=====================
Strict Pydantic v2 request/response schemas for SAFARI NPA inference and model metadata.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class NPAPredictRequest(BaseModel):
    """Single applicant credit-risk scoring request."""

    model_config = ConfigDict(extra="forbid")

    request_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Caller-supplied opaque request identifier (never applicant PII).",
    )
    input_mode: Literal["auto", "raw", "engineered", "encoded"] = Field(
        default="auto",
        description="Input contract: 'auto', 'raw' Home Credit inputs, 'engineered' 35 features, or 'encoded' numeric matrix.",
    )
    threshold: float = Field(
        default=0.50,
        gt=0.0,
        lt=1.0,
        description="Decision threshold on uncalibrated weighted model score (documented reference points: 0.40, 0.50, 0.60).",
    )
    features: Dict[str, Any] = Field(
        ...,
        description="Applicant feature payload matching raw or 35-feature NPA schema.",
    )

    @field_validator("threshold")
    @classmethod
    def _validate_finite_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("threshold must be finite.")
        return value

    @field_validator("features")
    @classmethod
    def _validate_non_empty_features(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        if not value:
            raise ValueError("features dictionary must not be empty.")
        return value


class NPABatchPredictRequest(BaseModel):
    """Batch applicant credit-risk scoring request."""

    model_config = ConfigDict(extra="forbid")

    request_id: Optional[str] = Field(default=None, max_length=128)
    input_mode: Literal["auto", "raw", "engineered", "encoded"] = Field(default="auto")
    threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    records: List[Dict[str, Any]] = Field(..., min_length=1, max_length=500)

    @field_validator("threshold")
    @classmethod
    def _validate_finite_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("threshold must be finite.")
        return value


class NPAPredictResponse(BaseModel):
    """Single NPA credit-risk inference response."""

    request_id: str
    model_id: str
    model_version: str
    provenance: str
    is_differentially_private: bool
    is_federated: bool
    calibrated: bool
    scale_pos_weight: float
    raw_score: float = Field(..., ge=0.0, le=1.0)
    prediction: int = Field(..., ge=0, le=1)
    threshold_used: float
    operating_band: str
    flagged_t_0_40: bool
    flagged_t_0_50: bool
    flagged_t_0_60: bool
    input_mode_resolved: str
    features_count: int
    calibration_notice: str
    latency_ms: float


class NPABatchPredictResponse(BaseModel):
    """Batch NPA credit-risk inference response."""

    request_id: str
    total_records: int
    flagged_count: int
    model_version: str
    provenance: str
    predictions: List[NPAPredictResponse]


class NPAModelInfoResponse(BaseModel):
    """NPA active model metadata, provenance, schema, and integrity checksums."""

    model_id: str
    model_version: str
    provenance: str
    is_differentially_private: bool
    is_federated: bool
    validation_approved: bool
    artifact_sha256: str
    joblib_sha256: Optional[str] = None
    preprocessor_sha256: str
    preprocessing_version: str
    feature_schema_version: str
    features_count: int
    features: List[str]
    categorical_features: List[str]
    raw_base_required_features: List[str]
    scale_pos_weight: float
    calibrated: bool
    calibration_notice: str
    documented_operating_points: Dict[str, float]
    validation_metrics: Dict[str, Any]
    rollback_model_id: str
    available_model_ids: List[str]
    dp_metadata: Optional[Dict[str, Any]] = None
