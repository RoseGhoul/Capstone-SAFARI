from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator
from app_fl.common.config import APP_MODEL_B_FEATURES, FORBIDDEN_COLUMNS


class GroundTruthLabel(str, Enum):
    CONFIRMED_FRAUD = "CONFIRMED_FRAUD"
    LEGITIMATE = "LEGITIMATE"
    UNCERTAIN = "UNCERTAIN"


class ReviewStatus(str, Enum):
    REVIEWED = "REVIEWED"
    PENDING = "PENDING"
    ESCALATED = "ESCALATED"


class ErrorType(str, Enum):
    TRUE_POSITIVE = "TRUE_POSITIVE"
    TRUE_NEGATIVE = "TRUE_NEGATIVE"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    FALSE_NEGATIVE = "FALSE_NEGATIVE"
    UNCERTAIN_SKIP = "UNCERTAIN_SKIP"


class ModelPromotionStatus(str, Enum):
    CANDIDATE = "candidate"
    VALIDATED = "validated"
    APPROVED = "approved"
    DEPLOYED = "deployed"
    REJECTED = "rejected"


class DPClassification(str, Enum):
    NON_DP = "NON_DP"
    RECORD_LEVEL_DP = "RECORD_LEVEL_DP"
    CLIENT_LEVEL_DP = "CLIENT_LEVEL_DP"
    INVALID_DP_METADATA = "INVALID_DP_METADATA"


class HumanFeedbackSubmission(BaseModel):
    """Schema for human analyst feedback on an APP model prediction (Phase 1)."""

    transaction_id: str = Field(..., min_length=1, description="Transaction identifier")
    model_name: str = Field(default="APP_MODEL_B_ABLATED", description="Model name")
    model_version: str = Field(default="APP_B_v1", description="Model version that produced prediction")
    prediction: int = Field(..., ge=0, le=1, description="Original binary prediction (0 or 1)")
    fraud_probability: float = Field(..., ge=0.0, le=1.0, description="Original predicted fraud probability")
    risk_level: str = Field(default="ELEVATED_RISK", description="Risk level returned by model")
    review_status: ReviewStatus = Field(default=ReviewStatus.REVIEWED, description="Status of human review")
    ground_truth: GroundTruthLabel = Field(..., description="Confirmed human ground truth")
    fraud_type: str = Field(default="APP", description="Fraud category")
    reviewer_id: str = Field(default="ANALYST_ANON_01", description="Anonymized reviewer identifier")
    review_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO UTC timestamp of review",
    )
    reviewer_notes: Optional[str] = Field(default=None, description="Optional non-sensitive analyst notes")
    step: Optional[int] = Field(default=550, ge=0, description="Temporal step index for chronological ordering")
    features: Optional[Dict[str, Any]] = Field(
        default=None, description="39 APP behavioral features associated with the transaction"
    )

    # Automatically derived fields
    error_type: Optional[ErrorType] = Field(default=None)
    training_label: Optional[int] = Field(default=None)
    eligible_for_training: bool = Field(default=False)

    @model_validator(mode="after")
    def derive_error_and_eligibility(self) -> "HumanFeedbackSubmission":
        # Strip any forbidden or sensitive columns from features if present
        if self.features is not None:
            cleaned = {
                k: v
                for k, v in self.features.items()
                if k in APP_MODEL_B_FEATURES and k not in FORBIDDEN_COLUMNS
            }
            self.features = cleaned

        # Classify error type and training eligibility
        if self.ground_truth == GroundTruthLabel.UNCERTAIN or self.review_status != ReviewStatus.REVIEWED:
            self.error_type = ErrorType.UNCERTAIN_SKIP
            self.training_label = None
            self.eligible_for_training = False
        elif self.ground_truth == GroundTruthLabel.CONFIRMED_FRAUD:
            self.training_label = 1
            self.eligible_for_training = True
            self.error_type = (
                ErrorType.TRUE_POSITIVE if self.prediction == 1 else ErrorType.FALSE_NEGATIVE
            )
        elif self.ground_truth == GroundTruthLabel.LEGITIMATE:
            self.training_label = 0
            self.eligible_for_training = True
            self.error_type = (
                ErrorType.FALSE_POSITIVE if self.prediction == 1 else ErrorType.TRUE_NEGATIVE
            )

        return self


class ModelVersionMetadata(BaseModel):
    """Metadata schema for every model version in the APP Model Registry (Phase 10)."""

    model_version: str
    model_type: str = "LightGBM_GBDT_39F"
    training_method: str
    training_round: int
    training_timestamp: str
    client_count: int
    training_sample_count: int
    positive_sample_count: int
    evaluation_metrics: Dict[str, Any]
    parent_model_version: Optional[str] = None
    promotion_status: ModelPromotionStatus = ModelPromotionStatus.CANDIDATE
    num_trees: int = 4
    thresholds: Dict[str, float] = Field(
        default_factory=lambda: {"strict_01_fpr": 0.998786, "standard_10_fpr": 0.001162}
    )
    dp_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Differential privacy accounting and adjacency metadata for this model version.",
    )

