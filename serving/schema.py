import math
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Optional, List, Dict, Any, Literal

class TransactionInput(BaseModel):
    transaction_id: Optional[str] = Field(default="TXN_AUTO", description="Unique transaction ID")
    type: Optional[str] = Field(default="TRANSFER", description="Transaction type: TRANSFER, CASH_OUT, PAYMENT, etc.")
    amount: float = Field(..., gt=0, description="Financial transfer amount")
    isFlaggedFraud: Optional[int] = Field(default=0, description="Simulator large transfer flag")
    transaction_hour: Optional[int] = Field(default=12, ge=0, le=23, description="Hour of the day (0-23)")
    transaction_day: Optional[int] = Field(default=15, ge=1, le=31, description="Day of the month (1-31)")
    is_weekend: Optional[int] = Field(default=0, ge=0, le=1, description="1 if weekend, else 0")
    
    # Customer baseline features
    customer_transaction_count: Optional[int] = Field(default=10, ge=0)
    customer_avg_transaction: Optional[float] = Field(default=None)
    customer_std_transaction: Optional[float] = Field(default=0.0)
    customer_max_transaction: Optional[float] = Field(default=None)
    customer_amount_zscore: Optional[float] = Field(default=0.0)
    amount_vs_average_ratio: Optional[float] = Field(default=None)
    days_since_first_transaction: Optional[float] = Field(default=60.0, ge=0)
    
    # Beneficiary features
    beneficiary_transaction_count: Optional[int] = Field(default=15, ge=0)
    beneficiary_total_received: Optional[float] = Field(default=15000.0)
    beneficiary_avg_received: Optional[float] = Field(default=1000.0)
    beneficiary_unique_senders: Optional[int] = Field(default=5, ge=0)
    is_new_beneficiary: Optional[int] = Field(default=0, ge=0, le=1)
    
    # Behavior & Alerts
    balance_change_ratio: Optional[float] = Field(default=1.0)
    transfer_percentage_of_balance: Optional[float] = Field(default=0.1, ge=0.0, le=1.0)
    large_transfer_flag: Optional[int] = Field(default=0, ge=0, le=1)
    round_amount_flag: Optional[int] = Field(default=None)
    high_risk_amount_flag: Optional[int] = Field(default=0, ge=0, le=1)
    transaction_velocity_1h: Optional[int] = Field(default=1, ge=0)
    transaction_velocity_24h: Optional[int] = Field(default=1, ge=0)
    
    # Demographics & Profiling
    customer_age: Optional[int] = Field(default=35, ge=18, le=100)
    account_age_days: Optional[int] = Field(default=720, ge=0)
    salary_band: Optional[str] = Field(default="Medium")
    employment_status: Optional[str] = Field(default="Employed")
    beneficiary_age_days: Optional[float] = Field(default=365.0, ge=0)
    beneficiary_risk_score: Optional[float] = Field(default=0.05, ge=0.0, le=1.0)
    
    # CoP & Telephony
    cop_result: Optional[str] = Field(default="PASS", description="PASS or FAIL")
    cop_override: Optional[bool] = Field(default=False, description="Whether user bypassed warning")
    call_before_transaction: Optional[bool] = Field(default=False)
    sms_before_transaction: Optional[bool] = Field(default=False)
    victim_previous_fraud_count: Optional[int] = Field(default=0, ge=0)
    victim_risk_score: Optional[float] = Field(default=0.10, ge=0.0, le=1.0)
    beneficiary_known: Optional[bool] = Field(default=True)
    first_time_payee: Optional[bool] = Field(default=None)


class AnalyzeRequest(BaseModel):
    """
    Unified SAFARI /analyze request supporting:
      - Transaction-only requests ('amount' provided, APP evaluated)
      - Applicant-only requests ('npa_features' provided, NPA evaluated without invoking APP)
      - Combined requests (APP and NPA evaluated independently without score averaging)
    """

    model_config = ConfigDict(extra="forbid")

    request_id: Optional[str] = Field(default=None, max_length=128)
    transaction_id: Optional[str] = Field(default=None, description="Unique transaction ID")
    type: Optional[str] = Field(default=None, description="Transaction type: TRANSFER, CASH_OUT, PAYMENT, etc.")
    amount: Optional[float] = Field(default=None, gt=0, description="Financial transfer amount")
    isFlaggedFraud: Optional[int] = Field(default=None)
    transaction_hour: Optional[int] = Field(default=None, ge=0, le=23)
    transaction_day: Optional[int] = Field(default=None, ge=1, le=31)
    is_weekend: Optional[int] = Field(default=None, ge=0, le=1)

    customer_transaction_count: Optional[int] = Field(default=None, ge=0)
    customer_avg_transaction: Optional[float] = Field(default=None)
    customer_std_transaction: Optional[float] = Field(default=None)
    customer_max_transaction: Optional[float] = Field(default=None)
    customer_amount_zscore: Optional[float] = Field(default=None)
    amount_vs_average_ratio: Optional[float] = Field(default=None)
    days_since_first_transaction: Optional[float] = Field(default=None, ge=0)

    beneficiary_transaction_count: Optional[int] = Field(default=None, ge=0)
    beneficiary_total_received: Optional[float] = Field(default=None)
    beneficiary_avg_received: Optional[float] = Field(default=None)
    beneficiary_unique_senders: Optional[int] = Field(default=None, ge=0)
    is_new_beneficiary: Optional[int] = Field(default=None, ge=0, le=1)

    balance_change_ratio: Optional[float] = Field(default=None)
    transfer_percentage_of_balance: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    large_transfer_flag: Optional[int] = Field(default=None, ge=0, le=1)
    round_amount_flag: Optional[int] = Field(default=None)
    high_risk_amount_flag: Optional[int] = Field(default=None, ge=0, le=1)
    transaction_velocity_1h: Optional[int] = Field(default=None, ge=0)
    transaction_velocity_24h: Optional[int] = Field(default=None, ge=0)

    customer_age: Optional[int] = Field(default=None, ge=18, le=100)
    account_age_days: Optional[int] = Field(default=None, ge=0)
    salary_band: Optional[str] = Field(default=None)
    employment_status: Optional[str] = Field(default=None)
    beneficiary_age_days: Optional[float] = Field(default=None, ge=0)
    beneficiary_risk_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    cop_result: Optional[str] = Field(default=None)
    cop_override: Optional[bool] = Field(default=None)
    call_before_transaction: Optional[bool] = Field(default=None)
    sms_before_transaction: Optional[bool] = Field(default=None)
    victim_previous_fraud_count: Optional[int] = Field(default=None, ge=0)
    victim_risk_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    beneficiary_known: Optional[bool] = Field(default=None)
    first_time_payee: Optional[bool] = Field(default=None)

    npa_features: Optional[Dict[str, Any]] = Field(default=None)
    npa_input_mode: Literal["auto", "raw", "engineered", "encoded"] = Field(default="auto")
    npa_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)

    @field_validator("npa_threshold")
    @classmethod
    def _validate_finite_npa_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("npa_threshold must be finite.")
        return value

    @field_validator("npa_features")
    @classmethod
    def _validate_npa_features_non_empty(cls, value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if value is not None and len(value) == 0:
            raise ValueError("npa_features must not be empty when provided.")
        return value


class PredictionResponse(BaseModel):
    transaction_id: str
    model: str
    model_version: Optional[str] = "APP_B_v1"
    fraud_probability: float
    prediction: int
    risk_level: str
    flagged_strict_01_fpr: bool
    flagged_standard_10_fpr: bool
    decision: str
    thresholds: Dict[str, float]
    feature_coverage: float
    key_risk_drivers: List[str]
    inference_time_ms: float


class BatchPredictionRequest(BaseModel):
    transactions: List[TransactionInput]


class BatchPredictionResponse(BaseModel):
    total_transactions: int
    flagged_count: int
    clean_count: int
    predictions: List[PredictionResponse]


class AnalyzeResponse(BaseModel):
    transaction_id: str
    overall_risk_score: Optional[float] = None
    risk_level: str
    primary_fraud_type: str
    models: Dict[str, Any]
    recommendation: str


class HealthResponse(BaseModel):
    status: str
    service: str
    model_name: str
    model_version: str
    features_count: int
    ready: bool
    models: Optional[Dict[str, Any]] = None


class FeedbackRequest(BaseModel):
    site_id: str = Field(default="client_1", description="Bank site identifier")
    transaction_id: str = Field(..., description="Reviewed transaction ID")
    model_name: str = Field(default="APP_MODEL_B_ABLATED")
    model_version: str = Field(default="APP_B_v1")
    prediction: int = Field(..., ge=0, le=1)
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: str = Field(default="ELEVATED_RISK")
    ground_truth: str = Field(..., description="CONFIRMED_FRAUD, LEGITIMATE, or UNCERTAIN")
    reviewer_id: str = Field(default="ANALYST_ANON_01")
    reviewer_notes: Optional[str] = Field(default=None)
    step: Optional[int] = Field(default=550)
    features: Optional[Dict[str, Any]] = Field(default=None)


class ModelPromotionRequest(BaseModel):
    model_version: str = Field(..., description="Version to promote, e.g. APP_FL_v2")
    target_status: str = Field(..., description="validated, approved, deployed, or rejected")


class ModelRollbackRequest(BaseModel):
    target_version: str = Field(..., description="Target model version to rollback to, e.g. APP_B_v1 or APP_FL_v2")
    reason: Optional[str] = Field(default="Operational rollback via serving API", description="Reason for rollback")

