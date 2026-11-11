import os
from typing import Dict, List

# Project Root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Dataset & Baseline Artifacts (Read-Only Reference)
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "dataset_paysim", "processed", "app_fraud_dataset.csv")
BASELINE_PKL_PATH = os.path.join(PROJECT_ROOT, "dataset_paysim", "processed", "model_ablated.pkl")
BASELINE_TXT_PATH = os.path.join(PROJECT_ROOT, "dataset_paysim", "processed", "model_ablated.txt")

# Model Registry Directories (Phase 10)
MODELS_ROOT = os.path.join(PROJECT_ROOT, "models", "app")
BASELINE_REGISTRY_DIR = os.path.join(MODELS_ROOT, "baseline", "APP_B_v1")
FEDERATED_REGISTRY_DIR = os.path.join(MODELS_ROOT, "federated")
SITES_DATA_DIR = os.path.join(PROJECT_ROOT, "app_fl", "sites_data")

# Exact 39 Features for APP Model B (Ablated) in Strict Positional Order
APP_MODEL_B_FEATURES: List[str] = [
    "type",
    "amount",
    "isFlaggedFraud",
    "transaction_hour",
    "transaction_day",
    "is_weekend",
    "customer_transaction_count",
    "customer_avg_transaction",
    "customer_std_transaction",
    "customer_max_transaction",
    "customer_amount_zscore",
    "amount_vs_average_ratio",
    "days_since_first_transaction",
    "beneficiary_transaction_count",
    "beneficiary_total_received",
    "beneficiary_avg_received",
    "beneficiary_unique_senders",
    "is_new_beneficiary",
    "balance_change_ratio",
    "transfer_percentage_of_balance",
    "large_transfer_flag",
    "round_amount_flag",
    "high_risk_amount_flag",
    "transaction_velocity_1h",
    "transaction_velocity_24h",
    "customer_age",
    "account_age_days",
    "salary_band",
    "employment_status",
    "beneficiary_age_days",
    "beneficiary_risk_score",
    "cop_result",
    "cop_override",
    "call_before_transaction",
    "sms_before_transaction",
    "victim_previous_fraud_count",
    "victim_risk_score",
    "beneficiary_known",
    "first_time_payee",
]

# Forbidden / Leakage Columns (Must never enter training or FL transmission)
FORBIDDEN_COLUMNS: List[str] = [
    "nameOrig",
    "nameDest",
    "scam_type",
    "fraud_category",
    "isFraud",
    "app_fraud_suspected",
    "app_fraud_risk_score",
    "app_fraud_label",
    "is_merchant_dest",
    "step_as_timestamp",
    "step",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

# Exact Categorical Vocabularies from model_ablated.txt line 246 (pandas_categorical)
CATEGORICAL_VOCABS: Dict[str, List[str]] = {
    "type": ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
    "salary_band": ["High", "Low", "Medium", "Very High"],
    "employment_status": ["Employed", "Retired", "Self-Employed", "Student", "Unemployed"],
    "cop_result": ["FAIL", "PASS"],
}

# Baseline Operating Thresholds (Calibrated on Validation Split 550 < step <= 650)
THRESHOLD_STRICT_01_FPR: float = 0.998786
THRESHOLD_STANDARD_10_FPR: float = 0.001162

# Baseline Hyperparameters
BASELINE_LGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "random_state": 42,
    "bagging_seed": 42,
    "feature_fraction_seed": 42,
    "data_random_seed": 42,
    "scale_pos_weight": 922.194,
    "verbose": -1,
    "n_jobs": -1,
}

# Configurable Federated Learning & Automation Settings (Phase 3, Phase 12 & Phase 13 Tree Budget)
FL_TRIGGER_MIN_LABELS: int = int(os.environ.get("FL_TRIGGER_MIN_LABELS", "20"))
FL_MIN_CLIENTS: int = int(os.environ.get("FL_MIN_CLIENTS", "3"))
FL_MAX_CLIENTS: int = int(os.environ.get("FL_MAX_CLIENTS", "10"))
FL_LOCAL_TREES_PER_ROUND: int = int(os.environ.get("FL_LOCAL_TREES_PER_ROUND", "2"))
FL_LEAF_REFIT_DECAY: float = float(os.environ.get("FL_LEAF_REFIT_DECAY", "0.75"))
FL_MAX_TOTAL_TREES: int = int(os.environ.get("FL_MAX_TOTAL_TREES", "30"))
FL_PROTECTED_BASE_TREES: int = int(os.environ.get("FL_PROTECTED_BASE_TREES", "4"))
FL_TREE_PRUNING_STRATEGY: str = os.environ.get("FL_TREE_PRUNING_STRATEGY", "combined")
VALIDATION_REQUIRED: bool = os.environ.get("VALIDATION_REQUIRED", "true").lower() == "true"
AUTO_DEPLOY: bool = os.environ.get("AUTO_DEPLOY", "false").lower() == "true"

# Configurable Differential Privacy Settings (Phase 14 / Phase 2 DP - Disabled by Default)
FL_DP_MODE: str = os.environ.get("FL_DP_MODE", "off")  # "off" | "record_level" | "client_level"
FL_DP_ADJACENCY: str = os.environ.get("FL_DP_ADJACENCY", "add_remove")  # "add_remove" | "replacement"
FL_DP_CLIP_NORM: float = float(os.environ.get("FL_DP_CLIP_NORM", "1.0"))  # C_g (record_level) or C_client (client_level)
FL_DP_HESSIAN_CLIP_NORM: float = float(os.environ.get("FL_DP_HESSIAN_CLIP_NORM", "0.25"))  # C_h (record_level)
FL_DP_NOISE_MULTIPLIER: float = float(os.environ.get("FL_DP_NOISE_MULTIPLIER", "2.5"))  # Effective round noise multiplier sigma
FL_DP_DELTA: float = float(os.environ.get("FL_DP_DELTA", "1e-5"))  # Target delta for (epsilon, delta)-DP
FL_DP_MAX_EPSILON: float = float(os.environ.get("FL_DP_MAX_EPSILON", "8.0"))  # Hard cumulative epsilon budget cap
FL_DP_POS_WEIGHT: float = float(os.environ.get("FL_DP_POS_WEIGHT", "1.0"))  # Public data-independent positive weight in DP mode
FL_DP_STEP_SIZE: float = float(os.environ.get("FL_DP_STEP_SIZE", "0.12"))  # Public Newton step size before 1/T ensemble damping
FL_DP_L2_REG: float = float(os.environ.get("FL_DP_L2_REG", "25.0"))  # Public L2 regularization floor for noisy Hessian denominator

