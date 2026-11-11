import os
import numpy as np

# Base directory setup (absolute paths based on file location to avoid hardcoding)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_DIR = os.path.join(BASE_DIR, "original")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# File paths
RAW_DATA_PATH = os.path.join(ORIGINAL_DIR, "dataset_paysim.csv")
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DIR, "app_fraud_dataset.csv")
SCHEMA_PATH = os.path.join(PROCESSED_DIR, "schema.json")
PREPROCESSING_REPORT_PATH = os.path.join(REPORTS_DIR, "preprocessing_report.md")
LABEL_VALIDATION_REPORT_PATH = os.path.join(REPORTS_DIR, "label_validation_report.md")
METRICS_REPORT_PATH = os.path.join(REPORTS_DIR, "metrics_report.md")
METRICS_BY_SUBSET_PATH = os.path.join(REPORTS_DIR, "metrics_by_subset.md")
MODEL_PATH = os.path.join(PROCESSED_DIR, "model.txt")
PIPELINE_LOG_PATH = os.path.join(REPORTS_DIR, "pipeline.log")

# Random seeds & generators for isolated execution and no label leakage
RANDOM_SEED_BEHAVIOR = 42
RANDOM_SEED_SYNTHETIC = 43
RANDOM_SEED_LABEL_NOISE = 44

# Initialize separate Generators for different components
rng_behavior = np.random.default_rng(RANDOM_SEED_BEHAVIOR)
rng_synthetic = np.random.default_rng(RANDOM_SEED_SYNTHETIC)
rng_label_noise = np.random.default_rng(RANDOM_SEED_LABEL_NOISE)

# Data categories
SCAM_TYPES = [
    "None",
    "Investment",
    "Romance",
    "Purchase",
    "Advance Fee",
    "Bank Impersonation",
    "Family Impersonation",
    "Police Impersonation"
]

EMPLOYMENT_STATUSES = [
    "Employed",
    "Self-Employed",
    "Unemployed",
    "Student",
    "Retired"
]

SALARY_BANDS = [
    "Low",
    "Medium",
    "High",
    "Very High"
]

# Optimal raw dtypes to conserve memory during 6.36M load
RAW_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float32",
    "nameOrig": "string",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "nameDest": "string",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
    "isFlaggedFraud": "int8"
}

# Threshold parameters for behavioral rules
HIGH_RISK_AMOUNT_THRESHOLD = 50000.0
LARGE_TRANSFER_THRESHOLD = 200000.0
LEAKAGE_AUC_THRESHOLD = 0.85
