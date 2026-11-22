"""
Data loading, bureau aggregation, and Reference Preprocessor module for NPA FL.
Implements strictly isolated reference-fitted transformations.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from npa_fl.common.config import (
    C2_1_ROOT,
    CATEGORICAL_FEATURES,
    NPA_35_FEATURES,
    NUMERICAL_IMPUTE_FEATURES,
    RAW_APPLICATION_PATH,
    RAW_BUREAU_PATH,
)
from npa_fl.common.feature_contract import validate_feature_matrix


NUMERICAL_35_FEATURES: List[str] = [
    c for c in NPA_35_FEATURES if c not in CATEGORICAL_FEATURES
]

RAW_BASE_REQUIRED_FEATURES: List[str] = [
    "DAYS_BIRTH",
    "DAYS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "AMT_INCOME_TOTAL",
]

RAW_DERIVED_ENGINEERED_MAP: Dict[str, Tuple[str, ...]] = {
    "AGE_YEARS": ("DAYS_BIRTH",),
    "REGISTRATION_YEARS": ("DAYS_REGISTRATION",),
    "PHONE_CHANGE_YEARS": ("DAYS_LAST_PHONE_CHANGE",),
    "LOAN_TO_INCOME_RATIO": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
    "EMI_TO_INCOME_RATIO": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
    "CREDIT_TO_GOODS_RATIO": ("AMT_CREDIT", "AMT_GOODS_PRICE"),
}


class ReferencePreprocessor:
    """
    Learned preprocessing transformations fit STRICTLY on the Reference initialization subset.
    Prevents any client data leakage into imputers, medians, or categorical encoders.
    Supports explicit raw vs. engineered input contracts and versioned serialization.
    """

    SCHEMA_VERSION: str = "2.0"
    SUPPORTED_LEGACY_VERSIONS = (None, "1.0")
    SUPPORTED_INPUT_CONTRACTS = ("auto", "raw", "engineered")

    def __init__(self):
        self.learned_medians: Dict[str, float] = {}
        self.learned_modes: Dict[str, Any] = {}
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.is_fitted: bool = False
        self.schema_version: str = self.SCHEMA_VERSION
        self.loaded_schema_version: Optional[str] = None

    def fit(self, df_ref: pd.DataFrame) -> "ReferencePreprocessor":
        """
        Fits medians, modes, and LabelEncoders strictly on the reference subset.
        Computes reference medians for all 29 numerical features in NPA_35_FEATURES
        (explicitly including EMPLOYMENT_YEARS) plus the auxiliary DAYS_EMPLOYED_MASKED.
        """
        df_work = df_ref.copy()
        self.learned_medians = {}
        self.learned_modes = {}
        self.label_encoders = {}
        self.is_fitted = False

        # Derive DAYS_EMPLOYED_MASKED if raw DAYS_EMPLOYED is provided
        if "DAYS_EMPLOYED_MASKED" not in df_work.columns and "DAYS_EMPLOYED" in df_work.columns:
            df_work["DAYS_EMPLOYED_MASKED"] = df_work["DAYS_EMPLOYED"].replace(365243, np.nan)

        # 1. Fit numerical medians for authoritative imputation features
        for col in NUMERICAL_IMPUTE_FEATURES:
            if col not in df_work.columns:
                raise ValueError(f"Required numeric imputation column '{col}' missing from reference DataFrame.")
            series_clean = df_work[col].replace([np.inf, -np.inf], np.nan)
            med = float(series_clean.median())
            if not np.isfinite(med):
                raise ValueError(f"Computed non-finite median for '{col}' in reference DataFrame.")
            self.learned_medians[col] = med

        # 2. Explicitly compute and store reference median for EMPLOYMENT_YEARS
        if "DAYS_EMPLOYED_MASKED" in df_work.columns:
            masked_days = df_work["DAYS_EMPLOYED_MASKED"].replace([np.inf, -np.inf], np.nan)
            masked_days_filled = masked_days.fillna(self.learned_medians["DAYS_EMPLOYED_MASKED"])
            emp_years_series = np.abs(masked_days_filled) / 365.0
            emp_med = float(emp_years_series.median())
            if not np.isfinite(emp_med):
                raise ValueError("Computed non-finite median for derived 'EMPLOYMENT_YEARS'.")
            self.learned_medians["EMPLOYMENT_YEARS"] = emp_med
        elif "EMPLOYMENT_YEARS" in df_work.columns:
            emp_clean = df_work["EMPLOYMENT_YEARS"].replace([np.inf, -np.inf], np.nan)
            emp_med = float(emp_clean.median())
            if not np.isfinite(emp_med):
                raise ValueError("Computed non-finite median for 'EMPLOYMENT_YEARS'.")
            self.learned_medians["EMPLOYMENT_YEARS"] = emp_med
        else:
            raise ValueError(
                "Reference DataFrame must contain DAYS_EMPLOYED_MASKED, DAYS_EMPLOYED, or EMPLOYMENT_YEARS."
            )

        # 3. Fit numerical medians for all remaining numeric features in NPA_35_FEATURES
        for col in NUMERICAL_35_FEATURES:
            if col in self.learned_medians:
                continue
            if col not in df_work.columns:
                raise ValueError(f"Required numerical feature '{col}' missing from reference DataFrame.")
            if not np.issubdtype(df_work[col].dtype, np.number):
                raise ValueError(f"Numerical feature '{col}' has non-numeric dtype '{df_work[col].dtype}'.")
            med = float(df_work[col].replace([np.inf, -np.inf], np.nan).median())
            if not np.isfinite(med):
                raise ValueError(f"Computed non-finite median for '{col}' in reference DataFrame.")
            self.learned_medians[col] = med

        # 4. Fit categorical modes and LabelEncoders strictly on reference subset
        for col in CATEGORICAL_FEATURES:
            if col not in df_work.columns:
                raise ValueError(f"Required categorical column '{col}' missing from reference DataFrame.")
            mode_val = df_work[col].mode()[0]
            self.learned_modes[col] = mode_val

            filled = df_work[col].fillna(mode_val).astype(str)
            le = LabelEncoder()
            le.fit(filled)
            self.label_encoders[col] = le

        self.is_fitted = True
        self.schema_version = self.SCHEMA_VERSION
        self.loaded_schema_version = self.SCHEMA_VERSION
        return self

    def _resolve_contract(self, df_out: pd.DataFrame, input_contract: str) -> str:
        """Determines and validates raw vs. engineered input schema contract."""
        if input_contract not in self.SUPPORTED_INPUT_CONTRACTS:
            raise ValueError(
                f"Invalid input_contract '{input_contract}'. Expected one of {self.SUPPORTED_INPUT_CONTRACTS}."
            )
        if input_contract != "auto":
            return input_contract

        # In auto mode, use raw derivation path if any derived financial/age column is absent
        # and raw source columns exist; otherwise validate as engineered 35-feature contract.
        missing_derived = [c for c in RAW_DERIVED_ENGINEERED_MAP if c not in df_out.columns]
        if missing_derived and set(RAW_BASE_REQUIRED_FEATURES).issubset(df_out.columns):
            return "raw"
        return "engineered"

    def transform(self, df_in: pd.DataFrame, input_contract: str = "auto") -> pd.DataFrame:
        """
        Applies fitted reference transformations to an incoming DataFrame.
        Enforces explicit contracts for raw vs. engineered 35-feature inputs, handles
        DAYS_EMPLOYED 365243 sentinel and EMPLOYMENT_YEARS fallback, guards against ratio
        zero-denominators, maps unseen categories to reference modes, and rejects non-finites.
        """
        if not self.is_fitted:
            raise RuntimeError("ReferencePreprocessor must be fitted before calling transform().")

        df_out = df_in.copy()
        effective_contract = self._resolve_contract(df_out, input_contract)

        if effective_contract == "raw":
            missing_raw = [c for c in RAW_BASE_REQUIRED_FEATURES if c not in df_out.columns]
            if missing_raw:
                raise ValueError(f"Raw input contract missing mandatory columns: {missing_raw}")
            if "DAYS_EMPLOYED_MASKED" not in df_out.columns and "DAYS_EMPLOYED" not in df_out.columns:
                raise ValueError(
                    "Raw input contract missing mandatory employment column ('DAYS_EMPLOYED' or 'DAYS_EMPLOYED_MASKED')."
                )

            # Check all other non-derived NPA features exist in input
            non_derived_required = [
                c for c in NPA_35_FEATURES
                if c not in RAW_DERIVED_ENGINEERED_MAP and c != "EMPLOYMENT_YEARS"
            ]
            missing_other = [c for c in non_derived_required if c not in df_out.columns]
            if missing_other:
                raise ValueError(f"Raw input contract missing mandatory features: {missing_other}")

            # Derive missing engineered features safely without silently inventing financial values
            if "AGE_YEARS" not in df_out.columns:
                df_out["AGE_YEARS"] = np.abs(df_out["DAYS_BIRTH"]) / 365.0
            if "REGISTRATION_YEARS" not in df_out.columns:
                df_out["REGISTRATION_YEARS"] = np.abs(df_out["DAYS_REGISTRATION"]) / 365.0
            if "PHONE_CHANGE_YEARS" not in df_out.columns:
                df_out["PHONE_CHANGE_YEARS"] = np.abs(df_out["DAYS_LAST_PHONE_CHANGE"]) / 365.0
            if "LOAN_TO_INCOME_RATIO" not in df_out.columns:
                df_out["LOAN_TO_INCOME_RATIO"] = (
                    df_out["AMT_CREDIT"] / df_out["AMT_INCOME_TOTAL"].replace(0, np.nan)
                )
            if "EMI_TO_INCOME_RATIO" not in df_out.columns:
                df_out["EMI_TO_INCOME_RATIO"] = (
                    df_out["AMT_ANNUITY"] / df_out["AMT_INCOME_TOTAL"].replace(0, np.nan)
                )
            if "CREDIT_TO_GOODS_RATIO" not in df_out.columns:
                df_out["CREDIT_TO_GOODS_RATIO"] = (
                    df_out["AMT_CREDIT"] / df_out["AMT_GOODS_PRICE"].replace(0, np.nan)
                )
        else:
            # Engineered 35-feature contract: all features except EMPLOYMENT_YEARS must exist;
            # EMPLOYMENT_YEARS may be derived if DAYS_EMPLOYED_MASKED or DAYS_EMPLOYED is provided.
            required_engineered = [c for c in NPA_35_FEATURES if c != "EMPLOYMENT_YEARS"]
            missing_eng = [c for c in required_engineered if c not in df_out.columns]
            if missing_eng:
                raise ValueError(f"Engineered input contract missing mandatory features: {missing_eng}")
            has_emp_source = any(
                col in df_out.columns for col in ("DAYS_EMPLOYED_MASKED", "DAYS_EMPLOYED", "EMPLOYMENT_YEARS")
            )
            if not has_emp_source:
                raise ValueError(
                    "Engineered input missing employment information: expected 'EMPLOYMENT_YEARS', "
                    "'DAYS_EMPLOYED_MASKED', or 'DAYS_EMPLOYED'."
                )

        # 1. Handle EMPLOYMENT_YEARS derivation / fallback without changing existing masked-days behavior
        if "DAYS_EMPLOYED_MASKED" in df_out.columns:
            masked_emp = df_out["DAYS_EMPLOYED_MASKED"].replace([np.inf, -np.inf], np.nan)
            masked_emp = masked_emp.fillna(self.learned_medians["DAYS_EMPLOYED_MASKED"])
            df_out["DAYS_EMPLOYED_MASKED"] = masked_emp
            df_out["EMPLOYMENT_YEARS"] = np.abs(masked_emp) / 365.0
        elif "DAYS_EMPLOYED" in df_out.columns:
            masked_emp = df_out["DAYS_EMPLOYED"].replace(365243, np.nan).replace([np.inf, -np.inf], np.nan)
            masked_emp = masked_emp.fillna(self.learned_medians["DAYS_EMPLOYED_MASKED"])
            df_out["EMPLOYMENT_YEARS"] = np.abs(masked_emp) / 365.0
        else:
            emp_years = df_out["EMPLOYMENT_YEARS"].replace([np.inf, -np.inf], np.nan)
            if (emp_years.dropna() < 0).any():
                raise ValueError("Invalid negative values detected in 'EMPLOYMENT_YEARS'.")
            df_out["EMPLOYMENT_YEARS"] = emp_years.fillna(self.learned_medians["EMPLOYMENT_YEARS"])

        # 2. Replace infinite values with NaN and impute numerical columns with reference medians
        for col, med in self.learned_medians.items():
            if col in ("DAYS_EMPLOYED_MASKED", "EMPLOYMENT_YEARS"):
                continue
            if col in df_out.columns:
                col_clean = df_out[col].replace([np.inf, -np.inf], np.nan)
                df_out[col] = col_clean.fillna(med)

        # 3. Impute & encode categorical features using reference encoders
        for col in CATEGORICAL_FEATURES:
            mode_val = self.learned_modes[col]
            le = self.label_encoders[col]
            known_classes = set(le.classes_)

            filled = df_out[col].fillna(mode_val).astype(str)
            filled = filled.apply(lambda x: x if x in known_classes else mode_val)
            df_out[col] = le.transform(filled)

        # 4. Enforce strict 35-feature schema and ordering
        X_out = df_out[NPA_35_FEATURES].copy()
        is_valid, errors = validate_feature_matrix(X_out)
        if not is_valid:
            raise ValueError(f"Transformation produced an invalid feature matrix: {errors}")

        return X_out

    def save(self, filepath: Union[str, Path]) -> None:
        """Saves fitted preprocessor state using versioned joblib payload."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted ReferencePreprocessor.")
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "learned_medians": self.learned_medians,
            "learned_modes": self.learned_modes,
            "label_encoders": self.label_encoders,
            "is_fitted": self.is_fitted,
            "features": list(NPA_35_FEATURES),
        }
        joblib.dump(payload, filepath)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "ReferencePreprocessor":
        """
        Loads fitted preprocessor state from disk and validates schema compatibility.
        Supports current v2.0 payloads and read-only legacy v1 payloads (backfilling
        EMPLOYMENT_YEARS fallback deterministically from DAYS_EMPLOYED_MASKED if absent).
        """
        payload = joblib.load(filepath)
        if not isinstance(payload, dict):
            raise ValueError("Invalid ReferencePreprocessor payload: expected dict.")

        required_keys = {"learned_medians", "learned_modes", "label_encoders", "is_fitted", "features"}
        missing_keys = required_keys - set(payload.keys())
        if missing_keys:
            raise ValueError(f"Incompatible ReferencePreprocessor payload; missing keys: {sorted(missing_keys)}")

        if payload.get("features") != NPA_35_FEATURES:
            raise ValueError("Feature list mismatch in serialized ReferencePreprocessor.")

        version = payload.get("schema_version")
        if version != cls.SCHEMA_VERSION and version not in cls.SUPPORTED_LEGACY_VERSIONS:
            raise ValueError(f"Unsupported ReferencePreprocessor schema_version: {version!r}")

        medians = dict(payload["learned_medians"])
        if version in cls.SUPPORTED_LEGACY_VERSIONS:
            if "DAYS_EMPLOYED_MASKED" not in medians:
                raise ValueError(
                    "Legacy ReferencePreprocessor payload missing required 'DAYS_EMPLOYED_MASKED' median."
                )
            if "EMPLOYMENT_YEARS" not in medians:
                medians["EMPLOYMENT_YEARS"] = float(abs(medians["DAYS_EMPLOYED_MASKED"]) / 365.0)
            loaded_tag = "1.0-compat"
        else:
            if "DAYS_EMPLOYED_MASKED" not in medians:
                raise ValueError("v2.0 ReferencePreprocessor payload missing 'DAYS_EMPLOYED_MASKED'.")
            loaded_tag = cls.SCHEMA_VERSION

        missing_num_medians = [c for c in NUMERICAL_35_FEATURES if c not in medians]
        if missing_num_medians:
            raise ValueError(f"Loaded preprocessor missing numerical medians for: {missing_num_medians}")
        if not all(isinstance(v, (int, float, np.number)) and np.isfinite(float(v)) for v in medians.values()):
            raise ValueError("Loaded preprocessor contains non-finite median value.")

        missing_cats = [c for c in CATEGORICAL_FEATURES if c not in payload["learned_modes"] or c not in payload["label_encoders"]]
        if missing_cats:
            raise ValueError(f"Loaded preprocessor missing categorical state for: {missing_cats}")

        instance = cls()
        instance.learned_medians = {k: float(v) for k, v in medians.items()}
        instance.learned_modes = dict(payload["learned_modes"])
        instance.label_encoders = dict(payload["label_encoders"])
        instance.is_fitted = bool(payload["is_fitted"])
        instance.schema_version = cls.SCHEMA_VERSION
        instance.loaded_schema_version = loaded_tag
        return instance


def load_raw_and_aggregate_bureau(use_cache: bool = True) -> pd.DataFrame:
    """
    Loads raw application_train.csv and bureau.csv, filters to Cash loans,
    and performs exact deterministic bureau aggregation.
    Returns merged DataFrame with raw engineered ratio features.
    Caches the merged DataFrame in scratch/npa_phase_c2_1/ for fast reproducible access.
    """
    cache_path = C2_1_ROOT / "df_merged_raw.joblib"
    if use_cache and cache_path.exists():
        return joblib.load(cache_path)

    app_cols = [
        "SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "CODE_GENDER",
        "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
        "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_HOUSING_TYPE",
        "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_LAST_PHONE_CHANGE",
        "OCCUPATION_TYPE", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
        "ORGANIZATION_TYPE", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "OBS_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE",
        "AMT_REQ_CREDIT_BUREAU_YEAR"
    ]

    df_app = pd.read_csv(RAW_APPLICATION_PATH, usecols=app_cols)
    df_cash = df_app[df_app["NAME_CONTRACT_TYPE"] == "Cash loans"].copy().reset_index(drop=True)

    df_b = pd.read_csv(RAW_BUREAU_PATH)
    bureau_basic = df_b.groupby("SK_ID_CURR").agg(
        BUREAU_TOTAL_LOANS=("SK_ID_BUREAU", "count"),
        BUREAU_TOTAL_CREDIT=("AMT_CREDIT_SUM", "sum"),
        BUREAU_TOTAL_DEBT=("AMT_CREDIT_SUM_DEBT", "sum"),
        BUREAU_AVG_CREDIT=("AMT_CREDIT_SUM", "mean"),
        BUREAU_AVG_DEBT=("AMT_CREDIT_SUM_DEBT", "mean"),
        BUREAU_LAST_CREDIT_DAYS=("DAYS_CREDIT", "max")
    )

    active_closed = pd.crosstab(df_b["SK_ID_CURR"], df_b["CREDIT_ACTIVE"]).rename(columns={
        "Active": "BUREAU_ACTIVE_LOANS",
        "Closed": "BUREAU_CLOSED_LOANS"
    })[["BUREAU_ACTIVE_LOANS", "BUREAU_CLOSED_LOANS"]]

    loan_types = pd.crosstab(df_b["SK_ID_CURR"], df_b["CREDIT_TYPE"])
    loan_types_sub = pd.DataFrame(index=loan_types.index)
    loan_types_sub["BUREAU_CONSUMER_CREDIT_COUNT"] = loan_types["Consumer credit"] if "Consumer credit" in loan_types else 0
    loan_types_sub["BUREAU_CREDIT_CARD_COUNT"] = loan_types["Credit card"] if "Credit card" in loan_types else 0

    bureau_features = bureau_basic.join(active_closed, how="left").join(loan_types_sub, how="left").reset_index()
    bureau_features["BUREAU_TOTAL_DEBT"] = bureau_features["BUREAU_TOTAL_DEBT"].clip(lower=0)
    bureau_features["BUREAU_DEBT_TO_CREDIT_RATIO"] = (
        bureau_features["BUREAU_TOTAL_DEBT"] / bureau_features["BUREAU_TOTAL_CREDIT"].replace(0, np.nan)
    ).fillna(0)

    df_merged = df_cash.merge(bureau_features, on="SK_ID_CURR", how="left")
    bureau_cols = [c for c in bureau_features.columns if c != "SK_ID_CURR"]
    df_merged[bureau_cols] = df_merged[bureau_cols].fillna(0)

    # Feature engineering formulas
    df_merged["AGE_YEARS"] = np.abs(df_merged["DAYS_BIRTH"]) / 365.0
    df_merged["REGISTRATION_YEARS"] = np.abs(df_merged["DAYS_REGISTRATION"]) / 365.0
    df_merged["PHONE_CHANGE_YEARS"] = np.abs(df_merged["DAYS_LAST_PHONE_CHANGE"]) / 365.0
    df_merged["LOAN_TO_INCOME_RATIO"] = df_merged["AMT_CREDIT"] / df_merged["AMT_INCOME_TOTAL"]
    df_merged["EMI_TO_INCOME_RATIO"] = df_merged["AMT_ANNUITY"] / df_merged["AMT_INCOME_TOTAL"]
    df_merged["CREDIT_TO_GOODS_RATIO"] = df_merged["AMT_CREDIT"] / df_merged["AMT_GOODS_PRICE"]
    df_merged["DAYS_EMPLOYED_MASKED"] = df_merged["DAYS_EMPLOYED"].replace(365243, np.nan)

    # Cache for reproducible fast access
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(df_merged, cache_path)

    return df_merged
