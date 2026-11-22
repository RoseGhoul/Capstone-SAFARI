"""
serving/npa_adapter.py
======================
Thread-safe, fail-closed model adapter and trusted read-only artifact loader
for SAFARI NPA credit-risk inference (Phase S1-R1 hardened).

Security & Governance Invariants:
- Code-anchored immutable SHA-256 trust descriptors for the approved Phase S1
  reference bundle (NPA_REF_LGBM_50, provenance="NON_PRIVATE_REFERENCE").
- Zero untrusted pickle/joblib deserialization: serves LightGBM text booster
  (NPA_REF_LGBM_50.txt) and pure data-only JSON preprocessor state
  (reference_preprocessor.json), while also verifying frozen joblib checksums.
- DP_FL_VALIDATED promotion is disabled in Phase S1 regardless of local
  manifest metadata or environment variables.
- Strict pre-preprocessing input validation rejecting client-supplied NaN/Inf,
  unknown feature keys, ambiguous or numeric categoricals in raw/engineered
  modes, and prohibited leakage columns.
- Sanitized public error codes preventing host filesystem path disclosure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

logger = logging.getLogger("serving.npa")


# Canonical ordered 35-feature schema matching npa_fl.common.config.NPA_35_FEATURES
NPA_35_FEATURES: List[str] = [
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "AGE_YEARS",
    "EMPLOYMENT_YEARS",
    "REGISTRATION_YEARS",
    "PHONE_CHANGE_YEARS",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "AMT_INCOME_TOTAL",
    "LOAN_TO_INCOME_RATIO",
    "EMI_TO_INCOME_RATIO",
    "CREDIT_TO_GOODS_RATIO",
    "BUREAU_LAST_CREDIT_DAYS",
    "BUREAU_DEBT_TO_CREDIT_RATIO",
    "BUREAU_TOTAL_CREDIT",
    "BUREAU_TOTAL_DEBT",
    "BUREAU_AVG_CREDIT",
    "BUREAU_AVG_DEBT",
    "BUREAU_ACTIVE_LOANS",
    "BUREAU_CLOSED_LOANS",
    "ORGANIZATION_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_HOUSING_TYPE",
    "BUREAU_TOTAL_LOANS",
    "OCCUPATION_TYPE",
    "BUREAU_CONSUMER_CREDIT_COUNT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "BUREAU_CREDIT_CARD_COUNT",
    "REGION_RATING_CLIENT_W_CITY",
    "REGION_RATING_CLIENT",
    "CODE_GENDER",
]

NPA_CATEGORICAL_FEATURES: List[str] = [
    "ORGANIZATION_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "CODE_GENDER",
]

NPA_NUMERICAL_FEATURES: List[str] = [
    c for c in NPA_35_FEATURES if c not in NPA_CATEGORICAL_FEATURES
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

ALLOWED_ENCODED_FEATURES: FrozenSet[str] = frozenset(NPA_35_FEATURES)
ALLOWED_ENGINEERED_FEATURES: FrozenSet[str] = frozenset(NPA_35_FEATURES) | frozenset(
    {"DAYS_EMPLOYED", "DAYS_EMPLOYED_MASKED"}
)
ALLOWED_RAW_FEATURES: FrozenSet[str] = (
    frozenset(NPA_35_FEATURES)
    | frozenset(RAW_BASE_REQUIRED_FEATURES)
    | frozenset({"DAYS_EMPLOYED", "DAYS_EMPLOYED_MASKED"})
)

PROHIBITED_LEAKAGE_COLUMNS: FrozenSet[str] = frozenset(
    {"SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE"}
)
NON_FINITE_STRING_TOKENS: FrozenSet[str] = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)

# Immutable code-controlled trust anchors for Phase S1 frozen reference artifacts.
# Modifying npa_model_manifest.json or redirecting NPA_MODEL_DIR cannot override these digests.
TRUSTED_REFERENCE_MODEL_TXT_SHA256 = (
    "629801708f451c677c0d24daf1c33be2d515feb7520772f790777577ec7b82b0"
)
TRUSTED_REFERENCE_MODEL_JOBLIB_SHA256 = (
    "c3fd45c4ec08a59ec9c165aa335ed67a453efa542ed2c9d103f35bb83c27240f"
)
TRUSTED_REFERENCE_PREPROCESSOR_JSON_SHA256 = (
    "c05396da8dabe35de8e53cff41ce826f251b85ac66d4506d6e1d60ac59a6c23f"
)
TRUSTED_REFERENCE_PREPROCESSOR_JOBLIB_SHA256 = (
    "7486796ccf038557e3a027fe320d03038d6f0fdd61db6db4a4ebd85f1d8c6709"
)

TRUSTED_REFERENCE_ARTIFACTS = MappingProxyType(
    {
        "NPA_REF_LGBM_50": MappingProxyType(
            {
                "model_version": "NPA_REF_LGBM_50_v1",
                "provenance": "NON_PRIVATE_REFERENCE",
                "model_sha256": TRUSTED_REFERENCE_MODEL_TXT_SHA256,
                "joblib_sha256": TRUSTED_REFERENCE_MODEL_JOBLIB_SHA256,
                "preprocessor_json_sha256": TRUSTED_REFERENCE_PREPROCESSOR_JSON_SHA256,
                "preprocessor_joblib_sha256": TRUSTED_REFERENCE_PREPROCESSOR_JOBLIB_SHA256,
            }
        )
    }
)

EXPECTED_FEATURE_SCHEMA_VERSION = "npa_35_v1"
DOCUMENTED_OPERATING_THRESHOLDS: Dict[str, float] = {
    "conservative_high_recall": 0.40,
    "balanced": 0.50,
    "strict_lower_fpr": 0.60,
}

DEFAULT_NPA_MODEL_DIR = Path(__file__).resolve().parent / "npa_model"
DEFAULT_MANIFEST_FILENAME = "npa_model_manifest.json"

# Sanitized public error codes (never include host paths or stack traces)
ERR_MODEL_INTEGRITY_FAILED = "NPA_MODEL_INTEGRITY_FAILED"
ERR_MODEL_INCOMPATIBLE = "NPA_MODEL_INCOMPATIBLE"
ERR_DP_FL_PROMOTION_DISABLED = "NPA_DP_FL_PROMOTION_DISABLED"
ERR_MODEL_UNAVAILABLE = "NPA_MODEL_UNAVAILABLE"
ERR_MODEL_DISABLED = "NPA_MODEL_DISABLED"


class NPAModelError(Exception):
    """Base exception for NPA model adapter failures with sanitized public metadata."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = ERR_MODEL_UNAVAILABLE,
        public_message: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.public_message = public_message or "NPA reference model is currently unavailable."


class NPAModelIntegrityError(NPAModelError):
    """Raised when artifact checksums, paths, or trusted anchors fail."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = ERR_MODEL_INTEGRITY_FAILED,
        public_message: str = "NPA model artifact failed integrity verification.",
    ) -> None:
        super().__init__(message, error_code=error_code, public_message=public_message)


class NPAModelCompatibilityError(NPAModelError):
    """Raised when model topology, schema, or promotion governance is incompatible."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = ERR_MODEL_INCOMPATIBLE,
        public_message: str = "NPA model artifact failed compatibility or governance verification.",
    ) -> None:
        super().__init__(message, error_code=error_code, public_message=public_message)


class NPAModelUnavailableError(NPAModelError):
    """Raised when no verified NPA model snapshot is currently loaded."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = ERR_MODEL_UNAVAILABLE,
        public_message: str = "NPA reference model is currently unavailable.",
    ) -> None:
        super().__init__(message, error_code=error_code, public_message=public_message)


class NPAInputValidationError(ValueError):
    """Raised when applicant input fails schema, leakage, mode, or finite-value checks."""


def compute_file_sha256(path: Path) -> str:
    """Computes lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _resolve_confined_path(base_dir: Path, relative_name: str) -> Path:
    """Resolves a relative artifact filename strictly within base_dir."""
    if not relative_name or not isinstance(relative_name, str):
        raise NPAModelIntegrityError("Artifact filename must be a non-empty string.")
    rel = Path(relative_name)
    if rel.is_absolute():
        raise NPAModelIntegrityError(f"Absolute artifact path rejected: {relative_name!r}")
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / rel).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise NPAModelIntegrityError(
            f"Artifact path escapes model directory: {relative_name!r}"
        ) from exc
    return candidate


def _is_plain_number(val: Any) -> bool:
    """Returns True for non-boolean finite int/float/numpy scalars."""
    if isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (int, float, np.number)):
        return bool(math.isfinite(float(val)))
    return False


def _is_any_number(val: Any) -> bool:
    """Returns True for any non-boolean numeric value (including non-finite floats)."""
    return not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, float, np.number))


class StandaloneReferencePreprocessor:
    """
    Standalone serving implementation of the reference-fitted preprocessing
    contract matching npa_fl.common.data.ReferencePreprocessor.

    Uses pure data-only JSON state (category class lists, learned medians,
    learned modes) so serving requires zero pickle deserialization.
    """

    SCHEMA_VERSION = "2.0-json"
    SUPPORTED_INPUT_CONTRACTS = ("auto", "raw", "engineered", "encoded")

    def __init__(
        self,
        learned_medians: Dict[str, float],
        learned_modes: Dict[str, str],
        category_classes: Dict[str, List[str]],
        loaded_schema_version: str,
    ) -> None:
        self.learned_medians = learned_medians
        self.learned_modes = learned_modes
        self.category_classes = category_classes
        self._category_to_code: Dict[str, Dict[str, int]] = {
            col: {cls_name: idx for idx, cls_name in enumerate(classes)}
            for col, classes in category_classes.items()
        }
        self.loaded_schema_version = loaded_schema_version

    @classmethod
    def _validate_and_build(
        cls,
        medians_raw: Mapping[str, Any],
        modes_raw: Mapping[str, Any],
        classes_raw: Mapping[str, List[str]],
        features: Any,
        is_fitted: Any,
        loaded_tag: str,
    ) -> "StandaloneReferencePreprocessor":
        if list(features) != NPA_35_FEATURES:
            raise NPAModelCompatibilityError("Feature list mismatch in serialized preprocessor.")
        if not bool(is_fitted):
            raise NPAModelCompatibilityError("Serialized preprocessor is marked unfitted.")

        medians = dict(medians_raw)
        if "DAYS_EMPLOYED_MASKED" not in medians:
            raise NPAModelCompatibilityError("Preprocessor payload missing 'DAYS_EMPLOYED_MASKED' median.")
        if "EMPLOYMENT_YEARS" not in medians:
            medians["EMPLOYMENT_YEARS"] = float(abs(float(medians["DAYS_EMPLOYED_MASKED"])) / 365.0)

        missing_num = [c for c in NPA_NUMERICAL_FEATURES if c not in medians]
        if missing_num:
            raise NPAModelCompatibilityError(f"Preprocessor missing numerical medians: {missing_num}")
        if not all(_is_plain_number(v) for v in medians.values()):
            raise NPAModelCompatibilityError("Preprocessor contains non-finite median value.")

        modes = {str(k): str(v) for k, v in modes_raw.items()}
        cat_classes = {str(k): [str(item) for item in v] for k, v in classes_raw.items()}
        missing_cats = [c for c in NPA_CATEGORICAL_FEATURES if c not in modes or c not in cat_classes]
        if missing_cats:
            raise NPAModelCompatibilityError(f"Preprocessor missing categorical state: {missing_cats}")
        for col in NPA_CATEGORICAL_FEATURES:
            if not cat_classes[col] or modes[col] not in cat_classes[col]:
                raise NPAModelCompatibilityError(
                    f"Preprocessor categorical mode for '{col}' not found in category classes."
                )

        return cls(
            learned_medians={k: float(v) for k, v in medians.items()},
            learned_modes=modes,
            category_classes=cat_classes,
            loaded_schema_version=loaded_tag,
        )

    @classmethod
    def from_json_file(cls, filepath: Path) -> "StandaloneReferencePreprocessor":
        """Loads pure data-only JSON preprocessor state without pickle deserialization."""
        try:
            with open(filepath, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception as exc:
            raise NPAModelCompatibilityError(f"Failed to parse JSON preprocessor artifact: {exc}") from exc

        if not isinstance(payload, dict):
            raise NPAModelCompatibilityError("Invalid JSON preprocessor payload: expected dict.")

        required_keys = {
            "schema_version",
            "is_fitted",
            "features",
            "learned_medians",
            "learned_modes",
            "category_classes",
        }
        missing_keys = required_keys - set(payload.keys())
        if missing_keys:
            raise NPAModelCompatibilityError(
                f"Incompatible JSON preprocessor payload; missing keys: {sorted(missing_keys)}"
            )
        if payload.get("schema_version") != cls.SCHEMA_VERSION:
            raise NPAModelCompatibilityError(
                f"Unsupported JSON preprocessor schema_version: {payload.get('schema_version')!r}"
            )

        return cls._validate_and_build(
            medians_raw=payload["learned_medians"],
            modes_raw=payload["learned_modes"],
            classes_raw=payload["category_classes"],
            features=payload["features"],
            is_fitted=payload["is_fitted"],
            loaded_tag=cls.SCHEMA_VERSION,
        )

    @classmethod
    def from_joblib_file(cls, filepath: Path) -> "StandaloneReferencePreprocessor":
        """
        Loads the frozen legacy joblib preprocessor ONLY after verifying its exact
        SHA-256 against the immutable code-anchored frozen digest. Refuses to
        deserialize any untrusted or modified joblib file.
        """
        actual_sha = compute_file_sha256(filepath)
        if actual_sha != TRUSTED_REFERENCE_PREPROCESSOR_JOBLIB_SHA256:
            raise NPAModelIntegrityError(
                f"Refusing to deserialize untrusted joblib preprocessor (sha256={actual_sha})."
            )
        payload = joblib.load(filepath)
        if not isinstance(payload, dict):
            raise NPAModelCompatibilityError("Invalid joblib preprocessor payload: expected dict.")
        required_keys = {"learned_medians", "learned_modes", "label_encoders", "is_fitted", "features"}
        missing_keys = required_keys - set(payload.keys())
        if missing_keys:
            raise NPAModelCompatibilityError(
                f"Incompatible joblib preprocessor payload; missing keys: {sorted(missing_keys)}"
            )
        classes_raw = {
            col: [str(c) for c in payload["label_encoders"][col].classes_]
            for col in NPA_CATEGORICAL_FEATURES
            if col in payload["label_encoders"]
        }
        return cls._validate_and_build(
            medians_raw=payload["learned_medians"],
            modes_raw=payload["learned_modes"],
            classes_raw=classes_raw,
            features=payload["features"],
            is_fitted=payload["is_fitted"],
            loaded_tag="1.0-joblib-anchored",
        )

    def _validate_client_values_finite_and_safe(self, row: Mapping[str, Any]) -> None:
        """
        Rejects prohibited leakage columns and client-supplied NaN/Infinity or
        non-finite string tokens before any preprocessing runs.
        """
        prohibited = PROHIBITED_LEAKAGE_COLUMNS.intersection(row.keys())
        if prohibited:
            raise NPAInputValidationError(
                f"Prohibited leakage/identifier columns rejected in features payload: {sorted(prohibited)}"
            )

        for col, val in row.items():
            if val is None:
                continue
            if isinstance(val, (bool, np.bool_)):
                raise NPAInputValidationError(f"Boolean value is not valid for feature '{col}'.")
            if isinstance(val, (float, np.floating)):
                if not math.isfinite(float(val)):
                    raise NPAInputValidationError(
                        f"Non-finite numerical value (NaN/Infinity) rejected for feature '{col}'."
                    )
            elif isinstance(val, str):
                if col not in NPA_CATEGORICAL_FEATURES and val.strip().lower() in NON_FINITE_STRING_TOKENS:
                    raise NPAInputValidationError(
                        f"Non-finite string token rejected for numerical feature '{col}'."
                    )

    def resolve_input_mode(self, row: Mapping[str, Any], input_mode: str = "auto") -> str:
        """
        Resolves input contract ('raw', 'engineered', or 'encoded') for a single record.
        Prevents encoded payloads with missing numeric values from falling back to
        engineered mode and corrupting numeric category codes.
        """
        if input_mode not in self.SUPPORTED_INPUT_CONTRACTS:
            raise NPAInputValidationError(
                f"Invalid input_mode '{input_mode}'. Expected one of {self.SUPPORTED_INPUT_CONTRACTS}."
            )
        if input_mode != "auto":
            return input_mode

        keys = set(row.keys())
        missing_derived = [c for c in RAW_DERIVED_ENGINEERED_MAP if c not in keys]
        has_raw_base = set(RAW_BASE_REQUIRED_FEATURES).issubset(keys)
        if missing_derived and has_raw_base:
            return "raw"

        has_all_35 = ALLOWED_ENCODED_FEATURES.issubset(keys)
        present_cat_vals = [row[c] for c in NPA_CATEGORICAL_FEATURES if c in keys and row[c] is not None]
        any_num_cat = any(_is_any_number(v) for v in present_cat_vals)
        any_str_cat = any(isinstance(v, str) for v in present_cat_vals)

        if any_num_cat and any_str_cat:
            raise NPAInputValidationError(
                "Ambiguous mixed numeric and string categorical features in 'auto' mode; specify input_mode explicitly."
            )

        if any_num_cat:
            if has_all_35 and keys == ALLOWED_ENCODED_FEATURES:
                return "encoded"
            raise NPAInputValidationError(
                "Numeric categorical values detected with incomplete or non-encoded schema; "
                "specify input_mode='encoded' with exact 35 finite features or supply string categories."
            )

        if has_all_35 and not present_cat_vals:
            # All 6 categoricals are None while all 35 keys exist: cannot distinguish encoded-with-nulls vs engineered
            raise NPAInputValidationError(
                "Ambiguous input_mode='auto' when all categorical features are null; specify input_mode explicitly."
            )

        return "engineered"

    def _coerce_numeric_series(self, series: pd.Series, col_name: str) -> pd.Series:
        """Rejects booleans, non-numeric strings, and non-finite string tokens."""
        for val in series:
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            if isinstance(val, (bool, np.bool_)):
                raise NPAInputValidationError(f"Boolean value is not valid for numeric feature '{col_name}'.")
            if isinstance(val, str) and val.strip().lower() in NON_FINITE_STRING_TOKENS:
                raise NPAInputValidationError(
                    f"Non-finite string token rejected for numeric feature '{col_name}'."
                )
        try:
            coerced = pd.to_numeric(series, errors="raise")
        except (TypeError, ValueError) as exc:
            raise NPAInputValidationError(
                f"Non-numeric value supplied for numerical feature '{col_name}'."
            ) from exc
        arr = coerced.astype(np.float64)
        if np.isinf(arr.to_numpy(dtype=np.float64, na_value=0.0)).any():
            raise NPAInputValidationError(
                f"Non-finite numerical value (Infinity) rejected for feature '{col_name}'."
            )
        return arr

    def transform_records(
        self,
        records: List[Mapping[str, Any]],
        input_mode: str = "auto",
    ) -> Tuple[pd.DataFrame, str]:
        """
        Validates and transforms a batch of applicant feature dicts into an exact
        ordered 35-feature float64 DataFrame.
        """
        if not records:
            raise NPAInputValidationError("At least one applicant feature payload is required.")

        for idx, rec in enumerate(records):
            if not isinstance(rec, Mapping) or not rec:
                raise NPAInputValidationError(f"Record at index {idx} must be a non-empty object.")
            self._validate_client_values_finite_and_safe(rec)

        resolved_modes = {self.resolve_input_mode(rec, input_mode) for rec in records}
        if len(resolved_modes) != 1:
            raise NPAInputValidationError(
                f"Mixed input modes detected within batch: {sorted(resolved_modes)}. "
                "Specify input_mode explicitly or keep batch schema consistent."
            )
        effective_mode = next(iter(resolved_modes))

        # Enforce strict authoritative feature-key allowlists per mode (reject unknown keys)
        allowed_set = (
            ALLOWED_ENCODED_FEATURES
            if effective_mode == "encoded"
            else (ALLOWED_RAW_FEATURES if effective_mode == "raw" else ALLOWED_ENGINEERED_FEATURES)
        )
        for rec in records:
            unknown_keys = sorted(set(rec.keys()) - allowed_set)
            if unknown_keys:
                raise NPAInputValidationError(
                    f"Unexpected feature keys rejected for '{effective_mode}' input mode: {unknown_keys}"
                )

        df_out = pd.DataFrame([dict(r) for r in records])

        if effective_mode == "encoded":
            missing_35 = [c for c in NPA_35_FEATURES if c not in df_out.columns]
            if missing_35:
                raise NPAInputValidationError(
                    f"Encoded input mode missing mandatory 35 features: {missing_35}"
                )

            encoded_df = pd.DataFrame(index=df_out.index)
            for col in NPA_35_FEATURES:
                if df_out[col].isna().any():
                    raise NPAInputValidationError(
                        f"Encoded input feature '{col}' cannot be null; finite numeric value required."
                    )
                numeric_col = self._coerce_numeric_series(df_out[col], col)
                if numeric_col.isna().any() or not np.isfinite(numeric_col.to_numpy()).all():
                    raise NPAInputValidationError(
                        f"Encoded input feature '{col}' contains NaN or infinite values."
                    )
                if col in NPA_CATEGORICAL_FEATURES:
                    max_code = len(self.category_classes[col]) - 1
                    vals = numeric_col.to_numpy()
                    if (
                        not np.all(np.equal(np.mod(vals, 1.0), 0.0))
                        or (vals < 0).any()
                        or (vals > max_code).any()
                    ):
                        raise NPAInputValidationError(
                            f"Encoded categorical feature '{col}' contains out-of-range code (expected int in [0, {max_code}])."
                        )
                encoded_df[col] = numeric_col
            return encoded_df[NPA_35_FEATURES], effective_mode

        if effective_mode == "raw":
            missing_raw = [c for c in RAW_BASE_REQUIRED_FEATURES if c not in df_out.columns]
            if missing_raw:
                raise NPAInputValidationError(f"Raw input contract missing mandatory columns: {missing_raw}")
            if "DAYS_EMPLOYED_MASKED" not in df_out.columns and "DAYS_EMPLOYED" not in df_out.columns:
                raise NPAInputValidationError(
                    "Raw input contract missing employment column ('DAYS_EMPLOYED' or 'DAYS_EMPLOYED_MASKED')."
                )
            non_derived_required = [
                c for c in NPA_35_FEATURES
                if c not in RAW_DERIVED_ENGINEERED_MAP and c != "EMPLOYMENT_YEARS"
            ]
            missing_other = [c for c in non_derived_required if c not in df_out.columns]
            if missing_other:
                raise NPAInputValidationError(f"Raw input contract missing mandatory features: {missing_other}")

            for raw_col in (
                "DAYS_BIRTH",
                "DAYS_REGISTRATION",
                "DAYS_LAST_PHONE_CHANGE",
                "AMT_CREDIT",
                "AMT_INCOME_TOTAL",
                "AMT_ANNUITY",
                "AMT_GOODS_PRICE",
            ):
                df_out[raw_col] = self._coerce_numeric_series(df_out[raw_col], raw_col)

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
            required_engineered = [c for c in NPA_35_FEATURES if c != "EMPLOYMENT_YEARS"]
            missing_eng = [c for c in required_engineered if c not in df_out.columns]
            if missing_eng:
                raise NPAInputValidationError(
                    f"Engineered input contract missing mandatory features: {missing_eng}"
                )
            if not any(c in df_out.columns for c in ("DAYS_EMPLOYED_MASKED", "DAYS_EMPLOYED", "EMPLOYMENT_YEARS")):
                raise NPAInputValidationError(
                    "Engineered input missing employment information ('EMPLOYMENT_YEARS', 'DAYS_EMPLOYED_MASKED', or 'DAYS_EMPLOYED')."
                )

        if "DAYS_EMPLOYED_MASKED" in df_out.columns:
            masked_emp = self._coerce_numeric_series(df_out["DAYS_EMPLOYED_MASKED"], "DAYS_EMPLOYED_MASKED")
            masked_emp = masked_emp.fillna(self.learned_medians["DAYS_EMPLOYED_MASKED"])
            df_out["DAYS_EMPLOYED_MASKED"] = masked_emp
            df_out["EMPLOYMENT_YEARS"] = np.abs(masked_emp) / 365.0
        elif "DAYS_EMPLOYED" in df_out.columns:
            masked_emp = self._coerce_numeric_series(df_out["DAYS_EMPLOYED"], "DAYS_EMPLOYED")
            masked_emp = masked_emp.replace(365243, np.nan).fillna(self.learned_medians["DAYS_EMPLOYED_MASKED"])
            df_out["EMPLOYMENT_YEARS"] = np.abs(masked_emp) / 365.0
        else:
            emp_years = self._coerce_numeric_series(df_out["EMPLOYMENT_YEARS"], "EMPLOYMENT_YEARS")
            if (emp_years.dropna() < 0).any():
                raise NPAInputValidationError("Invalid negative values detected in 'EMPLOYMENT_YEARS'.")
            df_out["EMPLOYMENT_YEARS"] = emp_years.fillna(self.learned_medians["EMPLOYMENT_YEARS"])

        for col in NPA_NUMERICAL_FEATURES:
            if col == "EMPLOYMENT_YEARS":
                continue
            med = self.learned_medians[col]
            coerced = self._coerce_numeric_series(df_out[col], col)
            df_out[col] = coerced.replace([np.inf, -np.inf], np.nan).fillna(med)

        # In raw and engineered modes, categorical features MUST be strings or None (never numeric codes)
        for col in NPA_CATEGORICAL_FEATURES:
            mode_val = self.learned_modes[col]
            code_map = self._category_to_code[col]
            encoded_vals: List[float] = []
            for raw_val in df_out[col]:
                if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
                    encoded_vals.append(float(code_map[mode_val]))
                elif isinstance(raw_val, str):
                    mapped = raw_val if raw_val in code_map else mode_val
                    encoded_vals.append(float(code_map[mapped]))
                else:
                    raise NPAInputValidationError(
                        f"Categorical feature '{col}' requires a string label or null in '{effective_mode}' mode; "
                        "numeric codes are only accepted in 'encoded' mode."
                    )
            df_out[col] = np.asarray(encoded_vals, dtype=np.float64)

        X_out = df_out[NPA_35_FEATURES].copy()
        if X_out.isna().any().any() or not np.isfinite(X_out.to_numpy(dtype=np.float64)).all():
            raise NPAInputValidationError("Feature matrix contains non-finite values after preprocessing.")
        return X_out, effective_mode


@dataclass(frozen=True)
class LoadedNPAModelSnapshot:
    """Immutable point-in-time snapshot for lock-safe atomic NPA inference."""

    model_id: str
    model_version: str
    provenance: str
    is_differentially_private: bool
    is_federated: bool
    validation_approved: bool
    model_sha256: str
    joblib_sha256: Optional[str]
    preprocessor_sha256: str
    preprocessing_version: str
    feature_schema_version: str
    scale_pos_weight: float
    calibrated: bool
    calibration_notice: str
    documented_operating_points: Dict[str, float]
    validation_metrics: Dict[str, Any]
    rollback_model_id: str
    dp_metadata: Optional[Dict[str, Any]]
    booster: lgb.Booster
    preprocessor: StandaloneReferencePreprocessor
    available_model_ids: Tuple[str, ...]


class NPAModelAdapter:
    """
    Model-agnostic serving adapter for SAFARI NPA scoring.
    Enforces immutable code-anchored SHA-256 verification before loading,
    zero untrusted pickle deserialization, disabled DP_FL_VALIDATED promotion
    in Phase S1, and atomic snapshot swapping.
    """

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        manifest_filename: str = DEFAULT_MANIFEST_FILENAME,
        active_model_id: Optional[str] = None,
        expected_model_sha256: Optional[str] = None,
        expected_preprocessor_sha256: Optional[str] = None,
        auto_load: bool = True,
        trusted_test_anchors: Optional[Mapping[str, Mapping[str, str]]] = None,
    ) -> None:
        env_dir = os.environ.get("NPA_MODEL_DIR")
        resolved_dir = Path(model_dir) if model_dir is not None else (
            Path(env_dir) if env_dir else DEFAULT_NPA_MODEL_DIR
        )
        self.model_dir: Path = resolved_dir
        self.manifest_filename: str = manifest_filename
        self.requested_model_id: Optional[str] = (
            active_model_id or os.environ.get("NPA_ACTIVE_MODEL_ID") or None
        )
        self.expected_model_sha256: Optional[str] = (
            (expected_model_sha256 or os.environ.get("NPA_EXPECTED_SHA256") or "").strip().lower() or None
        )
        self.expected_preprocessor_sha256: Optional[str] = (
            (expected_preprocessor_sha256 or os.environ.get("NPA_EXPECTED_PREPROCESSOR_SHA256") or "").strip().lower()
            or None
        )
        # Constructor-only isolated test anchors (never configurable from env or manifest;
        # cannot grant DP_FL_VALIDATED provenance).
        self._trusted_test_anchors: Dict[str, Dict[str, str]] = (
            {str(k): dict(v) for k, v in trusted_test_anchors.items()}
            if trusted_test_anchors is not None
            else {}
        )
        self._lock = threading.RLock()
        self._snapshot: Optional[LoadedNPAModelSnapshot] = None
        self._last_error_code: Optional[str] = None
        self._last_public_error: Optional[str] = None

        if auto_load:
            self.load()

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._snapshot is not None

    @property
    def last_error_code(self) -> Optional[str]:
        with self._lock:
            return self._last_error_code

    @property
    def last_error(self) -> Optional[str]:
        """Returns sanitized public error message (never raw host paths)."""
        with self._lock:
            return self._last_public_error

    def _read_manifest(self) -> Dict[str, Any]:
        manifest_path = _resolve_confined_path(self.model_dir, self.manifest_filename)
        if not manifest_path.is_file():
            raise NPAModelIntegrityError(
                f"NPA model manifest not found at {manifest_path}",
                error_code=ERR_MODEL_UNAVAILABLE,
                public_message="NPA model manifest is missing or inaccessible.",
            )
        try:
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except Exception as exc:
            raise NPAModelIntegrityError(
                f"Failed to parse NPA model manifest: {exc}",
                error_code=ERR_MODEL_INTEGRITY_FAILED,
                public_message="NPA model manifest is malformed.",
            ) from exc

        if not isinstance(manifest, dict) or "models" not in manifest or not isinstance(manifest["models"], dict):
            raise NPAModelCompatibilityError("Malformed NPA manifest: missing 'models' mapping.")
        return manifest

    def _resolve_trusted_anchor(self, target_model_id: str, provenance: Any) -> Mapping[str, str]:
        """
        Resolves the independently trusted hash anchor for target_model_id.
        DP_FL_VALIDATED is unconditionally disabled in Phase S1.
        """
        if provenance == "DP_FL_VALIDATED":
            raise NPAModelCompatibilityError(
                f"Blocked DP_FL_VALIDATED promotion attempt for '{target_model_id}': disabled in Phase S1.",
                error_code=ERR_DP_FL_PROMOTION_DISABLED,
                public_message=(
                    "DP_FL_VALIDATED serving is disabled in Phase S1; an independently "
                    "authenticated artifact trust contract is required."
                ),
            )

        if target_model_id in TRUSTED_REFERENCE_ARTIFACTS:
            anchor = TRUSTED_REFERENCE_ARTIFACTS[target_model_id]
            if provenance != anchor["provenance"]:
                raise NPAModelIntegrityError(
                    f"Manifest provenance {provenance!r} mismatches trusted anchor {anchor['provenance']!r}."
                )
            return anchor

        if target_model_id in self._trusted_test_anchors:
            if provenance != "SYNTHETIC_TEST_ONLY":
                raise NPAModelCompatibilityError(
                    f"Test-anchor model '{target_model_id}' must use provenance='SYNTHETIC_TEST_ONLY', got {provenance!r}."
                )
            return self._trusted_test_anchors[target_model_id]

        raise NPAModelIntegrityError(
            f"Untrusted NPA model_id '{target_model_id}' is not present in code-anchored trusted descriptors.",
            error_code=ERR_MODEL_INTEGRITY_FAILED,
            public_message="Requested NPA model is not an approved trusted artifact.",
        )

    def _build_snapshot(self, manifest: Dict[str, Any], target_model_id: str) -> LoadedNPAModelSnapshot:
        models_map = manifest["models"]
        if target_model_id not in models_map:
            raise NPAModelCompatibilityError(f"Requested NPA model_id '{target_model_id}' not in manifest.")

        spec = models_map[target_model_id]
        if not isinstance(spec, dict):
            raise NPAModelCompatibilityError(f"Invalid manifest entry for '{target_model_id}'.")

        provenance = spec.get("provenance")
        anchor = self._resolve_trusted_anchor(target_model_id, provenance)

        is_dp = bool(spec.get("is_differentially_private", False))
        is_fl = bool(spec.get("is_federated", False))
        approved = bool(spec.get("validation_approved", False))
        if is_dp or is_fl:
            raise NPAModelCompatibilityError(
                f"Model '{target_model_id}' claims DP/FL flags (dp={is_dp}, fl={is_fl}) which are disabled in Phase S1.",
                error_code=ERR_DP_FL_PROMOTION_DISABLED,
                public_message="Differentially private or federated model serving is disabled in Phase S1.",
            )

        if spec.get("feature_schema_version") != EXPECTED_FEATURE_SCHEMA_VERSION:
            raise NPAModelCompatibilityError(
                f"Incompatible feature_schema_version: {spec.get('feature_schema_version')!r}"
            )
        if spec.get("features") != NPA_35_FEATURES:
            raise NPAModelCompatibilityError("Model feature list does not match canonical NPA_35_FEATURES.")
        if spec.get("categorical_features") != NPA_CATEGORICAL_FEATURES:
            raise NPAModelCompatibilityError("Model categorical_features do not match canonical schema.")

        # 1. Verify model artifact strictly inside model_dir against BOTH manifest AND immutable trusted anchor
        model_format = spec.get("model_format", "lightgbm_booster")
        if model_format != "lightgbm_booster":
            raise NPAModelIntegrityError(
                f"Unsupported or unsafe model_format {model_format!r}; only 'lightgbm_booster' text format is permitted."
            )

        model_rel = spec.get("model_filename")
        manifest_model_hash = (spec.get("model_sha256") or "").strip().lower()
        trusted_model_hash = anchor["model_sha256"].strip().lower()
        if not manifest_model_hash or len(manifest_model_hash) != 64:
            raise NPAModelIntegrityError(f"Missing/invalid model_sha256 in manifest for '{target_model_id}'.")
        if manifest_model_hash != trusted_model_hash:
            raise NPAModelIntegrityError(
                f"Manifest model_sha256 does not match trusted anchor for '{target_model_id}'."
            )

        model_path = _resolve_confined_path(self.model_dir, str(model_rel))
        if not model_path.is_file():
            raise NPAModelIntegrityError(f"Missing model artifact: {model_path}")
        actual_model_hash = compute_file_sha256(model_path)
        if actual_model_hash != trusted_model_hash:
            raise NPAModelIntegrityError(
                f"Model SHA-256 mismatch for {model_path.name}: expected {trusted_model_hash}, got {actual_model_hash}"
            )

        # Unconditional NPA_EXPECTED_SHA256 enforcement against the actually selected model
        if self.expected_model_sha256 and actual_model_hash != self.expected_model_sha256:
            raise NPAModelIntegrityError(
                f"Selected model SHA-256 ({actual_model_hash}) does not match NPA_EXPECTED_SHA256."
            )

        # 2. Verify companion frozen joblib model digest if anchored (never deserialized)
        joblib_hash_verified: Optional[str] = None
        if "joblib_sha256" in anchor:
            joblib_rel = spec.get("joblib_filename")
            if not joblib_rel:
                raise NPAModelIntegrityError(f"Missing joblib_filename for anchored model '{target_model_id}'.")
            manifest_joblib_hash = (spec.get("joblib_sha256") or "").strip().lower()
            if manifest_joblib_hash != anchor["joblib_sha256"]:
                raise NPAModelIntegrityError("Manifest joblib_sha256 mismatches trusted anchor.")
            joblib_path = _resolve_confined_path(self.model_dir, str(joblib_rel))
            if not joblib_path.is_file():
                raise NPAModelIntegrityError(f"Missing companion joblib artifact: {joblib_path}")
            actual_joblib_hash = compute_file_sha256(joblib_path)
            if actual_joblib_hash != anchor["joblib_sha256"]:
                raise NPAModelIntegrityError(
                    f"Companion joblib SHA-256 mismatch for {joblib_path.name}: expected {anchor['joblib_sha256']}, got {actual_joblib_hash}"
                )
            joblib_hash_verified = actual_joblib_hash

        # 3. Verify preprocessor artifact against immutable trusted anchor BEFORE any read/deserialization
        prep_rel = spec.get("preprocessor_filename")
        prep_format = str(spec.get("preprocessor_format", "")).strip().lower()
        if not prep_format:
            prep_format = "json" if str(prep_rel).lower().endswith(".json") else "joblib"

        manifest_prep_hash = (spec.get("preprocessor_sha256") or "").strip().lower()
        if not manifest_prep_hash or len(manifest_prep_hash) != 64:
            raise NPAModelIntegrityError(f"Missing/invalid preprocessor_sha256 for '{target_model_id}'.")

        prep_path = _resolve_confined_path(self.model_dir, str(prep_rel))
        if not prep_path.is_file():
            raise NPAModelIntegrityError(f"Missing preprocessor artifact: {prep_path}")
        actual_prep_hash = compute_file_sha256(prep_path)

        if prep_format == "json":
            trusted_prep_hash = anchor.get("preprocessor_json_sha256", "").strip().lower()
            if not trusted_prep_hash:
                raise NPAModelIntegrityError("Trusted anchor missing preprocessor_json_sha256.")
            if manifest_prep_hash != trusted_prep_hash or actual_prep_hash != trusted_prep_hash:
                raise NPAModelIntegrityError(
                    f"JSON preprocessor SHA-256 mismatch for {prep_path.name}: expected {trusted_prep_hash}, got {actual_prep_hash}"
                )
            # Also verify companion frozen reference_preprocessor.joblib digest on disk if anchored (never unpickled)
            if "preprocessor_joblib_sha256" in anchor and spec.get("preprocessor_joblib_filename"):
                prep_jb_path = _resolve_confined_path(self.model_dir, str(spec["preprocessor_joblib_filename"]))
                if not prep_jb_path.is_file():
                    raise NPAModelIntegrityError(f"Missing frozen reference preprocessor joblib: {prep_jb_path}")
                actual_jb_prep = compute_file_sha256(prep_jb_path)
                if actual_jb_prep != anchor["preprocessor_joblib_sha256"]:
                    raise NPAModelIntegrityError(
                        f"Frozen preprocessor joblib SHA-256 mismatch: expected {anchor['preprocessor_joblib_sha256']}, got {actual_jb_prep}"
                    )
        elif prep_format == "joblib":
            trusted_prep_jb = anchor.get("preprocessor_joblib_sha256", "").strip().lower()
            if not trusted_prep_jb or trusted_prep_jb != TRUSTED_REFERENCE_PREPROCESSOR_JOBLIB_SHA256:
                raise NPAModelIntegrityError(
                    "Untrusted joblib preprocessor rejected; only frozen anchored reference_preprocessor.joblib is permitted."
                )
            if manifest_prep_hash != trusted_prep_jb or actual_prep_hash != trusted_prep_jb:
                raise NPAModelIntegrityError(
                    f"Joblib preprocessor SHA-256 mismatch for {prep_path.name}: expected {trusted_prep_jb}, got {actual_prep_hash}"
                )
        else:
            raise NPAModelIntegrityError(f"Unsupported preprocessor_format: {prep_format!r}")

        if self.expected_preprocessor_sha256 and actual_prep_hash != self.expected_preprocessor_sha256:
            raise NPAModelIntegrityError(
                f"Selected preprocessor SHA-256 ({actual_prep_hash}) does not match NPA_EXPECTED_PREPROCESSOR_SHA256."
            )

        # 4. Load verified preprocessor (pure JSON; or frozen-anchored joblib only) and LightGBM text booster
        if prep_format == "json":
            preprocessor = StandaloneReferencePreprocessor.from_json_file(prep_path)
        else:
            preprocessor = StandaloneReferencePreprocessor.from_joblib_file(prep_path)

        try:
            booster = lgb.Booster(model_file=str(model_path))
        except Exception as exc:
            raise NPAModelCompatibilityError(f"Failed to load LightGBM text booster: {exc}") from exc

        if booster.num_feature() != len(NPA_35_FEATURES):
            raise NPAModelCompatibilityError(
                f"Model expects {booster.num_feature()} features; expected {len(NPA_35_FEATURES)}."
            )
        if list(booster.feature_name()) != NPA_35_FEATURES:
            raise NPAModelCompatibilityError("Loaded LightGBM feature names do not match NPA_35_FEATURES.")

        rollback_id = str(spec.get("rollback_model_id") or manifest.get("active_model_id") or target_model_id)
        if rollback_id not in models_map:
            raise NPAModelCompatibilityError(f"Configured rollback_model_id '{rollback_id}' not found in manifest.")

        return LoadedNPAModelSnapshot(
            model_id=str(spec.get("model_id", target_model_id)),
            model_version=str(spec.get("model_version", target_model_id)),
            provenance=str(provenance),
            is_differentially_private=False,
            is_federated=False,
            validation_approved=approved,
            model_sha256=actual_model_hash,
            joblib_sha256=joblib_hash_verified,
            preprocessor_sha256=actual_prep_hash,
            preprocessing_version=str(spec.get("preprocessing_version", preprocessor.loaded_schema_version)),
            feature_schema_version=EXPECTED_FEATURE_SCHEMA_VERSION,
            scale_pos_weight=float(spec.get("scale_pos_weight", 1.0)),
            calibrated=bool(spec.get("calibrated", False)),
            calibration_notice=str(
                spec.get(
                    "calibration_notice",
                    "Outputs uncalibrated binary classification scores; interpret against documented operating points.",
                )
            ),
            documented_operating_points={
                k: float(v)
                for k, v in dict(spec.get("documented_operating_points", DOCUMENTED_OPERATING_THRESHOLDS)).items()
            },
            validation_metrics=dict(spec.get("validation_metrics", {})),
            rollback_model_id=rollback_id,
            dp_metadata=None,
            booster=booster,
            preprocessor=preprocessor,
            available_model_ids=tuple(sorted(models_map.keys())),
        )

    def load(self, model_id: Optional[str] = None) -> LoadedNPAModelSnapshot:
        """
        Reads manifest, validates trusted SHA-256 anchors and schema invariants,
        and atomically activates the snapshot. Fails closed on any error.
        """
        with self._lock:
            try:
                manifest = self._read_manifest()
                target_id = model_id or self.requested_model_id or manifest.get("active_model_id")
                if not target_id:
                    raise NPAModelCompatibilityError("No active_model_id specified in manifest.")
                snapshot = self._build_snapshot(manifest, str(target_id))
                self._snapshot = snapshot
                self._last_error_code = None
                self._last_public_error = None
                logger.info(
                    "NPA model loaded successfully: model_id=%s model_version=%s provenance=%s sha256=%s",
                    snapshot.model_id,
                    snapshot.model_version,
                    snapshot.provenance,
                    snapshot.model_sha256[:12],
                )
                return snapshot
            except NPAModelError as exc:
                self._snapshot = None
                self._last_error_code = exc.error_code
                self._last_public_error = exc.public_message
                logger.error("NPA model load failed (fail-closed, code=%s): %s", exc.error_code, exc)
                raise
            except Exception as exc:
                self._snapshot = None
                self._last_error_code = ERR_MODEL_UNAVAILABLE
                self._last_public_error = "NPA reference model failed to initialize."
                logger.error("NPA model unexpected load failure (fail-closed): %s", exc)
                raise NPAModelUnavailableError(
                    str(exc),
                    error_code=ERR_MODEL_UNAVAILABLE,
                    public_message=self._last_public_error,
                ) from exc

    def switch_model(self, target_model_id: str) -> LoadedNPAModelSnapshot:
        """
        Verifies and atomically switches to another trusted model.
        Preserves the currently loaded snapshot if verification fails.
        """
        with self._lock:
            manifest = self._read_manifest()
            new_snapshot = self._build_snapshot(manifest, target_model_id)
            self._snapshot = new_snapshot
            self._last_error_code = None
            self._last_public_error = None
            logger.info(
                "NPA adapter switched model: model_id=%s model_version=%s provenance=%s",
                new_snapshot.model_id,
                new_snapshot.model_version,
                new_snapshot.provenance,
            )
            return new_snapshot

    def rollback(self, target_model_id: Optional[str] = None) -> LoadedNPAModelSnapshot:
        """Rolls back atomically to target_model_id or current snapshot's rollback_model_id."""
        with self._lock:
            manifest = self._read_manifest()
            if target_model_id is None:
                if self._snapshot is not None:
                    target_model_id = self._snapshot.rollback_model_id
                else:
                    target_model_id = str(manifest.get("active_model_id", ""))
            new_snapshot = self._build_snapshot(manifest, target_model_id)
            self._snapshot = new_snapshot
            self._last_error_code = None
            self._last_public_error = None
            logger.info("NPA adapter rolled back to model_id=%s", new_snapshot.model_id)
            return new_snapshot

    def _require_snapshot(self) -> LoadedNPAModelSnapshot:
        with self._lock:
            snap = self._snapshot
            err_code = self._last_error_code or ERR_MODEL_UNAVAILABLE
            pub_msg = self._last_public_error or "NPA reference model is not initialized."
        if snap is None:
            raise NPAModelUnavailableError(
                pub_msg,
                error_code=err_code,
                public_message=pub_msg,
            )
        return snap

    @staticmethod
    def _classify_operating_band(score: float) -> str:
        if score >= DOCUMENTED_OPERATING_THRESHOLDS["strict_lower_fpr"]:
            return "HIGH_SCORE_BAND"
        if score >= DOCUMENTED_OPERATING_THRESHOLDS["conservative_high_recall"]:
            return "MEDIUM_SCORE_BAND"
        return "LOW_SCORE_BAND"

    def predict_batch(
        self,
        records: List[Mapping[str, Any]],
        input_mode: str = "auto",
        threshold: float = 0.50,
        request_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Scores a batch of applicant payloads without logging PII or feature values."""
        if not _is_plain_number(threshold) or not (0.0 < float(threshold) < 1.0):
            raise NPAInputValidationError("Threshold must be a finite number strictly between 0.0 and 1.0.")

        threshold_f = float(threshold)
        req_id = request_id or f"npa_{uuid.uuid4().hex[:12]}"
        snap = self._require_snapshot()
        t0 = time.perf_counter()

        X_mat, mode_resolved = snap.preprocessor.transform_records(records, input_mode=input_mode)
        raw_preds = np.asarray(
            snap.booster.predict(X_mat.to_numpy(dtype=np.float64)),
            dtype=np.float64,
        )
        if raw_preds.ndim != 1 or len(raw_preds) != len(records) or not np.isfinite(raw_preds).all():
            raise NPAModelError(
                "NPA booster produced malformed or non-finite scores.",
                error_code=ERR_MODEL_UNAVAILABLE,
                public_message="NPA model produced an invalid inference result.",
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        outputs: List[Dict[str, Any]] = []
        for idx, raw_score_np in enumerate(raw_preds):
            raw_score = float(np.clip(raw_score_np, 0.0, 1.0))
            item_id = req_id if len(records) == 1 else f"{req_id}_{idx}"
            outputs.append(
                {
                    "request_id": item_id,
                    "model_id": snap.model_id,
                    "model_version": snap.model_version,
                    "provenance": snap.provenance,
                    "is_differentially_private": snap.is_differentially_private,
                    "is_federated": snap.is_federated,
                    "calibrated": snap.calibrated,
                    "scale_pos_weight": snap.scale_pos_weight,
                    "raw_score": round(raw_score, 6),
                    "prediction": int(raw_score >= threshold_f),
                    "threshold_used": threshold_f,
                    "operating_band": self._classify_operating_band(raw_score),
                    "flagged_t_0_40": bool(raw_score >= 0.40),
                    "flagged_t_0_50": bool(raw_score >= 0.50),
                    "flagged_t_0_60": bool(raw_score >= 0.60),
                    "input_mode_resolved": mode_resolved,
                    "features_count": len(NPA_35_FEATURES),
                    "calibration_notice": snap.calibration_notice,
                    "latency_ms": latency_ms,
                }
            )

        logger.info(
            "NPA prediction completed: request_id=%s batch_size=%d model_version=%s input_mode=%s latency_ms=%.3f",
            req_id,
            len(records),
            snap.model_version,
            mode_resolved,
            latency_ms,
        )
        return outputs

    def predict_one(
        self,
        features: Mapping[str, Any],
        input_mode: str = "auto",
        threshold: float = 0.50,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Scores a single applicant payload."""
        return self.predict_batch(
            records=[features],
            input_mode=input_mode,
            threshold=threshold,
            request_id=request_id,
        )[0]

    def get_model_info(self) -> Dict[str, Any]:
        """Returns read-only metadata for active NPA model."""
        snap = self._require_snapshot()
        return {
            "model_id": snap.model_id,
            "model_version": snap.model_version,
            "provenance": snap.provenance,
            "is_differentially_private": snap.is_differentially_private,
            "is_federated": snap.is_federated,
            "validation_approved": snap.validation_approved,
            "artifact_sha256": snap.model_sha256,
            "joblib_sha256": snap.joblib_sha256,
            "preprocessor_sha256": snap.preprocessor_sha256,
            "preprocessing_version": snap.preprocessing_version,
            "feature_schema_version": snap.feature_schema_version,
            "features_count": len(NPA_35_FEATURES),
            "features": list(NPA_35_FEATURES),
            "categorical_features": list(NPA_CATEGORICAL_FEATURES),
            "raw_base_required_features": list(RAW_BASE_REQUIRED_FEATURES),
            "scale_pos_weight": snap.scale_pos_weight,
            "calibrated": snap.calibrated,
            "calibration_notice": snap.calibration_notice,
            "documented_operating_points": dict(snap.documented_operating_points),
            "validation_metrics": dict(snap.validation_metrics),
            "rollback_model_id": snap.rollback_model_id,
            "available_model_ids": list(snap.available_model_ids),
            "dp_metadata": snap.dp_metadata,
        }

    def health_status(self) -> Dict[str, Any]:
        """Returns non-throwing, path-sanitized health summary for the NPA model subsystem."""
        with self._lock:
            snap = self._snapshot
            err_code = self._last_error_code
            pub_err = self._last_public_error
        if snap is None:
            health_state = (
                "integrity_failed"
                if err_code in {ERR_MODEL_INTEGRITY_FAILED, ERR_MODEL_INCOMPATIBLE, ERR_DP_FL_PROMOTION_DISABLED}
                else "unavailable"
            )
            return {
                "ready": False,
                "status": health_state,
                "model_id": None,
                "model_version": None,
                "provenance": "NON_PRIVATE_REFERENCE",
                "error_code": err_code or ERR_MODEL_UNAVAILABLE,
                "error": pub_err or "NPA reference model is currently unavailable.",
            }
        return {
            "ready": True,
            "status": "healthy",
            "model_id": snap.model_id,
            "model_version": snap.model_version,
            "provenance": snap.provenance,
            "calibrated": snap.calibrated,
            "is_differentially_private": snap.is_differentially_private,
            "features_count": len(NPA_35_FEATURES),
            "artifact_sha256": snap.model_sha256,
            "error_code": None,
        }
