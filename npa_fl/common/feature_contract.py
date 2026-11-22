"""
Feature Contract module for NPA Federated Learning.
Enforces schema compatibility, column ordering, finite numeric constraints,
and validates that applicant identifiers are strictly excluded from predictors.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from npa_fl.common.config import CATEGORICAL_FEATURES, NPA_35_FEATURES


class FeatureContractError(ValueError):
    """Raised when a feature matrix violates the authoritative NPA feature contract."""
    pass


def validate_feature_matrix(
    df: pd.DataFrame,
    strict_order: bool = True,
    allow_extra_columns: bool = False
) -> Tuple[bool, List[str]]:
    """
    Validates that a feature DataFrame satisfies the NPA 35-feature contract:
    1. Contains all 35 authoritative features.
    2. Column order matches NPA_35_FEATURES exactly.
    3. No audit IDs (SK_ID_CURR) or targets (TARGET) are present.
    4. No NaN, null, or infinite values.
    5. All columns are numeric (float or int).
    """
    errors: List[str] = []

    # Check for prohibited ID or label leakage
    prohibited_cols = {"SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE"}
    present_prohibited = prohibited_cols.intersection(df.columns)
    if present_prohibited:
        errors.append(f"Prohibited columns detected in feature matrix: {sorted(list(present_prohibited))}")

    # Check column count
    if not allow_extra_columns and len(df.columns) != len(NPA_35_FEATURES):
        errors.append(f"Expected exactly {len(NPA_35_FEATURES)} columns, got {len(df.columns)}")

    # Check missing required columns
    missing_cols = [c for c in NPA_35_FEATURES if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required features: {missing_cols}")

    # Check exact ordering
    if strict_order and list(df.columns)[:len(NPA_35_FEATURES)] != NPA_35_FEATURES:
        errors.append("Column order does not match authoritative NPA_35_FEATURES sequence.")

    # Check for non-numeric types
    non_numeric = [c for c in NPA_35_FEATURES if c in df.columns and not np.issubdtype(df[c].dtype, np.number)]
    if non_numeric:
        errors.append(f"Non-numeric columns detected: {non_numeric}")

    # Check for NaN or infinite values
    if df[NPA_35_FEATURES].isna().any().any():
        nan_cols = [c for c in NPA_35_FEATURES if df[c].isna().any()]
        errors.append(f"NaN values detected in columns: {nan_cols}")

    # Check for infinite values
    inf_cols = [c for c in NPA_35_FEATURES if np.isinf(df[c].values).any()]
    if inf_cols:
        errors.append(f"Infinite values detected in columns: {inf_cols}")

    is_valid = len(errors) == 0
    return is_valid, errors


def enforce_contract(df: pd.DataFrame) -> pd.DataFrame:
    """
    Selects and reorders columns according to the authoritative NPA_35_FEATURES contract,
    raising FeatureContractError if validation fails.
    """
    is_valid, errors = validate_feature_matrix(df[NPA_35_FEATURES] if set(NPA_35_FEATURES).issubset(df.columns) else df)
    if not is_valid:
        raise FeatureContractError(f"Feature contract violation: {'; '.join(errors)}")
    return df[NPA_35_FEATURES].copy()
