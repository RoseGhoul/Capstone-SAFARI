"""SAFARI Recovery Phase R2 — Authoritative APP/NPA Feature Contracts, Authorization Gate & FL Exposure Audit.

Loads original APP (39-feature) and NPA (35-feature) contracts directly from frozen
serving metadata files, enforces fail-closed Home Credit NPA dataset-use restrictions,
and audits historical APP FL feedback consumption strictly read-only.
"""

from __future__ import annotations

import json
import math
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .schemas import (
    APP_FEATURE_SCHEMA_VERSION,
    BANK_IDS,
    NPA_FEATURE_SCHEMA_VERSION,
    PROHIBITED_STREAM_LABEL_KEYS,
    SchemaValidationStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_SCHEMA_PATH = PROJECT_ROOT / "serving" / "model" / "feature_schema.json"
NPA_MANIFEST_PATH = PROJECT_ROOT / "serving" / "npa_model" / "npa_model_manifest.json"
NPA_PREPROCESSOR_PATH = PROJECT_ROOT / "serving" / "npa_model" / "reference_preprocessor.json"
NPA_DECISION_REPORT_PATH = (
    PROJECT_ROOT / "scratch" / "npa_phase_c2_4b2" / "reports" / "npa_c2_4b4a_research_execution_decision.md"
)
NPA_ATTESTATION_PATH = PROJECT_ROOT / "docs" / "NPA_OWNER_DATA_USE_AUTHORIZATION.json"

APP_MANDATORY_FEATURES: Tuple[str, ...] = ("amount", "type", "cop_result")
APP_CRITICAL_BALANCE_FEATURES: Tuple[str, ...] = (
    "balance_change_ratio",
    "transfer_percentage_of_balance",
)
APP_BOOL_FEATURES = frozenset(
    {
        "cop_override",
        "call_before_transaction",
        "sms_before_transaction",
        "beneficiary_known",
        "first_time_payee",
    }
)
APP_CATEGORICAL_VOCABS: Dict[str, Set[str]] = {
    "type": {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"},
    "cop_result": {"FAIL", "PASS"},
    "salary_band": {"High", "Low", "Medium", "Very High"},
    "employment_status": {"Employed", "Retired", "Self-Employed", "Student", "Unemployed"},
}

NPA_MANDATORY_FEATURES: Tuple[str, ...] = (
    "EXT_SOURCE_2",
    "AGE_YEARS",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_INCOME_TOTAL",
)
NPA_LEAKAGE_OR_ID_KEYS = frozenset({"TARGET", "SK_ID_CURR", "NAME_CONTRACT_TYPE"})


class NPADatasetAuthorizationError(PermissionError):
    """Fail-closed exception raised when attempting to ingest restricted Home Credit NPA rows without authorization."""


@lru_cache(maxsize=1)
def load_app_feature_contract() -> Dict[str, Any]:
    raw = json.loads(APP_SCHEMA_PATH.read_text(encoding="utf-8"))
    features = [f["name"] for f in raw["features"]]
    feature_types = {f["name"]: f["type"] for f in raw["features"]}
    return {
        "schema_version": APP_FEATURE_SCHEMA_VERSION,
        "model_name": raw.get("model_name", "APP_Fraud_Model_B_Ablated"),
        "feature_count": len(features),
        "features": features,
        "feature_types": feature_types,
        "categoricals": list(raw.get("categoricals", [])),
        "mandatory_features": list(APP_MANDATORY_FEATURES),
        "critical_balance_features": list(APP_CRITICAL_BALANCE_FEATURES),
        "categorical_vocabs": {k: sorted(v) for k, v in APP_CATEGORICAL_VOCABS.items()},
        "boolean_features": sorted(APP_BOOL_FEATURES),
        "excluded_raw_balance_columns": ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
        "excluded_label_columns": ["app_fraud_label", "isFraud", "app_fraud_suspected", "app_fraud_risk_score"],
    }


@lru_cache(maxsize=1)
def load_npa_feature_contract() -> Dict[str, Any]:
    manifest = json.loads(NPA_MANIFEST_PATH.read_text(encoding="utf-8"))
    prep = json.loads(NPA_PREPROCESSOR_PATH.read_text(encoding="utf-8"))
    active_id = manifest["active_model_id"]
    model_meta = manifest["models"][active_id]
    features = list(model_meta["features"])
    categoricals = list(model_meta["categorical_features"])
    cat_vocabs = {k: list(v) for k, v in prep.get("category_classes", {}).items()}
    return {
        "schema_version": model_meta.get("feature_schema_version", NPA_FEATURE_SCHEMA_VERSION),
        "model_id": active_id,
        "model_version": model_meta.get("model_version", "NPA_REF_LGBM_50_v1"),
        "provenance": model_meta.get("provenance", "NON_PRIVATE_REFERENCE"),
        "feature_count": len(features),
        "features": features,
        "categoricals": categoricals,
        "numericals": [f for f in features if f not in set(categoricals)],
        "mandatory_features": list(NPA_MANDATORY_FEATURES),
        "categorical_vocabs": cat_vocabs,
        "calibrated": bool(model_meta.get("calibrated", False)),
        "excluded_leakage_columns": sorted(NPA_LEAKAGE_OR_ID_KEYS),
    }


def get_npa_dataset_authorization_status() -> Dict[str, Any]:
    """Fail-closed inspection of Home Credit NPA dataset-use authorization.

    NEVER grants authorization implicitly. Requires an explicit owner-verified
    authorization attestation file (not currently present) confirming verbatim
    Kaggle Home Credit Default Risk rules permit academic capstone stream ingestion.
    """
    attestation_path = NPA_ATTESTATION_PATH
    authorized = False
    reason = (
        "Home Credit Default Risk dataset-use authorization remains UNCONFIRMED "
        "(see scratch/npa_phase_c2_4b2/reports/npa_c2_4b4a_research_execution_decision.md). "
        "Raw Home Credit CSVs and protected C2.1 partitions MUST NOT be read or copied into the mixed stream."
    )
    if attestation_path.is_file():
        try:
            att = json.loads(attestation_path.read_text(encoding="utf-8"))
            if (
                att.get("owner_verified_kaggle_rules_permit_academic_use") is True
                and att.get("owner_download_provenance_attested") is True
                and att.get("authorized_for_mixed_stream_ingestion") is True
                and bool(att.get("owner_signature_or_statement"))
            ):
                authorized = True
                reason = "Explicit owner-attested Home Credit data-use authorization verified."
        except Exception as exc:
            reason = f"Authorization attestation file invalid (fail-closed): {exc}"

    try:
        rel_att = str(attestation_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        rel_att = str(attestation_path).replace("\\", "/")

    return {
        "dataset": "Home Credit Default Risk (New_NPA_Dataset/NPA & scratch/npa_phase_c2_1)",
        "authorized_for_real_data_ingestion": authorized,
        "status": "AUTHORIZED" if authorized else "BLOCKED_PENDING_OWNER_AUTHORIZATION",
        "attestation_path": rel_att,
        "decision_reference": (
            str(NPA_DECISION_REPORT_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/")
            if NPA_DECISION_REPORT_PATH.is_file()
            else "scratch/npa_phase_c2_4b2/reports/npa_c2_4b4a_research_execution_decision.md"
        ),
        "reason": reason,
    }


def require_npa_dataset_authorization() -> None:
    """Raises NPADatasetAuthorizationError unless explicit owner authorization is verified."""
    status = get_npa_dataset_authorization_status()
    if not status["authorized_for_real_data_ingestion"]:
        raise NPADatasetAuthorizationError(status["reason"])


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def validate_app_features(features: Dict[str, Any]) -> Tuple[SchemaValidationStatus, List[str]]:
    """Strictly validates a 39-feature APP payload without inventing defaults."""
    contract = load_app_feature_contract()
    errors: List[str] = []

    leaked = sorted(k for k in features.keys() if k in PROHIBITED_STREAM_LABEL_KEYS)
    if leaked:
        errors.append(f"Prohibited label/leakage keys present: {leaked}")
        return "MALFORMED", errors

    missing_mandatory = [m for m in APP_MANDATORY_FEATURES if m not in features or features[m] is None]
    if missing_mandatory:
        errors.append(f"Missing mandatory APP features: {missing_mandatory}")

    invalid_cats: List[str] = []
    malformed_errs: List[str] = []
    missing_other: List[str] = []

    for feat in contract["features"]:
        if feat not in features or features[feat] is None:
            if feat not in missing_mandatory:
                missing_other.append(feat)
            continue
        val = features[feat]
        if feat in APP_CATEGORICAL_VOCABS:
            if not isinstance(val, str):
                malformed_errs.append(f"{feat}: expected str categorical, got {type(val).__name__}")
            elif val not in APP_CATEGORICAL_VOCABS[feat]:
                invalid_cats.append(
                    f"{feat}: value '{val}' not in APP vocabulary {sorted(APP_CATEGORICAL_VOCABS[feat])}"
                )
        elif feat in APP_BOOL_FEATURES:
            if not isinstance(val, bool):
                malformed_errs.append(f"{feat}: expected bool, got {type(val).__name__}")
        else:
            if not _is_finite_number(val):
                malformed_errs.append(f"{feat}: expected finite numeric value, got {val!r}")
            elif feat == "amount" and float(val) <= 0.0:
                malformed_errs.append(f"amount must be > 0, got {val}")
            elif feat == "transfer_percentage_of_balance" and not (0.0 <= float(val) <= 1.0):
                malformed_errs.append(f"transfer_percentage_of_balance must be in [0, 1], got {val}")

    extra_unexpected = sorted(set(features.keys()) - set(contract["features"]))
    if extra_unexpected:
        malformed_errs.append(f"Unexpected non-APP keys in features dict: {extra_unexpected}")

    if missing_other:
        errors.append(f"Missing non-mandatory APP features ({len(missing_other)}): {missing_other[:8]}")
    errors.extend(invalid_cats)
    errors.extend(malformed_errs)

    if malformed_errs:
        return "MALFORMED", errors
    if invalid_cats:
        return "INVALID_CATEGORICAL", errors
    if missing_mandatory or missing_other:
        return "INCOMPLETE_MISSING_MANDATORY", errors
    return "VALID_COMPLETE", []


def validate_npa_features(features: Dict[str, Any]) -> Tuple[SchemaValidationStatus, List[str]]:
    """Strictly validates a 35-feature NPA engineered payload without inventing defaults."""
    contract = load_npa_feature_contract()
    cat_vocabs = {k: set(v) for k, v in contract["categorical_vocabs"].items()}
    errors: List[str] = []

    leaked = sorted(k for k in features.keys() if k in PROHIBITED_STREAM_LABEL_KEYS or k in NPA_LEAKAGE_OR_ID_KEYS)
    if leaked:
        errors.append(f"Prohibited leakage/ID keys present: {leaked}")
        return "MALFORMED", errors

    missing_mandatory = [m for m in NPA_MANDATORY_FEATURES if m not in features or features[m] is None]
    if missing_mandatory:
        errors.append(f"Missing mandatory NPA features: {missing_mandatory}")

    invalid_cats: List[str] = []
    malformed_errs: List[str] = []
    missing_other: List[str] = []

    for feat in contract["features"]:
        if feat not in features or features[feat] is None:
            if feat not in missing_mandatory:
                missing_other.append(feat)
            continue
        val = features[feat]
        if feat in cat_vocabs:
            if not isinstance(val, str):
                malformed_errs.append(f"{feat}: expected str categorical, got {type(val).__name__}")
            elif val not in cat_vocabs[feat]:
                invalid_cats.append(f"{feat}: value '{val}' not in Home Credit NPA vocabulary")
        else:
            if not _is_finite_number(val):
                malformed_errs.append(f"{feat}: expected finite numeric value, got {val!r}")
            elif feat in ("AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL") and float(val) <= 0.0:
                malformed_errs.append(f"{feat} must be > 0, got {val}")
            elif feat == "EMPLOYMENT_YEARS" and float(val) < 0.0:
                malformed_errs.append(f"EMPLOYMENT_YEARS must be >= 0, got {val}")

    extra_unexpected = sorted(set(features.keys()) - set(contract["features"]))
    if extra_unexpected:
        malformed_errs.append(f"Unexpected non-NPA keys in features dict: {extra_unexpected}")

    if missing_other:
        errors.append(f"Missing non-mandatory NPA features ({len(missing_other)}): {missing_other[:8]}")
    errors.extend(invalid_cats)
    errors.extend(malformed_errs)

    if malformed_errs:
        return "MALFORMED", errors
    if invalid_cats:
        return "INVALID_CATEGORICAL", errors
    if missing_mandatory or missing_other:
        return "INCOMPLETE_MISSING_MANDATORY", errors
    return "VALID_COMPLETE", []


@lru_cache(maxsize=1)
def audit_historical_app_fl_feedback() -> Dict[str, Any]:
    """Read-only inspection of original APP FL client feedback DBs (app_fl/sites_data/client_*/feedback.db).

    Identifies every historically consumed record (used_in_fl_round > 0) and UNCERTAIN record
    so historically consumed rows can never be silently reassigned as fresh FL feedback.
    """
    per_site: Dict[str, Any] = {}
    consumed_txn_ids: Set[str] = set()
    uncertain_txn_ids: Set[str] = set()
    max_consumed_step = 0
    total_consumed = 0
    total_uncertain = 0

    for sid in BANK_IDS:
        dbp = PROJECT_ROOT / "app_fl" / "sites_data" / sid / "feedback.db"
        if not dbp.is_file():
            per_site[sid] = {"exists": False, "consumed_count": 0, "uncertain_count": 0}
            continue
        conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            rows = cur.execute(
                "SELECT transaction_id, step, ground_truth, used_in_fl_round FROM reviewed_transactions"
            ).fetchall()
        finally:
            conn.close()

        site_consumed = 0
        site_uncertain = 0
        site_steps: List[int] = []
        for txn_id, step_val, gt, fl_round in rows:
            step_i = int(step_val or 0)
            site_steps.append(step_i)
            if int(fl_round or 0) > 0:
                site_consumed += 1
                total_consumed += 1
                consumed_txn_ids.add(str(txn_id))
                if step_i > max_consumed_step:
                    max_consumed_step = step_i
            elif str(gt).upper() == "UNCERTAIN":
                site_uncertain += 1
                total_uncertain += 1
                uncertain_txn_ids.add(str(txn_id))

        per_site[sid] = {
            "exists": True,
            "total_rows": len(rows),
            "consumed_in_fl_count": site_consumed,
            "uncertain_excluded_count": site_uncertain,
            "step_min": min(site_steps) if site_steps else None,
            "step_max": max(site_steps) if site_steps else None,
        }

    return {
        "total_reviewed_rows": total_consumed + total_uncertain,
        "total_historically_consumed_fl_rows": total_consumed,
        "total_uncertain_excluded_rows": total_uncertain,
        "max_consumed_step": max_consumed_step,
        "all_consumed_within_baseline_step_550": max_consumed_step <= 550,
        "consumed_transaction_ids": sorted(consumed_txn_ids),
        "uncertain_transaction_ids": sorted(uncertain_txn_ids),
        "per_site": per_site,
    }
