"""
SAFARI Stage D1-I & D1-J — Reproducible Synthetic Event Generator and
Synthetic NPA Demonstration Adapter.

STRICT DATA & LICENSING SAFEGUARDS:
- Every event and alert produced here carries demo_mode=True.
- Zero Home Credit CSV rows, protected NPA partitions, PHASE_B_TEST data,
  governance signing keys, or protected DP ledgers are ever accessed.
- NPA demo scoring uses a transparent, deterministic synthetic formula
  labeled 'SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE'.
- ATO and Mule scenarios are explicitly labeled as unintegrated synthetic previews.
"""

from __future__ import annotations

import math
import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from .database import SOCDatabase, utc_now_iso
from .schemas import (
    AlertSeverity,
    AlertStatus,
    EvaluationStatus,
    EventDomain,
    ModelPrediction,
    SOCAlert,
    SOCEvent,
)

NPA_DATA_RIGHTS_NOTICE = (
    "Home Credit Default Risk competition rules restrict data reuse outside competition scope; "
    "academic/capstone reuse authorization is unresolved. This dashboard uses strictly synthetic "
    "demonstration fixtures and does NOT load Home Credit records or claim a deployed NPA DP-FL model."
)

UNSUPPORTED_SCENARIO_KEYS = frozenset({"ato_session_anomaly", "mule_network_cluster"})

DEMO_SCENARIO_CATALOG: List[Dict[str, Any]] = [
    {
        "scenario_key": "normal_transaction",
        "title": "Normal Financial Transaction",
        "domain": EventDomain.APP_TRANSACTION.value,
        "model_id": "APP",
        "default_bank_id": "client_1",
        "expected_severity": "NONE (Cleared)",
        "description": "Routine domestic payment to a known beneficiary with CoP PASS and normal velocity.",
    },
    {
        "scenario_key": "suspicious_app_transfer",
        "title": "Suspicious APP Transfer",
        "domain": EventDomain.APP_TRANSACTION.value,
        "model_id": "APP",
        "default_bank_id": "client_2",
        "expected_severity": "CRITICAL",
        "description": "High-value round transfer with CoP FAIL manual override, active phone call, and high balance depletion.",
    },
    {
        "scenario_key": "higher_risk_loan_application",
        "title": "Higher-Risk Loan Application (Synthetic NPA Demo)",
        "domain": EventDomain.NPA_APPLICATION.value,
        "model_id": "NPA",
        "default_bank_id": "client_3",
        "expected_severity": "HIGH",
        "description": "Synthetic elevated-leverage credit application scored by the synthetic NPA demo adapter (NOT real NPA model inference).",
    },
    {
        "scenario_key": "model_service_degraded",
        "title": "Model Failure / Unavailable Service",
        "domain": EventDomain.SYSTEM_EVENT.value,
        "model_id": "SYSTEM",
        "default_bank_id": None,
        "expected_severity": "MEDIUM",
        "description": "Simulated model adapter timeout/unavailability alert demonstrating graceful isolation without crashing SOC triage.",
    },
    {
        "scenario_key": "investigation_escalation",
        "title": "Investigation Escalation",
        "domain": EventDomain.APP_TRANSACTION.value,
        "model_id": "APP",
        "default_bank_id": "client_2",
        "expected_severity": "CRITICAL",
        "description": "Synthetic APP alert with an active case escalated to Tier-2 Fraud Operations with persisted analyst notes and audit history.",
    },
    {
        "scenario_key": "false_positive_resolution",
        "title": "False-Positive Resolution",
        "domain": EventDomain.APP_TRANSACTION.value,
        "model_id": "APP",
        "default_bank_id": "client_1",
        "expected_severity": "MEDIUM",
        "description": "Synthetic flagged transfer verified as legitimate customer activity and closed as FALSE_POSITIVE with full disposition history.",
    },
]

SYNTHETIC_APP_PRESETS: Dict[str, Dict[str, Any]] = {
    "app_normal_retail": {
        "label": "Normal Retail Payment (Low Risk)",
        "bank_id": "client_1",
        "transaction": {
            "transaction_id": "SYN_TXN_NORMAL_01",
            "amount": 1850.0,
            "type": "PAYMENT",
            "transaction_hour": 14,
            "transaction_day": 12,
            "is_weekend": 0,
            "cop_result": "PASS",
            "cop_override": 0,
            "call_before_transaction": 0,
            "sms_before_transaction": 0,
            "is_new_beneficiary": 0,
            "first_time_payee": 0,
            "beneficiary_known": 1,
            "transfer_percentage_of_balance": 0.04,
            "balance_change_ratio": 0.04,
            "large_transfer_flag": 0,
            "round_amount_flag": 0,
            "high_risk_amount_flag": 0,
            "transaction_velocity_1h": 1,
            "transaction_velocity_24h": 2,
            "beneficiary_risk_score": 0.05,
            "victim_risk_score": 0.08,
            "customer_age": 36,
            "account_age_days": 1120,
            "salary_band": "Medium",
            "employment_status": "Employed",
        },
    },
    "app_challenge_medium": {
        "label": "Unusual New-Payee Transfer (Challenge Band)",
        "bank_id": "client_2",
        "transaction": {
            "transaction_id": "SYN_TXN_CHALLENGE_02",
            "amount": 18500.0,
            "type": "TRANSFER",
            "transaction_hour": 21,
            "transaction_day": 18,
            "is_weekend": 1,
            "cop_result": "FAIL",
            "cop_override": 0,
            "call_before_transaction": 0,
            "sms_before_transaction": 1,
            "is_new_beneficiary": 1,
            "first_time_payee": 1,
            "beneficiary_known": 0,
            "transfer_percentage_of_balance": 0.42,
            "balance_change_ratio": 0.42,
            "large_transfer_flag": 1,
            "round_amount_flag": 0,
            "high_risk_amount_flag": 0,
            "transaction_velocity_1h": 3,
            "transaction_velocity_24h": 5,
            "beneficiary_risk_score": 0.58,
            "victim_risk_score": 0.40,
            "customer_age": 48,
            "account_age_days": 640,
            "salary_band": "Medium",
            "employment_status": "Employed",
        },
    },
    "app_coached_scam_critical": {
        "label": "Coached APP Scam Transfer (High/Critical Risk)",
        "bank_id": "client_2",
        "transaction": {
            "transaction_id": "SYN_TXN_SCAM_03",
            "amount": 95000.0,
            "type": "TRANSFER",
            "transaction_hour": 23,
            "transaction_day": 19,
            "is_weekend": 0,
            "cop_result": "FAIL",
            "cop_override": 1,
            "call_before_transaction": 1,
            "sms_before_transaction": 1,
            "is_new_beneficiary": 1,
            "first_time_payee": 1,
            "beneficiary_known": 0,
            "transfer_percentage_of_balance": 0.94,
            "balance_change_ratio": 0.94,
            "large_transfer_flag": 1,
            "round_amount_flag": 1,
            "high_risk_amount_flag": 1,
            "transaction_velocity_1h": 6,
            "transaction_velocity_24h": 11,
            "beneficiary_risk_score": 0.92,
            "victim_risk_score": 0.85,
            "customer_age": 67,
            "account_age_days": 1820,
            "salary_band": "High",
            "employment_status": "Retired",
        },
    },
}

SYNTHETIC_NPA_PRESETS: Dict[str, Dict[str, Any]] = {
    "npa_prime_low_risk": {
        "label": "Synthetic Prime Retail Applicant (Low Risk)",
        "bank_id": "client_1",
        "features": {
            "EXT_SOURCE_2": 0.72,
            "EXT_SOURCE_3": 0.68,
            "AGE_YEARS": 39.0,
            "EMPLOYMENT_YEARS": 9.5,
            "AMT_INCOME_TOTAL": 260000.0,
            "AMT_CREDIT": 420000.0,
            "AMT_ANNUITY": 22500.0,
            "LOAN_TO_INCOME_RATIO": 1.62,
            "EMI_TO_INCOME_RATIO": 0.086,
            "BUREAU_DEBT_TO_CREDIT_RATIO": 0.14,
            "BUREAU_ACTIVE_LOANS": 1,
            "NAME_INCOME_TYPE": "Working",
            "NAME_EDUCATION_TYPE": "Higher education",
        },
    },
    "npa_mid_tier_moderate": {
        "label": "Synthetic Mid-Tier NBFC Applicant (Moderate Risk)",
        "bank_id": "client_2",
        "features": {
            "EXT_SOURCE_2": 0.44,
            "EXT_SOURCE_3": 0.41,
            "AGE_YEARS": 31.0,
            "EMPLOYMENT_YEARS": 3.2,
            "AMT_INCOME_TOTAL": 145000.0,
            "AMT_CREDIT": 520000.0,
            "AMT_ANNUITY": 29000.0,
            "LOAN_TO_INCOME_RATIO": 3.59,
            "EMI_TO_INCOME_RATIO": 0.20,
            "BUREAU_DEBT_TO_CREDIT_RATIO": 0.38,
            "BUREAU_ACTIVE_LOANS": 3,
            "NAME_INCOME_TYPE": "Commercial associate",
            "NAME_EDUCATION_TYPE": "Secondary / secondary special",
        },
    },
    "npa_high_leverage_elevated": {
        "label": "Synthetic High-Leverage Applicant (Elevated Risk)",
        "bank_id": "client_3",
        "features": {
            "EXT_SOURCE_2": 0.19,
            "EXT_SOURCE_3": 0.22,
            "AGE_YEARS": 26.0,
            "EMPLOYMENT_YEARS": 0.8,
            "AMT_INCOME_TOTAL": 115000.0,
            "AMT_CREDIT": 780000.0,
            "AMT_ANNUITY": 44000.0,
            "LOAN_TO_INCOME_RATIO": 6.78,
            "EMI_TO_INCOME_RATIO": 0.38,
            "BUREAU_DEBT_TO_CREDIT_RATIO": 0.64,
            "BUREAU_ACTIVE_LOANS": 6,
            "NAME_INCOME_TYPE": "Working",
            "NAME_EDUCATION_TYPE": "Secondary / secondary special",
        },
    },
}


def score_synthetic_npa_demo(features: Dict[str, Any], threshold: float = 0.50) -> Dict[str, Any]:
    """
    Deterministic, purely synthetic credit-risk scoring adapter for SOC dashboard demos.
    NEVER reads Home Credit data or loads NPA_REF_LGBM_50 weights.
    """
    ext2 = float(features.get("EXT_SOURCE_2", 0.50) or 0.50)
    ext3 = float(features.get("EXT_SOURCE_3", 0.50) or 0.50)
    income = max(float(features.get("AMT_INCOME_TOTAL", 160000.0) or 160000.0), 1.0)
    credit = max(float(features.get("AMT_CREDIT", 480000.0) or 480000.0), 0.0)
    lti = float(features.get("LOAN_TO_INCOME_RATIO", credit / income) or (credit / income))
    debt_ratio = float(features.get("BUREAU_DEBT_TO_CREDIT_RATIO", 0.25) or 0.25)
    emp_years = float(features.get("EMPLOYMENT_YEARS", 4.0) or 4.0)
    active_loans = float(features.get("BUREAU_ACTIVE_LOANS", 2.0) or 2.0)

    # Transparent linear log-odds demo formula (explicitly synthetic)
    logit = (
        -0.35
        + 2.35 * (0.52 - max(0.0, min(1.0, ext2)))
        + 1.95 * (0.50 - max(0.0, min(1.0, ext3)))
        + 0.22 * max(0.0, min(10.0, lti) - 2.5)
        + 1.35 * max(0.0, min(1.5, debt_ratio) - 0.25)
        + 0.09 * max(0.0, min(12.0, active_loans) - 2.0)
        - 0.06 * max(0.0, min(20.0, emp_years) - 3.0)
    )
    score = round(1.0 / (1.0 + math.exp(-logit)), 6)
    pred = 1 if score >= threshold else 0

    if score >= 0.65:
        band = "HIGH_RISK_SYNTHETIC_DEMO"
    elif score >= threshold:
        band = "ELEVATED_REVIEW_SYNTHETIC_DEMO"
    elif score >= 0.40:
        band = "MODERATE_WATCH_SYNTHETIC_DEMO"
    else:
        band = "LOW_RISK_SYNTHETIC_DEMO"

    drivers: List[str] = []
    if ext2 < 0.35 or ext3 < 0.35:
        drivers.append(f"Low synthetic external bureau proxies (EXT_SOURCE_2={ext2:.2f}, EXT_SOURCE_3={ext3:.2f})")
    if lti >= 4.0:
        drivers.append(f"High synthetic loan-to-income leverage ({lti:.2f}x annual income)")
    if debt_ratio >= 0.40:
        drivers.append(f"Elevated synthetic bureau debt-to-credit ratio ({debt_ratio*100:.0f}%)")
    if emp_years < 2.0:
        drivers.append(f"Short synthetic employment tenure ({emp_years:.1f} years)")
    if active_loans >= 4:
        drivers.append(f"Multiple synthetic active bureau tradelines ({int(active_loans)})")
    if not drivers:
        drivers.append("Synthetic applicant profile within baseline leverage and bureau bounds")

    return {
        "raw_score": score,
        "prediction": pred,
        "threshold_used": float(threshold),
        "operating_band": band,
        "synthetic_drivers": drivers,
        "score_semantics": (
            "SYNTHETIC DEMONSTRATION SCORE (0..1 uncalibrated heuristic proxy; "
            "NOT real NPA LightGBM or DP-FL inference)"
        ),
    }


def classify_app_severity(prob: float, strict_thr: float = 0.998786, std_thr: float = 0.001162) -> Tuple[Optional[AlertSeverity], str, str, str]:
    """Explicit, inspectable APP alert severity policy."""
    if prob >= strict_thr:
        return (
            AlertSeverity.CRITICAL,
            "APP_VERIFIED_STRICT_01_FPR_POLICY",
            "VERIFIED_APP_THRESHOLD_POLICY",
            f"APP fraud probability ({prob:.4f}) reached strict 0.1% FPR block threshold ({strict_thr:.6f}).",
        )
    if prob >= 0.70:
        return (
            AlertSeverity.HIGH,
            "DEMO_APP_HIGH_RISK_BAND_v1",
            "DEMONSTRATION_POLICY",
            f"APP fraud probability ({prob:.4f}) exceeded demonstration high-risk band (>= 0.70).",
        )
    if prob >= max(std_thr, 0.25):
        return (
            AlertSeverity.MEDIUM,
            "DEMO_APP_CHALLENGE_BAND_v1",
            "DEMONSTRATION_POLICY",
            f"APP fraud probability ({prob:.4f}) exceeded demonstration analyst review band (>= 0.25).",
        )
    if prob >= std_thr:
        return (
            AlertSeverity.LOW,
            "APP_VERIFIED_STANDARD_10_FPR_POLICY",
            "VERIFIED_APP_THRESHOLD_POLICY",
            f"APP fraud probability ({prob:.4f}) exceeded standard 1.0% FPR challenge threshold ({std_thr:.6f}).",
        )
    return None, "NO_ALERT", "VERIFIED_APP_THRESHOLD_POLICY", "Cleared below APP alert thresholds."


def _iso_offset(base_dt: datetime, minutes_ago: int) -> str:
    return (base_dt - timedelta(minutes=minutes_ago)).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def generate_scenario_records(
    db: SOCDatabase,
    scenario_key: str,
    *,
    bank_id: Optional[str] = None,
    timestamp_iso: Optional[str] = None,
    live_app_scorer: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    source_namespace: str = "soc_demo_replay",
    source_event_id: Optional[str] = None,
    replay_run_id: Optional[str] = None,
    customer_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Generates and persists one reproducible synthetic scenario with idempotent alert/event handling."""
    if scenario_key in UNSUPPORTED_SCENARIO_KEYS:
        raise ValueError(
            f"Unsupported scenario '{scenario_key}': ATO and Mule models are NOT_INTEGRATED / OFFLINE_ARTIFACT_ONLY "
            "and are excluded from active SOC operations."
        )

    ts = timestamp_iso or utc_now_iso()
    run_id = replay_run_id or f"RUN-{uuid.uuid4().hex[:8].upper()}"
    src_ev_id = source_event_id or f"{scenario_key}:{run_id}"
    ev_id = f"EVT-{uuid.uuid4().hex[:10].upper()}"
    al_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"

    if scenario_key == "normal_transaction":
        preset = SYNTHETIC_APP_PRESETS["app_normal_retail"]
        chosen_bank = bank_id or preset["bank_id"]
        cust = customer_ref or f"CUST_{chosen_bank.upper()}_NORM"
        txn = dict(preset["transaction"])
        txn["transaction_id"] = f"SYN_APP_{uuid.uuid4().hex[:6].upper()}"

        live_used = False
        score = 0.00021
        model_ver = "APP_B_v1"
        drivers = ["No critical behavioral risk flags detected"]
        decision = "ALLOW"
        if live_app_scorer is not None:
            try:
                out = live_app_scorer(txn)
                live_used = True
                score = float(out["fraud_probability"])
                model_ver = str(out["model_version"])
                drivers = list(out.get("key_risk_drivers") or drivers)
                decision = str(out.get("decision") or "ALLOW")
            except Exception:
                live_used = False

        event = SOCEvent(
            event_id=ev_id,
            event_type=EventDomain.APP_TRANSACTION,
            timestamp=ts,
            source="LIVE_APP_API" if live_used else "SYNTHETIC_DEMO_GENERATOR",
            bank_id=chosen_bank,
            model_id="APP",
            model_version=model_ver,
            model_provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT" if live_used else "SYNTHETIC_DEMONSTRATION_ONLY",
            demo_mode=True,
            evaluation_status=EvaluationStatus.EVALUATED if live_used else EvaluationStatus.SYNTHETIC_DEMO,
            scenario_key=scenario_key,
            summary=f"Synthetic routine payment INR {txn['amount']:,.0f} (CoP PASS, known payee) cleared.",
            payload_preview={
                "amount_inr": txn["amount"],
                "type": txn["type"],
                "cop_result": "PASS",
                "beneficiary_known": True,
                "customer_ref": cust,
                "replay_run_id": run_id,
            },
            prediction=ModelPrediction(
                model_id="APP",
                model_version=model_ver,
                provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT" if live_used else "SYNTHETIC_DEMONSTRATION_ONLY",
                prediction_type="APP_FRAUD_PROBABILITY",
                raw_model_score=round(score, 6),
                score_semantics="APP LightGBM fraud probability score (0..1, class-imbalance scaled)",
                calibrated=False,
                threshold=0.998786,
                threshold_source="APP_B_v1 strict_01_fpr (0.998786) / standard_10_fpr (0.001162)",
                prediction_status="CLEARED",
                explainability_status="RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP",
                decision=decision,
                risk_drivers=drivers,
            ),
            created_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            replay_run_id=run_id,
        )
        stored_ev, ev_created = db.insert_event_idempotent(event)
        return {
            "scenario_key": scenario_key,
            "event": stored_ev,
            "alert": None,
            "case": None,
            "event_created": ev_created,
            "alert_created": False,
            "case_created": False,
            "replay_run_id": run_id,
        }

    if scenario_key == "suspicious_app_transfer":
        preset = SYNTHETIC_APP_PRESETS["app_coached_scam_critical"]
        chosen_bank = bank_id or preset["bank_id"]
        cust = customer_ref or f"CUST_{chosen_bank.upper()}_APP"
        txn = dict(preset["transaction"])
        txn["transaction_id"] = f"SYN_APP_{uuid.uuid4().hex[:6].upper()}"

        live_used = False
        score = 0.999412
        model_ver = "APP_B_v1"
        drivers = [
            "Critical balance depletion (94% of total balance)",
            "Suspicious round transfer amount (INR 95,000.00)",
            "Confirmation of Payee (CoP) mismatch warning was manually bypassed by customer",
            "Active phone call detected immediately prior to payment authorization (social engineering indicator)",
            "First-time transfer to a new, unfamiliar beneficiary account",
        ]
        decision = "BLOCK"
        if live_app_scorer is not None:
            try:
                out = live_app_scorer(txn)
                live_used = True
                score = float(out["fraud_probability"])
                model_ver = str(out["model_version"])
                drivers = list(out.get("key_risk_drivers") or drivers)
                decision = str(out.get("decision") or "BLOCK")
            except Exception:
                live_used = False

        sev, pol_id, pol_label, reason = classify_app_severity(score)
        if sev is None:
            sev = AlertSeverity.HIGH
            pol_id = "DEMO_APP_BEHAVIORAL_OVERRIDE_v1"
            pol_label = "DEMONSTRATION_POLICY"
            reason = "Synthetic coached-transfer scenario triggered CoP override + active call rule."

        event = SOCEvent(
            event_id=ev_id,
            event_type=EventDomain.APP_TRANSACTION,
            timestamp=ts,
            source="LIVE_APP_API" if live_used else "SYNTHETIC_DEMO_GENERATOR",
            bank_id=chosen_bank,
            model_id="APP",
            model_version=model_ver,
            model_provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT" if live_used else "SYNTHETIC_DEMONSTRATION_ONLY",
            demo_mode=True,
            evaluation_status=EvaluationStatus.EVALUATED if live_used else EvaluationStatus.SYNTHETIC_DEMO,
            scenario_key=scenario_key,
            summary=f"Synthetic suspicious APP transfer INR {txn['amount']:,.0f} (CoP FAIL override + active call).",
            payload_preview={
                "amount_inr": txn["amount"],
                "type": txn["type"],
                "cop_result": "FAIL",
                "cop_override": 1,
                "call_before_transaction": 1,
                "transfer_percentage_of_balance": txn["transfer_percentage_of_balance"],
                "customer_ref": cust,
                "replay_run_id": run_id,
            },
            prediction=ModelPrediction(
                model_id="APP",
                model_version=model_ver,
                provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT" if live_used else "SYNTHETIC_DEMONSTRATION_ONLY",
                prediction_type="APP_FRAUD_PROBABILITY",
                raw_model_score=round(score, 6),
                score_semantics="APP LightGBM fraud probability score (0..1, class-imbalance scaled)",
                calibrated=False,
                threshold=0.998786,
                threshold_source="APP_B_v1 strict_01_fpr (0.998786) / standard_10_fpr (0.001162)",
                prediction_status="FLAGGED",
                explainability_status="RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP",
                decision=decision,
                risk_drivers=drivers,
            ),
            created_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            replay_run_id=run_id,
        )
        stored_ev, ev_created = db.insert_event_idempotent(event)
        alert = SOCAlert(
            alert_id=al_id,
            event_id=stored_ev.event_id,
            source_model="APP",
            timestamp=ts,
            severity=sev,
            reason=reason,
            policy_id=pol_id,
            policy_label=pol_label,
            model_score=round(score, 6),
            score_semantics=stored_ev.prediction.score_semantics,
            status=AlertStatus.NEW,
            bank_id=chosen_bank,
            demo_mode=True,
            updated_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            model_version=model_ver,
            verification_state="MODEL_FLAGGED",
        )
        stored_al, al_created = db.insert_alert_idempotent(alert)
        return {
            "scenario_key": scenario_key,
            "event": stored_ev,
            "alert": stored_al,
            "case": None,
            "event_created": ev_created,
            "alert_created": al_created,
            "case_created": False,
            "replay_run_id": run_id,
        }

    if scenario_key == "higher_risk_loan_application":
        preset = SYNTHETIC_NPA_PRESETS["npa_high_leverage_elevated"]
        chosen_bank = bank_id or preset["bank_id"]
        cust = customer_ref or f"APPL_{chosen_bank.upper()}_NPA"
        demo_out = score_synthetic_npa_demo(preset["features"], threshold=0.50)
        score = demo_out["raw_score"]
        sev = AlertSeverity.HIGH if score >= 0.65 else AlertSeverity.MEDIUM
        event = SOCEvent(
            event_id=ev_id,
            event_type=EventDomain.NPA_APPLICATION,
            timestamp=ts,
            source="SYNTHETIC_NPA_DEMO_ADAPTER",
            bank_id=chosen_bank,
            model_id="NPA",
            model_version="NPA_SYNTHETIC_DEMO_ADAPTER_v1",
            model_provenance="SYNTHETIC_DEMONSTRATION_ONLY",
            demo_mode=True,
            evaluation_status=EvaluationStatus.SYNTHETIC_DEMO,
            scenario_key=scenario_key,
            summary=(
                "SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE: "
                f"High-leverage synthetic credit application (LTI {preset['features']['LOAN_TO_INCOME_RATIO']}x)."
            ),
            payload_preview={
                "demo_banner": "SYNTHETIC DEMONSTRATION — NOT REAL NPA MODEL INFERENCE",
                "loan_to_income_ratio": preset["features"]["LOAN_TO_INCOME_RATIO"],
                "bureau_debt_to_credit_ratio": preset["features"]["BUREAU_DEBT_TO_CREDIT_RATIO"],
                "ext_source_2_proxy": preset["features"]["EXT_SOURCE_2"],
                "active_loans": preset["features"]["BUREAU_ACTIVE_LOANS"],
                "customer_ref": cust,
                "replay_run_id": run_id,
            },
            prediction=ModelPrediction(
                model_id="NPA",
                model_version="NPA_SYNTHETIC_DEMO_ADAPTER_v1",
                provenance="SYNTHETIC_DEMONSTRATION_ONLY",
                prediction_type="NPA_CREDIT_RISK_SYNTHETIC_SCORE",
                raw_model_score=score,
                score_semantics=demo_out["score_semantics"],
                calibrated=False,
                threshold=0.50,
                threshold_source="DEMO_NPA_SYNTHETIC_THRESHOLD_0.50 (NOT calibrated default probability)",
                prediction_status="SYNTHETIC_DEMO_FLAGGED",
                explainability_status="SYNTHETIC_DEMO_DRIVERS_NOT_SHAP",
                operating_band=demo_out["operating_band"],
                risk_drivers=demo_out["synthetic_drivers"],
            ),
            created_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            replay_run_id=run_id,
        )
        stored_ev, ev_created = db.insert_event_idempotent(event)
        alert = SOCAlert(
            alert_id=al_id,
            event_id=stored_ev.event_id,
            source_model="NPA",
            timestamp=ts,
            severity=sev,
            reason=(
                f"SYNTHETIC NPA DEMO: Synthetic credit-risk score ({score:.4f}) exceeded 0.50 review band "
                "(demonstration adapter only — NOT real Home Credit / DP-FL inference)."
            ),
            policy_id="DEMO_NPA_CREDIT_REVIEW_v1",
            policy_label="DEMONSTRATION_POLICY (SYNTHETIC_NPA_ADAPTER)",
            model_score=score,
            score_semantics=demo_out["score_semantics"],
            status=AlertStatus.NEW,
            bank_id=chosen_bank,
            demo_mode=True,
            updated_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            model_version="NPA_SYNTHETIC_DEMO_ADAPTER_v1",
            verification_state="MODEL_FLAGGED",
        )
        stored_al, al_created = db.insert_alert_idempotent(alert)
        return {
            "scenario_key": scenario_key,
            "event": stored_ev,
            "alert": stored_al,
            "case": None,
            "event_created": ev_created,
            "alert_created": al_created,
            "case_created": False,
            "replay_run_id": run_id,
        }

    if scenario_key == "model_service_degraded":
        cust = customer_ref or "SYS_ADAPTER_HEALTH"
        event = SOCEvent(
            event_id=ev_id,
            event_type=EventDomain.SYSTEM_EVENT,
            timestamp=ts,
            source="SYNTHETIC_HEALTH_MONITOR",
            bank_id=bank_id,
            model_id="SYSTEM",
            model_version="SAFARI_SOC_MONITOR_v1",
            model_provenance="SYNTHETIC_DEMONSTRATION_ONLY",
            demo_mode=True,
            evaluation_status=EvaluationStatus.SERVICE_DEGRADED,
            scenario_key=scenario_key,
            summary="Simulated model adapter timeout (HTTP 503): downstream scoring worker failed health probe; fail-closed isolation verified.",
            payload_preview={
                "component": "simulated_downstream_adapter",
                "http_status": 503,
                "isolation_status": "CONTAINED_NO_DATA_LEAK",
                "customer_ref": cust,
                "replay_run_id": run_id,
            },
            prediction=ModelPrediction(
                model_id="SYSTEM",
                model_version="SAFARI_SOC_MONITOR_v1",
                provenance="SYNTHETIC_DEMONSTRATION_ONLY",
                prediction_type="SYSTEM_HEALTH_CHECK",
                raw_model_score=None,
                score_semantics="Operational availability telemetry (no risk score).",
                calibrated=False,
                threshold=None,
                threshold_source="DEMO_SYSTEM_AVAILABILITY_POLICY_v1",
                prediction_status="SERVICE_DEGRADED",
                explainability_status="UNAVAILABLE",
                risk_drivers=["Simulated adapter 503 timeout; isolated from active APP fraud scoring pipeline"],
            ),
            created_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            replay_run_id=run_id,
        )
        stored_ev, ev_created = db.insert_event_idempotent(event)
        alert = SOCAlert(
            alert_id=al_id,
            event_id=stored_ev.event_id,
            source_model="SYSTEM",
            timestamp=ts,
            severity=AlertSeverity.MEDIUM,
            reason="Simulated model health degradation: downstream adapter returned HTTP 503 (isolated).",
            policy_id="DEMO_SYSTEM_AVAILABILITY_POLICY_v1",
            policy_label="DEMONSTRATION_POLICY",
            model_score=None,
            score_semantics=stored_ev.prediction.score_semantics,
            status=AlertStatus.NEW,
            bank_id=bank_id,
            demo_mode=True,
            updated_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            model_version="SAFARI_SOC_MONITOR_v1",
            verification_state="AWAITING_VERIFICATION",
        )
        stored_al, al_created = db.insert_alert_idempotent(alert)
        return {
            "scenario_key": scenario_key,
            "event": stored_ev,
            "alert": stored_al,
            "case": None,
            "event_created": ev_created,
            "alert_created": al_created,
            "case_created": False,
            "replay_run_id": run_id,
        }

    if scenario_key == "investigation_escalation":
        res = generate_scenario_records(
            db,
            "suspicious_app_transfer",
            bank_id=bank_id or "client_2",
            timestamp_iso=ts,
            live_app_scorer=live_app_scorer,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            replay_run_id=run_id,
            customer_ref=customer_ref or "CUST_CLIENT_2_ESC",
        )
        alert_obj: SOCAlert = res["alert"]
        case_obj, case_created = db.create_case(
            alert_id=alert_obj.alert_id,
            assigned_to="analyst_tier2_ops",
            initial_note="Synthetic triage: customer reported receiving urgent phone call instructing immediate transfer despite CoP mismatch.",
            created_by="analyst_tier1",
            initial_status=AlertStatus.INVESTIGATING,
            created_at=ts,
        )
        if case_created:
            esc_ts = (
                datetime.fromisoformat(ts.replace("Z", "+00:00")) + timedelta(minutes=8)
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            case_obj = db.update_case(
                case_obj.case_id,
                status=AlertStatus.ESCALATED,
                assigned_to="fraud_ops_lead",
                disposition="ESCALATED_HOLD_PAYMENT",
                reason="Confirmed social-engineering call pattern in synthetic demo; escalated to Tier-2 Hold Desk.",
                changed_by="analyst_tier2_ops",
                changed_at=esc_ts,
            )
            db.add_case_note(
                case_obj.case_id,
                author="fraud_ops_lead",
                content="Payment hold verified in synthetic simulation; Tier-2 hold desk confirmed outbound block.",
                created_at=esc_ts,
            )
        refreshed_alert = db.get_alert(alert_obj.alert_id)
        refreshed_case = db.get_case(case_obj.case_id)
        return {
            "scenario_key": scenario_key,
            "event": res["event"],
            "alert": refreshed_alert,
            "case": refreshed_case,
            "event_created": res["event_created"],
            "alert_created": res["alert_created"],
            "case_created": case_created,
            "replay_run_id": run_id,
        }

    if scenario_key == "false_positive_resolution":
        chosen_bank = bank_id or "client_1"
        cust = customer_ref or f"CUST_{chosen_bank.upper()}_FP"
        preset = SYNTHETIC_APP_PRESETS["app_challenge_medium"]
        txn = dict(preset["transaction"])
        txn["transaction_id"] = f"SYN_APP_FP_{uuid.uuid4().hex[:6].upper()}"
        score = 0.6124
        model_ver = "APP_B_v1"
        live_used = False
        drivers = [
            "First-time transfer to a new, unfamiliar beneficiary account",
            "Recipient account name did not match CoP bank registry",
        ]
        if live_app_scorer is not None:
            try:
                out = live_app_scorer(txn)
                live_used = True
                score = float(out["fraud_probability"])
                model_ver = str(out["model_version"])
                drivers = list(out.get("key_risk_drivers") or drivers)
            except Exception:
                live_used = False

        event = SOCEvent(
            event_id=ev_id,
            event_type=EventDomain.APP_TRANSACTION,
            timestamp=ts,
            source="LIVE_APP_API" if live_used else "SYNTHETIC_DEMO_GENERATOR",
            bank_id=chosen_bank,
            model_id="APP",
            model_version=model_ver,
            model_provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT" if live_used else "SYNTHETIC_DEMONSTRATION_ONLY",
            demo_mode=True,
            evaluation_status=EvaluationStatus.EVALUATED if live_used else EvaluationStatus.SYNTHETIC_DEMO,
            scenario_key=scenario_key,
            summary="Synthetic new-payee transfer verified via out-of-band callback as legitimate property-deposit payment.",
            payload_preview={
                "amount_inr": txn["amount"],
                "type": txn["type"],
                "cop_result": "FAIL",
                "cop_override": 0,
                "customer_ref": cust,
                "replay_run_id": run_id,
            },
            prediction=ModelPrediction(
                model_id="APP",
                model_version=model_ver,
                provenance="LIVE_APP_INFERENCE_ON_SYNTHETIC_INPUT" if live_used else "SYNTHETIC_DEMONSTRATION_ONLY",
                prediction_type="APP_FRAUD_PROBABILITY",
                raw_model_score=round(score, 6),
                score_semantics="APP LightGBM fraud probability score (0..1, class-imbalance scaled)",
                calibrated=False,
                threshold=0.998786,
                threshold_source="DEMO_APP_CHALLENGE_BAND_v1",
                prediction_status="CHALLENGED",
                explainability_status="RULE_BASED_BEHAVIORAL_DRIVERS_NOT_SHAP",
                decision="CHALLENGE",
                risk_drivers=drivers,
            ),
            created_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            replay_run_id=run_id,
        )
        stored_ev, ev_created = db.insert_event_idempotent(event)
        alert = SOCAlert(
            alert_id=al_id,
            event_id=stored_ev.event_id,
            source_model="APP",
            timestamp=ts,
            severity=AlertSeverity.MEDIUM,
            reason="Synthetic new-payee challenge alert (CoP spelling mismatch on legitimate vendor).",
            policy_id="DEMO_APP_CHALLENGE_BAND_v1",
            policy_label="DEMONSTRATION_POLICY",
            model_score=round(score, 6),
            score_semantics=stored_ev.prediction.score_semantics,
            status=AlertStatus.NEW,
            bank_id=chosen_bank,
            demo_mode=True,
            updated_at=ts,
            source_namespace=source_namespace,
            source_event_id=src_ev_id,
            model_version=model_ver,
            verification_state="VERIFIED_NEGATIVE",
        )
        stored_al, al_created = db.insert_alert_idempotent(alert)
        case_obj, case_created = db.create_case(
            alert_id=stored_al.alert_id,
            assigned_to="analyst_tier1",
            initial_note="Synthetic callback completed with account holder; beneficiary abbreviation mismatch explained.",
            created_by="analyst_tier1",
            initial_status=AlertStatus.INVESTIGATING,
            created_at=ts,
        )
        if case_created:
            close_ts = (
                datetime.fromisoformat(ts.replace("Z", "+00:00")) + timedelta(minutes=14)
            ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            case_obj = db.update_case(
                case_obj.case_id,
                status=AlertStatus.FALSE_POSITIVE,
                assigned_to="analyst_tier1",
                disposition="CUSTOMER_VERIFIED_LEGITIMATE",
                reason="Verified legitimate vendor transfer in synthetic demo; marked FALSE_POSITIVE.",
                changed_by="analyst_tier1",
                changed_at=close_ts,
            )
            db.record_analyst_feedback(
                event_id=stored_ev.event_id,
                alert_id=stored_al.alert_id,
                case_id=case_obj.case_id,
                model_id="APP",
                verdict="FALSE_POSITIVE",
                analyst_id="analyst_tier1",
                notes="Recorded in isolated SOC demo SQLite only (does not modify app_fl client feedback DB).",
            )
        return {
            "scenario_key": scenario_key,
            "event": stored_ev,
            "alert": db.get_alert(stored_al.alert_id),
            "case": db.get_case(case_obj.case_id),
            "event_created": ev_created,
            "alert_created": al_created,
            "case_created": case_created,
            "replay_run_id": run_id,
        }

    raise ValueError(f"Unknown demo scenario_key '{scenario_key}'.")


def seed_demo_dataset(
    db: SOCDatabase,
    *,
    reset_first: bool = True,
    seed: int = 42,
    seed_namespace: str = "soc_demo_seed",
    live_app_scorer: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Idempotently seeds supported synthetic scenarios (APP, NPA demo, SYSTEM — ZERO ATO/Mule) into safari_soc_demo.db."""
    rng = random.Random(seed)
    reset_stats = db.reset_demo_data() if reset_first else None
    now = datetime.now(timezone.utc)

    # Supported scenarios ONLY (ATO & Mule permanently excluded).
    # Distinct customer_ref separates unrelated customers while allowing repeat events for the same
    # customer (e.g. CUST_C2_ESC on client_2) to demonstrate defensible incident grouping.
    plan: List[Tuple[str, Optional[str], int, str]] = [
        ("normal_transaction", "client_1", 1140, "CUST_C1_001"),
        ("normal_transaction", "client_2", 1080, "CUST_C2_001"),
        ("higher_risk_loan_application", "client_3", 1010, "APPL_C3_301"),
        ("false_positive_resolution", "client_1", 920, "CUST_C1_FP1"),
        ("normal_transaction", "client_3", 860, "CUST_C3_001"),
        ("suspicious_app_transfer", "client_2", 790, "CUST_C2_ESC"),
        ("normal_transaction", "client_1", 650, "CUST_C1_002"),
        ("higher_risk_loan_application", "client_2", 520, "APPL_C2_201"),
        ("investigation_escalation", "client_2", 450, "CUST_C2_ESC"),
        ("normal_transaction", "client_2", 390, "CUST_C2_002"),
        ("model_service_degraded", None, 330, "SYS_ADAPTER_503"),
        ("false_positive_resolution", "client_3", 270, "CUST_C3_FP2"),
        ("normal_transaction", "client_1", 210, "CUST_C1_003"),
        ("suspicious_app_transfer", "client_3", 155, "CUST_C3_APP1"),
        ("higher_risk_loan_application", "client_3", 75, "APPL_C3_301"),
        ("suspicious_app_transfer", "client_1", 18, "CUST_C1_APP1"),
    ]

    events_created = 0
    alerts_created = 0
    cases_created = 0
    deduplicated_skipped = 0
    triage_target_alert_id: Optional[str] = None

    for idx, (sc_key, bk, mins_ago, cust_ref) in enumerate(plan):
        jitter = rng.randint(0, 6)
        ts = _iso_offset(now, max(1, mins_ago - jitter))
        slot_id = f"seed_{seed}_slot_{idx:02d}"
        out = generate_scenario_records(
            db,
            sc_key,
            bank_id=bk,
            timestamp_iso=ts,
            live_app_scorer=live_app_scorer,
            source_namespace=seed_namespace,
            source_event_id=slot_id,
            replay_run_id=f"SEED-{seed}",
            customer_ref=cust_ref,
        )
        if out["event_created"]:
            events_created += 1
        else:
            deduplicated_skipped += 1
        if out["alert_created"]:
            alerts_created += 1
        if out["case_created"]:
            cases_created += 1
        if sc_key == "suspicious_app_transfer" and out["alert"] is not None:
            triage_target_alert_id = out["alert"].alert_id

    # Open one active INVESTIGATING case on the deterministic latest APP suspicious alert (strictly idempotent)
    if triage_target_alert_id:
        _, created = db.create_case(
            alert_id=triage_target_alert_id,
            assigned_to="analyst_tier1",
            initial_note="Initial synthetic triage started: verifying recent outbound transfer pattern and CoP override telemetry.",
            created_by="analyst_tier1",
            initial_status=AlertStatus.INVESTIGATING,
            created_at=_iso_offset(now, 10),
        )
        if created:
            cases_created += 1

    summary = {
        "status": "seeded",
        "demo_mode": True,
        "seed": seed,
        "seed_namespace": seed_namespace,
        "reset_first": reset_first,
        "reset_stats": reset_stats,
        "events_created": events_created,
        "alerts_created": alerts_created,
        "cases_created": cases_created,
        "deduplicated_skipped": deduplicated_skipped,
        "scenarios_covered": sorted({p[0] for p in plan}),
    }
    db.record_demo_action("SEED", details=summary)
    return summary
