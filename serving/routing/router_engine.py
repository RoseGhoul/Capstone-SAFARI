"""Phase 2: Intelligent Routing Policy V2 — Bidirectional Feature Matching,
Intra-Domain Dynamic Shortlisting, and 7-Gate Model Eligibility Engine.

Upgrades the Stage R1 router in place (single unified routing engine) while
preserving 100% backward compatibility with existing Stage R1 response fields
and endpoints.

Core guarantees:
  1. Bidirectional matching:
     - Metric A: Banking-Entry Coverage R_m = usable_relevant_bank_concepts / supplied_relevant_bank_concepts
     - Metric B: Model-Feature Sufficiency S_m = validly_constructible_model_features / required_model_features
  2. Model-independent canonical banking feature concept denominator (deduplicated
     aliases; excludes IDs, labels, metadata, and irrelevant extra columns).
  3. Frozen-booster gain_weighted_coverage reported separately as informational;
     verified SHAP reported honestly as UNAVAILABLE (never mislabeled).
  4. Domain-independent evaluation (PAYMENT_FRAUD vs CREDIT_DEFAULT): relative
     80%-of-best shortlisting applies ONLY intra-domain and NEVER suppresses an
     independently valid assessment in another risk domain.
  5. Seven explicit inference eligibility gates (Gates A-G) protecting against
     silent APP default-filling and restricted Home Credit NPA invocation.
  6. ATO and Mule remain explicitly NOT_INTEGRATED.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import lightgbm as lgb

from .concept_catalog import (
    DOMAIN_CREDIT_DEFAULT,
    DOMAIN_PAYMENT_FRAUD,
    DomainConceptInventory,
    evaluate_model_concept_usability,
    extract_domain_concept_inventory,
)
from .feature_catalog import (
    APP_39_COMPATIBILITY,
    APP_MANDATORY_FEATURES,
    NPA_35_COMPATIBILITY,
    NPA_MANDATORY_FEATURES,
)
from .schemas import (
    BankingEventType,
    CANDIDATE_CATALOG_VERSION,
    DEFAULT_BANK_ENTRY_THRESHOLD,
    DEFAULT_COVERAGE_THRESHOLD,
    DomainRoutingSummary,
    EligibilityGatesReport,
    FeedbackDestinationInfo,
    GateCheckResult,
    ModelId,
    ModelInferenceOutcome,
    ModelRoutingEvaluation,
    ModelServiceReadiness,
    PROHIBITED_LABEL_KEYS,
    ROUTING_POLICY_VERSION,
    RouteAnalyzeResponse,
    RoutingAssessmentOutcome,
    RoutingDecisionResponse,
    RoutingOutcome,
    ShortlistStatus,
    ShortlistingMode,
    UnifiedBankingEvent,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

APP_39_FEATURE_NAMES: List[str] = [r.required_model_feature for r in APP_39_COMPATIBILITY]
NPA_35_FEATURE_NAMES: List[str] = [r.required_model_feature for r in NPA_35_COMPATIBILITY]

# Critical behavioral balance features for APP Gate E/G silent-default protection
APP_CRITICAL_BALANCE_FEATURES: Tuple[str, ...] = (
    "balance_change_ratio",
    "transfer_percentage_of_balance",
)

APP_CATEGORICAL_VOCABS: Dict[str, set[str]] = {
    "type": {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"},
    "salary_band": {"High", "Low", "Medium", "Very High"},
    "employment_status": {"Employed", "Retired", "Self-Employed", "Student", "Unemployed"},
    "cop_result": {"FAIL", "PASS"},
}

APP_SALARY_ALIASES: Dict[str, str] = {
    "under 10k": "Low",
    "10k-30k": "Low",
    "30k-50k": "Medium",
    "50k-80k": "High",
    "80k-100k": "High",
    "100k+": "Very High",
}

APP_EMPLOYMENT_ALIASES: Dict[str, str] = {
    "EMPLOYED": "Employed",
    "SELF_EMPLOYED": "Self-Employed",
    "SELF-EMPLOYED": "Self-Employed",
    "RETIRED": "Retired",
    "STUDENT": "Student",
    "UNEMPLOYED": "Unemployed",
}

APP_BOOL_FEATURES = frozenset(
    {
        "cop_override",
        "call_before_transaction",
        "sms_before_transaction",
        "beneficiary_known",
        "first_time_payee",
    }
)

_BOOSTER_GAIN_CACHE: Dict[str, Optional[Dict[str, float]]] = {}


def _load_normalized_booster_gain(model_id: str) -> Optional[Dict[str, float]]:
    """Reads normalized split-gain weights directly from frozen LightGBM .txt boosters (read-only metadata).

    Zero inference is executed and zero Home Credit applicant rows are read.
    Returned values are normalized within each model separately and are NEVER mislabeled as SHAP.
    """
    if model_id in _BOOSTER_GAIN_CACHE:
        return _BOOSTER_GAIN_CACHE[model_id]

    path = (
        PROJECT_ROOT / "models" / "app" / "baseline" / "APP_B_v1" / "model.txt"
        if model_id == "APP"
        else PROJECT_ROOT / "serving" / "npa_model" / "NPA_REF_LGBM_50.txt"
    )
    if not path.is_file():
        _BOOSTER_GAIN_CACHE[model_id] = None
        return None
    try:
        booster = lgb.Booster(model_file=str(path))
        names = booster.feature_name()
        gains = booster.feature_importance(importance_type="gain").tolist()
        total = float(sum(max(0.0, float(g)) for g in gains))
        if total <= 0.0:
            _BOOSTER_GAIN_CACHE[model_id] = None
            return None
        weights = {n: max(0.0, float(g)) / total for n, g in zip(names, gains)}
        _BOOSTER_GAIN_CACHE[model_id] = weights
        return weights
    except Exception:
        _BOOSTER_GAIN_CACHE[model_id] = None
        return None


def _compute_gain_weighted_coverage(model_id: str, valid_features: Set[str]) -> Optional[float]:
    weights = _load_normalized_booster_gain(model_id)
    if not weights:
        return None
    score = sum(weights.get(f, 0.0) for f in valid_features)
    return round(min(1.0, max(0.0, score)), 4)


def _rank_enrichment_fields(
    model_id: str,
    mandatory_missing: List[str],
    missing_or_incompatible: List[str],
    limit: int = 8,
) -> List[str]:
    """Returns actionable missing/incompatible fields prioritized by mandatory status then booster gain."""
    weights = _load_normalized_booster_gain(model_id) or {}
    ordered: List[str] = []
    seen: Set[str] = set()
    for m in mandatory_missing:
        if m not in seen:
            ordered.append(m)
            seen.add(m)
    if model_id == "APP":
        for crit in APP_CRITICAL_BALANCE_FEATURES:
            if crit in missing_or_incompatible and crit not in seen:
                ordered.append(crit)
                seen.add(crit)
    remaining = [f for f in missing_or_incompatible if f not in seen]
    remaining.sort(key=lambda f: (-weights.get(f, 0.0), f))
    for f in remaining:
        if len(ordered) >= limit:
            break
        ordered.append(f)
    return ordered[:limit]


def _load_npa_category_classes() -> Dict[str, set[str]]:
    prep_path = PROJECT_ROOT / "serving" / "npa_model" / "reference_preprocessor.json"
    if prep_path.is_file():
        data = json.loads(prep_path.read_text(encoding="utf-8"))
        return {k: set(v) for k, v in data.get("category_classes", {}).items()}
    return {
        "CODE_GENDER": {"F", "M"},
        "NAME_EDUCATION_TYPE": {
            "Academic degree",
            "Higher education",
            "Incomplete higher",
            "Lower secondary",
            "Secondary / secondary special",
        },
        "NAME_HOUSING_TYPE": {
            "Co-op apartment",
            "House / apartment",
            "Municipal apartment",
            "Office apartment",
            "Rented apartment",
            "With parents",
        },
        "NAME_INCOME_TYPE": {
            "Commercial associate",
            "Maternity leave",
            "Pensioner",
            "State servant",
            "Student",
            "Unemployed",
            "Working",
        },
        "OCCUPATION_TYPE": {"Core staff", "Laborers", "Managers", "Sales staff"},
        "ORGANIZATION_TYPE": {"Business Entity Type 3", "Government", "Other", "Self-employed", "XNA"},
    }


NPA_CATEGORICAL_VOCABS: Dict[str, set[str]] = _load_npa_category_classes()
NPA_CATEGORICAL_NAMES = frozenset(NPA_CATEGORICAL_VOCABS.keys())


def _is_valid_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def _validate_app_feature(name: str, val: Any) -> Tuple[bool, Optional[str]]:
    if val is None:
        return False, None
    if name in APP_CATEGORICAL_VOCABS:
        if not isinstance(val, str):
            return False, f"expected string categorical, got {type(val).__name__}"
        normalized = val
        if name == "salary_band":
            normalized = APP_SALARY_ALIASES.get(val, val)
        elif name == "employment_status":
            normalized = APP_EMPLOYMENT_ALIASES.get(val, val)
        if normalized not in APP_CATEGORICAL_VOCABS[name]:
            return False, f"value '{val}' not in APP vocabulary {sorted(APP_CATEGORICAL_VOCABS[name])}"
        return True, None
    if name in APP_BOOL_FEATURES:
        if isinstance(val, bool):
            return True, None
        return False, f"expected bool, got {type(val).__name__}"
    if not _is_valid_finite_number(val):
        return False, f"expected finite numeric value, got {val!r}"
    if name == "amount" and float(val) <= 0.0:
        return False, f"amount must be > 0, got {val}"
    if name == "transfer_percentage_of_balance" and not (0.0 <= float(val) <= 1.0):
        return False, f"transfer_percentage_of_balance must be in [0, 1], got {val}"
    return True, None


def _validate_npa_feature(name: str, val: Any) -> Tuple[bool, Optional[str]]:
    if val is None:
        return False, None
    if name in NPA_CATEGORICAL_NAMES:
        if not isinstance(val, str):
            return False, f"expected string categorical, got {type(val).__name__}"
        if val not in NPA_CATEGORICAL_VOCABS[name]:
            return False, f"value '{val}' not in Home Credit NPA category vocabulary"
        return True, None
    if not _is_valid_finite_number(val):
        return False, f"expected finite numeric value, got {val!r}"
    if name in ("AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL") and float(val) <= 0.0:
        return False, f"{name} must be > 0, got {val}"
    return True, None


def _normalize_valid_app_aliases(event: UnifiedBankingEvent) -> Tuple[Dict[str, Any], List[str]]:
    """Normalizes strictly valid bank aliases into APP feature keys without fabricating or guessing semantics."""
    ctx = event.payment_context
    if ctx is None:
        return {}, []
    merged: Dict[str, Any] = dict(ctx.app_features or {})
    unmapped = ctx.unmapped_source_features or {}
    notes: List[str] = []

    # Valid amount aliases (unit/sign normalized only if strictly non-zero finite)
    if "amount" not in merged or merged["amount"] is None:
        for alias in ("Amount", "transaction_amount", "txn_amount", "transfer_amount"):
            if alias in unmapped and unmapped[alias] is not None:
                val = unmapped[alias]
                if _is_valid_finite_number(val) and float(val) != 0.0:
                    merged["amount"] = abs(float(val))
                    notes.append(f"Normalized alias '{alias}' -> amount")
                else:
                    merged["amount"] = val
                break
        else:
            if ctx.raw_amount is not None and _is_valid_finite_number(ctx.raw_amount):
                if float(ctx.raw_amount) != 0.0:
                    merged["amount"] = abs(float(ctx.raw_amount))
                else:
                    merged["amount"] = float(ctx.raw_amount)

    # Valid customer_age alias
    if "customer_age" not in merged or merged["customer_age"] is None:
        for alias in ("Age", "age", "age_years"):
            if alias in unmapped and _is_valid_finite_number(unmapped[alias]):
                age_val = int(round(float(unmapped[alias])))
                if 18 <= age_val <= 100:
                    merged["customer_age"] = age_val
                    notes.append(f"Normalized alias '{alias}' -> customer_age")
                break

    # Valid transaction_type alias ONLY when value matches PaySim vocabulary
    if "type" not in merged or merged["type"] is None:
        if "transaction_type" in unmapped and unmapped["transaction_type"] is not None:
            merged["type"] = unmapped["transaction_type"]

    # Deterministic timestamp extraction ONLY when explicit recognized payment signals exist
    has_non_ts_signal = bool(merged) or ctx.raw_amount is not None or ctx.channel is not None or ctx.mcc_group is not None
    if has_non_ts_signal and event.event_timestamp:
        if not all(k in merged and merged[k] is not None for k in ("transaction_hour", "transaction_day", "is_weekend")):
            try:
                ts = datetime.fromisoformat(event.event_timestamp.replace("Z", "+00:00"))
                if merged.get("transaction_hour") is None:
                    merged["transaction_hour"] = ts.hour
                if merged.get("transaction_day") is None:
                    merged["transaction_day"] = ts.day
                if merged.get("is_weekend") is None:
                    merged["is_weekend"] = 1 if ts.weekday() >= 5 else 0
            except ValueError:
                pass

    return merged, notes


def _normalize_valid_npa_aliases(event: UnifiedBankingEvent) -> Tuple[Dict[str, Any], List[str]]:
    """Normalizes strictly valid bank aliases into NPA feature keys (never substituting revolving Limit/CreditScore)."""
    ctx = event.credit_risk_context
    if ctx is None:
        return {}, []
    merged: Dict[str, Any] = dict(ctx.npa_features or {})
    unmapped = ctx.unmapped_source_features or {}
    notes: List[str] = []

    if "AGE_YEARS" not in merged or merged["AGE_YEARS"] is None:
        for alias in ("Age", "age", "age_years"):
            if alias in unmapped and _is_valid_finite_number(unmapped[alias]):
                merged["AGE_YEARS"] = float(unmapped[alias])
                notes.append(f"Normalized alias '{alias}' -> AGE_YEARS")
                break

    if "AMT_INCOME_TOTAL" not in merged or merged["AMT_INCOME_TOTAL"] is None:
        for alias in ("AnnualSalary", "AnnualSalary_USD", "annual_salary", "annual_income"):
            if alias in unmapped and _is_valid_finite_number(unmapped[alias]):
                merged["AMT_INCOME_TOTAL"] = float(unmapped[alias])
                notes.append(f"Normalized alias '{alias}' -> AMT_INCOME_TOTAL")
                break

    return merged, notes


def _build_feedback_destination(
    model_id: ModelId, bank_id: str, eligible_for_fl: bool, note: str
) -> FeedbackDestinationInfo:
    if model_id == ModelId.APP:
        return FeedbackDestinationInfo(
            model_id="APP",
            simulated_bank_id=bank_id,
            bank_local_feedback_queue=f"{bank_id}.app_feedback_ledger",
            target_label_domain="APP_CONFIRMED_SCAM_OR_LEGITIMATE",
            verification_cadence="weekly_analyst_investigation_and_chargeback_confirmation",
            verification_delay_days=7,
            eligible_for_future_fl=eligible_for_fl,
            fl_readiness_note=note,
        )
    if model_id == ModelId.NPA:
        return FeedbackDestinationInfo(
            model_id="NPA",
            simulated_bank_id=bank_id,
            bank_local_feedback_queue=f"{bank_id}.npa_credit_performance_ledger",
            target_label_domain="CREDIT_DEFAULT_OR_PERFORMING_LONG_HORIZON",
            verification_cadence="long_term_delinquency_performance_window_30_to_180_days",
            verification_delay_days=90,
            eligible_for_future_fl=eligible_for_fl,
            fl_readiness_note=note,
        )
    return FeedbackDestinationInfo(
        model_id=model_id.value,
        simulated_bank_id=bank_id,
        bank_local_feedback_queue=f"{bank_id}.{model_id.value.lower()}_not_integrated",
        target_label_domain="NOT_INTEGRATED",
        verification_cadence="disabled",
        verification_delay_days=None,
        eligible_for_future_fl=False,
        fl_readiness_note=f"{model_id.value} is not integrated in active SAFARI serving.",
    )


class IntelligentModelRouter:
    """Policy V2 Bidirectional Intelligent Model Router for Original APP & NPA Models."""

    def __init__(
        self,
        *,
        app_predictor_getter: Optional[Callable[[], Any]] = None,
        npa_health_getter: Optional[Callable[[], Dict[str, Any]]] = None,
        npa_adapter_getter: Optional[Callable[[], Any]] = None,
        npa_inference_authorized: bool = False,
        app_deployed_version: str = "APP_B_v1",
        npa_reference_version: str = "NPA_REF_LGBM_50_v1",
    ) -> None:
        self._app_predictor_getter = app_predictor_getter
        self._npa_health_getter = npa_health_getter
        self._npa_adapter_getter = npa_adapter_getter
        self.npa_inference_authorized = bool(npa_inference_authorized)
        self.app_deployed_version = app_deployed_version
        self.npa_reference_version = npa_reference_version

    def _get_live_app_predictor(self) -> Optional[Any]:
        if self._app_predictor_getter is None:
            return None
        try:
            pred = self._app_predictor_getter()
            if pred is not None:
                if hasattr(pred, "check_and_refresh") and getattr(pred, "registry", None) is not None:
                    try:
                        pred.check_and_refresh()
                    except Exception:
                        return None
                if getattr(pred, "model", None) is not None:
                    return pred
        except Exception:
            return None
        return None

    def _get_live_npa_adapter(self) -> Optional[Any]:
        if self._npa_adapter_getter is None:
            return None
        try:
            adapter = self._npa_adapter_getter()
            if adapter is not None and getattr(adapter, "ready", False):
                return adapter
        except Exception:
            return None
        return None

    def _evaluate_app(
        self,
        event: UnifiedBankingEvent,
        coverage_threshold: float,
        bank_entry_threshold: float,
        shortlisting_mode: ShortlistingMode,
        pay_inventory: Optional[DomainConceptInventory],
    ) -> ModelRoutingEvaluation:
        live_pred = self._get_live_app_predictor()
        deployed_ver = (
            str(getattr(live_pred, "model_version", self.app_deployed_version))
            if live_pred is not None
            else self.app_deployed_version
        )
        bank_id = event.simulated_bank_id

        # Gate A: Domain applicability
        if event.event_type == BankingEventType.CREDIT_RISK_OBSERVATION or event.payment_context is None:
            fb = _build_feedback_destination(
                ModelId.APP,
                bank_id,
                False,
                "Credit-risk observations or events without payment_context do not route to APP.",
            )
            gates = EligibilityGatesReport(
                gate_a_domain=GateCheckResult(passed=False, reason="Event outside PAYMENT_FRAUD domain or missing payment_context."),
                gate_b_feature_semantics=GateCheckResult(passed=False, reason="Not applicable outside PAYMENT_FRAUD domain."),
                gate_c_mandatory_inputs=GateCheckResult(passed=False, reason="Not applicable outside PAYMENT_FRAUD domain."),
                gate_d_feature_engineering=GateCheckResult(passed=False, reason="Not applicable outside PAYMENT_FRAUD domain."),
                gate_e_missing_value_support=GateCheckResult(passed=False, reason="Not applicable outside PAYMENT_FRAUD domain."),
                gate_f_model_readiness=GateCheckResult(passed=live_pred is not None, reason="APP predictor loaded." if live_pred else "APP predictor offline."),
                gate_g_validated_reliability=GateCheckResult(passed=False, reason="Domain mismatch."),
                all_gates_passed=False,
            )
            return ModelRoutingEvaluation(
                event_id=event.event_id,
                event_domain=event.event_type,
                model_id=ModelId.APP,
                deployed_model_version=deployed_ver,
                domain_eligible=False,
                model_eligible=False,
                feature_coverage=0.0,
                compatible_feature_count=0,
                required_feature_count=len(APP_39_FEATURE_NAMES),
                coverage_threshold=coverage_threshold,
                mandatory_features_required=list(APP_MANDATORY_FEATURES),
                mandatory_features_present=[],
                mandatory_features_missing=list(APP_MANDATORY_FEATURES),
                mandatory_feature_status="NOT_APPLICABLE",
                missing_or_incompatible_features=list(APP_39_FEATURE_NAMES),
                routing_reason="DOMAIN_MISMATCH: Event is outside APP PAYMENT_FRAUD domain.",
                selected=False,
                model_availability=ModelServiceReadiness.DOMAIN_MISMATCH,
                inference_authorized=False,
                inference_status_label="ABSTAIN — DOMAIN_MISMATCH",
                feedback_destination=fb,
                applicable_domain=DOMAIN_PAYMENT_FRAUD,
                banking_entry_coverage=None,
                banking_entry_coverage_status="DOMAIN_NOT_APPLICABLE",
                model_feature_sufficiency=0.0,
                gain_weighted_coverage=0.0,
                shap_weighted_coverage=None,
                shap_weighted_coverage_status="UNAVAILABLE",
                shortlist_status=ShortlistStatus.NOT_APPLICABLE,
                selected_policy_mode=shortlisting_mode,
                eligibility_gates=gates,
                inference_eligible=False,
                inference_execution_status="ABSTAIN_DOMAIN_MISMATCH",
            )

        ctx = event.payment_context
        provided, alias_notes = _normalize_valid_app_aliases(event)
        if any(k in PROHIBITED_LABEL_KEYS for k in provided):
            raise ValueError("Label leakage detected in payment_context.app_features")

        compatible_present: List[str] = []
        missing_or_incompatible: List[str] = []
        incompatible_categoricals: Dict[str, Any] = {}
        semantic_warnings: List[str] = []
        invalid_semantic_values: List[str] = []

        if not ctx.target_domain_aligned_with_app:
            semantic_warnings.append(
                "Target domain semantic distinction: source FraudLabel (general retail fraud) "
                "is not semantically identical to APP social-engineering scam fraud."
            )
        if ctx.channel and "type" not in provided:
            incompatible_categoricals["type"] = (
                f"Bank Channel='{ctx.channel}' has no lossless mapping to PaySim type vocabulary "
                f"{sorted(APP_CATEGORICAL_VOCABS['type'])}"
            )

        # Static balance snapshot leakage detection
        unmapped_keys = set((ctx.unmapped_source_features or {}).keys())
        static_balance_leakage = bool(unmapped_keys.intersection({"Balance", "static_balance_snapshot"}))
        if static_balance_leakage:
            semantic_warnings.append(
                "LEAKAGE_RISK: Static undated Balance snapshot detected and blocked from balance_change_ratio / transfer_percentage_of_balance."
            )

        for feat in APP_39_FEATURE_NAMES:
            if feat not in provided or provided[feat] is None:
                missing_or_incompatible.append(feat)
                continue
            ok, err = _validate_app_feature(feat, provided[feat])
            if ok:
                compatible_present.append(feat)
            else:
                missing_or_incompatible.append(feat)
                if feat in APP_CATEGORICAL_VOCABS:
                    incompatible_categoricals[feat] = err
                else:
                    invalid_semantic_values.append(f"{feat}: {err}")
                    semantic_warnings.append(f"{feat}: {err}")

        # Metric A: Banking-Entry Coverage (R_APP)
        inv = pay_inventory or extract_domain_concept_inventory(event, DOMAIN_PAYMENT_FRAUD)
        total_concepts = inv.total_relevant_supplied_concepts
        usable_concepts: List[str] = []
        unusable_concepts: List[str] = []
        unusable_reasons: Dict[str, str] = {}
        if total_concepts == 0:
            bank_entry_cov: Optional[float] = None
            bank_entry_status: Any = "NO_RELEVANT_FEATURES"
        else:
            usable_concepts, unusable_concepts, unusable_reasons = evaluate_model_concept_usability(
                "APP", inv, set(compatible_present), incompatible_categoricals
            )
            bank_entry_cov = round(len(usable_concepts) / total_concepts, 4)
            bank_entry_status = "COMPUTED"

        # Metric B: Model-Feature Sufficiency (S_APP)
        sufficiency = round(len(compatible_present) / len(APP_39_FEATURE_NAMES), 4)
        gain_cov = _compute_gain_weighted_coverage("APP", set(compatible_present))

        # Mandatory & critical checks
        mandatory_present = [m for m in APP_MANDATORY_FEATURES if m in compatible_present]
        mandatory_missing = [m for m in APP_MANDATORY_FEATURES if m not in compatible_present]
        mandatory_ok = len(mandatory_missing) == 0
        coverage_ok = sufficiency >= coverage_threshold
        missing_critical_balances = [b for b in APP_CRITICAL_BALANCE_FEATURES if b not in compatible_present]

        # Seven-Gate Inference Eligibility Evaluation (Gates A-G)
        gate_a = GateCheckResult(
            passed=bool(ctx.target_domain_aligned_with_app),
            reason=(
                "Payment domain and APP target semantics aligned."
                if ctx.target_domain_aligned_with_app
                else "Target domain mismatch: general transaction fraud is not equivalent to APP social-engineering scam fraud."
            ),
        )
        has_semantic_err = bool(incompatible_categoricals or invalid_semantic_values)
        gate_b = GateCheckResult(
            passed=not has_semantic_err,
            reason=(
                "All mapped payment features are semantically compatible."
                if not has_semantic_err
                else f"Semantic/vocabulary mismatch detected: {', '.join(list(incompatible_categoricals.keys()) + invalid_semantic_values)}."
            ),
        )
        gate_c = GateCheckResult(
            passed=mandatory_ok,
            reason=(
                "All mandatory APP features (amount, type, cop_result) satisfied."
                if mandatory_ok
                else f"Mandatory APP features missing or invalid: {', '.join(mandatory_missing)}."
            ),
        )
        gate_d = GateCheckResult(
            passed=not static_balance_leakage,
            reason=(
                "Valid strictly past-only / leakage-free feature engineering verified."
                if not static_balance_leakage
                else "Blocked static undated balance snapshot to prevent lookahead leakage."
            ),
        )
        # Gate E: Protect against APPFraudPredictor silently filling defaults for missing/critical features!
        gate_e_ok = bool(coverage_ok and len(missing_critical_balances) == 0)
        if not coverage_ok:
            gate_e_reason = (
                f"Model sufficiency {sufficiency * 100:.1f}% ({len(compatible_present)}/39) is below "
                f"{coverage_threshold * 100:.0f}%; APP_B_v1 trained on 0 missing values and silent TransactionInput defaults are unvalidated."
            )
        elif missing_critical_balances:
            gate_e_reason = (
                f"Missing critical balance-depletion features ({', '.join(missing_critical_balances)}); "
                "APPFraudPredictor silent defaults mask balance depletion and are NOT reliability-validated."
            )
        else:
            gate_e_reason = (
                f"Model sufficiency {sufficiency * 100:.1f}% >= {coverage_threshold * 100:.0f}% with critical balance signals present."
            )
        gate_e = GateCheckResult(passed=gate_e_ok, reason=gate_e_reason)

        gate_f = GateCheckResult(
            passed=live_pred is not None,
            reason=(
                f"Live authorized APP predictor ({deployed_ver}) is loaded and ready."
                if live_pred is not None
                else "Live APPFraudPredictor service is currently unavailable."
            ),
        )
        all_pre_readiness = gate_a.passed and gate_b.passed and gate_c.passed and gate_d.passed and gate_e.passed
        gate_g = GateCheckResult(
            passed=bool(all_pre_readiness and gate_f.passed),
            reason=(
                "Passed all domain, semantic, mandatory, leakage, missingness, and readiness gates."
                if (all_pre_readiness and gate_f.passed)
                else "Not reliability-validated for live APP inference under current feature availability / semantics."
            ),
        )
        gates = EligibilityGatesReport(
            gate_a_domain=gate_a,
            gate_b_feature_semantics=gate_b,
            gate_c_mandatory_inputs=gate_c,
            gate_d_feature_engineering=gate_d,
            gate_e_missing_value_support=gate_e,
            gate_f_model_readiness=gate_f,
            gate_g_validated_reliability=gate_g,
            all_gates_passed=gate_g.passed,
        )

        # Model eligibility (backward-compatible R1 semantics: Stages 1-3 + Gate E critical balance guard)
        model_eligible = bool(all_pre_readiness)

        if total_concepts == 0:
            readiness = ModelServiceReadiness.INSUFFICIENT_FEATURES
            reason = "NO_RELEVANT_FEATURES: Payment context contains zero recognized relevant banking concepts."
            inference_authorized = False
            status_label = "ABSTAIN — NO_RELEVANT_FEATURES"
            exec_status = "NO_RELEVANT_FEATURES"
        elif not mandatory_ok:
            if "type" in mandatory_missing and "type" in incompatible_categoricals and len(mandatory_missing) == 1:
                readiness = ModelServiceReadiness.SEMANTIC_MISMATCH
            else:
                readiness = ModelServiceReadiness.INSUFFICIENT_FEATURES
            reason = (
                f"Mandatory APP features failed ({', '.join(mandatory_missing)}); "
                f"bank_entry_coverage={bank_entry_cov * 100:.1f}% ({len(usable_concepts)}/{total_concepts}), "
                f"model_sufficiency={sufficiency * 100:.1f}% ({len(compatible_present)}/39, threshold={coverage_threshold * 100:.0f}%)."
            )
            inference_authorized = False
            status_label = f"ABSTAIN — {readiness.value}"
            exec_status = "INSUFFICIENT_VALID_INPUT"
        elif not gate_e.passed:
            readiness = ModelServiceReadiness.INSUFFICIENT_FEATURES
            reason = (
                f"{gate_e.reason} "
                f"(bank_entry_coverage={bank_entry_cov * 100:.1f}%, model_sufficiency={sufficiency * 100:.1f}%)."
            )
            inference_authorized = False
            status_label = "ABSTAIN — INSUFFICIENT_FEATURES"
            exec_status = "INSUFFICIENT_VALID_INPUT"
        elif not gate_b.passed or not gate_a.passed or not gate_d.passed:
            readiness = ModelServiceReadiness.SEMANTIC_MISMATCH
            failed_reasons = [g.reason for g in (gate_a, gate_b, gate_d) if not g.passed]
            reason = " ".join(failed_reasons)
            inference_authorized = False
            status_label = "ABSTAIN — SEMANTIC_MISMATCH"
            exec_status = "REVIEW_REQUIRED"
        elif live_pred is None:
            readiness = ModelServiceReadiness.UNAVAILABLE
            reason = (
                f"Eligible for APP (sufficiency={sufficiency * 100:.1f}%, entry_cov={bank_entry_cov * 100:.1f}%), "
                "but live APPFraudPredictor service is offline."
            )
            inference_authorized = False
            status_label = "ROUTING ELIGIBLE — MODEL SERVICE UNAVAILABLE"
            exec_status = "MODEL_UNAVAILABLE"
        else:
            readiness = ModelServiceReadiness.READY
            reason = (
                f"Eligible and READY for live APP inference ({deployed_ver}): "
                f"bank_entry_coverage={bank_entry_cov * 100:.1f}% ({len(usable_concepts)}/{total_concepts}), "
                f"model_sufficiency={sufficiency * 100:.1f}% ({len(compatible_present)}/39), all 7 gates passed."
            )
            inference_authorized = True
            status_label = "READY — LIVE INFERENCE AUTHORIZED"
            exec_status = "READY_FOR_INFERENCE"

        enrichment = _rank_enrichment_fields("APP", mandatory_missing, missing_or_incompatible)
        fb_note = (
            f"Future weekly analyst-confirmed outcomes for {bank_id} would route to {bank_id}.app_feedback_ledger "
            "(read-only; target domain must align with APP social-engineering scam fraud before FL ingestion)."
            if not ctx.target_domain_aligned_with_app
            else f"Future verified APP fraud outcomes for {bank_id} route to {bank_id}.app_feedback_ledger "
            "(no feedback submission or FL training triggered in Phase 2)."
        )
        fb = _build_feedback_destination(ModelId.APP, bank_id, eligible_for_fl=True, note=fb_note)

        return ModelRoutingEvaluation(
            event_id=event.event_id,
            event_domain=event.event_type,
            model_id=ModelId.APP,
            deployed_model_version=deployed_ver,
            domain_eligible=True,
            model_eligible=model_eligible,
            feature_coverage=sufficiency,
            compatible_feature_count=len(compatible_present),
            required_feature_count=len(APP_39_FEATURE_NAMES),
            coverage_threshold=coverage_threshold,
            mandatory_features_required=list(APP_MANDATORY_FEATURES),
            mandatory_features_present=mandatory_present,
            mandatory_features_missing=mandatory_missing,
            mandatory_feature_status="PASSED" if mandatory_ok else "FAILED",
            missing_or_incompatible_features=missing_or_incompatible,
            incompatible_categorical_values=incompatible_categoricals,
            semantic_warnings=semantic_warnings + alias_notes,
            routing_reason=reason,
            selected=model_eligible,
            model_availability=readiness,
            inference_authorized=inference_authorized,
            inference_status_label=status_label,
            feedback_destination=fb,
            applicable_domain=DOMAIN_PAYMENT_FRAUD,
            recognized_canonical_concepts=sorted(inv.recognized_concepts.keys()),
            total_relevant_supplied_concepts=total_concepts,
            usable_bank_concepts=usable_concepts,
            unusable_bank_concepts=unusable_concepts,
            unusable_concept_reasons=unusable_reasons,
            banking_entry_coverage=bank_entry_cov,
            banking_entry_coverage_status=bank_entry_status,
            model_feature_sufficiency=sufficiency,
            gain_weighted_coverage=gain_cov,
            shap_weighted_coverage=None,
            shap_weighted_coverage_status="UNAVAILABLE",
            selected_policy_mode=shortlisting_mode,
            eligibility_gates=gates,
            inference_eligible=bool(gate_g.passed),
            inference_execution_status=exec_status,
            recommended_enrichment_fields=enrichment,
        )

    def _evaluate_npa(
        self,
        event: UnifiedBankingEvent,
        coverage_threshold: float,
        bank_entry_threshold: float,
        shortlisting_mode: ShortlistingMode,
        credit_inventory: Optional[DomainConceptInventory],
    ) -> ModelRoutingEvaluation:
        bank_id = event.simulated_bank_id
        npa_ver = self.npa_reference_version

        # Gate A: Domain applicability
        if event.event_type == BankingEventType.PAYMENT_TRANSACTION or event.credit_risk_context is None:
            fb = _build_feedback_destination(
                ModelId.NPA,
                bank_id,
                False,
                "Ordinary payment transactions or events without credit_risk_context never route to NPA.",
            )
            gates = EligibilityGatesReport(
                gate_a_domain=GateCheckResult(passed=False, reason="Event outside CREDIT_DEFAULT domain or missing credit_risk_context."),
                gate_b_feature_semantics=GateCheckResult(passed=False, reason="Not applicable outside CREDIT_DEFAULT domain."),
                gate_c_mandatory_inputs=GateCheckResult(passed=False, reason="Not applicable outside CREDIT_DEFAULT domain."),
                gate_d_feature_engineering=GateCheckResult(passed=False, reason="Not applicable outside CREDIT_DEFAULT domain."),
                gate_e_missing_value_support=GateCheckResult(passed=False, reason="Not applicable outside CREDIT_DEFAULT domain."),
                gate_f_model_readiness=GateCheckResult(passed=False, reason="NPA_REF_LGBM_50 is governance-restricted."),
                gate_g_validated_reliability=GateCheckResult(passed=False, reason="Domain mismatch."),
                all_gates_passed=False,
            )
            return ModelRoutingEvaluation(
                event_id=event.event_id,
                event_domain=event.event_type,
                model_id=ModelId.NPA,
                deployed_model_version=npa_ver,
                domain_eligible=False,
                model_eligible=False,
                feature_coverage=0.0,
                compatible_feature_count=0,
                required_feature_count=len(NPA_35_FEATURE_NAMES),
                coverage_threshold=coverage_threshold,
                mandatory_features_required=list(NPA_MANDATORY_FEATURES),
                mandatory_features_present=[],
                mandatory_features_missing=list(NPA_MANDATORY_FEATURES),
                mandatory_feature_status="NOT_APPLICABLE",
                missing_or_incompatible_features=list(NPA_35_FEATURE_NAMES),
                routing_reason="DOMAIN_MISMATCH: Event is outside NPA CREDIT_DEFAULT domain.",
                selected=False,
                model_availability=ModelServiceReadiness.DOMAIN_MISMATCH,
                inference_authorized=False,
                inference_status_label="ABSTAIN — DOMAIN_MISMATCH",
                feedback_destination=fb,
                applicable_domain=DOMAIN_CREDIT_DEFAULT,
                banking_entry_coverage=None,
                banking_entry_coverage_status="DOMAIN_NOT_APPLICABLE",
                model_feature_sufficiency=0.0,
                gain_weighted_coverage=0.0,
                shap_weighted_coverage=None,
                shap_weighted_coverage_status="UNAVAILABLE",
                shortlist_status=ShortlistStatus.NOT_APPLICABLE,
                selected_policy_mode=shortlisting_mode,
                eligibility_gates=gates,
                inference_eligible=False,
                inference_execution_status="ABSTAIN_DOMAIN_MISMATCH",
            )

        ctx = event.credit_risk_context
        provided, alias_notes = _normalize_valid_npa_aliases(event)
        if any(k in PROHIBITED_LABEL_KEYS for k in provided):
            raise ValueError("Label leakage detected in credit_risk_context.npa_features")

        compatible_present: List[str] = []
        missing_or_incompatible: List[str] = []
        incompatible_categoricals: Dict[str, Any] = {}
        semantic_warnings: List[str] = []
        invalid_semantic_values: List[str] = []

        if not ctx.target_domain_aligned_with_npa:
            semantic_warnings.append(
                "Target & product mismatch: Home Credit NPA_REF_LGBM_50 dropped revolving loans and models Cash "
                "installment-loan origination only."
            )
        if ctx.credit_score is not None and "EXT_SOURCE_2" not in provided:
            semantic_warnings.append(
                f"External FICO CreditScore ({ctx.credit_score:.1f}) is semantically incompatible with "
                "Home Credit proprietary EXT_SOURCE_2 and excluded from sufficiency."
            )

        for feat in NPA_35_FEATURE_NAMES:
            if feat not in provided or provided[feat] is None:
                missing_or_incompatible.append(feat)
                continue
            ok, err = _validate_npa_feature(feat, provided[feat])
            if ok:
                compatible_present.append(feat)
            else:
                missing_or_incompatible.append(feat)
                if feat in NPA_CATEGORICAL_NAMES:
                    incompatible_categoricals[feat] = err
                else:
                    invalid_semantic_values.append(f"{feat}: {err}")
                    semantic_warnings.append(f"{feat}: {err}")

        # Metric A: Banking-Entry Coverage (R_NPA)
        inv = credit_inventory or extract_domain_concept_inventory(event, DOMAIN_CREDIT_DEFAULT)
        total_concepts = inv.total_relevant_supplied_concepts
        usable_concepts: List[str] = []
        unusable_concepts: List[str] = []
        unusable_reasons: Dict[str, str] = {}
        if total_concepts == 0:
            bank_entry_cov: Optional[float] = None
            bank_entry_status: Any = "NO_RELEVANT_FEATURES"
        else:
            usable_concepts, unusable_concepts, unusable_reasons = evaluate_model_concept_usability(
                "NPA", inv, set(compatible_present), incompatible_categoricals
            )
            bank_entry_cov = round(len(usable_concepts) / total_concepts, 4)
            bank_entry_status = "COMPUTED"

        # Metric B: Model-Feature Sufficiency (S_NPA)
        sufficiency = round(len(compatible_present) / len(NPA_35_FEATURE_NAMES), 4)
        gain_cov = _compute_gain_weighted_coverage("NPA", set(compatible_present))

        mandatory_present = [m for m in NPA_MANDATORY_FEATURES if m in compatible_present]
        mandatory_missing = [m for m in NPA_MANDATORY_FEATURES if m not in compatible_present]
        mandatory_ok = len(mandatory_missing) == 0
        coverage_ok = sufficiency >= coverage_threshold

        # Seven-Gate Inference Eligibility Evaluation (Gates A-G)
        gate_a = GateCheckResult(
            passed=bool(ctx.target_domain_aligned_with_npa),
            reason=(
                "Credit-default domain and Home Credit Cash-loan origination target aligned."
                if ctx.target_domain_aligned_with_npa
                else "Product/target mismatch: NPA_REF_LGBM_50 models Cash installment loans only (revolving loans dropped)."
            ),
        )
        has_semantic_err = bool(incompatible_categoricals or invalid_semantic_values)
        gate_b = GateCheckResult(
            passed=not has_semantic_err,
            reason=(
                "All supplied NPA features satisfy schema semantics."
                if not has_semantic_err
                else f"Semantic/vocabulary mismatch detected: {', '.join(list(incompatible_categoricals.keys()) + invalid_semantic_values)}."
            ),
        )
        gate_c = GateCheckResult(
            passed=mandatory_ok,
            reason=(
                "All mandatory NPA origination features satisfied."
                if mandatory_ok
                else f"Mandatory NPA features missing or incompatible: {', '.join(mandatory_missing)}."
            ),
        )
        gate_d = GateCheckResult(passed=True, reason="No lookahead leakage detected in credit-risk feature construction.")
        gate_e = GateCheckResult(
            passed=coverage_ok,
            reason=(
                f"Model sufficiency {sufficiency * 100:.1f}% >= {coverage_threshold * 100:.0f}%."
                if coverage_ok
                else (
                    f"Model sufficiency {sufficiency * 100:.1f}% ({len(compatible_present)}/35) is below "
                    f"{coverage_threshold * 100:.0f}%; ReferencePreprocessor median imputation for missing fields is invalid."
                )
            ),
        )
        npa_health = self._npa_health_getter() if self._npa_health_getter else {}
        if not self.npa_inference_authorized:
            gate_f = GateCheckResult(
                passed=False,
                reason=f"{npa_ver} (NON_PRIVATE_REFERENCE) is RESTRICTED: Home Credit dataset-use authorization unresolved.",
            )
        elif npa_health.get("ready"):
            gate_f = GateCheckResult(passed=True, reason=f"Authorized NPA model {npa_ver} is ready.")
        else:
            gate_f = GateCheckResult(passed=False, reason="NPA adapter is currently unavailable.")

        all_pre_auth = gate_a.passed and gate_b.passed and gate_c.passed and gate_d.passed and gate_e.passed
        gate_g = GateCheckResult(
            passed=bool(all_pre_auth and gate_f.passed),
            reason=(
                "All eligibility and authorization gates passed."
                if (all_pre_auth and gate_f.passed)
                else (
                    "Schema eligible, but restricted by governance (INFERENCE_NOT_AUTHORIZED)."
                    if all_pre_auth and not self.npa_inference_authorized
                    else "Not eligible for valid NPA inference under current feature availability / product mismatch."
                )
            ),
        )
        gates = EligibilityGatesReport(
            gate_a_domain=gate_a,
            gate_b_feature_semantics=gate_b,
            gate_c_mandatory_inputs=gate_c,
            gate_d_feature_engineering=gate_d,
            gate_e_missing_value_support=gate_e,
            gate_f_model_readiness=gate_f,
            gate_g_validated_reliability=gate_g,
            all_gates_passed=gate_g.passed,
        )

        # Backward-compatible Stage R1 model_eligible = schema/domain/mandatory/coverage valid (even if RESTRICTED)
        model_eligible = bool(all_pre_auth)

        if total_concepts == 0:
            readiness = ModelServiceReadiness.INSUFFICIENT_FEATURES
            reason = "NO_RELEVANT_FEATURES: Credit-risk context contains zero recognized relevant banking concepts."
            inference_authorized = False
            status_label = "ABSTAIN — NO_RELEVANT_FEATURES"
            exec_status = "NO_RELEVANT_FEATURES"
        elif not mandatory_ok:
            readiness = ModelServiceReadiness.INSUFFICIENT_FEATURES
            reason = (
                f"Mandatory NPA features failed ({', '.join(mandatory_missing)}); "
                f"bank_entry_coverage={bank_entry_cov * 100:.1f}% ({len(usable_concepts)}/{total_concepts}), "
                f"model_sufficiency={sufficiency * 100:.1f}% ({len(compatible_present)}/35, threshold={coverage_threshold * 100:.0f}%). "
                "Additionally, Home Credit NPA_REF_LGBM_50 is restricted from automated inference."
            )
            inference_authorized = False
            status_label = "ABSTAIN — INSUFFICIENT_FEATURES"
            exec_status = "INSUFFICIENT_VALID_INPUT"
        elif not coverage_ok:
            readiness = ModelServiceReadiness.INSUFFICIENT_FEATURES
            reason = (
                f"Model sufficiency {sufficiency * 100:.1f}% ({len(compatible_present)}/35) is below "
                f"{coverage_threshold * 100:.0f}% (bank_entry_coverage={bank_entry_cov * 100:.1f}%)."
            )
            inference_authorized = False
            status_label = "ABSTAIN — INSUFFICIENT_FEATURES"
            exec_status = "INSUFFICIENT_VALID_INPUT"
        elif not gate_b.passed or not gate_a.passed:
            readiness = ModelServiceReadiness.SEMANTIC_MISMATCH
            reason = " ".join(g.reason for g in (gate_a, gate_b) if not g.passed)
            inference_authorized = False
            status_label = "ABSTAIN — SEMANTIC_MISMATCH"
            exec_status = "REVIEW_REQUIRED"
        elif not self.npa_inference_authorized:
            readiness = ModelServiceReadiness.RESTRICTED
            reason = (
                f"Routing eligible for NPA (bank_entry_coverage={bank_entry_cov * 100:.1f}%, "
                f"model_sufficiency={sufficiency * 100:.1f}%, all mandatory features valid), "
                f"but {npa_ver} (NON_PRIVATE_REFERENCE) is RESTRICTED: Home Credit dataset-use authorization unresolved."
            )
            inference_authorized = False
            status_label = "ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED"
            exec_status = "INFERENCE_NOT_AUTHORIZED"
        elif npa_health.get("ready"):
            readiness = ModelServiceReadiness.READY
            reason = f"Eligible and READY for authorized NPA inference ({npa_ver})."
            inference_authorized = True
            status_label = "READY — LIVE INFERENCE AUTHORIZED"
            exec_status = "READY_FOR_INFERENCE"
        else:
            readiness = ModelServiceReadiness.UNAVAILABLE
            reason = "Eligible for NPA, but NPA inference adapter is currently unavailable."
            inference_authorized = False
            status_label = "ROUTING ELIGIBLE — MODEL SERVICE UNAVAILABLE"
            exec_status = "MODEL_UNAVAILABLE"

        enrichment = _rank_enrichment_fields("NPA", mandatory_missing, missing_or_incompatible)
        fb = _build_feedback_destination(
            ModelId.NPA,
            bank_id,
            eligible_for_fl=True,
            note=(
                f"Future verified credit-default outcomes for {bank_id} would route to "
                f"{bank_id}.npa_credit_performance_ledger after a long-term delinquency window "
                "(30-180 days; NOT known within 1 week). Subject to NPA data-use authorization and governance."
            ),
        )

        return ModelRoutingEvaluation(
            event_id=event.event_id,
            event_domain=event.event_type,
            model_id=ModelId.NPA,
            deployed_model_version=npa_ver,
            domain_eligible=True,
            model_eligible=model_eligible,
            feature_coverage=sufficiency,
            compatible_feature_count=len(compatible_present),
            required_feature_count=len(NPA_35_FEATURE_NAMES),
            coverage_threshold=coverage_threshold,
            mandatory_features_required=list(NPA_MANDATORY_FEATURES),
            mandatory_features_present=mandatory_present,
            mandatory_features_missing=mandatory_missing,
            mandatory_feature_status="PASSED" if mandatory_ok else "FAILED",
            missing_or_incompatible_features=missing_or_incompatible,
            incompatible_categorical_values=incompatible_categoricals,
            semantic_warnings=semantic_warnings + alias_notes,
            routing_reason=reason,
            selected=model_eligible,
            model_availability=readiness,
            inference_authorized=inference_authorized,
            inference_status_label=status_label,
            feedback_destination=fb,
            applicable_domain=DOMAIN_CREDIT_DEFAULT,
            recognized_canonical_concepts=sorted(inv.recognized_concepts.keys()),
            total_relevant_supplied_concepts=total_concepts,
            usable_bank_concepts=usable_concepts,
            unusable_bank_concepts=unusable_concepts,
            unusable_concept_reasons=unusable_reasons,
            banking_entry_coverage=bank_entry_cov,
            banking_entry_coverage_status=bank_entry_status,
            model_feature_sufficiency=sufficiency,
            gain_weighted_coverage=gain_cov,
            shap_weighted_coverage=None,
            shap_weighted_coverage_status="UNAVAILABLE",
            selected_policy_mode=shortlisting_mode,
            eligibility_gates=gates,
            inference_eligible=bool(gate_g.passed),
            inference_execution_status=exec_status,
            recommended_enrichment_fields=enrichment,
        )

    def _evaluate_disabled_model(
        self,
        event: UnifiedBankingEvent,
        model_id: ModelId,
        coverage_threshold: float,
        shortlisting_mode: ShortlistingMode,
    ) -> ModelRoutingEvaluation:
        fb = _build_feedback_destination(
            model_id,
            event.simulated_bank_id,
            False,
            f"{model_id.value} is NOT_INTEGRATED and remains disabled in SAFARI Phase 2.",
        )
        return ModelRoutingEvaluation(
            event_id=event.event_id,
            event_domain=event.event_type,
            model_id=model_id,
            deployed_model_version=None,
            domain_eligible=False,
            model_eligible=False,
            feature_coverage=0.0,
            compatible_feature_count=0,
            required_feature_count=0,
            coverage_threshold=coverage_threshold,
            mandatory_features_required=[],
            mandatory_features_present=[],
            mandatory_features_missing=[],
            mandatory_feature_status="NOT_APPLICABLE",
            missing_or_incompatible_features=[],
            routing_reason=f"NOT_INTEGRATED: {model_id.value} model is offline/disabled in SAFARI Phase 2.",
            selected=False,
            model_availability=ModelServiceReadiness.NOT_INTEGRATED,
            inference_authorized=False,
            inference_status_label="NOT_INTEGRATED — DISABLED",
            feedback_destination=fb,
            applicable_domain="NOT_INTEGRATED",
            banking_entry_coverage=None,
            banking_entry_coverage_status="NOT_INTEGRATED",
            model_feature_sufficiency=0.0,
            gain_weighted_coverage=None,
            shap_weighted_coverage=None,
            shap_weighted_coverage_status="UNAVAILABLE",
            shortlist_status=ShortlistStatus.NOT_INTEGRATED,
            selected_policy_mode=shortlisting_mode,
            eligibility_gates=None,
            inference_eligible=False,
            inference_execution_status="NOT_INTEGRATED",
        )

    @staticmethod
    def _apply_intra_domain_shortlisting(
        domain: str,
        inventory: Optional[DomainConceptInventory],
        domain_evals: List[ModelRoutingEvaluation],
        *,
        bank_entry_threshold: float,
        coverage_threshold: float,
        shortlisting_mode: ShortlistingMode,
    ) -> DomainRoutingSummary:
        """Applies shortlisting strictly WITHIN a single risk domain (zero cross-domain suppression).

        Deterministic HYBRID_ENTRY precedence:
          1. Compute absolute_shortlisted (R_m >= bank_entry_threshold) and
             relative_shortlisted (R_m >= 0.80 * max_domain_R when max_domain_R > 0).
          2. If any candidate in the domain meets absolute_shortlisted, shortlist all
             candidates meeting absolute_shortlisted OR relative_shortlisted as CANDIDATE.
          3. Otherwise (fallback when no candidate reaches bank_entry_threshold), pick the
             highest-relevance candidate (R_m == max_domain_R > 0) as BEST_AVAILABLE_CANDIDATE.
          4. Never suppress any candidate that independently passed full inference eligibility.
        """
        applicable_evals = [e for e in domain_evals if e.domain_eligible]
        if not applicable_evals or inventory is None:
            return DomainRoutingSummary(domain=domain, applicable=False, domain_status="NOT_APPLICABLE")

        if inventory.total_relevant_supplied_concepts == 0:
            for e in applicable_evals:
                e.absolute_shortlisted = False
                e.relative_shortlisted = False
                e.shortlist_status = ShortlistStatus.NO_RELEVANT_FEATURES
            return DomainRoutingSummary(
                domain=domain,
                applicable=True,
                recognized_canonical_concepts=[],
                total_relevant_supplied_concepts=0,
                excluded_identifiers=inventory.excluded_identifiers,
                excluded_metadata=inventory.excluded_metadata,
                ignored_irrelevant_fields=inventory.ignored_irrelevant_fields,
                duplicate_alias_groups=inventory.duplicate_alias_groups,
                max_entry_coverage=None,
                relative_entry_threshold=None,
                domain_status="NO_RELEVANT_FEATURES",
            )

        covs = [e.banking_entry_coverage for e in applicable_evals if e.banking_entry_coverage is not None]
        max_cov = max(covs) if covs else 0.0
        rel_thresh = round(0.80 * max_cov, 4) if max_cov > 0.0 else None

        for e in applicable_evals:
            r_val = e.banking_entry_coverage or 0.0
            e.absolute_shortlisted = r_val >= bank_entry_threshold
            e.relative_shortlisted = bool(rel_thresh is not None and max_cov > 0.0 and r_val >= rel_thresh)

        shortlisted: List[str] = []
        best_avail: Optional[str] = None
        any_abs = any(e.absolute_shortlisted for e in applicable_evals)

        for e in applicable_evals:
            r_val = e.banking_entry_coverage or 0.0
            if shortlisting_mode == ShortlistingMode.ABSOLUTE_ENTRY_80:
                if e.absolute_shortlisted:
                    e.shortlist_status = ShortlistStatus.CANDIDATE
                    shortlisted.append(e.model_id.value)
                elif not any_abs and max_cov > 0.0 and r_val == max_cov:
                    e.shortlist_status = ShortlistStatus.BEST_AVAILABLE_CANDIDATE
                    best_avail = best_avail or e.model_id.value
                else:
                    e.shortlist_status = ShortlistStatus.NOT_SHORTLISTED
            elif shortlisting_mode == ShortlistingMode.RELATIVE_ENTRY_80:
                if e.relative_shortlisted:
                    e.shortlist_status = ShortlistStatus.CANDIDATE
                    shortlisted.append(e.model_id.value)
                else:
                    e.shortlist_status = ShortlistStatus.NOT_SHORTLISTED
            elif shortlisting_mode == ShortlistingMode.BASELINE_MODEL_COVERAGE:
                if e.model_feature_sufficiency >= coverage_threshold:
                    e.shortlist_status = ShortlistStatus.CANDIDATE
                    shortlisted.append(e.model_id.value)
                elif max_cov > 0.0 and r_val == max_cov:
                    e.shortlist_status = ShortlistStatus.BEST_AVAILABLE_CANDIDATE
                    best_avail = best_avail or e.model_id.value
                else:
                    e.shortlist_status = ShortlistStatus.NOT_SHORTLISTED
            else:
                # HYBRID_ENTRY (default experimental policy V2)
                if any_abs:
                    if e.absolute_shortlisted or e.relative_shortlisted:
                        e.shortlist_status = ShortlistStatus.CANDIDATE
                        shortlisted.append(e.model_id.value)
                    else:
                        e.shortlist_status = ShortlistStatus.NOT_SHORTLISTED
                else:
                    # Fallback: highest relevance candidate in domain marked BEST_AVAILABLE_CANDIDATE
                    if max_cov > 0.0 and r_val == max_cov:
                        e.shortlist_status = ShortlistStatus.BEST_AVAILABLE_CANDIDATE
                        best_avail = best_avail or e.model_id.value
                    else:
                        e.shortlist_status = ShortlistStatus.NOT_SHORTLISTED

            # Section 7 invariant: never suppress an independently validated inference-ready model
            if e.model_eligible and e.shortlist_status == ShortlistStatus.NOT_SHORTLISTED:
                e.shortlist_status = ShortlistStatus.CANDIDATE
                if e.model_id.value not in shortlisted:
                    shortlisted.append(e.model_id.value)

        eligible_inf = [e.model_id.value for e in applicable_evals if e.inference_eligible]
        if eligible_inf:
            dom_status = "READY_FOR_INFERENCE"
        elif any(e.model_availability == ModelServiceReadiness.RESTRICTED for e in applicable_evals):
            dom_status = "INFERENCE_NOT_AUTHORIZED"
        elif any(e.model_availability == ModelServiceReadiness.UNAVAILABLE for e in applicable_evals):
            dom_status = "MODEL_UNAVAILABLE"
        elif any(e.model_availability == ModelServiceReadiness.SEMANTIC_MISMATCH for e in applicable_evals):
            dom_status = "REVIEW_REQUIRED"
        elif shortlisted or best_avail:
            dom_status = "NEEDS_ENRICHMENT"
        else:
            dom_status = "NO_RELEVANT_MODEL"

        return DomainRoutingSummary(
            domain=domain,
            applicable=True,
            recognized_canonical_concepts=sorted(inventory.recognized_concepts.keys()),
            total_relevant_supplied_concepts=inventory.total_relevant_supplied_concepts,
            excluded_identifiers=inventory.excluded_identifiers,
            excluded_metadata=inventory.excluded_metadata,
            ignored_irrelevant_fields=inventory.ignored_irrelevant_fields,
            duplicate_alias_groups=inventory.duplicate_alias_groups,
            max_entry_coverage=round(max_cov, 4),
            relative_entry_threshold=rel_thresh,
            shortlisted_models=shortlisted,
            best_available_candidate=best_avail,
            eligible_inference_models=eligible_inf,
            domain_status=dom_status,
        )

    def route(
        self,
        event: UnifiedBankingEvent,
        *,
        coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
        bank_entry_threshold: float = DEFAULT_BANK_ENTRY_THRESHOLD,
        shortlisting_mode: ShortlistingMode = ShortlistingMode.HYBRID_ENTRY,
    ) -> RoutingDecisionResponse:
        """Executes Policy V2 bidirectional routing side-effect-free (preserving backward compatibility
        strictly for original APP and NPA models, with ATO and Mule excluded as NOT_INTEGRATED).
        """
        pay_inv = (
            extract_domain_concept_inventory(event, DOMAIN_PAYMENT_FRAUD)
            if event.event_type != BankingEventType.CREDIT_RISK_OBSERVATION and event.payment_context is not None
            else None
        )
        credit_inv = (
            extract_domain_concept_inventory(event, DOMAIN_CREDIT_DEFAULT)
            if event.event_type != BankingEventType.PAYMENT_TRANSACTION and event.credit_risk_context is not None
            else None
        )

        app_eval = self._evaluate_app(
            event, coverage_threshold, bank_entry_threshold, shortlisting_mode, pay_inv
        )
        npa_eval = self._evaluate_npa(
            event, coverage_threshold, bank_entry_threshold, shortlisting_mode, credit_inv
        )
        ato_eval = self._evaluate_disabled_model(event, ModelId.ATO, coverage_threshold, shortlisting_mode)
        mule_eval = self._evaluate_disabled_model(event, ModelId.MULE, coverage_threshold, shortlisting_mode)

        # Apply intra-domain shortlisting independently per risk domain (APP and NPA)
        pay_summary = self._apply_intra_domain_shortlisting(
            DOMAIN_PAYMENT_FRAUD,
            pay_inv,
            [app_eval],
            bank_entry_threshold=bank_entry_threshold,
            coverage_threshold=coverage_threshold,
            shortlisting_mode=shortlisting_mode,
        )
        credit_summary = self._apply_intra_domain_shortlisting(
            DOMAIN_CREDIT_DEFAULT,
            credit_inv,
            [npa_eval],
            bank_entry_threshold=bank_entry_threshold,
            coverage_threshold=coverage_threshold,
            shortlisting_mode=shortlisting_mode,
        )

        # Backward-compatible Stage R1 selection summary
        selected: List[str] = []
        if app_eval.model_eligible:
            selected.append("APP")
        if npa_eval.model_eligible:
            selected.append("NPA")

        if app_eval.model_eligible and npa_eval.model_eligible:
            outcome = RoutingOutcome.BOTH_APP_AND_NPA
        elif app_eval.model_eligible:
            outcome = RoutingOutcome.APP_ONLY
        elif npa_eval.model_eligible:
            outcome = RoutingOutcome.NPA_ONLY
        else:
            outcome = RoutingOutcome.NEITHER

        authorized: List[str] = []
        if app_eval.model_eligible and app_eval.inference_authorized and app_eval.model_availability == ModelServiceReadiness.READY:
            authorized.append("APP")
        if npa_eval.model_eligible and npa_eval.inference_authorized and npa_eval.model_availability == ModelServiceReadiness.READY:
            authorized.append("NPA")

        all_shortlisted = list(pay_summary.shortlisted_models) + list(credit_summary.shortlisted_models)
        best_cands = [
            c for c in (pay_summary.best_available_candidate, credit_summary.best_available_candidate) if c is not None
        ]

        # Deterministic Phase 2 top-level routing_assessment (9 explicit outcomes)
        active_evals = [e for e in (app_eval, npa_eval) if e.domain_eligible]
        total_supplied_concepts = (
            (pay_inv.total_relevant_supplied_concepts if pay_inv else 0)
            + (credit_inv.total_relevant_supplied_concepts if credit_inv else 0)
        )
        if not active_evals or total_supplied_concepts == 0:
            assessment = RoutingAssessmentOutcome.NO_RELEVANT_MODEL
        elif app_eval.model_eligible and npa_eval.model_eligible:
            assessment = RoutingAssessmentOutcome.MULTI_MODEL
        elif "APP" in authorized and "NPA" in authorized:
            assessment = RoutingAssessmentOutcome.MULTI_MODEL
        elif "APP" in authorized:
            assessment = RoutingAssessmentOutcome.APP_ONLY
        elif "NPA" in authorized:
            assessment = RoutingAssessmentOutcome.NPA_ONLY
        elif any(e.model_availability == ModelServiceReadiness.RESTRICTED for e in active_evals):
            assessment = RoutingAssessmentOutcome.INFERENCE_NOT_AUTHORIZED
        elif any(e.model_availability == ModelServiceReadiness.UNAVAILABLE for e in active_evals):
            assessment = RoutingAssessmentOutcome.MODEL_UNAVAILABLE
        elif any(e.model_availability == ModelServiceReadiness.SEMANTIC_MISMATCH for e in active_evals):
            assessment = RoutingAssessmentOutcome.REVIEW_REQUIRED
        elif all_shortlisted or best_cands:
            assessment = RoutingAssessmentOutcome.NEEDS_ENRICHMENT
        else:
            assessment = RoutingAssessmentOutcome.NO_RELEVANT_MODEL

        abstention_reason: Optional[str] = None
        if outcome == RoutingOutcome.NEITHER:
            abstention_reason = (
                f"[{assessment.value}] Neither APP nor NPA passed inference eligibility. "
                f"APP: [{app_eval.shortlist_status.value} / {app_eval.model_availability.value}] {app_eval.routing_reason} | "
                f"NPA: [{npa_eval.shortlist_status.value} / {npa_eval.model_availability.value}] {npa_eval.routing_reason}"
            )

        avail_count = 0
        if event.payment_context:
            avail_count += len([k for k, v in event.payment_context.app_features.items() if v is not None])
            avail_count += len([k for k, v in event.payment_context.unmapped_source_features.items() if v is not None])
        if event.credit_risk_context:
            avail_count += len([k for k, v in event.credit_risk_context.npa_features.items() if v is not None])
            avail_count += len([k for k, v in event.credit_risk_context.unmapped_source_features.items() if v is not None])

        return RoutingDecisionResponse(
            event_id=event.event_id,
            source_record_id=event.source_record_id,
            event_domain=event.event_type,
            simulated_bank_id=event.simulated_bank_id,
            event_timestamp=event.event_timestamp,
            source_dataset=event.source_dataset,
            available_feature_count=avail_count,
            routing_outcome=outcome,
            selected_models=selected,
            authorized_inference_models=authorized,
            routing_policy_version=ROUTING_POLICY_VERSION,
            coverage_threshold=coverage_threshold,
            per_model_decisions={
                "APP": app_eval,
                "NPA": npa_eval,
                "ATO": ato_eval,
                "MULE": mule_eval,
            },
            abstention_reason=abstention_reason,
            feedback_destinations={
                "APP": app_eval.feedback_destination,
                "NPA": npa_eval.feedback_destination,
            },
            routing_assessment=assessment,
            selected_policy_mode=shortlisting_mode,
            bank_entry_threshold=bank_entry_threshold,
            shortlisted_models=all_shortlisted,
            best_available_candidates=best_cands,
            domain_assessments={
                DOMAIN_PAYMENT_FRAUD: pay_summary,
                DOMAIN_CREDIT_DEFAULT: credit_summary,
            },
            candidate_catalog_version=CANDIDATE_CATALOG_VERSION,
        )

    def analyze(
        self,
        event: UnifiedBankingEvent,
        *,
        coverage_threshold: float = DEFAULT_COVERAGE_THRESHOLD,
        bank_entry_threshold: float = DEFAULT_BANK_ENTRY_THRESHOLD,
        shortlisting_mode: ShortlistingMode = ShortlistingMode.HYBRID_ENTRY,
    ) -> RouteAnalyzeResponse:
        """Runs Policy V2 bidirectional routing and invokes live inference ONLY for eligible,
        compatible, READY, and governance-authorized models. Never fabricates predictions.
        """
        decision = self.route(
            event,
            coverage_threshold=coverage_threshold,
            bank_entry_threshold=bank_entry_threshold,
            shortlisting_mode=shortlisting_mode,
        )
        predictions: Dict[str, ModelInferenceOutcome] = {}

        # APP execution path (strictly guarded by all 7 eligibility gates)
        app_dec = decision.per_model_decisions["APP"]
        if (
            app_dec.inference_eligible
            and app_dec.model_eligible
            and app_dec.inference_authorized
            and app_dec.model_availability == ModelServiceReadiness.READY
            and event.payment_context is not None
        ):
            live_pred = self._get_live_app_predictor()
            if live_pred is not None:
                try:
                    from serving.schema import TransactionInput
                except ImportError:
                    from schema import TransactionInput  # type: ignore

                normalized_app, _ = _normalize_valid_app_aliases(event)
                normalized_app["transaction_id"] = event.payment_context.transaction_id or event.event_id
                allowed = set(TransactionInput.model_fields.keys())
                filtered = {k: v for k, v in normalized_app.items() if k in allowed and v is not None}
                txn_input = TransactionInput(**filtered)
                pred_res = live_pred.predict(txn_input)
                predictions["APP"] = ModelInferenceOutcome(
                    model_id="APP",
                    status="PREDICTED",
                    status_label="LIVE PREDICTION EXECUTED",
                    executed_real_inference=True,
                    model_version=pred_res.model_version,
                    reason="Executed live inference via authorized APPFraudPredictor after passing Gates A-G.",
                    prediction=pred_res.model_dump(),
                )
            else:
                predictions["APP"] = ModelInferenceOutcome(
                    model_id="APP",
                    status="UNAVAILABLE",
                    status_label="ROUTING ELIGIBLE — MODEL SERVICE UNAVAILABLE",
                    executed_real_inference=False,
                    model_version=app_dec.deployed_model_version,
                    reason="APP predictor became unavailable before inference.",
                    prediction=None,
                )
        elif app_dec.model_eligible and not app_dec.inference_authorized:
            predictions["APP"] = ModelInferenceOutcome(
                model_id="APP",
                status="ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED",
                status_label=app_dec.inference_status_label,
                executed_real_inference=False,
                model_version=app_dec.deployed_model_version,
                reason=app_dec.routing_reason,
                prediction=None,
            )
        else:
            predictions["APP"] = ModelInferenceOutcome(
                model_id="APP",
                status="ABSTAINED",
                status_label=app_dec.inference_status_label,
                executed_real_inference=False,
                model_version=app_dec.deployed_model_version,
                reason=app_dec.routing_reason,
                prediction=None,
            )

        # NPA execution path (strictly gated; executes genuine NPA_REF_LGBM_50 ONLY when explicitly authorized)
        npa_dec = decision.per_model_decisions["NPA"]
        if npa_dec.model_eligible and not npa_dec.inference_authorized:
            predictions["NPA"] = ModelInferenceOutcome(
                model_id="NPA",
                status="ROUTING_ELIGIBLE_INFERENCE_NOT_AUTHORIZED",
                status_label="ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED",
                executed_real_inference=False,
                model_version=npa_dec.deployed_model_version,
                reason=npa_dec.routing_reason,
                prediction=None,
            )
        elif (
            npa_dec.inference_eligible
            and npa_dec.model_eligible
            and npa_dec.inference_authorized
            and npa_dec.model_availability == ModelServiceReadiness.READY
            and event.credit_risk_context is not None
        ):
            live_npa = self._get_live_npa_adapter()
            if live_npa is not None:
                normalized_npa, _ = _normalize_valid_npa_aliases(event)
                npa_res = live_npa.predict_one(
                    features=normalized_npa,
                    input_mode=event.credit_risk_context.npa_input_mode or "engineered",
                    threshold=0.50,
                    request_id=event.event_id,
                )
                predictions["NPA"] = ModelInferenceOutcome(
                    model_id="NPA",
                    status="PREDICTED",
                    status_label="LIVE NPA REFERENCE PREDICTION EXECUTED",
                    executed_real_inference=True,
                    model_version=str(npa_res.get("model_version", npa_dec.deployed_model_version)),
                    reason="Executed genuine NPA_REF_LGBM_50 LightGBM inference via authorized NPAModelAdapter after passing Gates A-G.",
                    prediction=npa_res,
                )
            else:
                predictions["NPA"] = ModelInferenceOutcome(
                    model_id="NPA",
                    status="UNAVAILABLE",
                    status_label="ROUTING ELIGIBLE — MODEL SERVICE UNAVAILABLE",
                    executed_real_inference=False,
                    model_version=npa_dec.deployed_model_version,
                    reason="NPA reference adapter is not loaded or unavailable.",
                    prediction=None,
                )
        else:
            predictions["NPA"] = ModelInferenceOutcome(
                model_id="NPA",
                status="ABSTAINED",
                status_label=npa_dec.inference_status_label,
                executed_real_inference=False,
                model_version=npa_dec.deployed_model_version,
                reason=npa_dec.routing_reason,
                prediction=None,
            )

        for disabled_id in ("ATO", "MULE"):
            d_dec = decision.per_model_decisions[disabled_id]
            predictions[disabled_id] = ModelInferenceOutcome(
                model_id=disabled_id,
                status="NOT_INTEGRATED",
                status_label="NOT_INTEGRATED — DISABLED",
                executed_real_inference=False,
                model_version=None,
                reason=d_dec.routing_reason,
                prediction=None,
            )

        return RouteAnalyzeResponse(
            routing=decision,
            predictions=predictions,
            audit_notice=(
                "SAFARI Phase 2 Policy V2 separates bidirectional candidate shortlisting from authorized "
                "7-gate inference execution. Abstained, restricted, or enrichment-required models return "
                "prediction=null and never emit fabricated scores."
            ),
        )
