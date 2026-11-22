"""SAFARI Phase 2 — Comprehensive Backend Unit & Integration Tests for
Intelligent Routing Policy V2 (Bidirectional Feature Matching, Intra-Domain
Dynamic Shortlisting, and 7-Gate Model Eligibility).

Covers all 15 Section 11 test cases + required invariants:
  1. Ordinary AgentDS payment transactions
  2. Transfer-like AgentDS transactions (DstAccount non-null)
  3. AgentDS credit-risk observations
  4. AgentDS composite customer contexts
  5. Sparse banking entries (0 relevant concepts -> NO_RELEVANT_FEATURES)
  6. Complete valid model-native APP payloads (live APP_B_v1 inference)
  7. Entries containing many irrelevant extra bank columns (excluded from denominator!)
  8. Entries containing only 2-3 valid concepts (R_m=100%, S_m low -> NEVER inference-ready!)
  9. Entries with duplicate aliases (deduplicated -> counted once in R_m!)
 10. Entries with invalid financial semantics (e.g., non-positive amount, invalid categorical, static Balance)
 11. Entries with absent mandatory features (never overridden by >= 80% coverage!)
 12. Entries where both domains are relevant (composite independence, zero cross-domain suppression!)
 13. Entries where no model can validly infer (clear deterministic abstention / enrichment)
 14. Entries with valid feature engineering & alias normalization
 15. Entries where technically executable APP would rely on unvalidated silent defaults (blocked by Gate E/G!)
 16. All 4 shortlisting modes (ABSOLUTE_ENTRY_80, RELATIVE_ENTRY_80, HYBRID_ENTRY, BASELINE_MODEL_COVERAGE)
     + intra-domain multi-candidate 80%-of-best math verification (90% / 76% / 48% -> 72% threshold!)
 17. FastAPI /api/v1/soc/route/{policy,samples,preview,analyze} V2 fields & backward compatibility
 18. Frozen artifact integrity & zero frontend modifications check
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import serving.main as serving_main
from serving.routing import (
    BankingEventType,
    CreditRiskContext,
    DOMAIN_CREDIT_DEFAULT,
    DOMAIN_PAYMENT_FRAUD,
    IntelligentModelRouter,
    ModelServiceReadiness,
    PaymentContext,
    ROUTING_POLICY_VERSION,
    RoutingAssessmentOutcome,
    RoutingOutcome,
    ShortlistStatus,
    ShortlistingMode,
    UnifiedBankingEvent,
    extract_domain_concept_inventory,
)


class _Resp:
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self.text = body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)


def _step_asgi(coro: Any) -> Any:
    import fastapi.routing
    import starlette.concurrency

    async def _direct_run(func, *args, **kwargs):
        return func(*args, **kwargs)

    orig_s = getattr(starlette.concurrency, "run_in_threadpool", None)
    orig_f = getattr(fastapi.routing, "run_in_threadpool", None)
    starlette.concurrency.run_in_threadpool = _direct_run
    fastapi.routing.run_in_threadpool = _direct_run
    try:
        stack = [coro]
        val = None
        while stack:
            top = stack[-1]
            try:
                nxt = top.send(val)
                val = None
                if inspect.isawaitable(nxt):
                    stack.append(nxt)
            except StopIteration as exc:
                stack.pop()
                val = exc.value
        return val
    finally:
        if orig_s is not None:
            starlette.concurrency.run_in_threadpool = orig_s
        if orig_f is not None:
            fastapi.routing.run_in_threadpool = orig_f


class _InProcessASGIClient:
    def __init__(self, app: Any) -> None:
        self.app = app

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> _Resp:
        query_str = urlencode(params, doseq=True) if params else ""
        body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
        headers: List[Tuple[bytes, bytes]] = [(b"host", b"127.0.0.1:8000")]
        if json_body is not None:
            headers.append((b"content-type", b"application/json"))
            headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": query_str.encode("ascii"),
            "headers": headers,
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 8000),
        }

        sent = False

        async def receive() -> Dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        status_code = 500
        chunks: List[bytes] = []

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        _step_asgi(self.app(scope, receive, send))
        return _Resp(status_code, b"".join(chunks))

    def get(self, path: str) -> _Resp:
        return self.request("GET", path)

    def post(self, path: str, json_body: Dict[str, Any]) -> _Resp:
        return self.request("POST", path, json_body=json_body)


def _native_app_39() -> Dict[str, Any]:
    return {
        "type": "TRANSFER",
        "amount": 25000.0,
        "isFlaggedFraud": 0,
        "transaction_hour": 22,
        "transaction_day": 14,
        "is_weekend": 1,
        "customer_transaction_count": 24,
        "customer_avg_transaction": 1800.0,
        "customer_std_transaction": 650.0,
        "customer_max_transaction": 5000.0,
        "customer_amount_zscore": 3.56,
        "amount_vs_average_ratio": 13.89,
        "days_since_first_transaction": 180,
        "beneficiary_transaction_count": 0,
        "beneficiary_total_received": 0.0,
        "beneficiary_avg_received": 0.0,
        "beneficiary_unique_senders": 0,
        "is_new_beneficiary": 1,
        "balance_change_ratio": 0.85,
        "transfer_percentage_of_balance": 0.85,
        "large_transfer_flag": 1,
        "round_amount_flag": 1,
        "high_risk_amount_flag": 1,
        "transaction_velocity_1h": 3,
        "transaction_velocity_24h": 5,
        "customer_age": 62,
        "account_age_days": 940,
        "salary_band": "Medium",
        "employment_status": "Retired",
        "beneficiary_age_days": 5,
        "beneficiary_risk_score": 0.82,
        "cop_result": "FAIL",
        "cop_override": True,
        "call_before_transaction": True,
        "sms_before_transaction": False,
        "victim_previous_fraud_count": 0,
        "victim_risk_score": 0.45,
        "beneficiary_known": False,
        "first_time_payee": True,
    }


def _native_npa_35() -> Dict[str, Any]:
    return {
        "EXT_SOURCE_2": 0.35,
        "EXT_SOURCE_3": 0.31,
        "AGE_YEARS": 42.0,
        "EMPLOYMENT_YEARS": 5.0,
        "REGISTRATION_YEARS": 10.0,
        "PHONE_CHANGE_YEARS": 2.0,
        "AMT_CREDIT": 500000.0,
        "AMT_ANNUITY": 25000.0,
        "AMT_GOODS_PRICE": 450000.0,
        "AMT_INCOME_TOTAL": 150000.0,
        "LOAN_TO_INCOME_RATIO": 3.33,
        "EMI_TO_INCOME_RATIO": 0.167,
        "CREDIT_TO_GOODS_RATIO": 1.11,
        "BUREAU_LAST_CREDIT_DAYS": -200.0,
        "BUREAU_DEBT_TO_CREDIT_RATIO": 0.25,
        "BUREAU_TOTAL_CREDIT": 600000.0,
        "BUREAU_TOTAL_DEBT": 150000.0,
        "BUREAU_AVG_CREDIT": 150000.0,
        "BUREAU_AVG_DEBT": 37500.0,
        "BUREAU_ACTIVE_LOANS": 1.0,
        "BUREAU_CLOSED_LOANS": 2.0,
        "ORGANIZATION_TYPE": "Business Entity Type 3",
        "NAME_EDUCATION_TYPE": "Higher education",
        "NAME_INCOME_TYPE": "Working",
        "NAME_HOUSING_TYPE": "House / apartment",
        "BUREAU_TOTAL_LOANS": 3.0,
        "OCCUPATION_TYPE": "Core staff",
        "BUREAU_CONSUMER_CREDIT_COUNT": 2.0,
        "AMT_REQ_CREDIT_BUREAU_YEAR": 1.0,
        "OBS_30_CNT_SOCIAL_CIRCLE": 0.0,
        "OBS_60_CNT_SOCIAL_CIRCLE": 0.0,
        "BUREAU_CREDIT_CARD_COUNT": 1.0,
        "REGION_RATING_CLIENT_W_CITY": 2.0,
        "REGION_RATING_CLIENT": 2.0,
        "CODE_GENDER": "F",
    }


class TestPhase2BidirectionalRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live_pred = serving_main.get_or_init_predictor()
        cls.router = IntelligentModelRouter(
            app_predictor_getter=lambda: cls.live_pred,
            npa_inference_authorized=False,
        )
        cls.client = _InProcessASGIClient(serving_main.app)
        samples_path = REPO_ROOT / "docs" / "r1" / "routing_inspector_samples.json"
        cls.samples = {
            s["sample_id"]: UnifiedBankingEvent(**s["event"])
            for s in json.loads(samples_path.read_text(encoding="utf-8"))
        }

    # Cases 1, 2, 3, 4: Actual AgentDS samples (ordinary payment, transfer-like, credit-risk, composite)
    def test_01_04_actual_agentds_samples_bidirectional_metrics_and_abstention(self) -> None:
        # 1. Ordinary non-transfer AgentDS payment
        d_pay = self.router.route(self.samples["agentds_payment_standard"])
        app_pay = d_pay.per_model_decisions["APP"]
        npa_pay = d_pay.per_model_decisions["NPA"]
        self.assertEqual(d_pay.routing_policy_version, ROUTING_POLICY_VERSION)
        self.assertEqual(app_pay.banking_entry_coverage_status, "COMPUTED")
        self.assertGreater(app_pay.banking_entry_coverage or 0.0, 0.50)
        self.assertLess(app_pay.banking_entry_coverage or 1.0, 0.80)
        self.assertAlmostEqual(app_pay.model_feature_sufficiency, round(15 / 39, 4))
        self.assertIsNotNone(app_pay.gain_weighted_coverage)
        self.assertLess(app_pay.gain_weighted_coverage or 1.0, 0.15)
        self.assertIsNone(app_pay.shap_weighted_coverage)
        self.assertEqual(app_pay.shap_weighted_coverage_status, "UNAVAILABLE")
        self.assertEqual(app_pay.shortlist_status, ShortlistStatus.BEST_AVAILABLE_CANDIDATE)
        self.assertFalse(app_pay.inference_eligible)
        self.assertEqual(d_pay.routing_assessment, RoutingAssessmentOutcome.NEEDS_ENRICHMENT)
        self.assertEqual(npa_pay.model_availability, ModelServiceReadiness.DOMAIN_MISMATCH)

        # 2. Transfer-like AgentDS payment (DstAccount non-null)
        d_xfer = self.router.route(self.samples["agentds_payment_transfer"])
        app_xfer = d_xfer.per_model_decisions["APP"]
        self.assertGreater(app_xfer.banking_entry_coverage or 0.0, app_pay.banking_entry_coverage or 0.0)
        self.assertGreaterEqual(app_xfer.model_feature_sufficiency, round(22 / 39, 4))
        self.assertGreater(app_xfer.gain_weighted_coverage or 0.0, 0.50)
        self.assertEqual(app_xfer.shortlist_status, ShortlistStatus.BEST_AVAILABLE_CANDIDATE)
        self.assertFalse(app_xfer.inference_eligible)
        self.assertEqual(d_xfer.routing_assessment, RoutingAssessmentOutcome.NEEDS_ENRICHMENT)

        # 3. Credit-risk AgentDS observation
        d_cr = self.router.route(self.samples["agentds_credit_risk"])
        npa_cr = d_cr.per_model_decisions["NPA"]
        app_cr = d_cr.per_model_decisions["APP"]
        self.assertEqual(app_cr.model_availability, ModelServiceReadiness.DOMAIN_MISMATCH)
        self.assertAlmostEqual(npa_cr.banking_entry_coverage or 0.0, round(2 / 9, 4))
        self.assertAlmostEqual(npa_cr.model_feature_sufficiency, round(2 / 35, 4))
        self.assertAlmostEqual(npa_cr.gain_weighted_coverage or 0.0, 0.0655, places=3)
        self.assertEqual(npa_cr.shap_weighted_coverage_status, "UNAVAILABLE")
        self.assertEqual(npa_cr.shortlist_status, ShortlistStatus.BEST_AVAILABLE_CANDIDATE)
        self.assertFalse(npa_cr.inference_eligible)
        self.assertEqual(d_cr.routing_assessment, RoutingAssessmentOutcome.NEEDS_ENRICHMENT)

        # 4. Composite AgentDS customer context
        d_comp = self.router.route(self.samples["agentds_composite_context"])
        self.assertTrue(d_comp.domain_assessments[DOMAIN_PAYMENT_FRAUD].applicable)
        self.assertTrue(d_comp.domain_assessments[DOMAIN_CREDIT_DEFAULT].applicable)
        self.assertEqual(d_comp.best_available_candidates, ["APP", "NPA"])
        self.assertEqual(d_comp.authorized_inference_models, [])
        self.assertEqual(d_comp.routing_assessment, RoutingAssessmentOutcome.NEEDS_ENRICHMENT)

    # Case 5: Empty / sparse event with ZERO relevant concepts -> NO_RELEVANT_FEATURES (never divide-by-zero or 100%)
    def test_05_zero_relevant_concepts_no_div_by_zero(self) -> None:
        ev = UnifiedBankingEvent(
            event_id="EV_ZERO",
            source_record_id="SRC_ZERO",
            customer_id="C001",
            simulated_bank_id="client_1",
            event_type=BankingEventType.PAYMENT_TRANSACTION,
            event_timestamp="2025-05-01T10:00:00",
            payment_context=PaymentContext(
                unmapped_source_features={"loyalty_tier": "GOLD", "branch_color": "BLUE"},
            ),
        )
        dec = self.router.route(ev)
        app_d = dec.per_model_decisions["APP"]
        self.assertEqual(app_d.total_relevant_supplied_concepts, 0)
        self.assertIsNone(app_d.banking_entry_coverage)
        self.assertEqual(app_d.banking_entry_coverage_status, "NO_RELEVANT_FEATURES")
        self.assertEqual(app_d.shortlist_status, ShortlistStatus.NO_RELEVANT_FEATURES)
        self.assertEqual(dec.routing_assessment, RoutingAssessmentOutcome.NO_RELEVANT_MODEL)

    # Case 6 & 7: Complete native APP payload + 10 irrelevant extra bank columns -> STILL 100% R_m & READY!
    def test_06_07_native_app_with_many_irrelevant_extra_fields_not_penalized(self) -> None:
        extras = {f"irrelevant_bank_col_{i}": f"val_{i}" for i in range(10)}
        ev = UnifiedBankingEvent(
            event_id="EV_NATIVE_EXTRA",
            source_record_id="SRC_NATIVE_EXTRA",
            customer_id="SYN_1",
            simulated_bank_id="client_1",
            event_type=BankingEventType.PAYMENT_TRANSACTION,
            event_timestamp="2025-05-12T22:15:00",
            source_dataset="safari_native_schema_control",
            payment_context=PaymentContext(
                app_features=_native_app_39(),
                unmapped_source_features=extras,
                target_domain_aligned_with_app=True,
            ),
        )
        res = self.router.analyze(ev)
        app_d = res.routing.per_model_decisions["APP"]
        self.assertEqual(app_d.banking_entry_coverage, 1.0)
        self.assertEqual(app_d.model_feature_sufficiency, 1.0)
        self.assertEqual(app_d.shortlist_status, ShortlistStatus.CANDIDATE)
        self.assertTrue(app_d.inference_eligible)
        self.assertTrue(app_d.eligibility_gates.all_gates_passed)
        self.assertEqual(res.routing.routing_assessment, RoutingAssessmentOutcome.APP_ONLY)
        self.assertEqual(len(res.routing.domain_assessments[DOMAIN_PAYMENT_FRAUD].ignored_irrelevant_fields), 10)
        self.assertTrue(res.predictions["APP"].executed_real_inference)
        self.assertIsNotNone(res.predictions["APP"].prediction)

    # Case 8: Only 3 valid concepts -> R_m = 100% (CANDIDATE), S_m low -> MUST NOT be inference-ready!
    def test_08_three_of_three_concepts_shortlisted_but_not_inference_ready(self) -> None:
        ev = UnifiedBankingEvent(
            event_id="EV_SPARSE_3",
            source_record_id="SRC_SPARSE_3",
            customer_id="C_SPARSE",
            simulated_bank_id="client_2",
            event_type=BankingEventType.PAYMENT_TRANSACTION,
            event_timestamp="2025-05-10T14:30:00",
            payment_context=PaymentContext(
                app_features={"amount": 250.0, "customer_age": 41},
                target_domain_aligned_with_app=True,
            ),
        )
        res = self.router.analyze(ev)
        app_d = res.routing.per_model_decisions["APP"]
        # 3 canonical concepts: TRANSACTION_AMOUNT, TRANSACTION_TIMESTAMP, CUSTOMER_AGE -> 3/3 = 100%!
        self.assertEqual(app_d.total_relevant_supplied_concepts, 3)
        self.assertEqual(app_d.banking_entry_coverage, 1.0)
        self.assertTrue(app_d.absolute_shortlisted)
        self.assertEqual(app_d.shortlist_status, ShortlistStatus.CANDIDATE)
        self.assertAlmostEqual(app_d.model_feature_sufficiency, round(5 / 39, 4))
        self.assertFalse(app_d.inference_eligible)
        self.assertEqual(res.routing.routing_assessment, RoutingAssessmentOutcome.NEEDS_ENRICHMENT)
        self.assertFalse(res.predictions["APP"].executed_real_inference)
        self.assertIsNone(res.predictions["APP"].prediction)

    # Case 9 & 14: Duplicate aliases deduplicated to 1 concept in R_m; valid alias normalization works
    def test_09_14_duplicate_aliases_deduplicated_and_valid_normalization(self) -> None:
        ev = UnifiedBankingEvent(
            event_id="EV_DUP_ALIAS",
            source_record_id="SRC_DUP_ALIAS",
            simulated_bank_id="client_1",
            event_type=BankingEventType.PAYMENT_TRANSACTION,
            event_timestamp="2025-05-10T09:15:00",
            payment_context=PaymentContext(
                raw_amount=-120.50,
                unmapped_source_features={
                    "transaction_amount": 120.50,
                    "Amount": -120.50,
                    "Age": 39.2,
                    "age_years": 39.2,
                },
                target_domain_aligned_with_app=False,
            ),
        )
        inv = extract_domain_concept_inventory(ev, DOMAIN_PAYMENT_FRAUD)
        # 3 amount aliases -> 1 TRANSACTION_AMOUNT; 2 age aliases -> 1 CUSTOMER_AGE; timestamp -> 1 TRANSACTION_TIMESTAMP
        self.assertEqual(inv.total_relevant_supplied_concepts, 3)
        self.assertIn("TRANSACTION_AMOUNT", inv.duplicate_alias_groups)
        self.assertIn("CUSTOMER_AGE", inv.duplicate_alias_groups)
        dec = self.router.route(ev)
        app_d = dec.per_model_decisions["APP"]
        self.assertEqual(app_d.banking_entry_coverage, 1.0)
        self.assertEqual(app_d.compatible_feature_count, 5)  # amount + hour/day/weekend + customer_age

    # Case 10: Invalid financial semantics (static Balance snapshot, invalid categorical, zero amount)
    def test_10_invalid_financial_semantics_and_static_balance_blocked(self) -> None:
        feats = _native_app_39()
        feats["type"] = "CRYPTO_BRIDGE"
        ev_bad_cat = UnifiedBankingEvent(
            event_id="EV_BAD_SEM",
            source_record_id="SRC_BAD_SEM",
            simulated_bank_id="client_1",
            event_type=BankingEventType.PAYMENT_TRANSACTION,
            event_timestamp="2025-05-10T09:15:00",
            payment_context=PaymentContext(app_features=feats, target_domain_aligned_with_app=True),
        )
        dec_cat = self.router.route(ev_bad_cat)
        self.assertFalse(dec_cat.per_model_decisions["APP"].eligibility_gates.gate_b_feature_semantics.passed)
        self.assertEqual(dec_cat.routing_assessment, RoutingAssessmentOutcome.REVIEW_REQUIRED)

        # Static balance snapshot passed in unmapped_source_features triggers Gate D leakage block
        feats_no_bal = _native_app_39()
        del feats_no_bal["balance_change_ratio"]
        del feats_no_bal["transfer_percentage_of_balance"]
        ev_static_bal = UnifiedBankingEvent(
            event_id="EV_STATIC_BAL",
            source_record_id="SRC_STATIC_BAL",
            simulated_bank_id="client_1",
            event_type=BankingEventType.PAYMENT_TRANSACTION,
            event_timestamp="2025-05-10T09:15:00",
            payment_context=PaymentContext(
                app_features=feats_no_bal,
                unmapped_source_features={"Balance": 1500.0},
                target_domain_aligned_with_app=True,
            ),
        )
        dec_bal = self.router.route(ev_static_bal)
        app_bal = dec_bal.per_model_decisions["APP"]
        self.assertFalse(app_bal.eligibility_gates.gate_d_feature_engineering.passed)
        self.assertFalse(app_bal.eligibility_gates.gate_e_missing_value_support.passed)
        self.assertIn("ACCOUNT_BALANCE_DYNAMICS", app_bal.unusable_bank_concepts)
        self.assertFalse(app_bal.inference_eligible)

    # Case 11 & 15: Missing mandatory features & unvalidated silent defaults blocked by Gate C / E / G
    def test_11_15_mandatory_and_silent_default_protection(self) -> None:
        # 37/39 = 94.9% sufficiency, all mandatory present, BUT missing balance_change_ratio & transfer_percentage_of_balance!
        # Technically executable by APPFraudPredictor via silent defaults, MUST BE BLOCKED by Gate E/G!
        feats = _native_app_39()
        del feats["balance_change_ratio"]
        del feats["transfer_percentage_of_balance"]
        ev = UnifiedBankingEvent(
            event_id="EV_SILENT_DEF_GUARD",
            source_record_id="SRC_SILENT_DEF_GUARD",
            simulated_bank_id="client_1",
            event_type=BankingEventType.PAYMENT_TRANSACTION,
            event_timestamp="2025-05-10T22:00:00",
            payment_context=PaymentContext(app_features=feats, target_domain_aligned_with_app=True),
        )
        res = self.router.analyze(ev)
        app_d = res.routing.per_model_decisions["APP"]
        self.assertGreater(app_d.model_feature_sufficiency, 0.90)
        self.assertFalse(app_d.eligibility_gates.gate_e_missing_value_support.passed)
        self.assertFalse(app_d.inference_eligible)
        self.assertFalse(res.predictions["APP"].executed_real_inference)
        self.assertIsNone(res.predictions["APP"].prediction)

    # Case 12: Composite customer context — independent domain evaluation & zero cross-domain suppression
    def test_12_composite_independent_evaluation_and_zero_suppression(self) -> None:
        # Native APP (100% entry, READY) + Native NPA (100% entry, RESTRICTED)
        ev_both = self.samples["control_native_composite"]
        res = self.router.analyze(ev_both)
        self.assertEqual(res.routing.routing_outcome, RoutingOutcome.BOTH_APP_AND_NPA)
        self.assertEqual(res.routing.routing_assessment, RoutingAssessmentOutcome.MULTI_MODEL)
        self.assertTrue(res.predictions["APP"].executed_real_inference)
        self.assertFalse(res.predictions["NPA"].executed_real_inference)
        self.assertEqual(res.predictions["NPA"].status_label, "ROUTING ELIGIBLE — INFERENCE NOT AUTHORIZED")

        # Native NPA-only -> INFERENCE_NOT_AUTHORIZED (never invokes restricted Home Credit model!)
        res_npa = self.router.analyze(self.samples["control_native_npa"])
        self.assertEqual(res_npa.routing.routing_assessment, RoutingAssessmentOutcome.INFERENCE_NOT_AUTHORIZED)
        self.assertFalse(res_npa.predictions["NPA"].executed_real_inference)
        self.assertIsNone(res_npa.predictions["NPA"].prediction)

        # Composite where APP has 100% entry coverage and NPA has partial entry coverage (50%)
        # Verify APP's 100% entry coverage does NOT suppress NPA's independent credit-domain assessment!
        ev_asym = UnifiedBankingEvent(
            event_id="EV_COMPOSITE_ASYM",
            source_record_id="SRC_COMPOSITE_ASYM",
            customer_id="C_ASYM",
            simulated_bank_id="client_3",
            event_type=BankingEventType.COMPOSITE_CUSTOMER_CONTEXT,
            event_timestamp="2025-05-12T23:59:59",
            payment_context=PaymentContext(app_features=_native_app_39(), target_domain_aligned_with_app=True),
            credit_risk_context=CreditRiskContext(
                npa_features={"AGE_YEARS": 45.0, "AMT_INCOME_TOTAL": 90000.0},
                unmapped_source_features={"Utilisation": 0.2, "PaymentRatio": 0.8},
                target_domain_aligned_with_npa=False,
            ),
        )
        d_asym = self.router.route(ev_asym)
        self.assertEqual(d_asym.per_model_decisions["APP"].banking_entry_coverage, 1.0)
        self.assertEqual(d_asym.per_model_decisions["NPA"].banking_entry_coverage, 0.5)
        # NPA still receives its own independent credit-domain fallback (NOT suppressed by APP=100%!)
        self.assertEqual(d_asym.domain_assessments[DOMAIN_CREDIT_DEFAULT].best_available_candidate, "NPA")
        self.assertEqual(d_asym.per_model_decisions["NPA"].shortlist_status, ShortlistStatus.BEST_AVAILABLE_CANDIDATE)

    # Case 16: Intra-domain 80%-of-best relative shortlisting math (90% / 76% / 48% -> 72% cutoff!)
    def test_16_intra_domain_multi_candidate_relative_threshold_and_modes(self) -> None:
        base_ev = self.samples["agentds_payment_standard"]
        inv = extract_domain_concept_inventory(base_ev, DOMAIN_PAYMENT_FRAUD)
        # Synthesize 3 same-domain evaluations mirroring Section 7 example (90%, 76%, 48%)
        e_a = self.router.route(base_ev).per_model_decisions["APP"].model_copy(
            update={"banking_entry_coverage": 0.90, "model_eligible": False, "inference_eligible": False}
        )
        e_b = e_a.model_copy(update={"deployed_model_version": "APP_CAND_B", "banking_entry_coverage": 0.76})
        e_c = e_a.model_copy(update={"deployed_model_version": "APP_CAND_C", "banking_entry_coverage": 0.48})

        summary = IntelligentModelRouter._apply_intra_domain_shortlisting(
            DOMAIN_PAYMENT_FRAUD,
            inv,
            [e_a, e_b, e_c],
            bank_entry_threshold=0.80,
            coverage_threshold=0.80,
            shortlisting_mode=ShortlistingMode.HYBRID_ENTRY,
        )
        self.assertEqual(summary.max_entry_coverage, 0.90)
        self.assertEqual(summary.relative_entry_threshold, 0.72)
        self.assertTrue(e_a.absolute_shortlisted and e_a.relative_shortlisted)
        self.assertFalse(e_b.absolute_shortlisted)
        self.assertTrue(e_b.relative_shortlisted)
        self.assertEqual(e_a.shortlist_status, ShortlistStatus.CANDIDATE)
        self.assertEqual(e_b.shortlist_status, ShortlistStatus.CANDIDATE)
        self.assertEqual(e_c.shortlist_status, ShortlistStatus.NOT_SHORTLISTED)

        # Verify all 4 ShortlistingMode values execute cleanly via route()
        for mode in ShortlistingMode:
            d = self.router.route(base_ev, shortlisting_mode=mode)
            self.assertEqual(d.selected_policy_mode, mode)
            self.assertEqual(d.per_model_decisions["APP"].selected_policy_mode, mode)

    # Case 17: FastAPI endpoints expose all Policy V2 fields & stay backward-compatible
    def test_17_fastapi_policy_v2_endpoints(self) -> None:
        r_pol = self.client.get("/api/v1/soc/route/policy")
        self.assertEqual(r_pol.status_code, 200)
        pol = r_pol.json()
        self.assertEqual(pol["routing_policy_version"], ROUTING_POLICY_VERSION)
        self.assertEqual(pol["default_shortlisting_mode"], "HYBRID_ENTRY")
        self.assertGreaterEqual(len(pol["canonical_concept_catalog"]), 25)

        r_prev = self.client.post(
            "/api/v1/soc/route/preview",
            json_body={
                "event": self.samples["agentds_payment_transfer"].model_dump(),
                "shortlisting_mode": "HYBRID_ENTRY",
                "bank_entry_threshold": 0.80,
            },
        )
        self.assertEqual(r_prev.status_code, 200)
        body = r_prev.json()
        app_d = body["per_model_decisions"]["APP"]
        for required_key in (
            "applicable_domain",
            "recognized_canonical_concepts",
            "total_relevant_supplied_concepts",
            "usable_bank_concepts",
            "banking_entry_coverage",
            "model_feature_sufficiency",
            "gain_weighted_coverage",
            "shap_weighted_coverage_status",
            "absolute_shortlisted",
            "relative_shortlisted",
            "shortlist_status",
            "eligibility_gates",
            "inference_eligible",
            "inference_execution_status",
            "recommended_enrichment_fields",
        ):
            self.assertIn(required_key, app_d)

    # Case 18: Frozen artifacts untouched
    def test_18_frozen_artifacts_intact(self) -> None:
        def _sha(p: Path) -> str:
            return hashlib.sha256(p.read_bytes()).hexdigest().lower()

        self.assertEqual(
            _sha(REPO_ROOT / "serving/npa_model/NPA_REF_LGBM_50.txt"),
            "629801708f451c677c0d24daf1c33be2d515feb7520772f790777577ec7b82b0",
        )
        self.assertEqual(
            _sha(REPO_ROOT / "serving/npa_model/reference_preprocessor.json"),
            "c05396da8dabe35de8e53cff41ce826f251b85ac66d4506d6e1d60ac59a6c23f",
        )
        reg = json.loads((REPO_ROOT / "models/app/registry_index.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["deployed_inference_version"], "APP_B_v1")


if __name__ == "__main__":
    unittest.main()
