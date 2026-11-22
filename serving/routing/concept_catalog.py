"""Phase 2: Model-independent Canonical Banking Feature Concept Catalog.

Maps incoming heterogeneous bank fields (aliases, types, units) into semantic
canonical concepts scoped by risk domain (PAYMENT_FRAUD, CREDIT_DEFAULT),
strictly excluding non-predictive identifiers, ground-truth labels, prediction
outputs, administrative metadata, and irrelevant extra bank columns from the
banking-entry coverage denominator.

Invariant:
  - Multiple aliases of the same canonical concept are deduplicated and counted
    EXACTLY ONCE in banking-entry coverage (R_m).
  - Semantic incompatibilities (e.g. retail Channel vs PaySim type, revolving
    card Limit vs Cash loan AMT_CREDIT, FICO CreditScore vs Home Credit EXT_SOURCE_2,
    undated static Balance vs point-in-time balance ratios) are preserved explicitly
    so a concept can be recognized in the bank entry without falsely being marked
    usable by a model whose contract rejects it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from .schemas import BankingEventType, PROHIBITED_LABEL_KEYS, UnifiedBankingEvent

# Prediction domains supported in Phase 2 (ATO & MULE remain NOT_INTEGRATED)
DOMAIN_PAYMENT_FRAUD = "PAYMENT_FRAUD"
DOMAIN_CREDIT_DEFAULT = "CREDIT_DEFAULT"

# Non-predictive identifiers, administrative fields, and metadata ALWAYS excluded from denominators
EXCLUDED_IDENTIFIER_KEYS: FrozenSet[str] = frozenset(
    {
        "event_id",
        "source_record_id",
        "TxnID",
        "txn_id",
        "transaction_id",
        "CustomerID",
        "customer_id",
        "SK_ID_CURR",
        "SK_ID_BUREAU",
        "AccountID",
        "account_id",
        "SrcAccount",
        "src_account",
        "DstAccount",
        "dst_account",
        "SessionID",
        "session_id",
        "DeviceID",
        "device_id",
        "observation_id",
        "request_id",
        "nameOrig",
        "nameDest",
    }
)

EXCLUDED_METADATA_KEYS: FrozenSet[str] = frozenset(
    {
        "simulated_bank_id",
        "source_dataset",
        "source_table",
        "panel_week",
        "week",
        "Week",
        "partition_split",
        "currency",
        "cross_bank_transfer",
        "dst_simulated_bank_id",
        "has_dst_account",
        "npa_input_mode",
        "target_domain_aligned_with_app",
        "target_domain_aligned_with_npa",
        "control_type",
        "linked_payment_event_id",
        "linked_credit_event_id",
        "payment_week",
        "credit_week",
        "temporal_alignment",
        "verification_status",
        "verification_delay_days",
        "prediction",
        "fraud_probability",
        "risk_level",
        "decision",
        "model_version",
    }
)

APP_VALID_TYPES = frozenset({"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"})
APP_VALID_COP = frozenset({"PASS", "FAIL"})
APP_VALID_SALARY_BANDS = frozenset(
    {
        "Low",
        "Medium",
        "High",
        "Very High",
        "under 10k",
        "10k-30k",
        "30k-50k",
        "50k-80k",
        "80k-100k",
        "100k+",
    }
)
APP_VALID_EMPLOYMENT = frozenset(
    {
        "Employed",
        "Retired",
        "Self-Employed",
        "Student",
        "Unemployed",
        "EMPLOYED",
        "SELF_EMPLOYED",
        "SELF-EMPLOYED",
        "RETIRED",
        "STUDENT",
        "UNEMPLOYED",
    }
)


@dataclass(frozen=True)
class CanonicalConceptSpec:
    concept_id: str
    display_name: str
    domains: Tuple[str, ...]
    aliases: Tuple[str, ...]
    expected_type: str
    requires_history: bool = False
    app_model_features: Tuple[str, ...] = ()
    npa_model_features: Tuple[str, ...] = ()
    description: str = ""


# Canonical model-independent banking feature concept catalog grounded in
# original PaySim APP (39 features) and Home Credit NPA (35 features).
CANONICAL_CONCEPTS: Tuple[CanonicalConceptSpec, ...] = (
    # --- Shared Customer Demographics / Profile ---
    CanonicalConceptSpec(
        concept_id="CUSTOMER_AGE",
        display_name="Customer Age",
        domains=(DOMAIN_PAYMENT_FRAUD, DOMAIN_CREDIT_DEFAULT),
        aliases=("customer_age", "Age", "age", "AGE_YEARS", "DAYS_BIRTH", "age_years"),
        expected_type="numeric_years",
        app_model_features=("customer_age",),
        npa_model_features=("AGE_YEARS",),
        description="Customer age in years (direct or derived from DAYS_BIRTH).",
    ),
    CanonicalConceptSpec(
        concept_id="CUSTOMER_INCOME",
        display_name="Customer Annual Income / Salary",
        domains=(DOMAIN_PAYMENT_FRAUD, DOMAIN_CREDIT_DEFAULT),
        aliases=(
            "AnnualSalary",
            "AnnualSalary_USD",
            "annual_salary",
            "annual_income",
            "salary",
            "income",
            "salary_band",
            "AMT_INCOME_TOTAL",
            "NAME_INCOME_TYPE",
        ),
        expected_type="numeric_or_categorical",
        app_model_features=("salary_band",),
        npa_model_features=("AMT_INCOME_TOTAL", "NAME_INCOME_TYPE"),
        description="Customer income amount or tier; APP requires calibrated salary_band and NPA consumes AMT_INCOME_TOTAL / NAME_INCOME_TYPE.",
    ),
    CanonicalConceptSpec(
        concept_id="CUSTOMER_LOCATION",
        display_name="Customer Geographic Location / Region",
        domains=(DOMAIN_PAYMENT_FRAUD, DOMAIN_CREDIT_DEFAULT),
        aliases=(
            "HomeCity",
            "home_city",
            "city",
            "REGION_RATING_CLIENT",
            "REGION_RATING_CLIENT_W_CITY",
        ),
        expected_type="categorical_or_ordinal",
        app_model_features=(),
        npa_model_features=("REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY"),
        description="Customer city/region; anonymized City IDs cannot map to Home Credit ordinal ratings.",
    ),
    CanonicalConceptSpec(
        concept_id="EMPLOYMENT_PROFILE",
        display_name="Employment Status & History",
        domains=(DOMAIN_PAYMENT_FRAUD, DOMAIN_CREDIT_DEFAULT),
        aliases=(
            "employment_status",
            "EMPLOYMENT_YEARS",
            "DAYS_EMPLOYED",
            "DAYS_EMPLOYED_MASKED",
            "OCCUPATION_TYPE",
            "ORGANIZATION_TYPE",
        ),
        expected_type="categorical_or_numeric_years",
        app_model_features=("employment_status",),
        npa_model_features=("EMPLOYMENT_YEARS", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"),
        description="Customer employment status, duration, occupation, and employer organization.",
    ),
    # --- Payment Fraud Domain Concepts ---
    CanonicalConceptSpec(
        concept_id="TRANSACTION_AMOUNT",
        display_name="Transaction Monetary Amount",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("amount", "Amount", "raw_amount", "transaction_amount", "txn_amount", "transfer_amount"),
        expected_type="positive_float",
        app_model_features=("amount",),
        description="Monetary magnitude of payment/transfer.",
    ),
    CanonicalConceptSpec(
        concept_id="TRANSACTION_TIMESTAMP",
        display_name="Transaction Date & Time",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("Timestamp", "timestamp", "transaction_timestamp", "transaction_hour", "transaction_day", "is_weekend", "step"),
        expected_type="datetime_or_temporal_components",
        app_model_features=("transaction_hour", "transaction_day", "is_weekend"),
        description="Timestamp or extracted temporal calendar attributes of the payment.",
    ),
    CanonicalConceptSpec(
        concept_id="PAYMENT_RAIL_TYPE",
        display_name="Payment Type / Channel",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("type", "transaction_type", "Channel", "channel", "payment_channel", "payment_rail"),
        expected_type="categorical",
        app_model_features=("type",),
        description="Payment rail/type; APP expects PaySim {CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER}.",
    ),
    CanonicalConceptSpec(
        concept_id="MERCHANT_CATEGORY",
        display_name="Merchant Category Code Group",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("MCC_Group", "mcc_group", "merchant_category", "mcc"),
        expected_type="categorical",
        app_model_features=(),
        description="Merchant category group (Groceries, Utilities, etc.); absent in frozen APP_B_v1.",
    ),
    CanonicalConceptSpec(
        concept_id="SOURCE_ACCOUNT_AGE",
        display_name="Source Account Tenure / Open Age",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("account_age_days", "src_account_open_date", "OpenDate"),
        expected_type="non_negative_days",
        app_model_features=("account_age_days",),
        description="Age of originating bank account in days at transaction time.",
    ),
    CanonicalConceptSpec(
        concept_id="SOURCE_ACCOUNT_TYPE",
        display_name="Source Account Product Type",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("SrcAccountType", "src_account_type", "account_type"),
        expected_type="categorical",
        app_model_features=(),
        description="Checking / savings / credit_card product type of source account; not consumed by frozen APP_B_v1.",
    ),
    CanonicalConceptSpec(
        concept_id="CUSTOMER_TRANSACTION_HISTORY",
        display_name="Customer Historical Transaction Aggregates",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=(
            "customer_transaction_count",
            "customer_avg_transaction",
            "customer_std_transaction",
            "customer_max_transaction",
            "customer_amount_zscore",
            "amount_vs_average_ratio",
            "days_since_first_transaction",
        ),
        expected_type="historical_aggregates",
        requires_history=True,
        app_model_features=(
            "customer_transaction_count",
            "customer_avg_transaction",
            "customer_std_transaction",
            "customer_max_transaction",
            "customer_amount_zscore",
            "amount_vs_average_ratio",
            "days_since_first_transaction",
        ),
        description="Strictly past-only expanding customer transaction statistics.",
    ),
    CanonicalConceptSpec(
        concept_id="TRANSACTION_VELOCITY",
        display_name="Recent Transaction Velocity",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("transaction_velocity_1h", "transaction_velocity_24h"),
        expected_type="historical_counts",
        requires_history=True,
        app_model_features=("transaction_velocity_1h", "transaction_velocity_24h"),
        description="Strictly past 1-hour and 24-hour transaction burst counts.",
    ),
    CanonicalConceptSpec(
        concept_id="BENEFICIARY_HISTORY_AND_FAMILIARITY",
        display_name="Beneficiary Receipt History & Payee Familiarity",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=(
            "beneficiary_transaction_count",
            "beneficiary_total_received",
            "beneficiary_avg_received",
            "beneficiary_unique_senders",
            "is_new_beneficiary",
            "beneficiary_known",
            "first_time_payee",
        ),
        expected_type="historical_aggregates_and_flags",
        requires_history=True,
        app_model_features=(
            "beneficiary_transaction_count",
            "beneficiary_total_received",
            "beneficiary_avg_received",
            "beneficiary_unique_senders",
            "is_new_beneficiary",
            "beneficiary_known",
            "first_time_payee",
        ),
        description="Strictly past beneficiary volume and customer-payee familiarity indicators.",
    ),
    CanonicalConceptSpec(
        concept_id="BENEFICIARY_ACCOUNT_AGE",
        display_name="Beneficiary Account Open Age",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("beneficiary_age_days", "dst_account_open_date"),
        expected_type="non_negative_days",
        app_model_features=("beneficiary_age_days",),
        description="Age of recipient account in days at transaction time.",
    ),
    CanonicalConceptSpec(
        concept_id="BENEFICIARY_RISK_PROFILE",
        display_name="Beneficiary Risk Score",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("beneficiary_risk_score",),
        expected_type="float_0_1",
        app_model_features=("beneficiary_risk_score",),
        description="Pre-transaction recipient risk score.",
    ),
    CanonicalConceptSpec(
        concept_id="ACCOUNT_BALANCE_DYNAMICS",
        display_name="Point-in-Time Balance Depletion Dynamics",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=(
            "balance_change_ratio",
            "transfer_percentage_of_balance",
            "oldbalanceOrg",
            "newbalanceOrig",
            "static_balance_snapshot",
            "Balance",
        ),
        expected_type="balance_ratios",
        app_model_features=("balance_change_ratio", "transfer_percentage_of_balance"),
        description="Point-in-time pre-/post-transaction balance depletion ratios; undated static snapshots are blocked as LEAKAGE_RISK.",
    ),
    CanonicalConceptSpec(
        concept_id="AMOUNT_RISK_FLAGS",
        display_name="Transaction Amount Alert Flags",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("large_transfer_flag", "round_amount_flag", "high_risk_amount_flag", "isFlaggedFraud"),
        expected_type="binary_flags",
        app_model_features=("large_transfer_flag", "round_amount_flag", "high_risk_amount_flag", "isFlaggedFraud"),
        description="PaySim-calibrated threshold and round-amount alert flags.",
    ),
    CanonicalConceptSpec(
        concept_id="CONFIRMATION_OF_PAYEE",
        display_name="Confirmation of Payee (CoP) Control",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("cop_result", "cop_override"),
        expected_type="categorical_and_bool",
        app_model_features=("cop_result", "cop_override"),
        description="Recipient account-name match result and warning bypass flag.",
    ),
    CanonicalConceptSpec(
        concept_id="PRE_TRANSACTION_TELEPHONY",
        display_name="Pre-Transaction Call/SMS Social Engineering Signals",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("call_before_transaction", "sms_before_transaction"),
        expected_type="bool",
        app_model_features=("call_before_transaction", "sms_before_transaction"),
        description="Active phone-call or SMS indicators immediately prior to payment.",
    ),
    CanonicalConceptSpec(
        concept_id="VICTIM_RISK_HISTORY",
        display_name="Customer Scam Vulnerability Profile",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("victim_previous_fraud_count", "victim_risk_score"),
        expected_type="numeric",
        app_model_features=("victim_previous_fraud_count", "victim_risk_score"),
        description="Verified prior customer fraud count and scam vulnerability score.",
    ),
    CanonicalConceptSpec(
        concept_id="DEVICE_SESSION_CONTEXT",
        display_name="Online Device & Session Telemetry",
        domains=(DOMAIN_PAYMENT_FRAUD,),
        aliases=("session_actions", "device_ip", "session_city", "Actions", "IP"),
        expected_type="session_telemetry",
        app_model_features=(),
        description="Online session activity/IP/location telemetry; not consumed by frozen APP_B_v1.",
    ),
    # --- Credit Default Domain Concepts ---
    CanonicalConceptSpec(
        concept_id="CREDIT_UTILISATION_REVOLVING",
        display_name="Revolving Credit-Card Utilisation",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("Utilisation", "utilisation", "credit_utilization", "card_utilisation"),
        expected_type="float_ratio",
        npa_model_features=(),
        description="Single-bank revolving credit-card balance/limit ratio; incompatible with Home Credit cash-loan bureau debt ratio.",
    ),
    CanonicalConceptSpec(
        concept_id="REPAYMENT_RATIO_REVOLVING",
        display_name="Revolving Credit Payment Ratio",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("PaymentRatio", "payment_ratio", "repayment_ratio"),
        expected_type="float_ratio",
        npa_model_features=(),
        description="Weekly payment ratio against prior credit-card balance; absent in frozen Home Credit NPA.",
    ),
    CanonicalConceptSpec(
        concept_id="RECENT_HARD_INQUIRIES",
        display_name="Credit Bureau Inquiry Count",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("HardInquiries", "hard_inquiries", "AMT_REQ_CREDIT_BUREAU_YEAR"),
        expected_type="non_negative_int",
        npa_model_features=("AMT_REQ_CREDIT_BUREAU_YEAR",),
        description="Hard credit inquiries; NPA requires 12-month AMT_REQ_CREDIT_BUREAU_YEAR.",
    ),
    CanonicalConceptSpec(
        concept_id="EXTERNAL_CREDIT_SCORE",
        display_name="External Credit Bureau Score",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("CreditScore", "credit_score", "EXT_SOURCE_2", "EXT_SOURCE_3"),
        expected_type="numeric_score",
        npa_model_features=("EXT_SOURCE_2", "EXT_SOURCE_3"),
        description="External credit score; NPA requires Home Credit normalized [0,1] EXT_SOURCE_2/3.",
    ),
    CanonicalConceptSpec(
        concept_id="BANK_RELATIONSHIP_TENURE",
        display_name="Bank Customer Tenure",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("BankTenureYears", "Tenure", "tenure", "bank_tenure_years"),
        expected_type="float_years",
        npa_model_features=(),
        description="Years as a retail bank customer; NOT equivalent to Home Credit EMPLOYMENT_YEARS.",
    ),
    CanonicalConceptSpec(
        concept_id="INTERNAL_CREDIT_CARDS",
        display_name="Internal Bank Credit-Card Holdings / Limit",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("InternalCreditCardCount", "credit_card_limit", "Limit", "card_limit"),
        expected_type="numeric",
        npa_model_features=(),
        description="Single-bank internal credit-card count or revolving limit; NOT cash-loan AMT_CREDIT.",
    ),
    CanonicalConceptSpec(
        concept_id="LOAN_PRINCIPAL_AMOUNT",
        display_name="Installment Loan Principal",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("AMT_CREDIT", "loan_principal", "LOAN_TO_INCOME_RATIO"),
        expected_type="positive_float",
        npa_model_features=("AMT_CREDIT", "LOAN_TO_INCOME_RATIO"),
        description="Cash installment loan origination principal requested.",
    ),
    CanonicalConceptSpec(
        concept_id="LOAN_ANNUITY_INSTALLMENT",
        display_name="Installment Loan Annuity / EMI",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("AMT_ANNUITY", "loan_annuity", "EMI_TO_INCOME_RATIO"),
        expected_type="positive_float",
        npa_model_features=("AMT_ANNUITY", "EMI_TO_INCOME_RATIO"),
        description="Periodic installment loan annuity/EMI obligation.",
    ),
    CanonicalConceptSpec(
        concept_id="FINANCED_GOODS_VALUE",
        display_name="Financed Goods Price",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("AMT_GOODS_PRICE", "CREDIT_TO_GOODS_RATIO"),
        expected_type="positive_float",
        npa_model_features=("AMT_GOODS_PRICE", "CREDIT_TO_GOODS_RATIO"),
        description="Value of consumer goods financed by loan.",
    ),
    CanonicalConceptSpec(
        concept_id="CLIENT_REGISTRATION_AND_PHONE_RECENCY",
        display_name="Client Registration & Phone Change Recency",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("REGISTRATION_YEARS", "DAYS_REGISTRATION", "PHONE_CHANGE_YEARS", "DAYS_LAST_PHONE_CHANGE"),
        expected_type="numeric_years",
        npa_model_features=("REGISTRATION_YEARS", "PHONE_CHANGE_YEARS"),
        description="Years since client registration change and phone change.",
    ),
    CanonicalConceptSpec(
        concept_id="EXTERNAL_BUREAU_EXPOSURE",
        display_name="Cross-Institution Credit Bureau Trade-Line History",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=(
            "BUREAU_LAST_CREDIT_DAYS",
            "BUREAU_DEBT_TO_CREDIT_RATIO",
            "BUREAU_TOTAL_CREDIT",
            "BUREAU_TOTAL_DEBT",
            "BUREAU_AVG_CREDIT",
            "BUREAU_AVG_DEBT",
            "BUREAU_ACTIVE_LOANS",
            "BUREAU_CLOSED_LOANS",
            "BUREAU_TOTAL_LOANS",
            "BUREAU_CONSUMER_CREDIT_COUNT",
            "BUREAU_CREDIT_CARD_COUNT",
        ),
        expected_type="bureau_aggregates",
        requires_history=True,
        npa_model_features=(
            "BUREAU_LAST_CREDIT_DAYS",
            "BUREAU_DEBT_TO_CREDIT_RATIO",
            "BUREAU_TOTAL_CREDIT",
            "BUREAU_TOTAL_DEBT",
            "BUREAU_AVG_CREDIT",
            "BUREAU_AVG_DEBT",
            "BUREAU_ACTIVE_LOANS",
            "BUREAU_CLOSED_LOANS",
            "BUREAU_TOTAL_LOANS",
            "BUREAU_CONSUMER_CREDIT_COUNT",
            "BUREAU_CREDIT_CARD_COUNT",
        ),
        description="Aggregated multi-lender external credit bureau loans, debt, and credit limits.",
    ),
    CanonicalConceptSpec(
        concept_id="DEMOGRAPHIC_PROFILE",
        display_name="Credit Applicant Demographics (Gender, Education, Housing)",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_HOUSING_TYPE"),
        expected_type="categorical",
        npa_model_features=("CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_HOUSING_TYPE"),
        description="Home Credit applicant demographic categories.",
    ),
    CanonicalConceptSpec(
        concept_id="SOCIAL_CIRCLE_DELINQUENCY",
        display_name="Social Circle Delinquency Observations",
        domains=(DOMAIN_CREDIT_DEFAULT,),
        aliases=("OBS_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE"),
        expected_type="non_negative_numeric",
        npa_model_features=("OBS_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE"),
        description="30-day and 60-day social-circle delinquency observation counts.",
    ),
)

CONCEPT_BY_ID: Dict[str, CanonicalConceptSpec] = {c.concept_id: c for c in CANONICAL_CONCEPTS}

ALIAS_TO_CONCEPT: Dict[str, CanonicalConceptSpec] = {}
for _spec in CANONICAL_CONCEPTS:
    for _alias in _spec.aliases:
        ALIAS_TO_CONCEPT[_alias] = _spec


@dataclass
class ExtractedConceptInstance:
    concept_id: str
    source_fields: List[str] = field(default_factory=list)
    raw_values: Dict[str, Any] = field(default_factory=dict)
    deduplicated_alias_count: int = 0
    mapping_issues: List[str] = field(default_factory=list)


@dataclass
class DomainConceptInventory:
    """Model-independent inventory of relevant concepts supplied by a banking event for one domain."""

    domain: str
    recognized_concepts: Dict[str, ExtractedConceptInstance]
    excluded_identifiers: List[str]
    excluded_metadata: List[str]
    ignored_irrelevant_fields: List[str]
    duplicate_alias_groups: Dict[str, List[str]]
    mapping_failures: List[str]

    @property
    def total_relevant_supplied_concepts(self) -> int:
        return len(self.recognized_concepts)


def _is_finite_num(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def _collect_domain_raw_fields(event: UnifiedBankingEvent, domain: str) -> Dict[str, Any]:
    """Collects non-null candidate fields supplied for a given risk domain without mixing domains."""
    raw: Dict[str, Any] = {}
    if domain == DOMAIN_PAYMENT_FRAUD:
        if event.payment_context is None:
            return {}
        ctx = event.payment_context
        # Structured payment context fields
        if ctx.raw_amount is not None:
            raw["raw_amount"] = ctx.raw_amount
        if ctx.channel is not None:
            raw["channel"] = ctx.channel
        if ctx.mcc_group is not None:
            raw["mcc_group"] = ctx.mcc_group
        if ctx.src_account is not None:
            raw["src_account"] = ctx.src_account
        if ctx.dst_account is not None:
            raw["dst_account"] = ctx.dst_account
        if ctx.session_id is not None:
            raw["session_id"] = ctx.session_id
        if ctx.device_id is not None:
            raw["device_id"] = ctx.device_id
        if event.event_timestamp:
            raw["timestamp"] = event.event_timestamp
        for k, v in (ctx.app_features or {}).items():
            if v is not None:
                raw[k] = v
        for k, v in (ctx.unmapped_source_features or {}).items():
            if v is not None:
                raw[k] = v
    elif domain == DOMAIN_CREDIT_DEFAULT:
        if event.credit_risk_context is None:
            return {}
        ctx = event.credit_risk_context
        if ctx.utilisation is not None:
            raw["utilisation"] = ctx.utilisation
        if ctx.payment_ratio is not None:
            raw["payment_ratio"] = ctx.payment_ratio
        if ctx.hard_inquiries is not None:
            raw["hard_inquiries"] = ctx.hard_inquiries
        if ctx.credit_score is not None:
            raw["credit_score"] = ctx.credit_score
        if ctx.week is not None:
            raw["week"] = ctx.week
        for k, v in (ctx.npa_features or {}).items():
            if v is not None:
                raw[k] = v
        for k, v in (ctx.unmapped_source_features or {}).items():
            if v is not None:
                raw[k] = v
    return raw


def extract_domain_concept_inventory(
    event: UnifiedBankingEvent,
    domain: str,
) -> DomainConceptInventory:
    """Builds the model-independent canonical concept inventory for one risk domain.

    Deduplicates aliases (e.g., Amount + amount + raw_amount -> 1 TRANSACTION_AMOUNT concept)
    and strictly excludes IDs, metadata, labels, and irrelevant/other-domain fields from
    the banking-entry coverage denominator.
    """
    raw_fields = _collect_domain_raw_fields(event, domain)
    recognized: Dict[str, ExtractedConceptInstance] = {}
    excluded_ids: List[str] = []
    excluded_meta: List[str] = []
    ignored_extra: List[str] = []
    mapping_failures: List[str] = []

    for field_name, val in raw_fields.items():
        if field_name in PROHIBITED_LABEL_KEYS:
            raise ValueError(f"Label leakage blocked: prohibited ground-truth key '{field_name}'")
        if field_name in EXCLUDED_IDENTIFIER_KEYS:
            excluded_ids.append(field_name)
            continue
        if field_name in EXCLUDED_METADATA_KEYS:
            excluded_meta.append(field_name)
            continue

        spec = ALIAS_TO_CONCEPT.get(field_name)
        if spec is None:
            # Unknown / irrelevant bank column (e.g., loyalty_points, branch_notes) -> excluded from denominator
            ignored_extra.append(field_name)
            continue
        if domain not in spec.domains:
            # Field belongs exclusively to another risk domain -> excluded from this domain's denominator
            ignored_extra.append(field_name)
            continue

        # Validate non-finite numbers
        if isinstance(val, float) and not math.isfinite(val):
            mapping_failures.append(f"{field_name}: non-finite numeric value rejected")
            continue

        inst = recognized.get(spec.concept_id)
        if inst is None:
            inst = ExtractedConceptInstance(concept_id=spec.concept_id)
            recognized[spec.concept_id] = inst
        inst.source_fields.append(field_name)
        inst.raw_values[field_name] = val

    # Special rule: if ONLY the required event-envelope timestamp was implicitly added and
    # ZERO other relevant payment concepts were supplied (even if irrelevant extra columns exist),
    # do NOT let the envelope timestamp alone fabricate relevant banking concepts.
    if (
        domain == DOMAIN_PAYMENT_FRAUD
        and set(recognized.keys()) == {"TRANSACTION_TIMESTAMP"}
        and recognized["TRANSACTION_TIMESTAMP"].source_fields == ["timestamp"]
    ):
        recognized.pop("TRANSACTION_TIMESTAMP", None)
        excluded_meta.append("timestamp")

    duplicate_alias_groups: Dict[str, List[str]] = {}
    for cid, inst in recognized.items():
        inst.deduplicated_alias_count = len(inst.source_fields)
        if len(inst.source_fields) > 1:
            duplicate_alias_groups[cid] = list(inst.source_fields)

    return DomainConceptInventory(
        domain=domain,
        recognized_concepts=recognized,
        excluded_identifiers=sorted(set(excluded_ids)),
        excluded_metadata=sorted(set(excluded_meta)),
        ignored_irrelevant_fields=sorted(set(ignored_extra)),
        duplicate_alias_groups=duplicate_alias_groups,
        mapping_failures=mapping_failures,
    )


def evaluate_model_concept_usability(
    model_id: str,
    inventory: DomainConceptInventory,
    valid_model_features: Set[str],
    incompatible_categoricals: Dict[str, Any],
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """Determines which supplied canonical concepts a specific model can genuinely understand/use.

    Returns:
      (usable_concept_ids, unusable_concept_ids, unusable_reasons_by_concept)
    """
    usable: List[str] = []
    unusable: List[str] = []
    reasons: Dict[str, str] = {}

    for cid, inst in inventory.recognized_concepts.items():
        spec = CONCEPT_BY_ID[cid]
        if model_id == "APP":
            target_feats = spec.app_model_features
        elif model_id == "NPA":
            target_feats = spec.npa_model_features
        else:
            target_feats = ()

        if not target_feats:
            unusable.append(cid)
            reasons[cid] = (
                f"Concept '{cid}' ({', '.join(inst.source_fields)}) is not consumed by {model_id} schema."
            )
            continue

        # Special leakage block: static balance snapshot is NEVER usable by APP
        if model_id == "APP" and cid == "ACCOUNT_BALANCE_DYNAMICS":
            has_static_only = set(inst.source_fields).issubset({"Balance", "static_balance_snapshot"})
            if has_static_only:
                unusable.append(cid)
                reasons[cid] = (
                    "LEAKAGE_RISK: Undated static Balance snapshot cannot reconstruct "
                    "point-in-time balance_change_ratio or transfer_percentage_of_balance."
                )
                continue

        # Check whether at least one model feature belonging to this concept was validly constructed!
        matched = [f for f in target_feats if f in valid_model_features]
        if matched:
            usable.append(cid)
        else:
            unusable.append(cid)
            # Build precise explanation
            cat_errs = [incompatible_categoricals[f] for f in target_feats if f in incompatible_categoricals]
            if cat_errs:
                reasons[cid] = f"SEMANTICALLY_INCOMPATIBLE: {'; '.join(str(e) for e in cat_errs)}"
            else:
                reasons[cid] = (
                    f"SEMANTICALLY_INCOMPATIBLE: Supplied field(s) {inst.source_fields} cannot validly map to "
                    f"{model_id} feature(s) {list(target_feats)}."
                )

    return sorted(usable), sorted(unusable), reasons


def export_concept_catalog_summary() -> List[Dict[str, Any]]:
    """Returns serializable catalog metadata for /api/v1/soc/route/policy."""
    return [
        {
            "concept_id": c.concept_id,
            "display_name": c.display_name,
            "domains": list(c.domains),
            "aliases": list(c.aliases),
            "expected_type": c.expected_type,
            "requires_history": c.requires_history,
            "app_model_features": list(c.app_model_features),
            "npa_model_features": list(c.npa_model_features),
            "description": c.description,
        }
        for c in CANONICAL_CONCEPTS
    ]
