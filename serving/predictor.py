import os
import json
import time
import pickle
import threading
import logging
import pandas as pd
import numpy as np
import lightgbm as lgb
from typing import Dict, Any, List, Tuple, Optional

logger = logging.getLogger("serving.predictor")

try:
    from serving.schema import TransactionInput, PredictionResponse
except ImportError:
    from schema import TransactionInput, PredictionResponse

try:
    from app_fl.server.model_registry import APPModelRegistry, _SafeModelUnpickler
    from app_fl.common.schemas import ModelPromotionStatus
    REGISTRY_AVAILABLE = True
except ImportError:
    APPModelRegistry = None
    _SafeModelUnpickler = None
    ModelPromotionStatus = None
    REGISTRY_AVAILABLE = False

CATEGORICAL_VOCABS = {
    "type": ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
    "salary_band": ["High", "Low", "Medium", "Very High"],
    "employment_status": ["Employed", "Retired", "Self-Employed", "Student", "Unemployed"],
    "cop_result": ["FAIL", "PASS"],
}

SALARY_ALIASES = {
    "under 10k": "Low",
    "10k-30k": "Low",
    "30k-50k": "Medium",
    "50k-80k": "High",
    "80k-100k": "High",
    "100k+": "Very High",
}

EMPLOYMENT_ALIASES = {
    "EMPLOYED": "Employed",
    "SELF_EMPLOYED": "Self-Employed",
    "SELF-EMPLOYED": "Self-Employed",
    "RETIRED": "Retired",
    "STUDENT": "Student",
    "UNEMPLOYED": "Unemployed",
}

DEFAULT_39_FEATURES = [
    "type", "amount", "isFlaggedFraud", "transaction_hour", "transaction_day", "is_weekend",
    "customer_transaction_count", "customer_avg_transaction", "customer_std_transaction",
    "customer_max_transaction", "customer_amount_zscore", "amount_vs_average_ratio",
    "days_since_first_transaction", "beneficiary_transaction_count", "beneficiary_total_received",
    "beneficiary_avg_received", "beneficiary_unique_senders", "is_new_beneficiary",
    "balance_change_ratio", "transfer_percentage_of_balance", "large_transfer_flag",
    "round_amount_flag", "high_risk_amount_flag", "transaction_velocity_1h", "transaction_velocity_24h",
    "customer_age", "account_age_days", "salary_band", "employment_status", "beneficiary_age_days",
    "beneficiary_risk_score", "cop_result", "cop_override", "call_before_transaction",
    "sms_before_transaction", "victim_previous_fraud_count", "victim_risk_score",
    "beneficiary_known", "first_time_payee"
]

DEFAULT_CATEGORICALS = ["type", "cop_result", "salary_band", "employment_status"]
DEFAULT_THRESHOLDS = {"strict_01_fpr": 0.998786, "standard_10_fpr": 0.001162}


class ModelSnapshot:
    """Immutable snapshot of the currently deployed model, thresholds, and version."""
    def __init__(
        self,
        model: Any,
        is_booster: bool,
        model_version: str,
        thresholds: Dict[str, float],
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.is_booster = is_booster
        self.model_version = str(model_version)
        self.thresholds = dict(thresholds)
        self.metadata = dict(metadata) if metadata else {}


class APPFraudPredictor:
    def __init__(
        self,
        registry: Optional[Any] = None,
        models_root: Optional[str] = None,
        model_dir: Optional[str] = None,
        model_version: str = "APP_B_v1"
    ):
        self.model_dir = model_dir or os.path.join(os.path.dirname(__file__), "model")
        self.models_root = models_root
        self.model_version = model_version
        self.current_deployed_version: Optional[str] = None
        self.current_deployed_meta_signature: Optional[Tuple[int, int]] = None
        self.model = None
        self.is_booster = False
        self.schema = {}
        self.features = list(DEFAULT_39_FEATURES)
        self.categoricals = list(DEFAULT_CATEGORICALS)
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        self.metadata = {}
        self._snapshot: Optional[ModelSnapshot] = None
        self._lock = threading.Lock()

        # Connect to registry if provided or available
        self.registry = registry
        if self.registry is None and REGISTRY_AVAILABLE:
            if models_root is not None:
                try:
                    self.registry = APPModelRegistry(models_root=models_root)
                except Exception as e:
                    logger.warning(f"Could not initialize registry from models_root '{models_root}': {e}")
            elif os.path.exists(os.path.join("models", "app", "registry_index.json")):
                try:
                    self.registry = APPModelRegistry()
                except Exception as e:
                    logger.warning(f"Could not initialize default APPModelRegistry: {e}")

        self.load_schema()

        if self.registry is not None:
            self.sync_with_registry(force_reload=True)
        else:
            self.load_model()

    def _clear_cache_unlocked(self):
        """Clears the active in-memory model cache. Must be called while holding self._lock."""
        self.model = None
        self.is_booster = False
        self.current_deployed_version = None
        self.current_deployed_meta_signature = None
        self._snapshot = None
        self.metadata = {}

    def _publish_snapshot_unlocked(
        self,
        model: Any,
        is_booster: bool,
        version: str,
        thresholds: Dict[str, float],
        metadata: Optional[Dict[str, Any]] = None,
        meta_signature: Optional[Tuple[int, int]] = None,
    ):
        """Publishes a new coherent model snapshot. Must be called while holding self._lock."""
        self.model = model
        self.is_booster = is_booster
        self.model_version = version
        self.current_deployed_version = version
        self.thresholds = dict(thresholds)
        self.metadata = dict(metadata) if metadata else {}
        self.current_deployed_meta_signature = meta_signature
        self._snapshot = ModelSnapshot(
            model=model,
            is_booster=is_booster,
            model_version=version,
            thresholds=thresholds,
            metadata=self.metadata,
        )

    def load_schema(self):
        schema_path = os.path.join(self.model_dir, "feature_schema.json")
        if os.path.exists(schema_path):
            try:
                with open(schema_path, "r", encoding="utf-8") as f:
                    self.schema = json.load(f)
                self.features = [feat["name"] for feat in self.schema.get("features", [])] or list(DEFAULT_39_FEATURES)
                self.categoricals = self.schema.get("categoricals", list(DEFAULT_CATEGORICALS))
                self.thresholds = self.schema.get("thresholds", dict(DEFAULT_THRESHOLDS))
            except Exception as e:
                logger.warning(f"Failed to load schema from {schema_path}: {e}")
                self.features = list(DEFAULT_39_FEATURES)
                self.categoricals = list(DEFAULT_CATEGORICALS)
                self.thresholds = dict(DEFAULT_THRESHOLDS)
        else:
            self.features = list(DEFAULT_39_FEATURES)
            self.categoricals = list(DEFAULT_CATEGORICALS)
            self.thresholds = dict(DEFAULT_THRESHOLDS)

    def load_model(self):
        """Loads baseline model from model_dir (standalone / non-registry mode)."""
        with self._lock:
            try:
                pkl_path = os.path.join(self.model_dir, "model_ablated.pkl")
                txt_path = os.path.join(self.model_dir, "model_ablated.txt")
                alt_txt_path = os.path.join(self.model_dir, "model.txt")

                # 1. Prefer native LightGBM Booster
                for candidate_txt in (txt_path, alt_txt_path):
                    if os.path.exists(candidate_txt):
                        loaded_model = lgb.Booster(model_file=candidate_txt)
                        self._publish_snapshot_unlocked(
                            model=loaded_model,
                            is_booster=True,
                            version=self.model_version,
                            thresholds=self.thresholds,
                            metadata={"model_version": self.model_version},
                            meta_signature=None,
                        )
                        logger.info(f"[Predictor] Loaded LightGBM Booster from {candidate_txt}")
                        return

                # 2. Scikit-learn model via safe unpickling
                if os.path.exists(pkl_path):
                    try:
                        with open(pkl_path, "rb") as f:
                            if _SafeModelUnpickler is not None:
                                loaded_model = _SafeModelUnpickler(f).load()
                            else:
                                loaded_model = pickle.load(f)
                        is_booster = isinstance(loaded_model, lgb.Booster)
                        self._publish_snapshot_unlocked(
                            model=loaded_model,
                            is_booster=is_booster,
                            version=self.model_version,
                            thresholds=self.thresholds,
                            metadata={"model_version": self.model_version},
                            meta_signature=None,
                        )
                        logger.info(f"[Predictor] Loaded model from {pkl_path}")
                        return
                    except Exception as e:
                        logger.warning(f"[Predictor] Safe unpickling failed: {e}")

                raise FileNotFoundError(f"Neither {pkl_path} nor {txt_path} could be loaded!")
            except Exception:
                self._clear_cache_unlocked()
                raise

    def sync_with_registry(self, force_reload: bool = False) -> str:
        """
        Synchronizes serving engine with the authoritative deployed_inference_version pointer.
        Fails closed if the deployed model is missing, corrupt, or in an ineligible status.
        Never promotes or approves models automatically.
        Invalidates active model cache on failure to ensure fail-closed behavior.
        """
        with self._lock:
            if self.registry is None:
                return self.model_version

            try:
                idx = self.registry._load_index()
                deployed_version = idx.get("deployed_inference_version")
                if not deployed_version:
                    raise RuntimeError("Authoritative registry index is missing 'deployed_inference_version' pointer.")

                # Check target directory
                v_dir = self.registry.get_version_dir(deployed_version)
                if not os.path.exists(v_dir):
                    raise FileNotFoundError(
                        f"Deployed model directory for version '{deployed_version}' not found at {v_dir}. Refusing to serve."
                    )

                # Metadata validation
                meta_path = os.path.join(v_dir, "metadata.json")
                if not os.path.exists(meta_path):
                    raise FileNotFoundError(f"metadata.json missing for deployed version '{deployed_version}'.")

                stat_meta = os.stat(meta_path)
                current_meta_sig = (stat_meta.st_mtime_ns, stat_meta.st_size)

                # Fast path: already loaded and valid, version matches, and metadata signature unchanged
                if (
                    not force_reload
                    and self.model is not None
                    and self._snapshot is not None
                    and self.current_deployed_version == deployed_version
                    and self.current_deployed_meta_signature == current_meta_sig
                ):
                    return self.model_version

                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)

                promo_status = meta.get("promotion_status")
                if promo_status != "deployed":
                    raise ValueError(
                        f"Model version '{deployed_version}' has status '{promo_status}', not 'deployed'. "
                        f"Candidate, validated, approved, or rejected models must never serve inference requests."
                    )

                # B-4.2: Enforce full registry verification before serving
                protected_versions = getattr(self.registry, "PROTECTED_IMMUTABLE_VERSIONS", {"APP_B_v1"})
                if deployed_version not in protected_versions:
                    # Non-baseline federated model: invoke verify_model_for_promotion
                    target_status_enum = ModelPromotionStatus.DEPLOYED if ModelPromotionStatus else "deployed"
                    ver_res = self.registry.verify_model_for_promotion(
                        version=deployed_version,
                        target_status=target_status_enum,
                        require_accountant_state=True,
                    )
                    if not (isinstance(ver_res, dict) and ver_res.get("verified") and ver_res.get("promotion_eligible")):
                        raise ValueError(
                            f"Deployed federated model '{deployed_version}' failed registry eligibility verification: {ver_res}"
                        )
                else:
                    # Baseline APP_B_v1: verify legitimate non-DP baseline integrity without modifying baseline
                    txt_path = os.path.join(v_dir, "model.txt")
                    pkl_path = os.path.join(v_dir, "model.pkl")
                    if not os.path.exists(txt_path) and not os.path.exists(pkl_path):
                        raise FileNotFoundError(f"Baseline model artifacts missing in {v_dir}")
                    dp_meta = meta.get("dp_metadata", {})
                    if dp_meta.get("dp_enabled") is True:
                        raise ValueError("Baseline model APP_B_v1 cannot claim dp_enabled=True.")

                # Load model artifact
                txt_path = os.path.join(v_dir, "model.txt")
                pkl_path = os.path.join(v_dir, "model.pkl")

                new_model = None
                is_booster = False

                if os.path.exists(txt_path):
                    new_model = lgb.Booster(model_file=txt_path)
                    is_booster = True
                elif os.path.exists(pkl_path):
                    with open(pkl_path, "rb") as f:
                        if _SafeModelUnpickler is not None:
                            new_model = _SafeModelUnpickler(f).load()
                        else:
                            new_model = pickle.load(f)
                    is_booster = isinstance(new_model, lgb.Booster)
                else:
                    raise FileNotFoundError(
                        f"No valid model artifact (model.txt or model.pkl) found for deployed version '{deployed_version}' in {v_dir}."
                    )

                # Validate feature schema: exactly 39 features required
                if is_booster:
                    n_features = new_model.num_feature()
                elif hasattr(new_model, "booster_"):
                    n_features = new_model.booster_.num_feature()
                elif hasattr(new_model, "n_features_in_"):
                    n_features = new_model.n_features_in_
                else:
                    n_features = 39

                if n_features != 39:
                    raise ValueError(
                        f"Model version '{deployed_version}' feature count ({n_features}) does not match expected 39 APP features."
                    )

                # Calibrated thresholds from metadata
                raw_th = meta.get("thresholds", {})
                if not raw_th or "strict_01_fpr" not in raw_th or "standard_10_fpr" not in raw_th:
                    raise ValueError(
                        f"Deployed model '{deployed_version}' metadata is missing required calibrated decision thresholds."
                    )

                strict_val = float(raw_th["strict_01_fpr"])
                standard_val = float(raw_th["standard_10_fpr"])

                if not (np.isfinite(strict_val) and np.isfinite(standard_val)):
                    raise ValueError(f"Non-finite thresholds in metadata for version '{deployed_version}'.")

                if not (0.0 < standard_val < strict_val <= 1.0):
                    raise ValueError(
                        f"Invalid calibrated threshold ordering for '{deployed_version}': "
                        f"standard ({standard_val}) must be < strict ({strict_val}) in (0, 1]."
                    )

                new_thresholds = {
                    "strict_01_fpr": strict_val,
                    "standard_10_fpr": standard_val,
                }

                # Publish atomic snapshot
                self._publish_snapshot_unlocked(
                    model=new_model,
                    is_booster=is_booster,
                    version=deployed_version,
                    thresholds=new_thresholds,
                    metadata=meta,
                    meta_signature=current_meta_sig,
                )

                logger.info(
                    f"[Predictor] Synchronized with registry: deployed_inference_version='{deployed_version}', "
                    f"strict_th={strict_val:.6f}, standard_th={standard_val:.6f}, is_booster={is_booster}"
                )
                return self.model_version

            except Exception:
                # B-4.4: Invalidate active cache on failed reload
                self._clear_cache_unlocked()
                raise

    def check_and_refresh(self) -> str:
        """
        Lightweight thread-safe check to determine if authoritative registry pointer
        or same-version metadata changed.
        If deployed_inference_version or metadata.json signature differs from currently cached state,
        reloads and verifies atomically.
        """
        if self.registry is None:
            return self.model_version

        idx = self.registry._load_index()
        target_version = idx.get("deployed_inference_version")
        if target_version != self.current_deployed_version:
            return self.sync_with_registry()

        # B-4.3: Same-version metadata change check
        if target_version is not None:
            try:
                v_dir = self.registry.get_version_dir(target_version)
                meta_path = os.path.join(v_dir, "metadata.json")
                if os.path.exists(meta_path):
                    stat_val = os.stat(meta_path)
                    current_sig = (stat_val.st_mtime_ns, stat_val.st_size)
                    if current_sig != self.current_deployed_meta_signature:
                        return self.sync_with_registry(force_reload=True)
            except Exception as e:
                logger.warning(f"Error checking metadata signature for '{target_version}': {e}")
                return self.sync_with_registry(force_reload=True)

        return self.model_version

    def switch_deployed_version(self, version_dir: str, version_name: str, thresholds: Dict[str, float] = None):
        """Explicitly loads a model version from a directory with optional thresholds."""
        with self._lock:
            try:
                txt_path = os.path.join(version_dir, "model.txt")
                pkl_path = os.path.join(version_dir, "model.pkl")

                if os.path.exists(txt_path):
                    new_model = lgb.Booster(model_file=txt_path)
                    is_booster = True
                elif os.path.exists(pkl_path):
                    with open(pkl_path, "rb") as f:
                        if _SafeModelUnpickler is not None:
                            new_model = _SafeModelUnpickler(f).load()
                        else:
                            new_model = pickle.load(f)
                    is_booster = isinstance(new_model, lgb.Booster)
                else:
                    raise FileNotFoundError(f"Model artifact not found in {version_dir}")

                new_thresholds = dict(self.thresholds)
                if thresholds:
                    st = thresholds.get("strict_01_fpr", DEFAULT_THRESHOLDS["strict_01_fpr"])
                    std = thresholds.get("standard_10_fpr", DEFAULT_THRESHOLDS["standard_10_fpr"])
                    new_thresholds = {
                        "strict_01_fpr": float(st),
                        "standard_10_fpr": float(std),
                    }

                self._publish_snapshot_unlocked(
                    model=new_model,
                    is_booster=is_booster,
                    version=version_name,
                    thresholds=new_thresholds,
                    metadata={"model_version": version_name},
                    meta_signature=None,
                )
            except Exception:
                self._clear_cache_unlocked()
                raise

    def prepare_features(self, item: TransactionInput) -> Tuple[pd.DataFrame, float]:
        data = item.model_dump()
        amount = float(data.get("amount", 0.0))

        # Check for non-finite numeric values
        for k, v in data.items():
            if isinstance(v, (float, int)) and not isinstance(v, bool):
                if not np.isfinite(v):
                    raise ValueError(f"Non-finite numeric value detected in field '{k}': {v}")

        # Automatic derivations for optional fields
        if data.get("round_amount_flag") is None:
            data["round_amount_flag"] = 1 if (amount >= 1000 and amount % 1000 == 0) else 0

        if data.get("first_time_payee") is None:
            data["first_time_payee"] = not bool(data.get("beneficiary_known", True))

        if data.get("customer_avg_transaction") is None:
            data["customer_avg_transaction"] = amount

        if data.get("customer_max_transaction") is None:
            data["customer_max_transaction"] = max(amount, data["customer_avg_transaction"])

        if data.get("amount_vs_average_ratio") is None:
            avg = data["customer_avg_transaction"]
            data["amount_vs_average_ratio"] = float(amount / (avg + 1e-5))

        # Normalize salary_band and employment_status aliases if supplied
        if data.get("salary_band") in SALARY_ALIASES:
            data["salary_band"] = SALARY_ALIASES[data["salary_band"]]
        if data.get("employment_status") in EMPLOYMENT_ALIASES:
            data["employment_status"] = EMPLOYMENT_ALIASES[data["employment_status"]]

        # Calculate feature availability coverage
        provided_keys = {k for k, v in item.model_dump(exclude_unset=True).items()}
        coverage = min(1.0, len(provided_keys.intersection(self.features)) / len(self.features))

        # Create 1-row DataFrame with exact 39 features in order
        row_dict = {f: [data.get(f)] for f in self.features}
        df = pd.DataFrame(row_dict)

        # Cast categoricals with exact vocabulary alignment
        for col in self.categoricals:
            if col in df.columns:
                if col in CATEGORICAL_VOCABS:
                    cat_type = pd.CategoricalDtype(categories=CATEGORICAL_VOCABS[col], ordered=False)
                    df[col] = df[col].astype(str)
                    mask = ~df[col].isin(CATEGORICAL_VOCABS[col])
                    if mask.any():
                        df.loc[mask, col] = np.nan
                    df[col] = df[col].astype(cat_type)
                else:
                    df[col] = df[col].astype("category")

        return df, coverage

    def identify_risk_drivers(self, item: TransactionInput, prob: float) -> List[str]:
        drivers = []
        if item.transfer_percentage_of_balance and item.transfer_percentage_of_balance >= 0.75:
            drivers.append(f"Critical balance depletion ({item.transfer_percentage_of_balance*100:.0f}% of total balance)")
        if item.round_amount_flag == 1 or (item.amount >= 1000 and item.amount % 1000 == 0):
            drivers.append(f"Suspicious round transfer amount (INR {item.amount:,.2f})")
        if item.cop_override:
            drivers.append("Confirmation of Payee (CoP) mismatch warning was manually bypassed by customer")
        if item.cop_result == "FAIL":
            drivers.append("Recipient account name did not match CoP bank registry")
        if item.call_before_transaction:
            drivers.append("Active phone call detected immediately prior to payment authorization (social engineering indicator)")
        if item.first_time_payee:
            drivers.append("First-time transfer to a new, unfamiliar beneficiary account")
        if item.transaction_velocity_1h and item.transaction_velocity_1h >= 3:
            drivers.append(f"Abnormal transaction burst velocity ({item.transaction_velocity_1h} transactions in past 60 min)")
        if item.beneficiary_risk_score and item.beneficiary_risk_score >= 0.7:
            drivers.append(f"High risk beneficiary profile score ({item.beneficiary_risk_score:.2f})")

        if not drivers and prob > 0.5:
            drivers.append("Composite behavioral anomaly score exceeds risk baseline")
        elif not drivers:
            drivers.append("No critical behavioral risk flags detected")

        return drivers

    def predict(self, item: TransactionInput) -> PredictionResponse:
        t0 = time.perf_counter()

        # B-4.1: Atomic inference snapshot capture under predictor lock
        with self._lock:
            if self.model is None:
                raise RuntimeError("Inference model is not loaded or ready.")

            if (
                self._snapshot is not None
                and self._snapshot.model is self.model
                and self._snapshot.model_version == self.model_version
                and self._snapshot.thresholds == self.thresholds
            ):
                snapshot = self._snapshot
            else:
                snapshot = ModelSnapshot(
                    model=self.model,
                    is_booster=self.is_booster,
                    model_version=self.model_version,
                    thresholds=self.thresholds,
                    metadata=self.metadata,
                )
                self._snapshot = snapshot

        # From this point forward, ONLY use immutable snapshot fields
        model = snapshot.model
        is_booster = snapshot.is_booster
        model_version = snapshot.model_version
        thresholds = snapshot.thresholds

        df, coverage = self.prepare_features(item)

        if is_booster:
            raw_prob = float(model.predict(df)[0])
        elif hasattr(model, "predict_proba"):
            raw_prob = float(model.predict_proba(df)[0, 1])
        elif hasattr(model, "booster_"):
            raw_prob = float(model.booster_.predict(df)[0])
        else:
            raw_prob = float(model.predict(df)[0])

        if not np.isfinite(raw_prob):
            raise RuntimeError(f"Model generated non-finite fraud probability: {raw_prob}")

        raw_prob = max(0.0, min(1.0, raw_prob))
        inference_ms = (time.perf_counter() - t0) * 1000.0

        th_strict = thresholds.get("strict_01_fpr", DEFAULT_THRESHOLDS["strict_01_fpr"])
        th_standard = thresholds.get("standard_10_fpr", DEFAULT_THRESHOLDS["standard_10_fpr"])

        flagged_strict = bool(raw_prob >= th_strict)
        flagged_std = bool(raw_prob >= th_standard)

        if flagged_strict:
            risk_level = "CRITICAL_FRAUD"
            decision = "BLOCK_IMMEDIATE"
        elif flagged_std:
            risk_level = "ELEVATED_RISK"
            decision = "STEP_UP_AUTH_REQUIRED"
        else:
            risk_level = "LOW_RISK"
            decision = "ALLOW"

        drivers = self.identify_risk_drivers(item, raw_prob)

        return PredictionResponse(
            transaction_id=item.transaction_id or "TXN_AUTO",
            model="APP_MODEL_B_ABLATED",
            model_version=model_version,
            fraud_probability=round(raw_prob, 6),
            prediction=1 if flagged_strict else 0,
            risk_level=risk_level,
            flagged_strict_01_fpr=flagged_strict,
            flagged_standard_10_fpr=flagged_std,
            decision=decision,
            thresholds=thresholds,
            feature_coverage=round(coverage, 4),
            key_risk_drivers=drivers,
            inference_time_ms=round(inference_ms, 2)
        )
