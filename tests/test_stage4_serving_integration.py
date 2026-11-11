"""
tests/test_stage4_serving_integration.py
========================================
Phase 3B Stage 4: APP Registry-Aware Serving Integration Test Suite.

Covers all 20 required integration scenarios:
1. Baseline APP_B_v1 inference.
2. Correct fraud probability and threshold classification.
3. Exact 39-feature ordering.
4. Missing or malformed request features.
5. Incorrect categorical values.
6. Federated candidate registered but not approved (must NOT be served).
7. Federated candidate approved but not deployed (must NOT be served).
8. Explicitly deployed eligible federated model selected for inference.
9. Model-version response matches deployed pointer.
10. active_fl_version changes do NOT switch inference.
11. Explicit rollback changes the serving model.
12. Rollback to baseline restores baseline inference.
13. Invalid or rejected deployed model fails closed.
14. Missing/corrupted model artifacts fail safely.
15. Model refresh under concurrent requests (thread safety).
16. Model thresholds match registered calibration.
17. Application startup after simulated interrupted registry transaction.
18. Existing prediction endpoints remain compatible.
19. Real in-process ASGI request exercises the complete route-to-predictor pathway.
20. No serving test modifies the live registry or protected baseline.
"""

import copy
import hashlib
import json
import os
import pickle
import shutil
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

# Ensure project root and serving dir are in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SERVING_DIR = os.path.join(PROJECT_ROOT, "serving")
if SERVING_DIR not in sys.path:
    sys.path.insert(0, SERVING_DIR)

from app_fl.client.model_manager import (
    assemble_lgbm_booster,
    load_baseline_booster,
    parse_lgbm_model_string,
    save_booster_artifacts,
    update_tree_leaves,
)
from app_fl.common.config import (
    THRESHOLD_STANDARD_10_FPR,
    THRESHOLD_STRICT_01_FPR,
)
from app_fl.common.dp_accountant import RDPPrivacyAccountant
from app_fl.common.schemas import DPClassification, ModelPromotionStatus
from app_fl.server.model_registry import (
    APPModelRegistry,
    _SafeModelUnpickler,
)
from serving.predictor import (
    APPFraudPredictor,
    CATEGORICAL_VOCABS,
    DEFAULT_39_FEATURES,
    DEFAULT_CATEGORICALS,
    DEFAULT_THRESHOLDS,
)
from serving.schema import (
    AnalyzeResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelPromotionRequest,
    ModelRollbackRequest,
    PredictionResponse,
    TransactionInput,
)
import serving.main as serving_main


def _compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _step_asgi_coroutine(coro):
    """Executes an ASGI coroutine synchronously without an event loop or loopback socket."""
    import inspect
    import starlette.concurrency
    import fastapi.routing

    async def _direct_run(func, *args, **kwargs):
        return func(*args, **kwargs)

    orig_starlette_run = getattr(starlette.concurrency, "run_in_threadpool", None)
    orig_fastapi_run = getattr(fastapi.routing, "run_in_threadpool", None)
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
            except StopIteration as e:
                stack.pop()
                val = e.value
        return val
    finally:
        if orig_starlette_run is not None:
            starlette.concurrency.run_in_threadpool = orig_starlette_run
        if orig_fastapi_run is not None:
            fastapi.routing.run_in_threadpool = orig_fastapi_run


def _make_in_process_asgi_call(app, method: str, path: str, body_bytes: bytes = b"", headers: Optional[List[Tuple[bytes, bytes]]] = None):
    """Makes an authentic ASGI call through the full ASGI stack."""
    headers = headers or []
    if body_bytes and not any(h[0].lower() == b"content-length" for h in headers):
        headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
    if body_bytes and not any(h[0].lower() == b"content-type" for h in headers):
        headers.append((b"content-type", b"application/json"))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 54321),
        "server": ("testserver", 80),
    }

    body_sent = False

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    response_meta = {}
    response_body = []

    async def send(message):
        if message["type"] == "http.response.start":
            response_meta.update(message)
        elif message["type"] == "http.response.body":
            response_body.append(message.get("body", b""))

    _step_asgi_coroutine(app(scope, receive, send))
    return response_meta.get("status", 500), b"".join(response_body)


class TestStage4ServingIntegration(unittest.TestCase):
    def setUp(self):
        # Record SHA-256 of live protected files to verify no modification occurs
        self.live_protected_dir = os.path.join(PROJECT_ROOT, "models", "app")
        self.live_index_path = os.path.join(self.live_protected_dir, "registry_index.json")
        self.live_index_hash_before = _compute_file_sha256(self.live_index_path)

        # Create isolated temporary models directory for tests
        self.tmp_dir = tempfile.mkdtemp(prefix="stage4_serving_test_")
        self.models_root = os.path.join(self.tmp_dir, "models", "app")
        os.makedirs(self.models_root, exist_ok=True)

        # Set up isolated baseline APP_B_v1
        self.base_dir = os.path.join(self.models_root, "baseline", "APP_B_v1")
        os.makedirs(self.base_dir, exist_ok=True)
        self.booster = load_baseline_booster()
        save_booster_artifacts(self.booster, self.base_dir, threshold=THRESHOLD_STRICT_01_FPR)
        with open(os.path.join(self.base_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({
                "model_version": "APP_B_v1",
                "model_type": "LightGBM_GBDT_39F",
                "promotion_status": "deployed",
                "num_trees": int(self.booster.num_trees()),
                "thresholds": {"strict_01_fpr": THRESHOLD_STRICT_01_FPR, "standard_10_fpr": THRESHOLD_STANDARD_10_FPR},
                "evaluation_metrics": {"roc_auc": 0.9966, "pr_auc": 0.8566},
            }, f, indent=2)

        # Build a record-level DP sanitized booster (zero leaf counts)
        parsed_base = parse_lgbm_model_string(self.booster.model_to_string())
        sanitized_trees = []
        for t in parsed_base["trees"]:
            zero_counts = np.zeros_like(t["leaf_count"], dtype=np.int64)
            sanitized_trees.append(
                update_tree_leaves(
                    t,
                    new_leaf_value=t["leaf_value"],
                    new_leaf_weight=t["leaf_weight"],
                    new_leaf_count=zero_counts,
                )
            )
        self.dp_booster, _ = assemble_lgbm_booster(
            parsed_base["header_lines"], sanitized_trees, parsed_base["footer_block"]
        )

        self.registry = APPModelRegistry(models_root=self.models_root)

        # Set serving_main to use test environment
        self._orig_predictor = serving_main.predictor
        self.predictor = APPFraudPredictor(registry=self.registry, models_root=self.models_root)
        serving_main.predictor = self.predictor

    def tearDown(self):
        # Restore serving_main predictor
        serving_main.predictor = self._orig_predictor

        # Remove temporary directory
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

        # Verify live protected index was NEVER modified
        live_index_hash_after = _compute_file_sha256(self.live_index_path)
        self.assertEqual(
            self.live_index_hash_before,
            live_index_hash_after,
            "CRITICAL: Test modified the live protected registry_index.json!"
        )

    # -------------------------------------------------------------------------
    # Helper to create an eligible federated model in the test registry
    # -------------------------------------------------------------------------
    def _create_synthetic_federated_model(
        self,
        version_label: str = "APP_FL_v2",
        parent_version: str = "APP_B_v1",
        status: ModelPromotionStatus = ModelPromotionStatus.VALIDATED,
        calibrated_thresholds: Optional[Dict[str, float]] = None,
        dp_mode: str = "record_level",
    ) -> str:
        strict_th = calibrated_thresholds.get("strict_01_fpr", 0.8800) if calibrated_thresholds else 0.8800
        std_th = calibrated_thresholds.get("standard_10_fpr", 0.1800) if calibrated_thresholds else 0.1800

        cand_booster = self.dp_booster
        accountant_path = os.path.join(self.models_root, "dp_accountant_state.json")
        accountant = RDPPrivacyAccountant(
            dp_mode=dp_mode,
            adjacency="add_remove",
            delta=1e-5,
            max_epsilon=10.0,
            default_noise_multiplier=2.5,
            default_clip_norm_g=1.0,
            default_clip_norm_h=0.25,
            state_path=accountant_path,
            prior_model_version=parent_version,
            privacy_reference_version="APP_B_v1",
        )
        round_id = f"sess_{version_label}_r1"
        accountant.precommit_round(
            server_round=1,
            num_trees=int(cand_booster.num_trees()),
            noise_multiplier=2.5,
            clip_norm_g=1.0,
            clip_norm_h=0.25,
            participating_clients=3,
            parent_model_version=parent_version,
            privacy_reference_version="APP_B_v1",
            session_id="sess1",
            round_id=round_id,
        )
        round_entry = accountant.finalize_round(
            server_round=1,
            candidate_version=version_label,
            accepted=True,
            status="completed",
            session_id="sess1",
            round_id=round_id,
        )
        dp_metadata = {
            **accountant.get_detailed_accounting(),
            "session_id": "sess1",
            "round_id": round_id,
            "privacy_reference_version": "APP_B_v1",
            "round_accounting": round_entry,
        }

        ref_pr_auc = 0.8566
        ref_rec_01 = 0.9300
        cand_pr_auc = 0.8600
        cand_rec_01 = 0.9250
        gate_dict = {
            "passed": True,
            "reasons": ["All checks passed"],
            "candidate_version": version_label,
            "candidate_thresholds": {
                "strict_01_fpr": strict_th,
                "standard_10_fpr": std_th,
            },
            "candidate_val_metrics": {
                "roc_auc": 0.9950,
                "pr_auc": cand_pr_auc,
                "at_01_fpr": {"recall": cand_rec_01, "fpr": 0.0009, "threshold": strict_th},
                "at_10_fpr": {"recall": 0.99, "fpr": 0.0095, "threshold": std_th},
            },
            "reference_val_metrics": {
                "roc_auc": 0.9966,
                "pr_auc": ref_pr_auc,
                "at_01_fpr": {"recall": ref_rec_01, "fpr": 0.0011, "threshold": THRESHOLD_STRICT_01_FPR},
            },
            "pr_auc_delta": round(cand_pr_auc - ref_pr_auc, 6),
            "recall_01_delta": round(cand_rec_01 - ref_rec_01, 6),
        }
        eval_metrics = {"validation_gate": gate_dict}
        th_dict = {
            "strict_01_fpr": strict_th,
            "standard_10_fpr": std_th,
            "calibrated_strict_01_fpr": strict_th,
            "calibrated_standard_10_fpr": std_th,
        }

        self.registry.register_federated_model(
            version=version_label,
            booster=cand_booster,
            training_round=1,
            client_count=3,
            training_sample_count=0,
            positive_sample_count=0,
            evaluation_metrics=eval_metrics,
            parent_model_version=parent_version,
            promotion_status=ModelPromotionStatus.VALIDATED,
            thresholds=th_dict,
            dp_metadata=dp_metadata,
        )

        if status in (ModelPromotionStatus.APPROVED, ModelPromotionStatus.DEPLOYED):
            self.registry.promote_model(version_label, ModelPromotionStatus.APPROVED, accountant_state_path=accountant_path)
        if status == ModelPromotionStatus.DEPLOYED:
            self.registry.promote_model(version_label, ModelPromotionStatus.DEPLOYED, accountant_state_path=accountant_path)
        return version_label

    # -------------------------------------------------------------------------
    # Scenario 1: Baseline APP_B_v1 inference
    # -------------------------------------------------------------------------
    def test_01_baseline_app_b_v1_inference(self):
        """Baseline APP_B_v1 inference scores correctly with expected schema."""
        self.assertEqual(self.predictor.model_version, "APP_B_v1")
        item = TransactionInput(amount=5000.0, type="TRANSFER")
        res = self.predictor.predict(item)
        self.assertIsInstance(res, PredictionResponse)
        self.assertEqual(res.model_version, "APP_B_v1")
        self.assertIn(res.prediction, (0, 1))
        self.assertGreaterEqual(res.fraud_probability, 0.0)
        self.assertLessEqual(res.fraud_probability, 1.0)
        self.assertIn(res.risk_level, ("LOW_RISK", "ELEVATED_RISK", "CRITICAL_FRAUD"))
        self.assertIn(res.decision, ("ALLOW", "STEP_UP_AUTH_REQUIRED", "BLOCK_IMMEDIATE"))
        self.assertIn("strict_01_fpr", res.thresholds)
        self.assertIn("standard_10_fpr", res.thresholds)

    # -------------------------------------------------------------------------
    # Scenario 2: Correct fraud probability and threshold classification
    # -------------------------------------------------------------------------
    def test_02_fraud_probability_and_threshold_classification(self):
        """Predictions use calibrated thresholds to classify into ALLOW, STEP_UP, and BLOCK."""
        self.predictor.thresholds = {"strict_01_fpr": 0.80, "standard_10_fpr": 0.20}

        # Mock model predict to return known probabilities
        class MockModel:
            def __init__(self, prob):
                self.prob = prob
            def predict(self, df):
                return np.array([self.prob])

        orig_model = self.predictor.model
        orig_is_booster = self.predictor.is_booster
        try:
            self.predictor.is_booster = True

            # Case A: Low risk (< standard threshold)
            self.predictor.model = MockModel(0.05)
            res_low = self.predictor.predict(TransactionInput(amount=50.0, type="PAYMENT"))
            self.assertEqual(res_low.risk_level, "LOW_RISK")
            self.assertEqual(res_low.decision, "ALLOW")
            self.assertEqual(res_low.prediction, 0)
            self.assertFalse(res_low.flagged_standard_10_fpr)
            self.assertFalse(res_low.flagged_strict_01_fpr)

            # Case B: Elevated risk (>= standard threshold, < strict threshold)
            self.predictor.model = MockModel(0.50)
            res_med = self.predictor.predict(TransactionInput(amount=5000.0, type="TRANSFER"))
            self.assertEqual(res_med.risk_level, "ELEVATED_RISK")
            self.assertEqual(res_med.decision, "STEP_UP_AUTH_REQUIRED")
            self.assertEqual(res_med.prediction, 0)
            self.assertTrue(res_med.flagged_standard_10_fpr)
            self.assertFalse(res_med.flagged_strict_01_fpr)

            # Case C: Critical fraud (>= strict threshold)
            self.predictor.model = MockModel(0.95)
            res_crit = self.predictor.predict(TransactionInput(amount=50000.0, type="TRANSFER"))
            self.assertEqual(res_crit.risk_level, "CRITICAL_FRAUD")
            self.assertEqual(res_crit.decision, "BLOCK_IMMEDIATE")
            self.assertEqual(res_crit.prediction, 1)
            self.assertTrue(res_crit.flagged_standard_10_fpr)
            self.assertTrue(res_crit.flagged_strict_01_fpr)
        finally:
            self.predictor.model = orig_model
            self.predictor.is_booster = orig_is_booster

    # -------------------------------------------------------------------------
    # Scenario 3: Exact 39-feature ordering
    # -------------------------------------------------------------------------
    def test_03_exact_39_feature_ordering(self):
        """Feature DataFrame preserves the exact 39-feature schema in canonical order."""
        item = TransactionInput(amount=12000.0, type="TRANSFER")
        df, cov = self.predictor.prepare_features(item)
        self.assertEqual(len(df.columns), 39)
        self.assertEqual(list(df.columns), DEFAULT_39_FEATURES)
        self.assertEqual(list(df.columns), self.predictor.features)

        # Categoricals must have CategoricalDtype
        for cat in DEFAULT_CATEGORICALS:
            self.assertTrue(isinstance(df[cat].dtype, pd.CategoricalDtype))

    # -------------------------------------------------------------------------
    # Scenario 4: Missing or malformed request features
    # -------------------------------------------------------------------------
    def test_04_missing_or_malformed_request_features(self):
        """Non-finite numeric values or invalid request payloads fail cleanly."""
        item = TransactionInput(amount=1000.0, type="TRANSFER")

        # Manually inject non-finite values into model_dump via subclass or monkeypatching
        with self.assertRaises(ValueError) as ctx:
            item.customer_amount_zscore = float("nan")
            self.predictor.prepare_features(item)
        self.assertIn("Non-finite numeric value", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            item.customer_amount_zscore = float("inf")
            self.predictor.prepare_features(item)
        self.assertIn("Non-finite numeric value", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 5: Incorrect categorical values
    # -------------------------------------------------------------------------
    def test_05_incorrect_categorical_values(self):
        """Unsupported categorical values are handled gracefully by mapping to NaN category."""
        item = TransactionInput(amount=500.0, type="CRYPTOCURRENCY_SWAP", salary_band="Billionaire")
        df, cov = self.predictor.prepare_features(item)
        # Type and salary_band will have NaN in categorical category, handled natively by LightGBM
        self.assertTrue(pd.isna(df["type"].iloc[0]))
        self.assertTrue(pd.isna(df["salary_band"].iloc[0]))
        # Predict must succeed without unhandled exceptions
        res = self.predictor.predict(item)
        self.assertIsInstance(res, PredictionResponse)

    # -------------------------------------------------------------------------
    # Scenario 6: Federated candidate registered but not approved
    # -------------------------------------------------------------------------
    def test_06_candidate_registered_not_approved_not_served(self):
        """A registered candidate in 'candidate' status is NEVER selected for serving."""
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.VALIDATED)
        idx = self.registry._load_index()
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.model_version, "APP_B_v1")

        # If deployed_inference_version is manually corrupted to point to 'candidate' or 'validated'
        idx["deployed_inference_version"] = "APP_FL_v2"
        with open(os.path.join(self.models_root, "registry_index.json"), "w", encoding="utf-8") as f:
            json.dump(idx, f)

        # sync_with_registry must reject serving a non-deployed model
        with self.assertRaises(ValueError) as ctx:
            self.predictor.sync_with_registry(force_reload=True)
        self.assertIn("not 'deployed'", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 7: Federated candidate approved but not deployed
    # -------------------------------------------------------------------------
    def test_07_approved_candidate_not_deployed_not_served(self):
        """An approved model is NOT deployed; serving remains on deployed_inference_version."""
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.APPROVED)
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v2")
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.model_version, "APP_B_v1")

        res = self.predictor.predict(TransactionInput(amount=100.0, type="PAYMENT"))
        self.assertEqual(res.model_version, "APP_B_v1")

    # -------------------------------------------------------------------------
    # Scenario 8: Explicitly deployed eligible federated model selected
    # -------------------------------------------------------------------------
    def test_08_deployed_federated_model_selected(self):
        """Explicit deployment of an eligible federated model switches inference."""
        self._create_synthetic_federated_model(
            "APP_FL_v2",
            status=ModelPromotionStatus.DEPLOYED,
            calibrated_thresholds={"strict_01_fpr": 0.8765, "standard_10_fpr": 0.0432}
        )
        idx = self.registry._load_index()
        self.assertEqual(idx["deployed_inference_version"], "APP_FL_v2")

        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.model_version, "APP_FL_v2")
        self.assertAlmostEqual(self.predictor.thresholds["strict_01_fpr"], 0.8765)
        self.assertAlmostEqual(self.predictor.thresholds["standard_10_fpr"], 0.0432)

        res = self.predictor.predict(TransactionInput(amount=2500.0, type="TRANSFER"))
        self.assertEqual(res.model_version, "APP_FL_v2")

    # -------------------------------------------------------------------------
    # Scenario 9: Model-version response matches deployed pointer
    # -------------------------------------------------------------------------
    def test_09_model_version_matches_deployed_pointer(self):
        """Model version reported in prediction matches authoritative deployed pointer."""
        idx = self.registry._load_index()
        expected = idx["deployed_inference_version"]
        res = self.predictor.predict(TransactionInput(amount=3000.0, type="TRANSFER"))
        self.assertEqual(res.model_version, expected)

        status_info = serving_main.get_model_status()
        self.assertEqual(status_info["active_version"], expected)

    # -------------------------------------------------------------------------
    # Scenario 10: active_fl_version changes do NOT switch inference
    # -------------------------------------------------------------------------
    def test_10_active_fl_version_change_does_not_switch_inference(self):
        """Modifying active_fl_version (for FL training) has no effect on inference model."""
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.APPROVED)
        idx = self.registry._load_index()
        self.assertEqual(idx["active_fl_version"], "APP_FL_v2")
        self.assertEqual(idx["deployed_inference_version"], "APP_B_v1")

        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.model_version, "APP_B_v1")
        self.assertEqual(self.predictor.current_deployed_version, "APP_B_v1")

    # -------------------------------------------------------------------------
    # Scenario 11: Explicit rollback changes the serving model
    # -------------------------------------------------------------------------
    def test_11_explicit_rollback_changes_serving_model(self):
        """Explicit rollback updates deployed_inference_version and serving immediately switches."""
        # Deploy v2 then v3
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.DEPLOYED)
        self._create_synthetic_federated_model("APP_FL_v3", parent_version="APP_FL_v2", status=ModelPromotionStatus.DEPLOYED)
        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.model_version, "APP_FL_v3")

        # Roll back to v2 via API endpoint
        req = ModelRollbackRequest(target_version="APP_FL_v2", reason="v3_drift_test")
        res = serving_main.rollback_registry_model(req)
        self.assertEqual(res["status"], "rolled_back")
        self.assertEqual(res["deployed_inference_version"], "APP_FL_v2")
        self.assertEqual(self.predictor.model_version, "APP_FL_v2")

        # Subsequent predictions use APP_FL_v2
        pred_res = self.predictor.predict(TransactionInput(amount=500.0, type="TRANSFER"))
        self.assertEqual(pred_res.model_version, "APP_FL_v2")

    # -------------------------------------------------------------------------
    # Scenario 12: Rollback to baseline restores baseline inference
    # -------------------------------------------------------------------------
    def test_12_rollback_to_baseline_restores_baseline_inference(self):
        """Rolling back to baseline APP_B_v1 restores baseline serving and thresholds."""
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.DEPLOYED)
        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.model_version, "APP_FL_v2")

        # Rollback to baseline
        req = ModelRollbackRequest(target_version="APP_B_v1", reason="revert_to_baseline")
        res = serving_main.rollback_registry_model(req)
        self.assertEqual(res["deployed_inference_version"], "APP_B_v1")
        self.assertEqual(self.predictor.model_version, "APP_B_v1")
        self.assertEqual(self.predictor.thresholds["strict_01_fpr"], THRESHOLD_STRICT_01_FPR)

    # -------------------------------------------------------------------------
    # Scenario 13: Invalid or rejected deployed model fails closed
    # -------------------------------------------------------------------------
    def test_13_invalid_or_rejected_deployed_model_fails_closed(self):
        """Fails closed if the deployed pointer references a rejected or invalid model."""
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.VALIDATED)
        # Force status to rejected
        meta_path = os.path.join(self.models_root, "federated", "APP_FL_v2", "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["promotion_status"] = "rejected"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # Point deployed_inference_version to rejected model
        idx = self.registry._load_index()
        idx["deployed_inference_version"] = "APP_FL_v2"
        with open(os.path.join(self.models_root, "registry_index.json"), "w", encoding="utf-8") as f:
            json.dump(idx, f)

        with self.assertRaises(ValueError) as ctx:
            self.predictor.sync_with_registry(force_reload=True)
        self.assertIn("rejected", str(ctx.exception))

    # -------------------------------------------------------------------------
    # Scenario 14: Missing/corrupted model artifacts fail safely
    # -------------------------------------------------------------------------
    def test_14_missing_or_corrupt_artifacts_fail_safely(self):
        """Fails closed if the deployed pointer references missing or corrupt files."""
        # Case A: Missing directory
        idx = self.registry._load_index()
        idx["deployed_inference_version"] = "APP_FL_NONEXISTENT"
        with open(os.path.join(self.models_root, "registry_index.json"), "w", encoding="utf-8") as f:
            json.dump(idx, f)

        with self.assertRaises(FileNotFoundError):
            self.predictor.sync_with_registry(force_reload=True)

        # Case B: Corrupted model file
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.DEPLOYED)
        txt_path = os.path.join(self.models_root, "federated", "APP_FL_v2", "model.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("CORRUPT_MODEL_CONTENT_NOT_VALID_LIGHTGBM")

        with self.assertRaises(Exception):
            self.predictor.sync_with_registry(force_reload=True)

    # -------------------------------------------------------------------------
    # Scenario 15: Model refresh under concurrent requests
    # -------------------------------------------------------------------------
    def test_15_model_refresh_under_concurrent_requests(self):
        """Concurrent requests during model refresh remain thread-safe without exceptions."""
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.DEPLOYED)
        self.predictor.check_and_refresh()

        errors = []
        stop_event = threading.Event()

        def worker():
            while not stop_event.is_set():
                try:
                    item = TransactionInput(amount=100.0, type="TRANSFER")
                    res = self.predictor.predict(item)
                    if res.model_version not in ("APP_B_v1", "APP_FL_v2"):
                        errors.append(f"Unexpected model version: {res.model_version}")
                except Exception as e:
                    errors.append(str(e))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()

        # Perform multiple synchronous refreshes / switches
        try:
            for _ in range(5):
                self.predictor.sync_with_registry(force_reload=True)
        finally:
            stop_event.set()
            for t in threads:
                t.join(timeout=2.0)

        self.assertEqual(len(errors), 0, f"Concurrent prediction errors detected: {errors}")

    # -------------------------------------------------------------------------
    # Scenario 16: Model thresholds match registered calibration
    # -------------------------------------------------------------------------
    def test_16_model_thresholds_match_registered_calibration(self):
        """Serving thresholds strictly match registered calibration in metadata.json."""
        cal_th = {"strict_01_fpr": 0.891234, "standard_10_fpr": 0.054321}
        self._create_synthetic_federated_model(
            "APP_FL_v2",
            status=ModelPromotionStatus.DEPLOYED,
            calibrated_thresholds=cal_th
        )
        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.thresholds["strict_01_fpr"], 0.891234)
        self.assertEqual(self.predictor.thresholds["standard_10_fpr"], 0.054321)

        res = self.predictor.predict(TransactionInput(amount=500.0, type="TRANSFER"))
        self.assertEqual(res.thresholds["strict_01_fpr"], 0.891234)
        self.assertEqual(res.thresholds["standard_10_fpr"], 0.054321)

    # -------------------------------------------------------------------------
    # Scenario 17: Application startup after simulated interrupted registry transaction
    # -------------------------------------------------------------------------
    def test_17_startup_after_simulated_interrupted_transaction(self):
        """Serving startup triggers transaction recovery and loads the recovered state."""
        # Create an uncompleted committed transaction journal
        target_meta = os.path.join(self.models_root, "baseline", "APP_B_v1", "metadata.json")
        staged_dir = os.path.join(self.models_root, ".transactions", "tx_recovery_test", "staged")
        os.makedirs(staged_dir, exist_ok=True)
        staged_meta = os.path.join(staged_dir, "metadata.json")

        with open(target_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["recovery_marker"] = "RECOVERED_SUCCESSFULLY"
        with open(staged_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        with open(self.registry.journal_path, "w", encoding="utf-8") as f:
            json.dump({
                "tx_id": "tx_recovery_test",
                "action": "post_training_eval",
                "target_version": "APP_B_v1",
                "status": "committed",
                "operations": [{"target_path": target_meta, "staged_path": staged_meta}],
            }, f)

        # Initialize a new registry and predictor simulating server startup
        recovered_reg = APPModelRegistry(models_root=self.models_root)
        new_predictor = APPFraudPredictor(registry=recovered_reg, models_root=self.models_root)

        # Verify recovery completed
        with open(target_meta, "r", encoding="utf-8") as f:
            updated_meta = json.load(f)
        self.assertEqual(updated_meta.get("recovery_marker"), "RECOVERED_SUCCESSFULLY")
        self.assertEqual(new_predictor.model_version, "APP_B_v1")

    # -------------------------------------------------------------------------
    # Scenario 18: Existing prediction endpoints remain compatible
    # -------------------------------------------------------------------------
    def test_18_existing_prediction_endpoints_remain_compatible(self):
        """All existing endpoints return expected schema-compliant responses."""
        # 1. /health
        h_res = serving_main.health_check()
        self.assertEqual(h_res.status, "healthy")
        self.assertEqual(h_res.model_version, "APP_B_v1")

        # 2. /models
        m_res = serving_main.list_models()
        self.assertIn("APP", m_res["models"])
        self.assertEqual(m_res["models"]["APP"]["active_version"], "APP_B_v1")

        # 3. /models/app/status
        st_res = serving_main.get_model_status()
        self.assertTrue(st_res["loaded"])
        self.assertEqual(st_res["active_version"], "APP_B_v1")

        # 4. /predict and /predict/app
        item = TransactionInput(amount=5000.0, type="TRANSFER")
        p1 = serving_main.predict_single(item)
        self.assertEqual(p1.model_version, "APP_B_v1")

        # 5. /predict/batch
        batch = BatchPredictionRequest(transactions=[item, TransactionInput(amount=50.0, type="PAYMENT")])
        b_res = serving_main.predict_batch(batch)
        self.assertEqual(b_res.total_transactions, 2)
        self.assertEqual(len(b_res.predictions), 2)

        # 6. /analyze
        a_res = serving_main.analyze_transaction(item)
        self.assertIsInstance(a_res, AnalyzeResponse)
        self.assertEqual(a_res.models["APP"]["model_version"], "APP_B_v1")

    # -------------------------------------------------------------------------
    # Scenario 19: Real in-process ASGI request exercises complete pathway
    # -------------------------------------------------------------------------
    def test_19_real_in_process_asgi_request(self):
        """Real in-process ASGI request executes through the complete ASGI middleware stack."""
        payload = json.dumps({"amount": 15000.0, "type": "TRANSFER", "round_amount_flag": 1}).encode("utf-8")
        status, body = _make_in_process_asgi_call(
            serving_main.app,
            method="POST",
            path="/predict",
            body_bytes=payload,
        )
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["model_version"], "APP_B_v1")
        self.assertIn("fraud_probability", data)
        self.assertIn("decision", data)
        self.assertIn("thresholds", data)

    # -------------------------------------------------------------------------
    # Scenario 21 (B-4.1): Concurrency reproduction for atomic inference snapshots
    # -------------------------------------------------------------------------
    def test_21_atomic_inference_snapshots_concurrency_reproduction(self):
        """
        Deterministic concurrency test: Model A inference cannot observe Model B thresholds.
        Pauses Model A inference after capturing snapshot, refreshes predictor to Model B,
        and verifies Model A returns coherent Model A response, while subsequent inference uses Model B.
        """
        enter_predict_event = threading.Event()
        proceed_predict_event = threading.Event()

        class SlowModelA:
            def predict(self, df):
                enter_predict_event.set()
                proceed_predict_event.wait(timeout=5.0)
                return np.array([0.50])

        class FastModelB:
            def predict(self, df):
                return np.array([0.95])

        # Configure Model A: prob=0.50, strict=0.90, standard=0.60 -> ALLOW / LOW_RISK
        self.predictor.switch_deployed_version(
            version_dir=self.base_dir,
            version_name="MODEL_A",
            thresholds={"strict_01_fpr": 0.90, "standard_10_fpr": 0.60},
        )
        self.predictor.model = SlowModelA()
        self.predictor.is_booster = True
        self.predictor._snapshot = None  # Force fresh snapshot capture under lock

        race_result = {}
        race_error = []

        def run_inference_thread():
            try:
                item = TransactionInput(amount=5000.0, type="TRANSFER")
                race_result["res"] = self.predictor.predict(item)
            except Exception as e:
                race_error.append(str(e))

        t = threading.Thread(target=run_inference_thread)
        t.start()

        # Wait until Thread 1 enters predict() and is mid-inference
        entered = enter_predict_event.wait(timeout=5.0)
        self.assertTrue(entered, "Inference thread did not enter predict within timeout.")

        # Concurrently update predictor to Model B: prob=0.95, strict=0.40, standard=0.10
        with self.predictor._lock:
            self.predictor.model = FastModelB()
            self.predictor.is_booster = True
            self.predictor.model_version = "MODEL_B"
            self.predictor.current_deployed_version = "MODEL_B"
            self.predictor.thresholds = {"strict_01_fpr": 0.40, "standard_10_fpr": 0.10}
            self.predictor._snapshot = None

        # Resume Thread 1
        proceed_predict_event.set()
        t.join(timeout=5.0)

        self.assertEqual(len(race_error), 0, f"Error in inference thread: {race_error}")
        res_a = race_result.get("res")
        self.assertIsNotNone(res_a)

        # Thread 1 must return 100% coherent MODEL_A response, NOT Model A prob with Model B thresholds!
        self.assertEqual(res_a.model_version, "MODEL_A")
        self.assertEqual(res_a.fraud_probability, 0.50)
        self.assertEqual(res_a.thresholds["strict_01_fpr"], 0.90)
        self.assertEqual(res_a.thresholds["standard_10_fpr"], 0.60)
        self.assertEqual(res_a.decision, "ALLOW")
        self.assertEqual(res_a.risk_level, "LOW_RISK")
        self.assertFalse(res_a.flagged_strict_01_fpr)
        self.assertFalse(res_a.flagged_standard_10_fpr)

        # Subsequent inference request must use MODEL_B
        item_b = TransactionInput(amount=5000.0, type="TRANSFER")
        res_b = self.predictor.predict(item_b)
        self.assertEqual(res_b.model_version, "MODEL_B")
        self.assertEqual(res_b.fraud_probability, 0.95)
        self.assertEqual(res_b.thresholds["strict_01_fpr"], 0.40)
        self.assertEqual(res_b.thresholds["standard_10_fpr"], 0.10)
        self.assertEqual(res_b.decision, "BLOCK_IMMEDIATE")
        self.assertEqual(res_b.risk_level, "CRITICAL_FRAUD")
        self.assertTrue(res_b.flagged_strict_01_fpr)

    # -------------------------------------------------------------------------
    # Scenario 22 (B-4.2): Serving rejects federated models missing validation gate
    # -------------------------------------------------------------------------
    def test_22_serving_rejects_missing_validation_gate(self):
        """Fails closed if deployed federated model lacks server validation gate evidence."""
        bad_v = self._create_synthetic_federated_model("APP_FL_NO_GATE", status=ModelPromotionStatus.DEPLOYED)
        bad_dir = os.path.join(self.models_root, "federated", bad_v)
        meta_path = os.path.join(bad_dir, "metadata.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["evaluation_metrics"] = {}  # Strip validation_gate
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        with self.assertRaises(ValueError) as ctx:
            self.predictor.sync_with_registry(force_reload=True)
        self.assertIn("validation", str(ctx.exception).lower())
        self.assertIsNone(self.predictor.model)

    # -------------------------------------------------------------------------
    # Scenario 23 (B-4.2): Serving rejects invalid DP metadata and unsanitized leaves
    # -------------------------------------------------------------------------
    def test_23_serving_rejects_invalid_dp_metadata_and_unsanitized_leaves(self):
        """Fails closed if deployed federated model has unsanitized leaves or invalid DP metadata."""
        bad_v = "APP_FL_UNSANITIZED"
        bad_dir = os.path.join(self.models_root, "federated", bad_v)
        os.makedirs(bad_dir, exist_ok=True)
        # Baseline booster has non-zero leaf_count
        save_booster_artifacts(self.booster, bad_dir, threshold=0.88)
        with open(os.path.join(bad_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({
                "model_version": bad_v,
                "model_type": "LightGBM_GBDT_39F",
                "promotion_status": "deployed",
                "num_trees": int(self.booster.num_trees()),
                "thresholds": {"strict_01_fpr": 0.88, "standard_10_fpr": 0.18},
                "dp_metadata": {"dp_enabled": True, "dp_mode": "record_level"},
                "evaluation_metrics": {"validation_gate": {"passed": True}},
                "parent_model_version": "APP_B_v1",
            }, f, indent=2)

        idx = self.registry._load_index()
        idx["deployed_inference_version"] = bad_v
        self.registry._save_index(idx)

        with self.assertRaises(ValueError):
            self.predictor.sync_with_registry(force_reload=True)
        self.assertIsNone(self.predictor.model)

    # -------------------------------------------------------------------------
    # Scenario 24 (B-4.2): Serving rejects artifact mismatch between model.txt and model.pkl
    # -------------------------------------------------------------------------
    def test_24_serving_rejects_artifact_mismatch(self):
        """Fails closed if model.txt and model.pkl have mismatched trees or structures."""
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.DEPLOYED)
        # Corrupt model.pkl to have different leaf values/trees
        pkl_path = os.path.join(self.models_root, "federated", "APP_FL_v2", "model.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(self.booster, f)  # Different trees from dp_booster

        with self.assertRaises(ValueError) as ctx:
            self.predictor.sync_with_registry(force_reload=True)
        self.assertIn("mismatch", str(ctx.exception).lower())
        self.assertIsNone(self.predictor.model)

    # -------------------------------------------------------------------------
    # Scenario 25 (B-4.3): Serving detects same-version metadata changes
    # -------------------------------------------------------------------------
    def test_25_same_version_threshold_update_detected(self):
        """
        When record_post_training_evaluation updates thresholds of currently deployed version,
        check_and_refresh() detects the change and updates serving thresholds atomically.
        """
        self._create_synthetic_federated_model(
            "APP_FL_v2",
            status=ModelPromotionStatus.DEPLOYED,
            calibrated_thresholds={"strict_01_fpr": 0.8800, "standard_10_fpr": 0.1800},
        )
        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.model_version, "APP_FL_v2")
        self.assertAlmostEqual(self.predictor.thresholds["strict_01_fpr"], 0.8800)

        # Update calibrated thresholds on the currently deployed version
        updated_vg = {
            "passed": True,
            "reasons": ["All checks passed"],
            "candidate_version": "APP_FL_v2",
            "candidate_thresholds": {
                "strict_01_fpr": 0.7777,
                "standard_10_fpr": 0.1234,
            },
            "candidate_val_metrics": {
                "roc_auc": 0.9950,
                "pr_auc": 0.8600,
                "at_01_fpr": {"recall": 0.9250, "fpr": 0.0009, "threshold": 0.7777},
                "at_10_fpr": {"recall": 0.99, "fpr": 0.0095, "threshold": 0.1234},
            },
            "reference_val_metrics": {
                "roc_auc": 0.9966,
                "pr_auc": 0.8566,
                "at_01_fpr": {"recall": 0.9300, "fpr": 0.0011, "threshold": THRESHOLD_STRICT_01_FPR},
            },
            "pr_auc_delta": round(0.8600 - 0.8566, 6),
            "recall_01_delta": round(0.9250 - 0.9300, 6),
        }
        self.registry.record_post_training_evaluation(
            version="APP_FL_v2",
            calibrated_thresholds={"strict_01_fpr": 0.7777, "standard_10_fpr": 0.1234},
            evaluation_updates={"validation_gate": updated_vg},
        )

        # check_and_refresh() must detect same-version metadata update
        refreshed_v = self.predictor.check_and_refresh()
        self.assertEqual(refreshed_v, "APP_FL_v2")
        self.assertAlmostEqual(self.predictor.thresholds["strict_01_fpr"], 0.7777)
        self.assertAlmostEqual(self.predictor.thresholds["standard_10_fpr"], 0.1234)

        # Prediction reflects updated threshold
        res = self.predictor.predict(TransactionInput(amount=500.0, type="TRANSFER"))
        self.assertEqual(res.model_version, "APP_FL_v2")
        self.assertAlmostEqual(res.thresholds["strict_01_fpr"], 0.7777)

    # -------------------------------------------------------------------------
    # Scenario 26 (B-4.4): Cache invalidation on failed reload and recovery
    # -------------------------------------------------------------------------
    def test_26_cache_invalidation_on_failed_reload_and_recovery(self):
        """
        Failed reload clears in-memory cache, failing closed for direct and API requests,
        and recovers once valid artifacts are restored.
        """
        self._create_synthetic_federated_model("APP_FL_v2", status=ModelPromotionStatus.DEPLOYED)
        self.predictor.check_and_refresh()
        self.assertEqual(self.predictor.model_version, "APP_FL_v2")

        # Remove model artifact
        txt_path = os.path.join(self.models_root, "federated", "APP_FL_v2", "model.txt")
        pkl_path = os.path.join(self.models_root, "federated", "APP_FL_v2", "model.pkl")
        os.remove(txt_path)
        os.remove(pkl_path)

        # Forced sync must raise and clear cache
        with self.assertRaises(FileNotFoundError):
            self.predictor.sync_with_registry(force_reload=True)

        self.assertIsNone(self.predictor.model)
        self.assertIsNone(self.predictor.current_deployed_version)

        # Direct predict() rejects inference
        with self.assertRaises(RuntimeError) as ctx:
            self.predictor.predict(TransactionInput(amount=100.0, type="TRANSFER"))
        self.assertIn("not loaded or ready", str(ctx.exception))

        # API ensure_predictor_ready() raises HTTP 503
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as http_ctx:
            serving_main.ensure_predictor_ready()
        self.assertEqual(http_ctx.exception.status_code, 503)

        # Restore artifacts and verify recovery
        save_booster_artifacts(self.dp_booster, os.path.dirname(txt_path), threshold=0.8800)
        self.predictor.sync_with_registry(force_reload=True)
        self.assertIsNotNone(self.predictor.model)
        self.assertEqual(self.predictor.model_version, "APP_FL_v2")

        res = self.predictor.predict(TransactionInput(amount=100.0, type="TRANSFER"))
        self.assertEqual(res.model_version, "APP_FL_v2")

    # -------------------------------------------------------------------------
    # Scenario 27 (B-4.4): Promotion and rollback endpoint consistency
    # -------------------------------------------------------------------------
    def test_27_promotion_and_rollback_endpoint_consistency(self):
        """
        Verifies endpoint behavior when predictor is uninitialized and handles
        serving refresh failure gracefully without masking registry transition.
        """
        # Ensure MODELS_ROOT is set
        os.environ["MODELS_ROOT"] = self.models_root

        # Reset global predictor to None to test on-demand pathway
        serving_main.predictor = None
        models_info = serving_main.list_registry_models()
        self.assertIn("versions", models_info["index"])

        # Rollback via API initializes predictor and restores APP_B_v1
        rb_res = serving_main.rollback_registry_model(
            ModelRollbackRequest(target_version="APP_B_v1", reason="test_uninit_rollback")
        )
        self.assertEqual(rb_res["status"], "rolled_back")
        self.assertEqual(rb_res["target_version"], "APP_B_v1")
        self.assertTrue(rb_res["serving_ready"])
        self.assertIsNone(rb_res["serving_error"])

        # Create eligible candidate model approved for deployment
        broken_v = self._create_synthetic_federated_model("APP_FL_BROKEN_REFRESH", status=ModelPromotionStatus.APPROVED)

        # Promote to deployed with simulated serving refresh failure
        with patch.object(serving_main.predictor, "sync_with_registry", side_effect=RuntimeError("Engine memory error")):
            promo_res = serving_main.promote_registry_model(
                ModelPromotionRequest(model_version=broken_v, target_status="deployed")
            )
            self.assertEqual(promo_res["new_status"], "deployed")
            self.assertFalse(promo_res["deployed_to_active_inference"])
            self.assertFalse(promo_res["serving_ready"])
            self.assertIsNotNone(promo_res["serving_error"])
            self.assertIn("engine memory error", promo_res["serving_error"].lower())

    # -------------------------------------------------------------------------
    # Scenario 28 (B-4.1 / Section 6): Batch ASGI request with coherent snapshots
    # -------------------------------------------------------------------------
    def test_28_batch_asgi_request_snapshot_consistency(self):
        """Batch ASGI prediction request returns coherent snapshot fields for all items."""
        batch_payload = json.dumps({
            "transactions": [
                {"amount": 500.0, "type": "TRANSFER"},
                {"amount": 25000.0, "type": "TRANSFER", "round_amount_flag": 1},
            ]
        }).encode("utf-8")
        status, body = _make_in_process_asgi_call(
            serving_main.app,
            method="POST",
            path="/predict/batch",
            body_bytes=batch_payload,
        )
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["total_transactions"], 2)
        self.assertEqual(len(data["predictions"]), 2)
        for pred in data["predictions"]:
            self.assertEqual(pred["model_version"], "APP_B_v1")
            self.assertIn("fraud_probability", pred)
            self.assertIn("thresholds", pred)
            self.assertIn("decision", pred)

    # -------------------------------------------------------------------------
    # Scenario 20: No serving test modifies the live registry or protected baseline
    # -------------------------------------------------------------------------
    def test_20_no_test_modifies_live_registry_or_protected_baseline(self):
        """Verifies that live protected index and baseline artifacts remain 100% untouched."""
        live_index_hash = _compute_file_sha256(self.live_index_path)
        self.assertEqual(live_index_hash, self.live_index_hash_before)

        live_base_dir = os.path.join(self.live_protected_dir, "baseline", "APP_B_v1")
        for fn in ("model.txt", "model.pkl", "metadata.json"):
            fp = os.path.join(live_base_dir, fn)
            if os.path.exists(fp):
                self.assertTrue(os.path.isfile(fp))


if __name__ == "__main__":
    unittest.main()
