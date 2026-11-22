"""
tests/npa/test_s1_npa_serving_integration.py
============================================
SAFARI — NPA Phase S1 / S1-R1 Comprehensive Serving, Security & Integration Test Suite.
Synthetic-Only (zero protected applicant data, zero PHASE_B_TEST, zero real keys).

Covers:
- Raw, engineered, encoded, and batch NPA inference parity against frozen NPA_REF_LGBM_50
- DEF-S1-01: Immutable code-anchored SHA-256 trust boundary, zero pickle RCE,
  unbypassable NPA_EXPECTED_SHA256 / NPA_EXPECTED_PREPROCESSOR_SHA256,
  and disabled DP_FL_VALIDATED promotion
- DEF-S1-02: Auto-mode encoded-with-null rejection (no silent categorical corruption)
- DEF-S1-03: Unified /analyze transaction-only, applicant-only (no APP invocation),
  combined (no cross-averaging), and neither-domain rejection
- DEF-S1-04: Strict Pydantic extra='forbid', non-finite NaN/Inf/'inf' rejection,
  and unknown feature key rejection across all modes while preserving valid null imputation
- DEF-S1-05: Sanitized public error codes with zero host-path leakage and /health granularity
- Concurrent thread-safe switching & rollback with isolated SYNTHETIC_TEST_ONLY anchors
- Zero raw-feature / PII logging on both success and error paths
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import os
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SERVING_DIR = PROJECT_ROOT / "serving"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))

from npa_fl.common.config import C2_1_MODELS_DIR, NPA_35_FEATURES
from npa_fl.common.data import ReferencePreprocessor

import serving.main as serving_main
import serving.npa_router as npa_router
from serving.npa_adapter import (
    ERR_DP_FL_PROMOTION_DISABLED,
    ERR_MODEL_DISABLED,
    ERR_MODEL_INTEGRITY_FAILED,
    ERR_MODEL_UNAVAILABLE,
    NPA_CATEGORICAL_FEATURES,
    NPAModelAdapter,
    NPAModelCompatibilityError,
    NPAModelIntegrityError,
    TRUSTED_REFERENCE_MODEL_TXT_SHA256,
    TRUSTED_REFERENCE_PREPROCESSOR_JSON_SHA256,
    compute_file_sha256,
)
from serving.schema import AnalyzeRequest, TransactionInput


class _PickleCanaryPayload:
    """Synthetic pickle canary used strictly to prove deserialization never occurs."""

    triggered = False

    def __reduce__(self):
        return (_trip_pickle_canary, ())


def _trip_pickle_canary():
    _PickleCanaryPayload.triggered = True
    return {"compromised": True}


def _step_asgi_coroutine(coro):
    """Executes an ASGI coroutine synchronously without spawning an event loop."""
    import fastapi.routing
    import starlette.concurrency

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
            except StopIteration as exc:
                stack.pop()
                val = exc.value
        return val
    finally:
        if orig_starlette_run is not None:
            starlette.concurrency.run_in_threadpool = orig_starlette_run
        if orig_fastapi_run is not None:
            fastapi.routing.run_in_threadpool = orig_fastapi_run


def _make_in_process_asgi_call(
    asgi_app,
    method: str,
    path: str,
    body_bytes: bytes = b"",
    query_string: bytes = b"",
) -> Tuple[int, bytes]:
    """Executes an in-process ASGI HTTP call cleanly without opening sockets."""
    headers: List[Tuple[bytes, bytes]] = []
    if body_bytes:
        headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
        headers.append((b"content-type", b"application/json"))

    sent = False
    response_meta: Dict[str, Any] = {}
    response_chunks: List[bytes] = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            response_meta.update(message)
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string,
        "headers": headers,
        "client": ("127.0.0.1", 0),
        "server": ("testserver", 80),
    }

    _step_asgi_coroutine(asgi_app(scope, receive, send))
    return response_meta.get("status", 500), b"".join(response_chunks)


def _synthetic_engineered_record(
    ext2: float = 0.62,
    ext3: float = 0.54,
    income: float = 180000.0,
    credit: float = 450000.0,
    annuity: float = 22500.0,
    goods: float = 400000.0,
    org_type: str = "Business Entity Type 3",
    gender: str = "F",
) -> Dict[str, Any]:
    return {
        "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3,
        "AGE_YEARS": 36.5,
        "EMPLOYMENT_YEARS": 6.2,
        "REGISTRATION_YEARS": 11.0,
        "PHONE_CHANGE_YEARS": 2.4,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods,
        "AMT_INCOME_TOTAL": income,
        "LOAN_TO_INCOME_RATIO": credit / income,
        "EMI_TO_INCOME_RATIO": annuity / income,
        "CREDIT_TO_GOODS_RATIO": credit / goods,
        "BUREAU_LAST_CREDIT_DAYS": -320.0,
        "BUREAU_DEBT_TO_CREDIT_RATIO": 0.25,
        "BUREAU_TOTAL_CREDIT": 650000.0,
        "BUREAU_TOTAL_DEBT": 162500.0,
        "BUREAU_AVG_CREDIT": 216666.0,
        "BUREAU_AVG_DEBT": 54166.0,
        "BUREAU_ACTIVE_LOANS": 1.0,
        "BUREAU_CLOSED_LOANS": 2.0,
        "ORGANIZATION_TYPE": org_type,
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
        "CODE_GENDER": gender,
    }


def _synthetic_raw_record(**overrides) -> Dict[str, Any]:
    rec = _synthetic_engineered_record()
    for derived_col in (
        "AGE_YEARS",
        "EMPLOYMENT_YEARS",
        "REGISTRATION_YEARS",
        "PHONE_CHANGE_YEARS",
        "LOAN_TO_INCOME_RATIO",
        "EMI_TO_INCOME_RATIO",
        "CREDIT_TO_GOODS_RATIO",
    ):
        rec.pop(derived_col)
    rec.update(
        {
            "DAYS_BIRTH": -13322,
            "DAYS_EMPLOYED": 365243,  # Sentinel pensioner/unemployed code -> must mask to median
            "DAYS_REGISTRATION": -4015,
            "DAYS_LAST_PHONE_CHANGE": -876,
        }
    )
    rec.update(overrides)
    return rec


class TestNPAS1ServingIntegration(unittest.TestCase):
    """Tests NPA Phase S1 / S1-R1 serving, trust boundaries, parity, and SAFARI isolation."""

    @classmethod
    def setUpClass(cls):
        cls.ref_prep = ReferencePreprocessor.load(C2_1_MODELS_DIR / "reference_preprocessor.joblib")
        cls.ref_lgbm = joblib.load(C2_1_MODELS_DIR / "NPA_REF_LGBM_50.joblib")

    def setUp(self):
        npa_router.init_npa_adapter(force_reload=True)

    def tearDown(self):
        npa_router.init_npa_adapter(force_reload=True)

    def test_01_raw_input_inference_and_parity(self):
        """Raw Home Credit payload (DAYS_EMPLOYED=365243, zero denom, null, unseen cat) matches canonical pipeline."""
        for extra in (
            {"EXT_SOURCE_3": None, "ORGANIZATION_TYPE": "NEVER_SEEN_CATEGORY_XYZ"},
            {"AMT_INCOME_TOTAL": 0.0, "AMT_GOODS_PRICE": 0.0},
        ):
            raw_rec = _synthetic_raw_record(**extra)
            raw_rec_df = {k: (np.nan if v is None else v) for k, v in raw_rec.items()}
            X_expected = self.ref_prep.transform(pd.DataFrame([raw_rec_df]), input_contract="raw")
            expected_score = float(self.ref_lgbm.predict_proba(X_expected)[0, 1])

            status, body = _make_in_process_asgi_call(
                serving_main.app,
                "POST",
                "/api/v1/npa/predict",
                json.dumps(
                    {
                        "request_id": "req-raw-001",
                        "input_mode": "auto",
                        "threshold": 0.50,
                        "features": raw_rec,
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(status, 200, body.decode("utf-8"))
            data = json.loads(body.decode("utf-8"))
            self.assertEqual(data["provenance"], "NON_PRIVATE_REFERENCE")
            self.assertFalse(data["is_differentially_private"])
            self.assertFalse(data["is_federated"])
            self.assertFalse(data["calibrated"])
            self.assertEqual(data["input_mode_resolved"], "raw")
            self.assertEqual(data["features_count"], 35)
            self.assertAlmostEqual(data["raw_score"], round(expected_score, 6), places=6)

    def test_02_engineered_and_encoded_parity_and_alias(self):
        """Engineered strings, pre-encoded numerics, and /predict/npa alias produce identical scores."""
        eng = _synthetic_engineered_record()
        X_eng = self.ref_prep.transform(pd.DataFrame([eng]), input_contract="engineered")
        expected_score = float(self.ref_lgbm.predict_proba(X_eng)[0, 1])
        encoded_dict = {col: float(X_eng.iloc[0][col]) for col in NPA_35_FEATURES}

        st_eng, b_eng = _make_in_process_asgi_call(
            serving_main.app,
            "POST",
            "/api/v1/npa/predict",
            json.dumps({"request_id": "req-eng", "features": eng}).encode("utf-8"),
        )
        self.assertEqual(st_eng, 200)
        d_eng = json.loads(b_eng.decode("utf-8"))
        self.assertEqual(d_eng["input_mode_resolved"], "engineered")
        self.assertAlmostEqual(d_eng["raw_score"], round(expected_score, 6), places=6)

        st_enc, b_enc = _make_in_process_asgi_call(
            serving_main.app,
            "POST",
            "/predict/npa",
            json.dumps({"request_id": "req-enc", "features": encoded_dict}).encode("utf-8"),
        )
        self.assertEqual(st_enc, 200)
        d_enc = json.loads(b_enc.decode("utf-8"))
        self.assertEqual(d_enc["input_mode_resolved"], "encoded")
        self.assertAlmostEqual(d_enc["raw_score"], round(expected_score, 6), places=6)

    def test_03_batch_prediction_and_operating_bands(self):
        """Batch endpoint returns accurate per-record predictions and threshold flags."""
        low_risk = _synthetic_engineered_record(ext2=0.82, ext3=0.81, credit=150000.0, income=350000.0)
        high_risk = _synthetic_engineered_record(ext2=0.05, ext3=0.04, credit=950000.0, income=90000.0)

        status, body = _make_in_process_asgi_call(
            serving_main.app,
            "POST",
            "/api/v1/npa/predict/batch",
            json.dumps(
                {
                    "request_id": "batch-001",
                    "threshold": 0.50,
                    "records": [low_risk, high_risk],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["total_records"], 2)
        self.assertEqual(data["provenance"], "NON_PRIVATE_REFERENCE")
        p0, p1 = data["predictions"]
        self.assertLess(p0["raw_score"], p1["raw_score"])
        self.assertEqual(p0["operating_band"], "LOW_SCORE_BAND")
        self.assertGreaterEqual(p1["raw_score"], 0.60)
        self.assertEqual(p1["operating_band"], "HIGH_SCORE_BAND")
        self.assertTrue(p1["flagged_t_0_40"] and p1["flagged_t_0_50"] and p1["flagged_t_0_60"])

    def test_04_model_info_health_and_models_discovery(self):
        """Checks /api/v1/npa/model/info, /model/info, /health, and /models discovery."""
        for info_path in ("/api/v1/npa/model/info", "/model/info"):
            st, body = _make_in_process_asgi_call(serving_main.app, "GET", info_path)
            self.assertEqual(st, 200)
            info = json.loads(body.decode("utf-8"))
            self.assertEqual(info["model_id"], "NPA_REF_LGBM_50")
            self.assertEqual(info["provenance"], "NON_PRIVATE_REFERENCE")
            self.assertFalse(info["calibrated"])
            self.assertEqual(info["features_count"], 35)
            self.assertEqual(info["features"], NPA_35_FEATURES)
            self.assertEqual(info["documented_operating_points"]["balanced"], 0.5)
            self.assertEqual(info["artifact_sha256"], TRUSTED_REFERENCE_MODEL_TXT_SHA256)
            self.assertEqual(info["preprocessor_sha256"], TRUSTED_REFERENCE_PREPROCESSOR_JSON_SHA256)

        st_h, b_h = _make_in_process_asgi_call(serving_main.app, "GET", "/health")
        self.assertEqual(st_h, 200)
        health = json.loads(b_h.decode("utf-8"))
        self.assertEqual(health["status"], "healthy")
        self.assertTrue(health["models"]["APP"]["ready"])
        self.assertTrue(health["models"]["NPA"]["ready"])
        self.assertEqual(health["models"]["NPA"]["provenance"], "NON_PRIVATE_REFERENCE")

        st_m, b_m = _make_in_process_asgi_call(serving_main.app, "GET", "/models")
        self.assertEqual(st_m, 200)
        models = json.loads(b_m.decode("utf-8"))["models"]
        self.assertEqual(models["NPA"]["status"], "ONLINE_REFERENCE")
        self.assertEqual(models["NPA"]["endpoint"], "/api/v1/npa/predict")

    def test_05_validation_rejects_bad_leakage_missing_and_malformed_inputs(self):
        """Missing columns, prohibited SK_ID_CURR/TARGET, booleans, bad numerics, and out-of-range codes fail cleanly."""
        missing = _synthetic_engineered_record()
        missing.pop("EXT_SOURCE_2")
        st, _ = _make_in_process_asgi_call(
            serving_main.app, "POST", "/api/v1/npa/predict",
            json.dumps({"features": missing}).encode("utf-8"),
        )
        self.assertEqual(st, 422)

        for leak_col in ("TARGET", "SK_ID_CURR", "NAME_CONTRACT_TYPE"):
            bad = _synthetic_engineered_record()
            bad[leak_col] = 1
            st, _ = _make_in_process_asgi_call(
                serving_main.app, "POST", "/api/v1/npa/predict",
                json.dumps({"features": bad}).encode("utf-8"),
            )
            self.assertEqual(st, 422)

        bad_bool = _synthetic_engineered_record()
        bad_bool["EXT_SOURCE_2"] = True
        st, _ = _make_in_process_asgi_call(
            serving_main.app, "POST", "/api/v1/npa/predict",
            json.dumps({"features": bad_bool}).encode("utf-8"),
        )
        self.assertEqual(st, 422)

        bad_str = _synthetic_engineered_record()
        bad_str["AMT_CREDIT"] = "not-a-number"
        st, _ = _make_in_process_asgi_call(
            serving_main.app, "POST", "/api/v1/npa/predict",
            json.dumps({"features": bad_str}).encode("utf-8"),
        )
        self.assertEqual(st, 422)

        enc = {c: 0.5 for c in NPA_35_FEATURES}
        for c in NPA_CATEGORICAL_FEATURES:
            enc[c] = 9999
        st, _ = _make_in_process_asgi_call(
            serving_main.app, "POST", "/api/v1/npa/predict",
            json.dumps({"input_mode": "encoded", "features": enc}).encode("utf-8"),
        )
        self.assertEqual(st, 422)

        bad_emp = _synthetic_engineered_record()
        bad_emp["EMPLOYMENT_YEARS"] = -2.0
        st, _ = _make_in_process_asgi_call(
            serving_main.app, "POST", "/api/v1/npa/predict",
            json.dumps({"input_mode": "engineered", "features": bad_emp}).encode("utf-8"),
        )
        self.assertEqual(st, 422)

    def test_06_integrity_tampering_path_traversal_and_schema_rejection(self):
        """Tampered artifacts, expected hash mismatch, path traversal, and invalid schema fail closed."""
        src_dir = SERVING_DIR / "npa_model"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            shutil.copytree(src_dir, bundle)
            with open(bundle / "NPA_REF_LGBM_50.txt", "ab") as f:
                f.write(b"\n# tampered\n")
            with self.assertRaises(NPAModelIntegrityError):
                NPAModelAdapter(model_dir=bundle, auto_load=True)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            shutil.copytree(src_dir, bundle)
            with self.assertRaises(NPAModelIntegrityError):
                NPAModelAdapter(model_dir=bundle, expected_model_sha256="0" * 64, auto_load=True)
            with self.assertRaises(NPAModelIntegrityError):
                NPAModelAdapter(model_dir=bundle, expected_preprocessor_sha256="0" * 64, auto_load=True)

            manifest_path = bundle / "npa_model_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            bad_manifest = copy.deepcopy(manifest)
            bad_manifest["models"]["NPA_REF_LGBM_50"]["model_filename"] = "../outside.txt"
            manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
            with self.assertRaises(NPAModelIntegrityError):
                NPAModelAdapter(model_dir=bundle, auto_load=True)

            bad_schema = copy.deepcopy(manifest)
            bad_schema["models"]["NPA_REF_LGBM_50"]["features"] = ["WRONG"] * 35
            manifest_path.write_text(json.dumps(bad_schema), encoding="utf-8")
            with self.assertRaises(NPAModelCompatibilityError):
                NPAModelAdapter(model_dir=bundle, auto_load=True)

    def test_07_adapter_switch_and_rollback_with_isolated_test_anchor(self):
        """Tests NPAModelAdapter switch_model + rollback using SYNTHETIC_TEST_ONLY test anchor (never DP_FL_VALIDATED)."""
        src_dir = SERVING_DIR / "npa_model"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            shutil.copytree(src_dir, bundle)

            rng = np.random.default_rng(42)
            X_syn = pd.DataFrame(rng.normal(size=(60, 35)), columns=NPA_35_FEATURES)
            y_syn = rng.integers(0, 2, size=60)
            syn_clf = lgb.LGBMClassifier(n_estimators=4, num_leaves=4, max_depth=2, random_state=42, n_jobs=1, verbose=-1)
            syn_clf.fit(X_syn, y_syn)
            syn_txt_path = bundle / "SYN_TEST_MODEL.txt"
            syn_clf.booster_.save_model(str(syn_txt_path))
            syn_sha = compute_file_sha256(syn_txt_path)

            manifest_path = bundle / "npa_model_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            syn_entry = copy.deepcopy(manifest["models"]["NPA_REF_LGBM_50"])
            syn_entry.update(
                {
                    "model_id": "SYN_TEST_MODEL",
                    "model_version": "SYN_TEST_MODEL_v1",
                    "provenance": "SYNTHETIC_TEST_ONLY",
                    "is_differentially_private": False,
                    "is_federated": False,
                    "validation_approved": False,
                    "model_filename": "SYN_TEST_MODEL.txt",
                    "model_sha256": syn_sha,
                    "joblib_filename": None,
                    "joblib_sha256": None,
                    "rollback_model_id": "NPA_REF_LGBM_50",
                }
            )
            manifest["models"]["SYN_TEST_MODEL"] = syn_entry
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            # Without explicit constructor test anchor, switching to SYN_TEST_MODEL MUST fail closed!
            strict_adapter = NPAModelAdapter(model_dir=bundle, auto_load=True)
            with self.assertRaises(NPAModelIntegrityError):
                strict_adapter.switch_model("SYN_TEST_MODEL")
            self.assertEqual(strict_adapter.get_model_info()["model_id"], "NPA_REF_LGBM_50")

            # With explicit isolated test anchor (still JSON preprocessor, zero DP_FL_VALIDATED):
            test_anchors = {
                "SYN_TEST_MODEL": {
                    "model_sha256": syn_sha,
                    "preprocessor_json_sha256": TRUSTED_REFERENCE_PREPROCESSOR_JSON_SHA256,
                }
            }
            adapter = NPAModelAdapter(model_dir=bundle, auto_load=True, trusted_test_anchors=test_anchors)
            sample = _synthetic_engineered_record()

            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(adapter.predict_one, sample) for _ in range(12)]
                adapter.switch_model("SYN_TEST_MODEL")
                self.assertEqual(adapter.get_model_info()["model_id"], "SYN_TEST_MODEL")
                self.assertEqual(adapter.get_model_info()["provenance"], "SYNTHETIC_TEST_ONLY")
                adapter.rollback()
                self.assertEqual(adapter.get_model_info()["model_id"], "NPA_REF_LGBM_50")
                for fut in futs:
                    res = fut.result()
                    self.assertIn(res["model_id"], {"NPA_REF_LGBM_50", "SYN_TEST_MODEL"})

    def test_08_failure_isolation_and_unified_analyze_routing(self):
        """Transaction-only, combined, and broken-NPA isolation in /analyze."""
        txn_only = TransactionInput(amount=5000.0, type="TRANSFER")
        res_txn = serving_main.analyze_transaction(txn_only)
        self.assertEqual(res_txn.models["APP"]["status"], "EVALUATED")
        self.assertEqual(res_txn.models["NPA"]["status"], "INSUFFICIENT_DATA")
        self.assertFalse(res_txn.models["NPA"]["eligible"])
        self.assertEqual(res_txn.overall_risk_score, res_txn.models["APP"]["fraud_probability"])

        txn_with_npa = AnalyzeRequest(
            amount=5000.0,
            type="TRANSFER",
            npa_features=_synthetic_engineered_record(),
        )
        res_both = serving_main.analyze_transaction(txn_with_npa)
        self.assertEqual(res_both.models["APP"]["status"], "EVALUATED")
        self.assertEqual(res_both.models["NPA"]["status"], "EVALUATED")
        self.assertTrue(res_both.models["NPA"]["eligible"])
        self.assertIn("raw_score", res_both.models["NPA"])
        self.assertIsNone(res_both.models["NPA"]["fraud_probability"])
        self.assertEqual(res_both.overall_risk_score, res_both.models["APP"]["fraud_probability"])

        txn_bad_npa = AnalyzeRequest(
            amount=5000.0,
            type="TRANSFER",
            npa_features={"AMT_CREDIT": "INVALID"},
        )
        res_err = serving_main.analyze_transaction(txn_bad_npa)
        self.assertEqual(res_err.models["APP"]["status"], "EVALUATED")
        self.assertEqual(res_err.models["NPA"]["status"], "VALIDATION_ERROR")

    def test_09_logs_never_contain_raw_applicant_features(self):
        """Structured logging records request_id/model_version but zero applicant feature values on success or error."""
        records: List[str] = []

        class _MemHandler(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        npa_logger = logging.getLogger("serving.npa")
        handler = _MemHandler()
        orig_level = npa_logger.level
        npa_logger.setLevel(logging.INFO)
        npa_logger.addHandler(handler)
        try:
            sentinel_org = "SECRET_EMPLOYER_SENTINEL_77419"
            sentinel_err = "SECRET_SSN_999_88_7777"
            payload = _synthetic_engineered_record(income=739182.0, org_type=sentinel_org)
            _make_in_process_asgi_call(
                serving_main.app,
                "POST",
                "/api/v1/npa/predict",
                json.dumps({"request_id": "privacy-audit-req-1", "features": payload}).encode("utf-8"),
            )
            bad_payload = _synthetic_engineered_record()
            bad_payload["AMT_CREDIT"] = sentinel_err
            _make_in_process_asgi_call(
                serving_main.app,
                "POST",
                "/api/v1/npa/predict",
                json.dumps({"request_id": "privacy-audit-err-1", "features": bad_payload}).encode("utf-8"),
            )
        finally:
            npa_logger.removeHandler(handler)
            npa_logger.setLevel(orig_level)

        joined = "\n".join(records)
        self.assertIn("privacy-audit-req-1", joined)
        self.assertIn("NPA_REF_LGBM_50_v1", joined)
        self.assertNotIn(sentinel_org, joined)
        self.assertNotIn("739182", joined)
        self.assertNotIn(sentinel_err, joined)

    def test_10_def_s1_01_pickle_canary_blocked_and_dp_fl_promotion_disabled(self):
        """DEF-S1-01: Substituted pickle canary never executes; mutable manifest & env vars cannot bypass trust."""
        src_dir = SERVING_DIR / "npa_model"
        _PickleCanaryPayload.triggered = False

        # 1. Attacker-controlled directory with pickle canary + self-consistent manifest hashes
        with tempfile.TemporaryDirectory() as tmp:
            evil_dir = Path(tmp) / "evil_bundle"
            shutil.copytree(src_dir, evil_dir)
            prep_jb = evil_dir / "reference_preprocessor.joblib"
            joblib.dump(_PickleCanaryPayload(), prep_jb)
            evil_sha = compute_file_sha256(prep_jb)

            mpath = evil_dir / "npa_model_manifest.json"
            m = json.loads(mpath.read_text(encoding="utf-8"))
            m["models"]["NPA_REF_LGBM_50"]["preprocessor_format"] = "joblib"
            m["models"]["NPA_REF_LGBM_50"]["preprocessor_filename"] = "reference_preprocessor.joblib"
            m["models"]["NPA_REF_LGBM_50"]["preprocessor_sha256"] = evil_sha
            mpath.write_text(json.dumps(m), encoding="utf-8")

            with self.assertRaises(NPAModelIntegrityError):
                NPAModelAdapter(model_dir=evil_dir, auto_load=True)
            self.assertFalse(_PickleCanaryPayload.triggered, "Pickle canary MUST NEVER execute!")

        # 2. Fake DP_FL_VALIDATED candidate in manifest + NPA_ACTIVE_MODEL_ID cannot bypass trust or NPA_EXPECTED_SHA256
        with tempfile.TemporaryDirectory() as tmp:
            evil_dir = Path(tmp) / "evil_dp"
            shutil.copytree(src_dir, evil_dir)
            rng = np.random.default_rng(7)
            X_s = pd.DataFrame(rng.normal(size=(40, 35)), columns=NPA_35_FEATURES)
            y_s = rng.integers(0, 2, size=40)
            clf = lgb.LGBMClassifier(n_estimators=2, num_leaves=4, max_depth=2, n_jobs=1, verbose=-1)
            clf.fit(X_s, y_s)
            evil_txt = evil_dir / "FAKE_DP.txt"
            clf.booster_.save_model(str(evil_txt))
            evil_sha = compute_file_sha256(evil_txt)

            mpath = evil_dir / "npa_model_manifest.json"
            m = json.loads(mpath.read_text(encoding="utf-8"))
            dp_spec = copy.deepcopy(m["models"]["NPA_REF_LGBM_50"])
            dp_spec.update(
                {
                    "model_id": "FAKE_DP_FL",
                    "model_version": "FAKE_DP_FL_v9",
                    "provenance": "DP_FL_VALIDATED",
                    "is_differentially_private": True,
                    "is_federated": True,
                    "validation_approved": True,
                    "model_filename": "FAKE_DP.txt",
                    "model_sha256": evil_sha,
                    "joblib_filename": None,
                    "joblib_sha256": None,
                    "dp_metadata": {"epsilon": 1.0, "delta": 1e-5, "accountant": "SELF_DECLARED"},
                }
            )
            m["models"]["FAKE_DP_FL"] = dp_spec
            mpath.write_text(json.dumps(m), encoding="utf-8")

            with self.assertRaises(NPAModelCompatibilityError) as ctx:
                NPAModelAdapter(
                    model_dir=evil_dir,
                    active_model_id="FAKE_DP_FL",
                    expected_model_sha256=TRUSTED_REFERENCE_MODEL_TXT_SHA256,
                    auto_load=True,
                )
            self.assertEqual(ctx.exception.error_code, ERR_DP_FL_PROMOTION_DISABLED)

            # Even if manifest sets provenance='NON_PRIVATE_REFERENCE' for FAKE_DP_FL, untrusted ID fails closed
            m["models"]["FAKE_DP_FL"]["provenance"] = "NON_PRIVATE_REFERENCE"
            m["models"]["FAKE_DP_FL"]["is_differentially_private"] = False
            m["models"]["FAKE_DP_FL"]["is_federated"] = False
            mpath.write_text(json.dumps(m), encoding="utf-8")
            with self.assertRaises(NPAModelIntegrityError):
                NPAModelAdapter(model_dir=evil_dir, active_model_id="FAKE_DP_FL", auto_load=True)

    def test_11_def_s1_02_auto_mode_rejects_encoded_with_null_and_numeric_cats(self):
        """DEF-S1-02: Encoded record with null EXT_SOURCE_3 returns HTTP 422 instead of corrupting categories."""
        X_m = self.ref_prep.transform(
            pd.DataFrame([_synthetic_engineered_record(gender="M")]),
            input_contract="engineered",
        )
        enc_with_null = {c: float(X_m.iloc[0][c]) for c in NPA_35_FEATURES}
        enc_with_null["EXT_SOURCE_3"] = None

        st, body = _make_in_process_asgi_call(
            serving_main.app,
            "POST",
            "/api/v1/npa/predict",
            json.dumps({"input_mode": "auto", "features": enc_with_null}).encode("utf-8"),
        )
        self.assertEqual(st, 422, body.decode("utf-8"))

        # Numeric categorical in explicit engineered mode -> HTTP 422
        bad_eng = _synthetic_engineered_record()
        bad_eng["CODE_GENDER"] = 1
        st2, _ = _make_in_process_asgi_call(
            serving_main.app,
            "POST",
            "/api/v1/npa/predict",
            json.dumps({"input_mode": "engineered", "features": bad_eng}).encode("utf-8"),
        )
        self.assertEqual(st2, 422)

        # Ambiguous mixed numeric + string categoricals in auto mode -> HTTP 422
        st3, _ = _make_in_process_asgi_call(
            serving_main.app,
            "POST",
            "/api/v1/npa/predict",
            json.dumps({"input_mode": "auto", "features": bad_eng}).encode("utf-8"),
        )
        self.assertEqual(st3, 422)

    def test_12_def_s1_03_applicant_only_and_empty_analyze_routing(self):
        """DEF-S1-03: Applicant-only /analyze scores NPA without calling APP; empty payload returns 422."""
        serving_main.ensure_predictor_ready()
        with patch.object(serving_main.predictor, "predict") as mock_app_predict:
            st, body = _make_in_process_asgi_call(
                serving_main.app,
                "POST",
                "/analyze",
                json.dumps({"request_id": "app-only-01", "npa_features": _synthetic_engineered_record()}).encode("utf-8"),
            )
            self.assertEqual(st, 200, body.decode("utf-8"))
            mock_app_predict.assert_not_called()

        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["models"]["APP"]["status"], "INSUFFICIENT_DATA")
        self.assertFalse(data["models"]["APP"]["eligible"])
        self.assertEqual(data["models"]["NPA"]["status"], "EVALUATED")
        self.assertTrue(data["models"]["NPA"]["eligible"])
        self.assertFalse(data["models"]["NPA"]["calibrated"])
        self.assertIsNone(data["overall_risk_score"])
        self.assertEqual(data["primary_fraud_type"], "NONE")

        # Neither domain provided -> HTTP 422
        st_empty, _ = _make_in_process_asgi_call(serving_main.app, "POST", "/analyze", b"{}")
        self.assertEqual(st_empty, 422)

    def test_13_def_s1_04_strict_validation_non_finite_and_unknown_fields(self):
        """DEF-S1-04: Rejects bare JSON NaN/Infinity, string 'inf'/'nan', extra top-level keys, and unknown feature keys."""
        probes = [
            json.dumps({"input_mode": "raw", "features": _synthetic_raw_record(EXT_SOURCE_2=float("nan"))}, allow_nan=True),
            json.dumps({"input_mode": "raw", "features": _synthetic_raw_record(EXT_SOURCE_2=float("inf"))}, allow_nan=True),
            json.dumps({"input_mode": "engineered", "features": _synthetic_engineered_record(ext2=float("-inf"))}, allow_nan=True),
            json.dumps({"input_mode": "engineered", "features": {**_synthetic_engineered_record(), "EXT_SOURCE_2": "inf"}}),
            json.dumps({"input_mode": "raw", "features": _synthetic_raw_record(UNKNOWN_EXTRA_COL=123.0)}),
            json.dumps({"input_mode": "engineered", "features": {**_synthetic_engineered_record(), "UNKNOWN_EXTRA_COL": 123.0}}),
            json.dumps({"unexpected_top_field": "abc", "features": _synthetic_engineered_record()}),
        ]
        for raw_json in probes:
            st, body = _make_in_process_asgi_call(
                serving_main.app, "POST", "/api/v1/npa/predict", raw_json.encode("utf-8"),
            )
            self.assertEqual(st, 422, f"Expected 422 for payload {raw_json[:120]}, got {st}: {body.decode('utf-8')}")

        # Oversized batch (>500) & empty batch -> 422
        st_e, _ = _make_in_process_asgi_call(
            serving_main.app, "POST", "/api/v1/npa/predict/batch", json.dumps({"records": []}).encode("utf-8"),
        )
        self.assertEqual(st_e, 422)
        st_o, _ = _make_in_process_asgi_call(
            serving_main.app, "POST", "/api/v1/npa/predict/batch",
            json.dumps({"records": [_synthetic_engineered_record()] * 501}).encode("utf-8"),
        )
        self.assertEqual(st_o, 422)

    def test_14_def_s1_05_sanitized_errors_and_health_states(self):
        """DEF-S1-05: Zero host filesystem paths in 503 or /health; distinguishes disabled vs unavailable vs integrity_failed."""
        # 1. Missing model dir -> unavailable, degraded top-level /health, APP still 200, zero path leaked
        secret_dir = str(PROJECT_ROOT / "nonexistent_secret_npa_dir")
        with patch.dict(os.environ, {"NPA_MODEL_DIR": secret_dir}):
            npa_router.init_npa_adapter(force_reload=True)
            st_npa, b_npa = _make_in_process_asgi_call(
                serving_main.app, "POST", "/api/v1/npa/predict",
                json.dumps({"features": _synthetic_engineered_record()}).encode("utf-8"),
            )
            self.assertEqual(st_npa, 503)
            txt_npa = b_npa.decode("utf-8")
            self.assertNotIn("nonexistent_secret_npa_dir", txt_npa)
            self.assertNotIn("C:\\", txt_npa)
            self.assertEqual(json.loads(txt_npa)["detail"]["error_code"], ERR_MODEL_UNAVAILABLE)

            st_h, b_h = _make_in_process_asgi_call(serving_main.app, "GET", "/health")
            self.assertEqual(st_h, 200)
            h_txt = b_h.decode("utf-8")
            self.assertNotIn("nonexistent_secret_npa_dir", h_txt)
            h_data = json.loads(h_txt)
            self.assertEqual(h_data["status"], "degraded")
            self.assertTrue(h_data["models"]["APP"]["ready"])
            self.assertEqual(h_data["models"]["NPA"]["status"], "unavailable")
            self.assertEqual(h_data["models"]["NPA"]["error_code"], ERR_MODEL_UNAVAILABLE)

            st_app, _ = _make_in_process_asgi_call(
                serving_main.app, "POST", "/predict",
                json.dumps({"amount": 5000.0, "type": "TRANSFER"}).encode("utf-8"),
            )
            self.assertEqual(st_app, 200)

        # 2. Tampered artifact -> integrity_failed + degraded top-level /health, zero path leaked
        with tempfile.TemporaryDirectory() as tmp:
            bad_bundle = Path(tmp) / "tampered_bundle"
            shutil.copytree(SERVING_DIR / "npa_model", bad_bundle)
            with open(bad_bundle / "NPA_REF_LGBM_50.txt", "ab") as f:
                f.write(b"# corrupt")
            with patch.dict(os.environ, {"NPA_MODEL_DIR": str(bad_bundle)}):
                npa_router.init_npa_adapter(force_reload=True)
                st_h2, b_h2 = _make_in_process_asgi_call(serving_main.app, "GET", "/health")
                self.assertEqual(st_h2, 200)
                h2_txt = b_h2.decode("utf-8")
                self.assertNotIn("tampered_bundle", h2_txt)
                h2 = json.loads(h2_txt)
                self.assertEqual(h2["status"], "degraded")
                self.assertEqual(h2["models"]["NPA"]["status"], "integrity_failed")
                self.assertEqual(h2["models"]["NPA"]["error_code"], ERR_MODEL_INTEGRITY_FAILED)

        # 3. Intentionally disabled (NPA_ENABLED=false) -> top-level /health stays healthy, NPA disabled
        with patch.dict(os.environ, {"NPA_ENABLED": "false"}):
            npa_router.init_npa_adapter(force_reload=True)
            st_h3, b_h3 = _make_in_process_asgi_call(serving_main.app, "GET", "/health")
            self.assertEqual(st_h3, 200)
            h3 = json.loads(b_h3.decode("utf-8"))
            self.assertEqual(h3["status"], "healthy")
            self.assertEqual(h3["models"]["NPA"]["status"], "disabled")
            self.assertEqual(h3["models"]["NPA"]["error_code"], ERR_MODEL_DISABLED)

            st_npa3, b_npa3 = _make_in_process_asgi_call(
                serving_main.app, "POST", "/api/v1/npa/predict",
                json.dumps({"features": _synthetic_engineered_record()}).encode("utf-8"),
            )
            self.assertEqual(st_npa3, 503)
            self.assertEqual(json.loads(b_npa3.decode("utf-8"))["detail"]["error_code"], ERR_MODEL_DISABLED)


if __name__ == "__main__":
    unittest.main()
