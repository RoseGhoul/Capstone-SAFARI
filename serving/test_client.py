import urllib.request
import urllib.error
import json
import sys

BASE_URL = "http://localhost:8000"

def make_request(method: str, endpoint: str, data: dict = None):
    url = f"{BASE_URL}{endpoint}"
    headers = {"Content-Type": "application/json"}
    body = json.dumps(data).encode("utf-8") if data else None
    
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            status_code = response.getcode()
            response_body = response.read().decode("utf-8")
            return status_code, json.loads(response_body)
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8")
        return e.code, json.loads(error_body) if error_body else {"error": str(e)}
    except Exception as e:
        print(f"Connection error to {url}: {e}")
        return None, None

def run_tests():
    print("=" * 70)
    print("    Testing Containerized Bank of India APP Fraud Detection API     ")
    print("=" * 70)

    # 1. Health check
    print("\n1. Testing GET /health...")
    status, res = make_request("GET", "/health")
    print(f"   Status Code : {status}")
    print(f"   Response    : {json.dumps(res, indent=2)}")
    assert status == 200, "Health check failed!"
    assert res["status"] == "healthy", "Service is not healthy!"

    # 2. Models list
    print("\n2. Testing GET /models...")
    status, res = make_request("GET", "/models")
    print(f"   Registered Models: {list(res['models'].keys())}")
    print(f"   APP Model Status : {res['models']['APP']['status']}")

    # 3. Legitimate Transaction Test
    print("\n3. Testing POST /predict (Normal / Legitimate Case)...")
    legit_payload = {
        "transaction_id": "TXN_LEGIT_001",
        "type": "PAYMENT",
        "amount": 45.99,
        "cop_result": "PASS",
        "cop_override": False,
        "call_before_transaction": False,
        "sms_before_transaction": False,
        "transfer_percentage_of_balance": 0.02,
        "round_amount_flag": 0,
        "beneficiary_known": True,
        "customer_age": 28,
        "customer_avg_transaction": 40.0
    }
    status, res_legit = make_request("POST", "/predict", legit_payload)
    print(f"   Status Code       : {status}")
    print(f"   Fraud Probability : {res_legit['fraud_probability']}")
    print(f"   Risk Level        : {res_legit['risk_level']}")
    print(f"   Decision          : {res_legit['decision']}")
    print(f"   Flagged Strict    : {res_legit['flagged_strict_01_fpr']}")
    print(f"   Inference Time    : {res_legit['inference_time_ms']} ms")
    assert status == 200, "Predict failed!"
    assert res_legit["fraud_probability"] < 0.01, "Legitimate transfer must have low fraud probability!"
    assert res_legit["decision"] == "ALLOW", "Legit transfer should be allowed!"

    # 4. Fraudulent Transaction Test (Full Coached APP Scam - Row 7 profile)
    print("\n4. Testing POST /predict (High-Risk Coached APP Fraud Case)...")
    fraud_payload = {
        "transaction_id": "TXN_FRAUD_001",
        "type": "CASH_OUT",
        "amount": 10000.0,
        "isFlaggedFraud": 0,
        "transaction_hour": 15,
        "transaction_day": 16,
        "is_weekend": 0,
        "customer_transaction_count": 22,
        "customer_avg_transaction": 210.0,
        "customer_std_transaction": 90.0,
        "customer_max_transaction": 500.0,
        "customer_amount_zscore": 108.7,
        "amount_vs_average_ratio": 47.61,
        "days_since_first_transaction": 180,
        "beneficiary_transaction_count": 1,
        "beneficiary_total_received": 10000.0,
        "beneficiary_avg_received": 10000.0,
        "beneficiary_unique_senders": 1,
        "is_new_beneficiary": 1,
        "beneficiary_age_days": 1,
        "beneficiary_risk_score": 0.80,
        "balance_change_ratio": 1.0,
        "transfer_percentage_of_balance": 0.90,
        "large_transfer_flag": 1,
        "round_amount_flag": 1,
        "high_risk_amount_flag": 1,
        "transaction_velocity_1h": 5,
        "transaction_velocity_24h": 10,
        "cop_result": "FAIL",
        "cop_override": True,
        "call_before_transaction": True,
        "sms_before_transaction": True,
        "victim_previous_fraud_count": 0,
        "victim_risk_score": 0.70,
        "beneficiary_known": False,
        "first_time_payee": True,
        "customer_age": 55,
        "account_age_days": 900,
        "salary_band": "80k-100k",
        "employment_status": "EMPLOYED"
    }
    status, res_fraud = make_request("POST", "/predict", fraud_payload)
    print(f"   Status Code       : {status}")
    print(f"   Fraud Probability : {res_fraud['fraud_probability']}")
    print(f"   Risk Level        : {res_fraud['risk_level']}")
    print(f"   Decision          : {res_fraud['decision']}")
    print(f"   Flagged Strict    : {res_fraud['flagged_strict_01_fpr']}")
    print(f"   Key Risk Drivers  :")
    for d in res_fraud["key_risk_drivers"]:
        print(f"     * {d}")
    assert status == 200, "Fraud predict failed!"
    assert res_fraud["fraud_probability"] > 0.99, "Fraud transfer must have high probability!"
    assert res_fraud["flagged_strict_01_fpr"] is True, "Fraud transfer must be flagged strictly!"

    # 5. Batch Predictions
    print("\n5. Testing POST /predict/batch...")
    batch_payload = {"transactions": [legit_payload, fraud_payload]}
    status, res_batch = make_request("POST", "/predict/batch", batch_payload)
    print(f"   Total Transactions Processed: {res_batch['total_transactions']}")
    print(f"   Flagged Fraudulent Count     : {res_batch['flagged_count']}")
    print(f"   Clean / Allowed Count        : {res_batch['clean_count']}")
    assert res_batch["flagged_count"] == 1, "Batch should flag exactly 1 fraud transaction!"

    # 6. Analyze Endpoint Test (Hackathon Multi-Model Aggregator interface)
    print("\n6. Testing POST /analyze (Multi-Engine Aggregation Interface)...")
    status, res_analyze = make_request("POST", "/analyze", fraud_payload)
    print(f"   Overall Risk Score : {res_analyze['overall_risk_score']}")
    print(f"   Primary Fraud Type : {res_analyze['primary_fraud_type']}")
    print(f"   Recommendation     : {res_analyze['recommendation']}")
    assert res_analyze["primary_fraud_type"] == "APP", "Primary fraud type must be APP!"

    print("\n" + "=" * 70)
    print("   ALL DOCKER CONTAINER API VERIFICATION TESTS PASSED! (100%)       ")
    print("=" * 70)
    return True

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
