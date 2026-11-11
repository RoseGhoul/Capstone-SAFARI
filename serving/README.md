# Bank of India — Containerized APP Fraud Detection Microservice

This directory contains the production-grade, containerized FastAPI inference engine for the **Authorized Push Payment (APP) Fraud Detection Model (Model B - Ablated)**.

---

## 1. Quick Start

### Option A: Using Docker Directly
```bash
# Build the Docker image
docker build -t boi-app-fraud-service:v1 serving

# Run the container in the background
docker run -d --name boi-fraud-api -p 8000:8000 boi-app-fraud-service:v1

# View running container status
docker ps
```

### Option B: Using Docker Compose
From the project root:
```bash
docker compose up -d
```

---

## 2. API Endpoints

Interactive Swagger UI documentation is available at:
**`http://localhost:8000/docs`**

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Healthcheck and model readiness probe |
| `GET` | `/models` | List registered fraud detection models and status |
| `GET` | `/models/app/features` | Full 39-feature schema with data types and defaults |
| `GET` | `/models/app/status` | Model status, operating thresholds, and test metrics |
| `POST` | `/predict` | Real-time single transaction fraud inference |
| `POST` | `/predict/app` | Alias for APP model inference |
| `POST` | `/predict/batch` | Batch transaction inference |
| `POST` | `/analyze` | Multi-model aggregation interface for hackathon engine |

---

## 3. Sample Payloads

### Legitimate Transaction Example:
```json
POST /predict
{
  "transaction_id": "TXN_LEGIT_001",
  "type": "PAYMENT",
  "amount": 45.99,
  "cop_result": "PASS",
  "cop_override": false,
  "transfer_percentage_of_balance": 0.02,
  "round_amount_flag": 0,
  "beneficiary_known": true,
  "customer_age": 28,
  "customer_avg_transaction": 40.0
}
```
**Response**:
```json
{
  "transaction_id": "TXN_LEGIT_001",
  "model": "APP_MODEL_B_ABLATED",
  "fraud_probability": 0.000831,
  "prediction": 0,
  "risk_level": "LOW_RISK",
  "flagged_strict_01_fpr": false,
  "flagged_standard_10_fpr": false,
  "decision": "ALLOW",
  "inference_time_ms": 4.97
}
```

---

### Fraudulent Transaction Example (High Risk Coached Scam):
```json
POST /predict
{
  "transaction_id": "TXN_FRAUD_001",
  "type": "CASH_OUT",
  "amount": 10000.0,
  "transfer_percentage_of_balance": 0.90,
  "round_amount_flag": 1,
  "transaction_velocity_1h": 5,
  "transaction_velocity_24h": 10,
  "cop_result": "FAIL",
  "cop_override": true,
  "call_before_transaction": true,
  "sms_before_transaction": true,
  "beneficiary_known": false,
  "first_time_payee": true,
  "beneficiary_risk_score": 0.80,
  "customer_age": 55
}
```
**Response**:
```json
{
  "transaction_id": "TXN_FRAUD_001",
  "model": "APP_MODEL_B_ABLATED",
  "fraud_probability": 1.0,
  "prediction": 1,
  "risk_level": "CRITICAL_FRAUD",
  "flagged_strict_01_fpr": true,
  "decision": "BLOCK_IMMEDIATE",
  "key_risk_drivers": [
    "Critical balance depletion (90% of total balance)",
    "Suspicious round transfer amount (INR 10,000.00)",
    "Confirmation of Payee (CoP) mismatch warning was manually bypassed by customer",
    "Recipient account name did not match CoP bank registry",
    "Active phone call detected immediately prior to payment authorization (social engineering indicator)",
    "First-time transfer to a new, unfamiliar beneficiary account",
    "Abnormal transaction burst velocity (5 transactions in past 60 min)",
    "High risk beneficiary profile score (0.80)"
  ],
  "inference_time_ms": 5.12
}
```

---

## 4. Automated Testing

Run the included verification client to test all endpoints:
```bash
python serving/test_client.py
```
