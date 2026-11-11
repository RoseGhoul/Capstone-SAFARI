import os
import sys
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import recall_score, precision_score, f1_score

# Ensure project modules can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

def generate_new_test_samples():
    print("==================================================================")
    print("        Generating 10 New Random Test Cases (6 Legit, 4 Fraud)    ")
    print("==================================================================\n")
    
    # 1. Define Model B Feature Schema (39 columns)
    features = [
        "type", "amount", "isFlaggedFraud", "transaction_hour", "transaction_day", "is_weekend",
        "customer_transaction_count", "customer_avg_transaction", "customer_std_transaction",
        "customer_max_transaction", "customer_amount_zscore", "amount_vs_average_ratio",
        "days_since_first_transaction",
        "beneficiary_transaction_count", "beneficiary_total_received", "beneficiary_avg_received",
        "beneficiary_unique_senders", "is_new_beneficiary", "balance_change_ratio", "transfer_percentage_of_balance",
        "large_transfer_flag", "round_amount_flag", "high_risk_amount_flag", "transaction_velocity_1h",
        "transaction_velocity_24h", "customer_age", "account_age_days", "salary_band", "employment_status",
        "beneficiary_age_days", "beneficiary_risk_score", "cop_result", "cop_override",
        "call_before_transaction", "sms_before_transaction", "victim_previous_fraud_count", "victim_risk_score",
        "beneficiary_known", "first_time_payee"
    ]
    
    # 2. Build 6 Legitimate Entries (app_fraud_label = 0)
    legit_data = [
        # Normal card payment
        {"type": "PAYMENT", "amount": 15.50, "isFlaggedFraud": 0, "transaction_hour": 10, "transaction_day": 15, "is_weekend": 0,
         "customer_transaction_count": 45, "customer_avg_transaction": 22.0, "customer_std_transaction": 5.0,
         "customer_max_transaction": 60.0, "customer_amount_zscore": -1.3, "amount_vs_average_ratio": 0.7,
         "days_since_first_transaction": 120,
         "beneficiary_transaction_count": 12000, "beneficiary_total_received": 240000.0, "beneficiary_avg_received": 20.0,
         "beneficiary_unique_senders": 450, "is_new_beneficiary": 0, "beneficiary_age_days": 180, "beneficiary_risk_score": 0.05,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.01, "large_transfer_flag": 0,
         "round_amount_flag": 0, "high_risk_amount_flag": 0, "transaction_velocity_1h": 1, "transaction_velocity_24h": 3,
         "cop_result": "PASS", "cop_override": False, "call_before_transaction": False, "sms_before_transaction": False,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.12, "beneficiary_known": True, "first_time_payee": False,
         "customer_age": 34, "account_age_days": 720, "salary_band": "30k-50k", "employment_status": "EMPLOYED"},
         
        # ATM cash-in
        {"type": "CASH_IN", "amount": 2000.0, "isFlaggedFraud": 0, "transaction_hour": 14, "transaction_day": 16, "is_weekend": 0,
         "customer_transaction_count": 12, "customer_avg_transaction": 1500.0, "customer_std_transaction": 400.0,
         "customer_max_transaction": 3000.0, "customer_amount_zscore": 1.25, "amount_vs_average_ratio": 1.33,
         "days_since_first_transaction": 90,
         "beneficiary_transaction_count": 89000, "beneficiary_total_received": 178000000.0, "beneficiary_avg_received": 2000.0,
         "beneficiary_unique_senders": 1, "is_new_beneficiary": 0, "beneficiary_age_days": 1200, "beneficiary_risk_score": 0.0,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.15, "large_transfer_flag": 0,
         "round_amount_flag": 1, "high_risk_amount_flag": 0, "transaction_velocity_1h": 1, "transaction_velocity_24h": 1,
         "cop_result": "PASS", "cop_override": False, "call_before_transaction": False, "sms_before_transaction": False,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.08, "beneficiary_known": True, "first_time_payee": False,
         "customer_age": 45, "account_age_days": 1800, "salary_band": "50k-80k", "employment_status": "EMPLOYED"},
         
        # Small cash-out
        {"type": "CASH_OUT", "amount": 120.45, "isFlaggedFraud": 0, "transaction_hour": 18, "transaction_day": 17, "is_weekend": 1,
         "customer_transaction_count": 80, "customer_avg_transaction": 110.0, "customer_std_transaction": 30.0,
         "customer_max_transaction": 250.0, "customer_amount_zscore": 0.35, "amount_vs_average_ratio": 1.09,
         "days_since_first_transaction": 45,
         "beneficiary_transaction_count": 5600, "beneficiary_total_received": 840000.0, "beneficiary_avg_received": 150.0,
         "beneficiary_unique_senders": 1, "is_new_beneficiary": 0, "beneficiary_age_days": 540, "beneficiary_risk_score": 0.02,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.05, "large_transfer_flag": 0,
         "round_amount_flag": 0, "high_risk_amount_flag": 0, "transaction_velocity_1h": 2, "transaction_velocity_24h": 4,
         "cop_result": "PASS", "cop_override": False, "call_before_transaction": False, "sms_before_transaction": False,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.15, "beneficiary_known": True, "first_time_payee": False,
         "customer_age": 28, "account_age_days": 360, "salary_band": "10k-30k", "employment_status": "EMPLOYED"},

        # Regular peer transfer
        {"type": "TRANSFER", "amount": 350.00, "isFlaggedFraud": 0, "transaction_hour": 9, "transaction_day": 18, "is_weekend": 0,
         "customer_transaction_count": 30, "customer_avg_transaction": 320.0, "customer_std_transaction": 80.0,
         "customer_max_transaction": 600.0, "customer_amount_zscore": 0.375, "amount_vs_average_ratio": 1.09,
         "days_since_first_transaction": 60,
         "beneficiary_transaction_count": 8, "beneficiary_total_received": 2800.0, "beneficiary_avg_received": 350.0,
         "beneficiary_unique_senders": 1, "is_new_beneficiary": 0, "beneficiary_age_days": 90, "beneficiary_risk_score": 0.05,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.08, "large_transfer_flag": 0,
         "round_amount_flag": 0, "high_risk_amount_flag": 0, "transaction_velocity_1h": 1, "transaction_velocity_24h": 2,
         "cop_result": "PASS", "cop_override": False, "call_before_transaction": False, "sms_before_transaction": False,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.10, "beneficiary_known": True, "first_time_payee": False,
         "customer_age": 52, "account_age_days": 1200, "salary_band": "50k-80k", "employment_status": "EMPLOYED"},

        # Grocery purchase
        {"type": "PAYMENT", "amount": 45.99, "isFlaggedFraud": 0, "transaction_hour": 16, "transaction_day": 19, "is_weekend": 0,
         "customer_transaction_count": 150, "customer_avg_transaction": 40.0, "customer_std_transaction": 15.0,
         "customer_max_transaction": 120.0, "customer_amount_zscore": 0.4, "amount_vs_average_ratio": 1.15,
         "days_since_first_transaction": 200,
         "beneficiary_transaction_count": 45000, "beneficiary_total_received": 1800000.0, "beneficiary_avg_received": 40.0,
         "beneficiary_unique_senders": 2500, "is_new_beneficiary": 0, "beneficiary_age_days": 900, "beneficiary_risk_score": 0.01,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.02, "large_transfer_flag": 0,
         "round_amount_flag": 0, "high_risk_amount_flag": 0, "transaction_velocity_1h": 1, "transaction_velocity_24h": 5,
         "cop_result": "PASS", "cop_override": False, "call_before_transaction": False, "sms_before_transaction": False,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.11, "beneficiary_known": True, "first_time_payee": False,
         "customer_age": 22, "account_age_days": 180, "salary_band": "under 10k", "employment_status": "STUDENT"},

        # Salary transfer out
        {"type": "TRANSFER", "amount": 1200.0, "isFlaggedFraud": 0, "transaction_hour": 12, "transaction_day": 20, "is_weekend": 0,
         "customer_transaction_count": 5, "customer_avg_transaction": 1200.0, "customer_std_transaction": 100.0,
         "customer_max_transaction": 1500.0, "customer_amount_zscore": 0.0, "amount_vs_average_ratio": 1.0,
         "days_since_first_transaction": 150,
         "beneficiary_transaction_count": 18, "beneficiary_total_received": 21600.0, "beneficiary_avg_received": 1200.0,
         "beneficiary_unique_senders": 1, "is_new_beneficiary": 0, "beneficiary_age_days": 150, "beneficiary_risk_score": 0.05,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.35, "large_transfer_flag": 0,
         "round_amount_flag": 1, "high_risk_amount_flag": 0, "transaction_velocity_1h": 1, "transaction_velocity_24h": 1,
         "cop_result": "PASS", "cop_override": False, "call_before_transaction": False, "sms_before_transaction": False,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.09, "beneficiary_known": True, "first_time_payee": False,
         "customer_age": 30, "account_age_days": 450, "salary_band": "30k-50k", "employment_status": "EMPLOYED"}
    ]
    
    # 3. Build 4 Fraudulent APP Entries (app_fraud_label = 1)
    # They exhibit high balance depletion, CoP failures, overrides, and pre-transaction call anomalies
    fraud_data = [
        # Investment scam victim (TRANSFER)
        {"type": "TRANSFER", "amount": 5000.0, "isFlaggedFraud": 0, "transaction_hour": 11, "transaction_day": 15, "is_weekend": 0,
         "customer_transaction_count": 18, "customer_avg_transaction": 120.0, "customer_std_transaction": 45.0,
         "customer_max_transaction": 300.0, "customer_amount_zscore": 108.4, "amount_vs_average_ratio": 41.67,
         "days_since_first_transaction": 300,
         "beneficiary_transaction_count": 0, "beneficiary_total_received": 0.0, "beneficiary_avg_received": 0.0,
         "beneficiary_unique_senders": 0, "is_new_beneficiary": 1, "beneficiary_age_days": 0, "beneficiary_risk_score": 0.85,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.95, "large_transfer_flag": 1,
         "round_amount_flag": 1, "high_risk_amount_flag": 1, "transaction_velocity_1h": 4, "transaction_velocity_24h": 8,
         "cop_result": "FAIL", "cop_override": True, "call_before_transaction": True, "sms_before_transaction": False,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.65, "beneficiary_known": False, "first_time_payee": True,
         "customer_age": 68, "account_age_days": 1800, "salary_band": "50k-80k", "employment_status": "RETIRED"},
         
        # Impersonation scam victim (CASH_OUT)
        {"type": "CASH_OUT", "amount": 10000.0, "isFlaggedFraud": 0, "transaction_hour": 15, "transaction_day": 16, "is_weekend": 0,
         "customer_transaction_count": 22, "customer_avg_transaction": 210.0, "customer_std_transaction": 90.0,
         "customer_max_transaction": 500.0, "customer_amount_zscore": 108.7, "amount_vs_average_ratio": 47.61,
         "days_since_first_transaction": 180,
         "beneficiary_transaction_count": 1, "beneficiary_total_received": 10000.0, "beneficiary_avg_received": 10000.0,
         "beneficiary_unique_senders": 1, "is_new_beneficiary": 1, "beneficiary_age_days": 1, "beneficiary_risk_score": 0.80,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.90, "large_transfer_flag": 1,
         "round_amount_flag": 1, "high_risk_amount_flag": 1, "transaction_velocity_1h": 5, "transaction_velocity_24h": 10,
         "cop_result": "FAIL", "cop_override": True, "call_before_transaction": True, "sms_before_transaction": True,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.70, "beneficiary_known": False, "first_time_payee": True,
         "customer_age": 55, "account_age_days": 900, "salary_band": "80k-100k", "employment_status": "EMPLOYED"},
         
        # Purchase scam victim (TRANSFER)
        {"type": "TRANSFER", "amount": 25000.0, "isFlaggedFraud": 0, "transaction_hour": 17, "transaction_day": 17, "is_weekend": 1,
         "customer_transaction_count": 50, "customer_avg_transaction": 500.0, "customer_std_transaction": 150.0,
         "customer_max_transaction": 1500.0, "customer_amount_zscore": 163.3, "amount_vs_average_ratio": 50.0,
         "days_since_first_transaction": 450,
         "beneficiary_transaction_count": 2, "beneficiary_total_received": 1200.0, "beneficiary_avg_received": 600.0,
         "beneficiary_unique_senders": 2, "is_new_beneficiary": 1, "beneficiary_age_days": 4, "beneficiary_risk_score": 0.75,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.85, "large_transfer_flag": 1,
         "round_amount_flag": 1, "high_risk_amount_flag": 1, "transaction_velocity_1h": 3, "transaction_velocity_24h": 6,
         "cop_result": "FAIL", "cop_override": True, "call_before_transaction": True, "sms_before_transaction": False,
         "victim_previous_fraud_count": 1, "victim_risk_score": 0.78, "beneficiary_known": False, "first_time_payee": True,
         "customer_age": 42, "account_age_days": 1200, "salary_band": "100k+", "employment_status": "SELF_EMPLOYED"},

        # Romance scam transfer (TRANSFER)
        {"type": "TRANSFER", "amount": 3000.0, "isFlaggedFraud": 0, "transaction_hour": 22, "transaction_day": 18, "is_weekend": 0,
         "customer_transaction_count": 14, "customer_avg_transaction": 75.0, "customer_std_transaction": 25.0,
         "customer_max_transaction": 150.0, "customer_amount_zscore": 117.0, "amount_vs_average_ratio": 40.0,
         "days_since_first_transaction": 600,
         "beneficiary_transaction_count": 1, "beneficiary_total_received": 3000.0, "beneficiary_avg_received": 3000.0,
         "beneficiary_unique_senders": 1, "is_new_beneficiary": 1, "beneficiary_age_days": 2, "beneficiary_risk_score": 0.88,
         "balance_change_ratio": 1.0, "transfer_percentage_of_balance": 0.98, "large_transfer_flag": 1,
         "round_amount_flag": 1, "high_risk_amount_flag": 1, "transaction_velocity_1h": 2, "transaction_velocity_24h": 3,
         "cop_result": "FAIL", "cop_override": True, "call_before_transaction": True, "sms_before_transaction": True,
         "victim_previous_fraud_count": 0, "victim_risk_score": 0.60, "beneficiary_known": False, "first_time_payee": True,
         "customer_age": 72, "account_age_days": 2400, "salary_band": "30k-50k", "employment_status": "RETIRED"}
    ]
    
    # Combined df
    test_df = pd.DataFrame(legit_data + fraud_data)
    y_true = np.array([0]*6 + [1]*4)
    
    # 4. Load the Model B (Ablated) Pickle
    model_path = os.path.join(config.PROCESSED_DIR, "model_ablated.pkl")
    if not os.path.exists(model_path):
        print(f"Error: Model pickle file not found at {model_path}!")
        return
        
    print(f"Loading pickled Model B (Ablated) from: {model_path}...")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print("Model B loaded successfully.\n")
    
    # 5. Extract features and cast categoricals
    X_test = test_df[features].copy()
    cat_cols = ["type", "cop_result", "employment_status", "salary_band"]
    for col in cat_cols:
        if col in X_test.columns:
            X_test[col] = X_test[col].astype("category")
            
    # 6. Run Inference
    probs = model.predict_proba(X_test)[:, 1]
    
    # Define our validation threshold for 0.1% target FPR
    validation_threshold = 0.998786
    y_pred = (probs >= validation_threshold).astype(int)
    
    # 7. Print formatted transaction-level predictions
    print("Inference results on the 10 custom test cases:")
    print("-" * 110)
    print(f"{'Row':<4} | {'Type':<8} | {'Amount':<10} | {'CoP Match':<9} | {'Override':<8} | {'True Label':<10} | {'Pred Prob':<10} | {'Flagged (>=0.9987)'}")
    print("-" * 110)
    
    for idx, row in test_df.iterrows():
        p = probs[idx]
        true_label = "Fraud" if y_true[idx] == 1 else "Legit"
        pred_label = "Yes (RED)" if y_pred[idx] == 1 else "No (GREEN)"
        override_str = "Yes" if row["cop_override"] else "No"
        print(f"{idx:<4} | {row['type']:<8} | {row['amount']:<10.2f} | {row['cop_result']:<9} | {override_str:<8} | {true_label:<10} | {p:<10.6f} | {pred_label}")
        
    print("-" * 110)
    
    # 8. Compute Batch Metrics
    recall = recall_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fpr = fp / (fp + tn + 1e-5)
    
    print("\nBatch Evaluation Metrics on 10 Custom Test Cases:")
    print(f" - True Positives (Detected Fraud): {((y_pred == 1) & (y_true == 1)).sum()}")
    print(f" - False Positives (False Alarms): {fp}")
    print(f" - True Negatives (Correct Legit): {tn}")
    print(f" - False Negatives (Missed Fraud): {((y_pred == 0) & (y_true == 1)).sum()}")
    print("-" * 50)
    print(f" - Recall (Sensitivity): {recall*100:.2f}%")
    print(f" - Precision (Exactness): {precision*100:.2f}%")
    print(f" - False Positive Rate (FPR): {fpr*100:.2f}%")
    print(f" - F1-Score: {f1:.4f}")
    print("====================================================")

if __name__ == "__main__":
    generate_new_test_samples()
