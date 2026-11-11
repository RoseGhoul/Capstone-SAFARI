import os
import sys
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import recall_score, precision_score, f1_score, average_precision_score, roc_auc_score

# Ensure project modules can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

def test_full_split():
    print("==================================================================")
    # 1. Paths of saved model and dataset
    model_path = os.path.join(config.PROCESSED_DIR, "model_ablated.pkl")
    dataset_path = config.PROCESSED_DATA_PATH
    
    if not os.path.exists(model_path):
        print(f"Error: Model pickle file not found at {model_path}!")
        print("Please run train_model.py once to train and save the model.")
        return
        
    print(f"Loading pickled Model B (Ablated) from: {model_path}...")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print("Model B loaded successfully.")
    
    print(f"Loading preprocessed dataset from: {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    # 2. Extract Test Split (step > 650)
    test_df = df[df["step"] > 650].copy()
    print(f"Test Split Shape: {test_df.shape} (Positives = {test_df['app_fraud_label'].sum():,}, Negatives = {(test_df['app_fraud_label'] == 0).sum():,})")
    print("==================================================================\n")
    
    # 3. Define Model B Feature Schema (39 columns)
    features = [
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
    
    X_test = test_df[features].copy()
    y_test = test_df["app_fraud_label"].values
    
    # Cast categoricals
    cat_cols = ["type", "cop_result", "employment_status", "salary_band"]
    for col in cat_cols:
        if col in X_test.columns:
            X_test[col] = X_test[col].astype("category")
            
    # 4. Perform Inference (Get Probabilities)
    print("Running inference on all 80,826 test transactions...")
    probs = model.predict_proba(X_test)[:, 1]
    
    # 5. Define thresholds selected in Validation
    th_01 = 0.998786
    th_1 = 0.001162
    
    # 6. Compute metrics
    # at 0.1% FPR
    y_pred_01 = (probs >= th_01).astype(int)
    rec_01 = recall_score(y_test, y_pred_01)
    prec_01 = precision_score(y_test, y_pred_01)
    f1_01 = f1_score(y_test, y_pred_01)
    fp_01 = ((y_pred_01 == 1) & (y_test == 0)).sum()
    tn_01 = ((y_pred_01 == 0) & (y_test == 0)).sum()
    fpr_01 = fp_01 / (fp_01 + tn_01)
    
    # at 1.0% FPR
    y_pred_1 = (probs >= th_1).astype(int)
    rec_1 = recall_score(y_test, y_pred_1)
    prec_1 = precision_score(y_test, y_pred_1)
    f1_1 = f1_score(y_test, y_pred_1)
    fp_1 = ((y_pred_1 == 1) & (y_test == 0)).sum()
    tn_1 = ((y_pred_1 == 0) & (y_test == 0)).sum()
    fpr_1 = fp_1 / (fp_1 + tn_1)
    
    # General classification metrics
    roc_auc = roc_auc_score(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)
    
    # 7. Print Results Table
    print("\n" + "=" * 55)
    print("            Model B Evaluation Summary (Test Set)       ")
    print("=" * 55)
    print(f"ROC-AUC score: {roc_auc:.6f}")
    print(f"PR-AUC score : {pr_auc:.6f}")
    print("-" * 55)
    print(f"At Target 0.1% FPR Threshold ({th_01:.6f}):")
    print(f" - Actual FPR : {fpr_01*100:.4f}% (False Alarms: {fp_01})")
    print(f" - Recall     : {rec_01*100:.2f}% (Fraud Caught: {y_pred_01[y_test == 1].sum()}/{y_test.sum()})")
    print(f" - Precision  : {prec_01*100:.2f}%")
    print(f" - F1-Score   : {f1_01:.4f}")
    print("-" * 55)
    print(f"At Target 1.0% FPR Threshold ({th_1:.6f}):")
    print(f" - Actual FPR : {fpr_1*100:.4f}% (False Alarms: {fp_1})")
    print(f" - Recall     : {rec_1*100:.2f}% (Fraud Caught: {y_pred_1[y_test == 1].sum()}/{y_test.sum()})")
    print(f" - Precision  : {prec_1*100:.2f}%")
    print(f" - F1-Score   : {f1_1:.4f}")
    print("=" * 55)

if __name__ == "__main__":
    test_full_split()
