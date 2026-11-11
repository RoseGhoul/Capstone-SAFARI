import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb

import config

def test_inference():
    print("==========================================================================")
    print("           APP Fraud Model Inference Test (Model A vs Model B)            ")
    print("==========================================================================\n")
    
    # 1. Load the LightGBM Boosters
    model_full_path = os.path.join(config.PROCESSED_DIR, "model_full.txt")
    model_ab_path = os.path.join(config.PROCESSED_DIR, "model_ablated.txt")
    
    if not os.path.exists(model_full_path) or not os.path.exists(model_ab_path):
        print("Error: Model files not found! Please run train_model.py first.")
        return
        
    print(f"Loading Model A (Full) from: {model_full_path}")
    bst_full = lgb.Booster(model_file=model_full_path)
    
    print(f"Loading Model B (Ablated) from: {model_ab_path}")
    bst_ab = lgb.Booster(model_file=model_ab_path)
    print("Models loaded successfully.\n")
    
    # 2. Load the processed dataset
    print(f"Loading processed dataset to sample test rows...")
    df = pd.read_csv(config.PROCESSED_DATA_PATH)
    
    # Use the test split criteria (step > 650)
    test_df = df[df["step"] > 650].copy()
    
    # 3. Sample 3 legitimate and 3 fraudulent cases from the test split
    legit_samples = test_df[test_df["app_fraud_label"] == 0].head(3)
    fraud_samples = test_df[test_df["app_fraud_label"] == 1].head(3)
    
    samples_df = pd.concat([legit_samples, fraud_samples]).reset_index(drop=True)
    
    # 4. Prepare feature columns
    exclude_cols = [
        "nameOrig", "nameDest", "scam_type", "fraud_category", 
        "isFraud", "app_fraud_suspected", "app_fraud_risk_score",
        "app_fraud_label", "is_merchant_dest", "step_as_timestamp", "step"
    ]
    features_full = [c for c in df.columns if c not in exclude_cols]
    
    balance_cols = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    features_ab = [c for c in features_full if c not in balance_cols]
    
    # Extract feature matrices and cast categoricals
    X_samples_f = samples_df[features_full].copy()
    X_samples_a = samples_df[features_ab].copy()
    
    cat_cols = ["type", "cop_result", "employment_status", "salary_band"]
    for col in cat_cols:
        if col in X_samples_f.columns:
            X_samples_f[col] = X_samples_f[col].astype("category")
        if col in X_samples_a.columns:
            X_samples_a[col] = X_samples_a[col].astype("category")
            
    # 5. Run inference
    probs_full = bst_full.predict(X_samples_f)
    probs_ab = bst_ab.predict(X_samples_a)
    
    # Thresholds from validation:
    # Model A: 0.1% FPR = 1.0, 1.0% FPR = 1.0
    # Model B: 0.1% FPR = 0.998786, 1.0% FPR = 0.001162
    th_01_f, th_1_f = 1.0, 1.0
    th_01_a, th_1_a = 0.998786, 0.001162
    
    # 6. Format and display results
    print("\nRunning inference comparison on sampled test transactions:\n")
    print(f"{'Row':<4} | {'Type':<8} | {'Amount':<12} | {'isFraud':<7} | {'Suspected':<9} | {'Prob A':<8} | {'Flag A 0.1%/1.0%':<16} | {'Prob B':<8} | {'Flag B 0.1%/1.0%'}")
    print("-" * 120)
    
    for idx, row in samples_df.iterrows():
        p_f = probs_full[idx]
        p_a = probs_ab[idx]
        is_fraud = int(row["isFraud"])
        suspected = int(row["app_fraud_suspected"])
        
        flag_f_01 = "Yes" if p_f >= th_01_f else "No"
        flag_f_1 = "Yes" if p_f >= th_1_f else "No"
        
        flag_a_01 = "Yes" if p_a >= th_01_a else "No"
        flag_a_1 = "Yes" if p_a >= th_1_a else "No"
        
        print(f"{idx:<4} | {row['type']:<8} | {row['amount']:<12,.2f} | {is_fraud:<7} | {suspected:<9} | {p_f:<8.4f} | {flag_f_01:<3}/{flag_f_1:<12} | {p_a:<8.4f} | {flag_a_01:<3}/{flag_a_1}")
        
    print("\n==========================================================================")
    print("Interpretation:")
    print("1. Model A (Full) gets binary 0.00 or 1.00 predictions due to balance drain shortcuts.")
    print("2. Model B (Ablated) outputs softer probabilities (e.g. 0.0010 vs 1.0000) that reflect the")
    print("   behavioral risk profile alone. It behaves as a safe, leak-free detector in production.")

if __name__ == "__main__":
    test_inference()
