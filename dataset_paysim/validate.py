import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from utils import logger, time_block
import config

def run_validation(raw_shape: tuple, df: pd.DataFrame) -> bool:
    """Runs automated verification checks on the final processed dataset."""
    logger.info("Starting Automated Dataset Validation")
    
    validation_passed = True
    
    # Fill default na parsed from string 'None' (e.g. when loading from CSV)
    if "scam_type" in df.columns:
        df["scam_type"] = df["scam_type"].fillna("None")
        
    # 1. Row Count Validation (accounting for the 16 dropped invalid records in Phase 1 cleaning)
    expected_rows = raw_shape[0] - 16
    if df.shape[0] != expected_rows and df.shape[0] != raw_shape[0]:
        logger.error(f"Row count mismatch! Raw rows: {raw_shape[0]:,}, Expected: {expected_rows:,}, Processed rows: {df.shape[0]:,}")
        validation_passed = False
    else:
        logger.info(f"Row count validation passed: {df.shape[0]:,} rows.")
        
    # 2. Check for unexpected nulls (excluding original columns)
    expected_cols = [
        "transaction_hour", "transaction_day", "is_weekend",
        "customer_transaction_count", "customer_avg_transaction", "customer_std_transaction",
        "customer_max_transaction", "customer_amount_zscore", "amount_vs_average_ratio",
        "days_since_first_transaction", "beneficiary_transaction_count", "beneficiary_total_received",
        "beneficiary_avg_received", "beneficiary_unique_senders", "is_new_beneficiary",
        "beneficiary_age_days", "beneficiary_risk_score", "balance_change_ratio",
        "transaction_velocity_1h", "transaction_velocity_24h", "large_transfer_flag",
        "round_amount_flag", "high_risk_amount_flag", "transfer_percentage_of_balance",
        "scam_type", "cop_result", "cop_override", "call_before_transaction",
        "sms_before_transaction", "victim_previous_fraud_count", "victim_risk_score",
        "beneficiary_known", "first_time_payee", "customer_age", "account_age_days",
        "salary_band", "employment_status", "app_fraud_label", "app_fraud_suspected",
        "app_fraud_risk_score", "fraud_category"
    ]
    
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        logger.error(f"Missing expected columns: {missing_cols}")
        validation_passed = False
    else:
        # Check null values in the newly engineered columns
        nulls = df[expected_cols].isnull().sum()
        total_nulls = nulls.sum()
        if total_nulls > 0:
            logger.error(f"Null values detected in engineered columns:\n{nulls[nulls > 0].to_string()}")
            validation_passed = False
        else:
            logger.info("Null values validation passed (0 nulls in engineered features).")
            
    # 3. Logical integrity: first_time_payee is exact inverse of beneficiary_known
    if "first_time_payee" in df.columns and "beneficiary_known" in df.columns:
        inverse_check = (df["first_time_payee"] == ~df["beneficiary_known"]).all()
        if not inverse_check:
            logger.error("Logical integrity failure: first_time_payee is not the exact inverse of beneficiary_known!")
            validation_passed = False
        else:
            logger.info("Logical integrity check passed: first_time_payee matches inverse of beneficiary_known.")
            
    # 4. Check for infs / nans in customer Z-score and amount ratio
    for col in ["customer_amount_zscore", "amount_vs_average_ratio"]:
        if col in df.columns:
            if np.isinf(df[col]).any() or df[col].isnull().any():
                logger.error(f"Infinite or null values found in '{col}'!")
                validation_passed = False
                
    # 5. Temporal Leakage spot-check (100 random repeat customers)
    if "customer_avg_transaction" in df.columns:
        logger.info("Performing temporal leakage verification on random customers")
        counts = df["nameOrig"].value_counts()
        repeat_custs = counts[counts > 1].index
        
        if len(repeat_custs) > 0:
            sample_custs = config.rng_behavior.choice(
                repeat_custs, size=min(100, len(repeat_custs)), replace=False
            )
            
            leakage_detected = False
            for cust in sample_custs:
                cust_df = df[df["nameOrig"] == cust].sort_values("step")
                amounts = cust_df["amount"].values
                avg_features = cust_df["customer_avg_transaction"].values
                
                # Check expanding average manually
                for i in range(1, len(amounts)):
                    expected_avg = np.mean(amounts[:i])
                    actual_avg = avg_features[i]
                    if not np.isclose(expected_avg, actual_avg, atol=1e-3):
                        logger.error(
                            f"TEMPORAL LEAKAGE DETECTED for customer {cust} at transaction {i}! "
                            f"Expected expanding average: {expected_avg:.4f}, Actual: {actual_avg:.4f}"
                        )
                        leakage_detected = True
                        validation_passed = False
                        break
                if leakage_detected:
                    break
            if not leakage_detected:
                logger.info("Temporal leakage verification passed: Expanding aggregates are temporally safe.")
        else:
            logger.warning("No repeat customers found for temporal leakage spot check.")
            
    # 6. Label Leakage Check: verify no single feature exceeds AUC threshold
    if "isFraud" in df.columns:
        logger.info("Performing label leakage validation")
        synthetic_cols_check = [
            "cop_result", "cop_override", "call_before_transaction", 
            "sms_before_transaction", "first_time_payee", "beneficiary_known",
            "victim_previous_fraud_count", "victim_risk_score", "beneficiary_age_days",
            "beneficiary_risk_score", "customer_age", "account_age_days"
        ]
        
        y = df["isFraud"].values
        leakage_found = False
        
        for col in synthetic_cols_check:
            if col not in df.columns:
                continue
            x = df[col]
            if x.dtype.name in ['category', 'object', 'string', 'str'] or pd.api.types.is_string_dtype(x):
                category_means = df.groupby(col, observed=False)["isFraud"].mean()
                encoded_x = x.map(category_means).fillna(0.0)
            else:
                encoded_x = x.fillna(0.0)
                
            auc = roc_auc_score(y, encoded_x)
            auc = max(auc, 1.0 - auc)
            
            if col == "scam_type":
                continue # descriptive category
                
            if auc > config.LEAKAGE_AUC_THRESHOLD:
                logger.error(f"LABEL LEAKAGE FAILURE: Feature '{col}' AUC = {auc:.4f} (> {config.LEAKAGE_AUC_THRESHOLD})")
                leakage_found = True
                validation_passed = False
                
        if not leakage_found:
            logger.info("Label leakage validation passed: No single feature leaks the label.")
            
    # 7. Check if plots were successfully generated
    plot_names = [
        "fraud_vs_non_fraud.png", "transaction_amount_dist.png", "scam_types_dist.png",
        "cop_success_rate.png", "beneficiary_risk_dist.png", "customer_behaviour_dist.png",
        "correlation_heatmap.png", "leakage_audit_auc.png"
    ]
    for plot in plot_names:
        plot_path = os.path.join(config.OUTPUTS_DIR, plot)
        if not os.path.exists(plot_path):
            logger.error(f"Verification failure: Plot file not found at {plot_path}")
            validation_passed = False
            
    if validation_passed:
        logger.info("All verification assertions PASSED successfully!")
    else:
        logger.error("Some verification assertions FAILED! Check the logs above.")
        
    return validation_passed

if __name__ == "__main__":
    # Test script standalone
    if os.path.exists(config.PROCESSED_DATA_PATH):
        df = pd.read_csv(config.PROCESSED_DATA_PATH)
        run_validation((6362620, 11), df)
    else:
        print("Processed dataset not found. Run the pipeline first.")
