import os
import json
import pandas as pd
from utils import logger, time_block
import config
import preprocessing
import feature_engineering
import synthetic_app_features
import labeling
import eda
import validate

def get_column_description(col_name: str) -> str:
    """Returns a brief explanation for each column to populate schema.json."""
    descriptions = {
        # Original columns
        "step": "Time step in hours from start of simulation.",
        "type": "Transaction type (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER).",
        "amount": "Transaction amount in local currency.",
        "nameOrig": "Unique ID of the originating customer.",
        "oldbalanceOrg": "Initial balance of originator before transaction.",
        "newbalanceOrig": "Post-transaction balance of originator.",
        "nameDest": "Unique ID of the beneficiary customer.",
        "oldbalanceDest": "Initial balance of beneficiary before transaction (0 for merchants).",
        "newbalanceDest": "Post-transaction balance of beneficiary (0 for merchants).",
        "isFraud": "Ground truth flag for simulation-defined Account Takeover fraud.",
        "isFlaggedFraud": "Original system-flagged fraud for transfers > 200,000.",
        
        # Time features
        "transaction_hour": "Hour of the day of the transaction (0-23).",
        "transaction_day": "Day of the simulation (1-31).",
        "is_weekend": "Flag indicating if the transaction occurred on a weekend (Day 6 or 7).",
        
        # Customer Behaviour
        "customer_transaction_count": "Cumulative number of prior transactions by this originator.",
        "customer_avg_transaction": "Expanding average transaction amount for this originator.",
        "customer_std_transaction": "Expanding standard deviation of transaction amounts for this originator.",
        "customer_max_transaction": "Expanding maximum transaction amount for this originator.",
        "customer_amount_zscore": "Transaction amount Z-score relative to originator's historical average and std.",
        "amount_vs_average_ratio": "Ratio of current transaction amount to originator's expanding average.",
        "days_since_first_transaction": "Days elapsed since the originator's first observed transaction.",
        
        # Beneficiary Behaviour
        "beneficiary_transaction_count": "Cumulative number of prior transactions received by this beneficiary.",
        "beneficiary_total_received": "Expanding sum of all amounts received by this beneficiary.",
        "beneficiary_avg_received": "Expanding average amount received by this beneficiary.",
        "beneficiary_unique_senders": "Expanding count of unique originators who have sent to this beneficiary.",
        "is_new_beneficiary": "Flag indicating if this is the beneficiary's first received transaction.",
        "beneficiary_age_days": "Synthetically generated beneficiary account age in days (mules are younger).",
        "beneficiary_risk_score": "Composite risk score of beneficiary based on age, transaction count, and label.",
        
        # Transaction Behaviour
        "balance_change_ratio": "Ratio of originator balance change relative to the transaction amount.",
        "transfer_percentage_of_balance": "Transaction amount as a fraction of originator's starting balance.",
        "large_transfer_flag": "Flag indicating a TRANSFER transaction exceeding 200,000.",
        "round_amount_flag": "Flag indicating if the transaction amount is a multiple of 100 or 1000.",
        "high_risk_amount_flag": "Flag indicating if the transaction amount exceeds 50,000.",
        "transaction_velocity_1h": "Count of originator's transactions in the trailing 1-hour window.",
        "transaction_velocity_24h": "Count of originator's transactions in the trailing 24-hour window.",
        
        # Synthetic APP Features
        "scam_type": "Descriptive category of the APP fraud (None, Purchase, Romance, Investment, etc.).",
        "cop_result": "Confirmation of Payee result (PASS or FAIL). FAIL is highly correlated with fraud.",
        "cop_override": "Flag indicating if customer overrode CoP warning (FAIL). Common in coached APP scams.",
        "call_before_transaction": "Flag indicating if customer was called immediately before transaction.",
        "sms_before_transaction": "Flag indicating if customer received SMS immediately before transaction.",
        "victim_previous_fraud_count": "Poisson-distributed count of customer's previous fraud victimizations.",
        "victim_risk_score": "Derived score of customer vulnerability based on age, previous frauds, and label.",
        "beneficiary_known": "Flag indicating if originator has transacted with this beneficiary before.",
        "first_time_payee": "Flag indicating if this is the first transaction between this originator and beneficiary.",
        "customer_age": "Customer age in years, mapped with scam-type targeting profiles.",
        "account_age_days": "Customer account age in days.",
        "salary_band": "Categorical salary band (Low, Medium, High, Very High) derived from typical transaction size.",
        "employment_status": "Categorical employment status (Employed, Student, Retired, etc.) conditioned on age.",
        
        # APP Refined Labels
        "app_fraud_risk_score": "Composite probability score representing potential APP fraud risk.",
        "app_fraud_suspected": "Flag indicating if transaction is suspected of APP fraud based on risk score.",
        "app_fraud_label": "Refined target variable (1 if isFraud == 1 or app_fraud_suspected == True).",
        "fraud_category": "Refined category mapping scam type or Normal."
    }
    return descriptions.get(col_name, "Engineered or synthetic feature for APP fraud detection.")

def save_schema(df: pd.DataFrame) -> None:
    """Generates a schema dictionary and saves it to processed/schema.json."""
    logger.info(f"Generating data schema dictionary and saving to {config.SCHEMA_PATH}")
    
    original_cols = [
        "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"
    ]
    
    schema = {
        "dataset_shape": df.shape,
        "columns": {}
    }
    
    for col in df.columns:
        if col == "is_merchant_dest":
            # Temporary internal column, skip in final schema if we drop it, 
            # but let's keep or drop it. We drop it in run_pipeline before saving.
            continue
            
        dtype_name = str(df[col].dtype)
        
        # Classify column source
        if col in original_cols:
            source = "original"
        elif col in [
            "beneficiary_age_days", "beneficiary_risk_score", "scam_type", 
            "cop_result", "cop_override", "call_before_transaction", 
            "sms_before_transaction", "victim_previous_fraud_count", 
            "victim_risk_score", "beneficiary_known", "first_time_payee", 
            "customer_age", "account_age_days", "salary_band", "employment_status"
        ]:
            source = "synthetic_app_scenario"
        elif col in ["app_fraud_risk_score", "app_fraud_suspected", "app_fraud_label", "fraud_category"]:
            source = "refined_labels"
        else:
            source = "engineered_behavioral"
            
        schema["columns"][col] = {
            "dtype": dtype_name,
            "description": get_column_description(col),
            "source": source
        }
        
    with open(config.SCHEMA_PATH, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=4)
        
    logger.info("Schema dictionary written successfully.")

def main():
    """Runs the complete data processing, feature engineering, and validation pipeline."""
    with time_block("Total Pipeline Execution"):
        # Setup directories
        os.makedirs(config.PROCESSED_DIR, exist_ok=True)
        os.makedirs(config.REPORTS_DIR, exist_ok=True)
        os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
        
        # Step 1: Load and Preprocess/Clean
        df = preprocessing.load_raw_dataset()
        raw_shape = df.shape
        
        with time_block("Phase 1: Data Cleaning"):
            df = preprocessing.clean_data(df)
            
        # Step 2: Feature Engineering
        with time_block("Phase 2: Behavioral Feature Engineering"):
            df = feature_engineering.run_feature_engineering(df)
            
        # Step 3: Synthetic Feature Generation
        with time_block("Phase 3: Synthetic APP Features"):
            df = synthetic_app_features.run_synthetic_app_features(df)
            
        # Step 4: Label Refinement
        with time_block("Phase 4: Label Refinement"):
            df = labeling.refine_labels(df)
            
        # Save Schema before dropping any temporary helpers
        save_schema(df)
        
        # Drop temporary helper column used in merchant validation if present
        if "is_merchant_dest" in df.columns:
            df = df.drop(columns=["is_merchant_dest"])
            
        # Step 5: Save Processed Dataset to Disk
        with time_block("Saving Processed Dataset"):
            logger.info(f"Saving final dataset to {config.PROCESSED_DATA_PATH}")
            df.to_csv(config.PROCESSED_DATA_PATH, index=False)
            logger.info(f"Processed dataset saved successfully. Shape: {df.shape}")
            
        # Step 6: Generate EDA Plots
        with time_block("Phase 5: EDA & Visualizations"):
            eda.create_plots(df)
            
        # Step 7: Automated Verification & Validation
        with time_block("Phase 6: Automated Verification"):
            success = validate.run_validation(raw_shape, df)
            if success:
                logger.info("Pipeline completed successfully and validated!")
            else:
                logger.error("Pipeline completed but failed some validation checks. Check reports/pipeline.log.")

if __name__ == "__main__":
    main()
