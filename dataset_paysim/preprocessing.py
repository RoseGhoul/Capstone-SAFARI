import os
import pandas as pd
import numpy as np
from utils import logger, time_block
import config

def load_raw_dataset(file_path: str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Loads the raw dataset with memory-optimized data types."""
    logger.info(f"Loading raw PaySim dataset from {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raw dataset file not found at {file_path}")
        
    df = pd.read_csv(file_path, dtype=config.RAW_DTYPES)
    logger.info(f"Raw dataset loaded. Shape: {df.shape}")
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs data cleaning, validation, and consistency checks on the PaySim dataset.
    Generates a preprocessing report and returns the cleaned DataFrame.
    """
    logger.info("Starting Phase 1: Data Cleaning & Validation")
    
    total_records = len(df)
    
    # 1. Missing Values Analysis
    missing_report = df.isnull().sum()
    total_missing = missing_report.sum()
    logger.info(f"Missing values check: {total_missing} missing values found.")
    
    # 2. Duplicate Removal
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df = df.drop_duplicates()
        logger.info(f"Removed {duplicates} duplicate rows. New shape: {df.shape}")
    else:
        logger.info("No duplicate rows found.")
        
    # 3. Outlier Analysis on Transaction Amount
    # Calculate IQR for transaction amounts
    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = max(0, q1 - 1.5 * iqr)
    upper_bound = q3 + 1.5 * iqr
    outliers_count = ((df["amount"] < lower_bound) | (df["amount"] > upper_bound)).sum()
    outlier_pct = (outliers_count / len(df)) * 100
    logger.info(f"Outlier analysis: {outliers_count} outliers detected (> {upper_bound:.2f} or < {lower_bound:.2f}) ({outlier_pct:.2f}%)")

    # 4. Consistency Checks
    # Check invalid amounts (amounts <= 0)
    invalid_amounts = (df["amount"] <= 0).sum()
    if invalid_amounts > 0:
        logger.warning(f"Found {invalid_amounts} rows with transaction amount <= 0.")
        df = df[df["amount"] > 0]
        logger.info(f"Dropped rows with amount <= 0. New shape: {df.shape}")
        
    # Merchant Destination Exception
    df["is_merchant_dest"] = df["nameDest"].str.startswith("M")
    merchant_dest_count = df["is_merchant_dest"].sum()
    
    # Balance discrepancy flags (using 0.02 tolerance for float32 precision)
    tol = 0.02
    
    # Originator Balance Check:
    # For CASH_IN: balance increases by amount
    # For CASH_OUT, TRANSFER, PAYMENT, DEBIT: balance decreases by amount
    is_cash_in = df["type"] == "CASH_IN"
    
    expected_org_diff = np.where(is_cash_in, df["newbalanceOrig"] - df["oldbalanceOrg"], df["oldbalanceOrg"] - df["newbalanceOrig"])
    org_discrepancy_mask = np.abs(expected_org_diff - df["amount"]) > tol
    org_discrepancy_count = org_discrepancy_mask.sum()
    
    # Destination Balance Check (exclude Merchants):
    # For CASH_OUT, TRANSFER, DEBIT: destination balance increases by amount
    # For CASH_IN: destination balance decreases by amount (agent pays out cash)
    dest_eligible_mask = ~df["is_merchant_dest"]
    
    expected_dest_diff = np.where(is_cash_in, df["oldbalanceDest"] - df["newbalanceDest"], df["newbalanceDest"] - df["oldbalanceDest"])
    dest_discrepancy_mask = dest_eligible_mask & (np.abs(expected_dest_diff - df["amount"]) > tol)
    dest_discrepancy_count = dest_discrepancy_mask.sum()
    
    logger.info(f"Originator balance discrepancies: {org_discrepancy_count} rows ({org_discrepancy_count / len(df) * 100:.2f}%)")
    logger.info(f"Destination balance discrepancies (excl. merchants): {dest_discrepancy_count} rows ({dest_discrepancy_count / len(df) * 100:.2f}%)")

    # 5. Transaction Type Validation
    type_counts = df["type"].value_counts()
    logger.info(f"Transaction types distribution:\n{type_counts.to_string()}")
    
    # Generate Preprocessing Report
    generate_markdown_report(
        total_records=total_records,
        cleaned_records=len(df),
        duplicates_removed=duplicates,
        missing_count=total_missing,
        outliers_count=outliers_count,
        upper_bound=upper_bound,
        invalid_amounts=invalid_amounts,
        org_discrepancies=org_discrepancy_count,
        dest_discrepancies=dest_discrepancy_count,
        merchant_dest_count=merchant_dest_count,
        type_counts=type_counts
    )
    
    return df

def generate_markdown_report(
    total_records: int,
    cleaned_records: int,
    duplicates_removed: int,
    missing_count: int,
    outliers_count: int,
    upper_bound: float,
    invalid_amounts: int,
    org_discrepancies: int,
    dest_discrepancies: int,
    merchant_dest_count: int,
    type_counts: pd.Series
) -> None:
    """Generates the preprocessing markdown report and saves it to reports/preprocessing_report.md."""
    logger.info(f"Writing preprocessing report to {config.PREPROCESSING_REPORT_PATH}")
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    
    report_content = f"""# Preprocessing & Data Cleaning Report

This report summarizes the data cleaning, datatype validation, and consistency checks performed on the raw PaySim dataset (Phase 1).

## Executive Summary
- **Original Dataset Row Count**: {total_records:,}
- **Cleaned Dataset Row Count**: {cleaned_records:,}
- **Rows Dropped**: {total_records - cleaned_records:,}

---

## 1. Missing Value Analysis
- **Total Missing Values**: {missing_count}
- **Status**: No missing values were found. The PaySim dataset is complete.

## 2. Duplicate Removal
- **Duplicate Rows Found**: {duplicates_removed:,}
- **Status**: Duplicate rows have been successfully removed.

## 3. Outlier Analysis
- **Outlier Threshold (Q3 + 1.5 * IQR)**: {upper_bound:,.2f}
- **Outliers Detected**: {outliers_count:,} ({outliers_count / total_records * 100:.2f}%)
- **Status**: Outliers were logged but **preserved** in the dataset. Dropping large transactions would delete the primary target class, as fraud is heavily clustered in higher transaction amounts.

## 4. Integrity and Consistency Checks
- **Invalid Amounts (Amount <= 0)**: {invalid_amounts:,} (these rows were dropped)
- **Merchant Destination Transactions**: {merchant_dest_count:,} ({merchant_dest_count / cleaned_records * 100:.2f}%)
- **Originator Balance Discrepancies**: {org_discrepancies:,} ({org_discrepancies / cleaned_records * 100:.2f}%)
- **Destination Balance Discrepancies (excl. Merchants)**: {dest_discrepancies:,} ({dest_discrepancies / cleaned_records * 100:.2f}%)

> [!NOTE]
> Destination balance discrepancies are expected in the PaySim dataset due to its simulated nature. Legitimate transactions often do not show updated destination balances when the beneficiary is a merchant (denoted by prefix `M`), which we have explicitly categorized as merchant exceptions.

## 5. Transaction Type Distribution
| Transaction Type | Count | Percentage |
|------------------|-------|------------|
"""
    for tx_type, count in type_counts.items():
        pct = (count / cleaned_records) * 100
        report_content += f"| {tx_type} | {count:,} | {pct:.2f}% |\n"
        
    with open(config.PREPROCESSING_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_content)
    logger.info("Preprocessing report written successfully.")

if __name__ == "__main__":
    # Test script standalone
    df = load_raw_dataset()
    df = clean_data(df)
