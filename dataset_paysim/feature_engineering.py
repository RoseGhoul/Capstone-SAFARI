import pandas as pd
import numpy as np
from utils import logger, time_block
import config

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds time-based features from the transaction step."""
    logger.info("Adding time-based features")
    # 1 step = 1 hour. Day starts at step 1.
    df["transaction_hour"] = ((df["step"] - 1) % 24).astype("int8")
    df["transaction_day"] = (((df["step"] - 1) // 24) + 1).astype("int16")
    # Assuming Day 1 is Monday (Day 6 & 7 are Sat/Sun)
    df["is_weekend"] = (((df["transaction_day"] - 1) % 7) >= 5).astype("int8")
    return df

def add_customer_behavior_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes expanding customer behavioral statistics.
    Optimized via slice-and-dice to avoid slow groupby transform on unique customer rows.
    """
    logger.info("Adding customer behavioral features")
    
    # Initialize defaults for all customers (which are mostly single-transaction)
    df["customer_transaction_count"] = 0
    df["customer_avg_transaction"] = df["amount"]
    df["customer_std_transaction"] = 0.0
    df["customer_max_transaction"] = df["amount"]
    df["customer_amount_zscore"] = 0.0
    df["amount_vs_average_ratio"] = 1.0
    df["days_since_first_transaction"] = 0.0
    
    # Identify repeat originators
    counts = df["nameOrig"].value_counts()
    repeat_cust = counts[counts > 1].index
    
    if len(repeat_cust) > 0:
        logger.info(f"Computing expanding customer statistics for {len(repeat_cust)} repeat customers")
        mask = df["nameOrig"].isin(repeat_cust)
        df_repeat = df[mask].sort_values(["nameOrig", "step"])
        
        g = df_repeat.groupby("nameOrig")
        
        # Prior count (excluding current transaction)
        df_repeat["count_prior"] = g.cumcount()
        
        # Cumulative Sum & expanding mean
        df_repeat["cumsum_amount"] = g["amount"].cumsum()
        df_repeat["cumsum_prior"] = g["cumsum_amount"].shift(1)
        df_repeat["avg_prior"] = df_repeat["cumsum_prior"] / df_repeat["count_prior"]
        
        # Cumulative Max
        df_repeat["cummax_amount"] = g["amount"].cummax()
        df_repeat["max_prior"] = g["cummax_amount"].shift(1)
        
        # Expanding Variance & Standard Deviation using: Var = (Sum(x^2) - n * Mean^2) / (n - 1)
        df_repeat["amount_sq"] = df_repeat["amount"] ** 2
        df_repeat["cumsum_sq"] = g["amount_sq"].cumsum()
        df_repeat["cumsum_sq_prior"] = g["cumsum_sq"].shift(1)
        
        df_repeat["var_prior"] = (
            df_repeat["cumsum_sq_prior"] - df_repeat["count_prior"] * (df_repeat["avg_prior"] ** 2)
        ) / (df_repeat["count_prior"] - 1)
        # Avoid tiny negative values due to floating-point precision issues
        df_repeat["std_prior"] = np.sqrt(df_repeat["var_prior"].clip(lower=0))
        
        # Temporal days since first transaction
        df_repeat["first_step"] = g["step"].transform("first")
        df_repeat["days_since"] = (df_repeat["step"] - df_repeat["first_step"]) / 24.0
        
        # Map values back to the main DataFrame
        df.loc[mask, "customer_transaction_count"] = df_repeat["count_prior"].astype("int32")
        df.loc[mask, "customer_avg_transaction"] = df_repeat["avg_prior"].fillna(df_repeat["amount"]).astype("float32")
        df.loc[mask, "customer_std_transaction"] = df_repeat["std_prior"].fillna(0.0).astype("float32")
        df.loc[mask, "customer_max_transaction"] = df_repeat["max_prior"].fillna(df_repeat["amount"]).astype("float32")
        df.loc[mask, "days_since_first_transaction"] = df_repeat["days_since"].astype("float32")
        
    # Re-calculate amount ratios & Z-scores for all rows using the computed averages and stds
    df["customer_amount_zscore"] = (
        (df["amount"] - df["customer_avg_transaction"]) 
        / (df["customer_std_transaction"] + 1e-5)
    ).astype("float32")
    df["amount_vs_average_ratio"] = (df["amount"] / (df["customer_avg_transaction"] + 1e-5)).astype("float32")
    
    return df

def add_beneficiary_behavior_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes expanding beneficiary behavioral statistics.
    Uses O(N) vectorized logic for cumulative unique senders to prevent memory issues.
    """
    logger.info("Adding beneficiary behavioral features")
    
    # 1. Sort dataframe by nameDest and step to compute sequential aggregates
    df = df.sort_values(["nameDest", "step"])
    
    g = df.groupby("nameDest")
    
    # Cumulative transaction counts received *before* current transaction
    df["beneficiary_transaction_count"] = g.cumcount().astype("int32")
    
    # Cumulative total received *before* current transaction
    df["beneficiary_total_received"] = g["amount"].cumsum().groupby(df["nameDest"]).shift(1).fillna(0.0).astype("float32")
    
    # Average amount received *before* current transaction
    df["beneficiary_avg_received"] = (df["beneficiary_total_received"] / df["beneficiary_transaction_count"]).fillna(0.0).astype("float32")
    
    # 2. Cumulative Unique Senders (O(N) vectorized approach)
    # Detect the first time a sender-beneficiary pair occurs
    first_pair_mask = ~df.duplicated(subset=["nameOrig", "nameDest"])
    # Sum up the unique senders cumulatively and shift
    df["beneficiary_unique_senders"] = (
        first_pair_mask.groupby(df["nameDest"]).cumsum()
        .groupby(df["nameDest"]).shift(1).fillna(0).astype("int32")
    )
    
    # Flag new beneficiaries
    df["is_new_beneficiary"] = (df["beneficiary_transaction_count"] == 0).astype("int8")
    
    # Record the step at first observed transaction for age calculations
    df["beneficiary_first_step"] = g["step"].transform("first").astype("int32")
    
    return df

def add_transaction_behavior_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds transaction-level flags and features."""
    logger.info("Adding transaction behavioral features")
    
    # Balance change ratio (originator balance change relative to amount)
    df["balance_change_ratio"] = (
        (df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["amount"] + 1e-5)
    ).astype("float32")
    
    # Transfer percentage of sender's balance
    df["transfer_percentage_of_balance"] = (
        df["amount"] / (df["oldbalanceOrg"] + 1e-5)
    ).astype("float32")
    
    # Large transfer flag (above 200,000 and type TRANSFER)
    df["large_transfer_flag"] = (
        (df["amount"] > config.LARGE_TRANSFER_THRESHOLD) & (df["type"] == "TRANSFER")
    ).astype("int8")
    
    # Round amount flag (multiples of 100 or 1000, handling float precision)
    # e.g., amounts like 500, 1000, 50000
    df["round_amount_flag"] = (
        (df["amount"] % 100 < 1e-2) | (df["amount"] % 100 > 99.99)
    ).astype("int8")
    
    # High risk amount flag (above 50,000)
    df["high_risk_amount_flag"] = (
        df["amount"] > config.HIGH_RISK_AMOUNT_THRESHOLD
    ).astype("int8")
    
    return df

def add_rolling_velocities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes transaction velocities in 1h and 24h rolling windows per customer.
    Optimized by executing only on the repeat customer subset.
    """
    logger.info("Adding transaction velocity features")
    
    df["transaction_velocity_1h"] = 0
    df["transaction_velocity_24h"] = 0
    
    # Repeat originators
    counts = df["nameOrig"].value_counts()
    repeat_cust = counts[counts > 1].index
    
    if len(repeat_cust) > 0:
        mask = df["nameOrig"].isin(repeat_cust)
        df_repeat = df[mask].sort_values(["nameOrig", "step"])
        
        # Determine the maximum transaction count dynamically
        max_tx = int(counts.max())
        
        # Initialize velocities on the repeat subset
        df_repeat["velocity_1h"] = 0
        df_repeat["velocity_24h"] = 0
        
        # Calculate velocities using vectorized group lags
        g = df_repeat.groupby("nameOrig")
        for lag in range(1, max_tx):
            lag_step = g["step"].shift(lag)
            # A prior transaction is within the window if the difference is smaller than window hours
            df_repeat["velocity_1h"] += (df_repeat["step"] - lag_step < 1).fillna(False).astype(int)
            df_repeat["velocity_24h"] += (df_repeat["step"] - lag_step < 24).fillna(False).astype(int)
            
        # Map back using original index alignment
        df.loc[mask, "transaction_velocity_1h"] = df_repeat["velocity_1h"].astype("int16")
        df.loc[mask, "transaction_velocity_24h"] = df_repeat["velocity_24h"].astype("int16")
        
    return df


def run_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Runs all behavioral feature engineering steps sequentially."""
    logger.info("Starting Phase 2: Behavioral Feature Engineering")
    
    df = add_time_features(df)
    df = add_customer_behavior_features(df)
    df = add_beneficiary_behavior_features(df)
    df = add_transaction_behavior_features(df)
    df = add_rolling_velocities(df)
    
    # Sort back to original order by indexing if needed, or keep sorted.
    # To keep code simple, we sort by step and index at the end
    df = df.sort_index()
    logger.info("Phase 2 complete.")
    return df
