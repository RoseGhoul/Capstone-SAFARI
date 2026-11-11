import pandas as pd
import numpy as np
from utils import logger, time_block
import config

def generate_beneficiary_ages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates synthetic age in days for beneficiary accounts.
    Uses a vectorized approach grouped by unique destination.
    """
    logger.info("Generating synthetic beneficiary account ages")
    
    unique_dests = df["nameDest"].unique()
    n_unique = len(unique_dests)
    
    # 1. Get the 'isFraud' label of the first transaction for each unique destination
    # We use this as a feature to condition the initial age (mule accounts are young)
    first_idx = df.groupby("nameDest", observed=True)["step"].idxmin()
    first_isfraud = df.loc[first_idx, "isFraud"].values
    
    # 2. Sample base age and apply noisy, bounded fraud reduction
    base_ages = config.rng_synthetic.uniform(60, 1000, size=n_unique)
    fraud_reduction_pct = config.rng_synthetic.beta(2, 2, size=n_unique) * 0.95  # up to 95% reduction
    
    initial_ages = base_ages * (1.0 - first_isfraud * fraud_reduction_pct)
    initial_ages = np.clip(initial_ages, 1.0, None)  # minimum age is 1 day
    
    # Map back to unique destinations
    dest_age_map = dict(zip(unique_dests, initial_ages))
    df["beneficiary_initial_age"] = df["nameDest"].map(dest_age_map)
    
    # Age increases with elapsed steps (1 step = 1 hour = 1/24 day)
    df["beneficiary_age_days"] = (
        df["beneficiary_initial_age"] + (df["step"] - df["beneficiary_first_step"]) / 24.0
    ).astype("float32")
    
    df = df.drop(columns=["beneficiary_initial_age", "beneficiary_first_step"])
    return df

def generate_beneficiary_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates beneficiary risk scores based on age and newness, with a noisy fraud lift."""
    logger.info("Generating beneficiary risk scores")
    
    # Base risk decreases with account age (younger accounts are riskier)
    base_risk = 1.0 - (df["beneficiary_age_days"] / 1000.0)
    base_risk = np.clip(base_risk, 0.0, 1.0)
    
    # Add risk for new beneficiaries
    new_dest_risk = df["is_new_beneficiary"] * 0.2
    
    # Add a noisy fraud lift (mules are riskier)
    fraud_lift = df["isFraud"] * (config.rng_synthetic.beta(2, 2, size=len(df)) * 0.3)
    
    # Add small normal noise
    noise = config.rng_synthetic.normal(0, 0.03, size=len(df))
    
    df["beneficiary_risk_score"] = np.clip(
        base_risk + new_dest_risk + fraud_lift + noise, 0.0, 1.0
    ).astype("float32")
    
    return df

def generate_scam_types(df: pd.DataFrame) -> pd.DataFrame:
    """Assigns realistic scam types to fraudulent records based on transaction amount."""
    logger.info("Generating scam types for fraudulent transactions")
    
    # Initialize all as None
    df["scam_type"] = "None"
    
    fraud_mask = df["isFraud"] == 1
    n_fraud = fraud_mask.sum()
    
    if n_fraud > 0:
        amounts = df.loc[fraud_mask, "amount"].values
        scam_categories = np.empty(n_fraud, dtype=object)
        
        # Categorize by amount bands
        small_mask = amounts < 2000.0
        medium_mask = (amounts >= 2000.0) & (amounts < 20000.0)
        large_mask = amounts >= 20000.0
        
        # Small scams (e.g. Purchase, Advance Fee)
        n_small = small_mask.sum()
        if n_small > 0:
            scam_categories[small_mask] = config.rng_synthetic.choice(
                ["Purchase", "Advance Fee", "Romance", "Family Impersonation"],
                size=n_small,
                p=[0.50, 0.30, 0.10, 0.10]
            )
            
        # Medium scams (e.g. Romance, Family, Bank Impersonation)
        n_medium = medium_mask.sum()
        if n_medium > 0:
            scam_categories[medium_mask] = config.rng_synthetic.choice(
                ["Romance", "Family Impersonation", "Bank Impersonation", "Purchase", "Advance Fee", "Investment"],
                size=n_medium,
                p=[0.30, 0.25, 0.20, 0.10, 0.10, 0.05]
            )
            
        # Large scams (e.g. Investment, Bank, Police Impersonation)
        n_large = large_mask.sum()
        if n_large > 0:
            scam_categories[large_mask] = config.rng_synthetic.choice(
                ["Investment", "Bank Impersonation", "Police Impersonation", "Romance", "Family Impersonation"],
                size=n_large,
                p=[0.40, 0.25, 0.15, 0.10, 0.10]
            )
            
        df.loc[fraud_mask, "scam_type"] = scam_categories
        
    df["scam_type"] = df["scam_type"].astype("category")
    return df

def generate_cop_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generates Confirmation of Payee (CoP) results and customer overrides."""
    logger.info("Generating CoP results and customer overrides")
    
    # 1. CoP Result (PASS or FAIL)
    # Legitimate base fail rate is 1%. Fraud has a noisy lift (15% - 75% fail rate)
    base_fail_rate = 0.01
    fraud_lift = config.rng_synthetic.beta(2, 5, size=len(df)) * 0.5 + 0.15
    p_fail = base_fail_rate + df["isFraud"] * fraud_lift
    p_fail = np.clip(p_fail, 0.0, 1.0)
    
    draw_fail = config.rng_synthetic.random(size=len(df)) < p_fail
    df["cop_result"] = np.where(draw_fail, "FAIL", "PASS")
    df["cop_result"] = df["cop_result"].astype("category")
    
    # 2. CoP Override (Customer overrides the warning)
    # Only possible if CoP result is FAIL
    fail_mask = df["cop_result"] == "FAIL"
    n_fail = fail_mask.sum()
    
    df["cop_override"] = False
    
    if n_fail > 0:
        # Probabilities of override: 5% for normal, 60%-90% for fraud (coached by fraudster)
        isfraud_fail = df.loc[fail_mask, "isFraud"].values
        base_override_rate = 0.05
        fraud_override_lift = config.rng_synthetic.beta(4, 2, size=n_fail) * 0.3 + 0.55
        
        p_override = base_override_rate + isfraud_fail * fraud_override_lift
        p_override = np.clip(p_override, 0.0, 1.0)
        
        draw_override = config.rng_synthetic.random(size=n_fail) < p_override
        df.loc[fail_mask, "cop_override"] = draw_override
        
    df["cop_override"] = df["cop_override"].astype(bool)
    return df

def generate_communication_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Generates call_before_transaction and sms_before_transaction flags."""
    logger.info("Generating communication flags (call/SMS)")
    
    # Initialize defaults
    p_call = np.zeros(len(df))
    p_sms = np.zeros(len(df))
    
    # Legitimate base rates: Call is 12%, SMS is 15% (adjusted for safety)
    legit_mask = df["isFraud"] == 0
    p_call[legit_mask] = 0.12
    p_sms[legit_mask] = 0.15
    
    # Fraud rates depend heavily on scam type (adjusted downwards slightly to prevent leakage)
    fraud_mask = df["isFraud"] == 1
    if fraud_mask.sum() > 0:
        scams = df.loc[fraud_mask, "scam_type"].astype(str).values
        
        # Maps for scam-specific probabilities
        call_map = {
            "Bank Impersonation": 0.65,
            "Police Impersonation": 0.65,
            "Family Impersonation": 0.60,
            "Romance": 0.55,
            "Investment": 0.50,
            "Purchase": 0.20,
            "Advance Fee": 0.35
        }
        sms_map = {
            "Bank Impersonation": 0.35,
            "Police Impersonation": 0.30,
            "Family Impersonation": 0.55,
            "Romance": 0.65,
            "Investment": 0.60,
            "Purchase": 0.70,
            "Advance Fee": 0.55
        }
        
        fraud_calls = np.array([call_map.get(s, 0.40) for s in scams])
        fraud_sms = np.array([sms_map.get(s, 0.45) for s in scams])
        
        p_call[fraud_mask] = fraud_calls
        p_sms[fraud_mask] = fraud_sms
        
    # Draw binary flags
    df["call_before_transaction"] = config.rng_synthetic.random(size=len(df)) < p_call
    df["sms_before_transaction"] = config.rng_synthetic.random(size=len(df)) < p_sms
    
    df["call_before_transaction"] = df["call_before_transaction"].astype(bool)
    df["sms_before_transaction"] = df["sms_before_transaction"].astype(bool)
    
    return df

def generate_victim_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generates victim_previous_fraud_count and victim_risk_score."""
    logger.info("Generating victim statistics and risk scores")
    
    # 1. Previous Fraud Count (Poisson distribution)
    lmbda = np.where(df["isFraud"] == 1, 0.30, 0.01)
    df["victim_previous_fraud_count"] = config.rng_synthetic.poisson(lmbda).astype("int16")
    
    # 2. Victim Risk Score (designed with overlapping support to prevent AUC leakage)
    n_rows = len(df)
    
    # Base score grows with age and previous frauds
    base_score = 0.10 + 0.05 * df["victim_previous_fraud_count"] + (df["customer_age"] / 250.0)
    
    # Add noise
    noise = config.rng_synthetic.uniform(0.0, 0.5, size=n_rows)
    
    # Fraud lift is small and overlapping
    fraud_lift = df["isFraud"] * config.rng_synthetic.uniform(0.01, 0.10, size=n_rows)
    
    df["victim_risk_score"] = np.clip(
        base_score + noise + fraud_lift, 0.0, 1.0
    ).astype("float32")
    
    return df

def generate_beneficiary_known_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Generates beneficiary_known and first_time_payee flags."""
    logger.info("Generating beneficiary familiarity flags")
    
    # Legitimate transactions: 62% chance beneficiary is known (adjusted down)
    # Fraud transactions: 28% chance beneficiary is known (adjusted up)
    p_known = np.where(df["isFraud"] == 1, 0.28, 0.62)
    df["beneficiary_known"] = config.rng_synthetic.random(size=len(df)) < p_known
    df["beneficiary_known"] = df["beneficiary_known"].astype(bool)
    
    # first_time_payee is the exact inverse
    df["first_time_payee"] = (~df["beneficiary_known"]).astype(bool)

    
    return df

def generate_customer_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Generates customer_age, account_age_days, salary_band, and employment_status."""
    logger.info("Generating customer demographics")
    
    n_rows = len(df)
    
    # 1. Customer Age
    # For normal rows, age is around 40.
    # For fraud rows, age depends on scam type (older people targeted by impersonation, younger by purchase)
    ages = config.rng_synthetic.normal(40, 14, size=n_rows)
    
    fraud_mask = df["isFraud"] == 1
    if fraud_mask.sum() > 0:
        scams = df.loc[fraud_mask, "scam_type"].astype(str).values
        scam_age_means = {
            "Bank Impersonation": 67.0,
            "Police Impersonation": 65.0,
            "Romance": 48.0,
            "Investment": 42.0,
            "Purchase": 29.0,
            "Advance Fee": 38.0
        }
        scam_age_stds = {
            "Bank Impersonation": 8.0,
            "Police Impersonation": 8.0,
            "Romance": 11.0,
            "Investment": 10.0,
            "Purchase": 7.0,
            "Advance Fee": 12.0
        }
        
        fraud_age_means = np.array([scam_age_means.get(s, 40.0) for s in scams])
        fraud_age_stds = np.array([scam_age_stds.get(s, 14.0) for s in scams])
        
        fraud_ages = config.rng_synthetic.normal(fraud_age_means, fraud_age_stds)
        ages[fraud_mask] = fraud_ages
        
    df["customer_age"] = np.clip(ages, 18.0, 90.0).astype("int8")
    
    # 2. Customer Account Age in Days
    df["account_age_days"] = np.clip(
        config.rng_synthetic.normal(1100, 450, size=n_rows), 30.0, None
    ).astype("int16")
    
    # 3. Salary Band (Low, Medium, High, Very High) based on transaction amounts
    amounts = df["amount"].values
    salary_bands = np.empty(n_rows, dtype=object)
    
    high_amount_mask = amounts > 150000.0
    med_amount_mask = (amounts > 30000.0) & (amounts <= 150000.0)
    low_amount_mask = amounts <= 30000.0
    
    n_high = high_amount_mask.sum()
    if n_high > 0:
        salary_bands[high_amount_mask] = config.rng_synthetic.choice(
            config.SALARY_BANDS, size=n_high, p=[0.01, 0.09, 0.20, 0.70]
        )
        
    n_med = med_amount_mask.sum()
    if n_med > 0:
        salary_bands[med_amount_mask] = config.rng_synthetic.choice(
            config.SALARY_BANDS, size=n_med, p=[0.05, 0.25, 0.50, 0.20]
        )
        
    n_low = low_amount_mask.sum()
    if n_low > 0:
        salary_bands[low_amount_mask] = config.rng_synthetic.choice(
            config.SALARY_BANDS, size=n_low, p=[0.32, 0.50, 0.15, 0.03]
        )
        
    df["salary_band"] = salary_bands
    df["salary_band"] = df["salary_band"].astype("category")
    
    # 4. Employment Status (Employed, Self-Employed, Unemployed, Student, Retired) based on Age & Salary
    employment_statuses = np.empty(n_rows, dtype=object)
    ages_arr = df["customer_age"].values
    
    retired_mask = ages_arr >= 65
    student_mask = (ages_arr < 23) & (~retired_mask)
    adult_mask = (~retired_mask) & (~student_mask)
    
    n_retired = retired_mask.sum()
    if n_retired > 0:
        employment_statuses[retired_mask] = config.rng_synthetic.choice(
            config.EMPLOYMENT_STATUSES, size=n_retired, p=[0.05, 0.05, 0.0, 0.0, 0.90]
        )
        
    n_student = student_mask.sum()
    if n_student > 0:
        employment_statuses[student_mask] = config.rng_synthetic.choice(
            config.EMPLOYMENT_STATUSES, size=n_student, p=[0.25, 0.05, 0.15, 0.55, 0.0]
        )
        
    n_adult = adult_mask.sum()
    if n_adult > 0:
        employment_statuses[adult_mask] = config.rng_synthetic.choice(
            config.EMPLOYMENT_STATUSES, size=n_adult, p=[0.65, 0.20, 0.10, 0.05, 0.0]
        )
        
    df["employment_status"] = employment_statuses
    df["employment_status"] = df["employment_status"].astype("category")
    
    return df

def run_synthetic_app_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generates all APP-specific synthetic columns."""
    logger.info("Starting Phase 3: Synthetic APP Feature Generation")
    
    df = generate_scam_types(df)
    df = generate_customer_demographics(df)
    df = generate_beneficiary_ages(df)
    df = generate_beneficiary_risk_scores(df)
    df = generate_cop_features(df)
    df = generate_communication_flags(df)
    df = generate_victim_features(df)
    df = generate_beneficiary_known_flags(df)
    
    logger.info("Phase 3 complete.")
    return df

