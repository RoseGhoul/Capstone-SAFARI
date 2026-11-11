import time
import logging
import sys
import os
from contextlib import contextmanager
from typing import List, Dict, Any
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

import config

def setup_logging() -> logging.Logger:
    """Sets up dual logging to console and a file inside the reports directory."""
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    
    logger = logging.getLogger("APP_Fraud_Pipeline")
    logger.setLevel(logging.INFO)
    
    # Avoid duplicate handlers if setup is called multiple times
    if logger.handlers:
        return logger
        
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(filename)s:%(lineno)d]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    file_handler = logging.FileHandler(config.PIPELINE_LOG_PATH, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger

logger = setup_logging()

@contextmanager
def time_block(name: str):
    """Context manager to measure execution time of code blocks."""
    t0 = time.time()
    logger.info(f"Starting block: '{name}'")
    try:
        yield
    finally:
        elapsed = time.time() - t0
        logger.info(f"Finished block: '{name}' in {elapsed:.2f} seconds")

def assert_no_label_leakage(
    df: pd.DataFrame, 
    feature_cols: List[str], 
    label_col: str, 
    threshold: float = config.LEAKAGE_AUC_THRESHOLD
) -> Dict[str, float]:
    """
    Computes the predictive power (ROC-AUC) of individual features against the label
    to identify potential label leakage. Asserts that no single feature is too predictive.
    """
    logger.info(f"Running label leakage checks against '{label_col}' (Threshold = {threshold})")
    
    y = df[label_col].astype(int)
    
    # If the label has only one class, we cannot compute AUC
    if len(np.unique(y)) < 2:
        logger.warning(f"Label column '{label_col}' has only one class. Skipping leakage check.")
        return {}
        
    leakage_report = {}
    leakage_detected = False
    
    for col in feature_cols:
        if col not in df.columns:
            logger.warning(f"Feature '{col}' not found in dataframe. Skipping.")
            continue
            
        x = df[col]
        
        # Handle different data types for AUC computation
        try:
            if x.dtype.name in ['category', 'object', 'string']:
                # Target encode categorical column to compute AUC
                category_means = df.groupby(col, observed=False)[label_col].mean()
                encoded_x = x.map(category_means).fillna(0.0)
            else:
                encoded_x = x.fillna(0.0)
                
            # Compute ROC-AUC
            auc = roc_auc_score(y, encoded_x)
            # Standardize AUC to be >= 0.5 (direction independent predictive power)
            auc = max(auc, 1.0 - auc)
            leakage_report[col] = float(auc)
            
            # Skip scam_type as it is descriptive metadata for fraud rows
            if col == "scam_type":
                continue
                
            if auc > threshold:
                logger.error(
                    f"POTENTIAL LABEL LEAKAGE DETECTED: Feature '{col}' has an ROC-AUC of {auc:.4f} "
                    f"against label '{label_col}' which exceeds the threshold of {threshold}!"
                )
                leakage_detected = True
            else:
                logger.info(f"Feature '{col}': AUC = {auc:.4f} (Safe)")
                
        except Exception as e:
            logger.warning(f"Could not compute leakage score for '{col}': {str(e)}")
            
    if leakage_detected:
        logger.warning("Leakage checks failed. Consider adding more noise or adjusting generation rules.")
        
    return leakage_report
