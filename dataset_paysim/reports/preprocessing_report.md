# Preprocessing & Data Cleaning Report

This report summarizes the data cleaning, datatype validation, and consistency checks performed on the raw PaySim dataset (Phase 1).

## Executive Summary
- **Original Dataset Row Count**: 6,362,620
- **Cleaned Dataset Row Count**: 6,362,604
- **Rows Dropped**: 16

---

## 1. Missing Value Analysis
- **Total Missing Values**: 0
- **Status**: No missing values were found. The PaySim dataset is complete.

## 2. Duplicate Removal
- **Duplicate Rows Found**: 0
- **Status**: Duplicate rows have been successfully removed.

## 3. Outlier Analysis
- **Outlier Threshold (Q3 + 1.5 * IQR)**: 501,719.35
- **Outliers Detected**: 338,078 (5.31%)
- **Status**: Outliers were logged but **preserved** in the dataset. Dropping large transactions would delete the primary target class, as fraud is heavily clustered in higher transaction amounts.

## 4. Integrity and Consistency Checks
- **Invalid Amounts (Amount <= 0)**: 16 (these rows were dropped)
- **Merchant Destination Transactions**: 2,151,495 (33.81%)
- **Originator Balance Discrepancies**: 4,336,916 (68.16%)
- **Destination Balance Discrepancies (excl. Merchants)**: 2,174,229 (34.17%)

> [!NOTE]
> Destination balance discrepancies are expected in the PaySim dataset due to its simulated nature. Legitimate transactions often do not show updated destination balances when the beneficiary is a merchant (denoted by prefix `M`), which we have explicitly categorized as merchant exceptions.

## 5. Transaction Type Distribution
| Transaction Type | Count | Percentage |
|------------------|-------|------------|
| CASH_OUT | 2,237,484 | 35.17% |
| PAYMENT | 2,151,495 | 33.81% |
| CASH_IN | 1,399,284 | 21.99% |
| TRANSFER | 532,909 | 8.38% |
| DEBIT | 41,432 | 0.65% |
