"""
SAFARI — NPA Federated Learning Simulation Partitioner
Deterministic three-bank non-IID partitioning for private credit applications.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class BankPartitioner:
    """
    Partitions private loan applications into three simulated heterogeneous banking institutions
    based on borrower financial characteristics, institutional risk profiles, and bureau history,
    without using target labels (zero TARGET leakage).

    The three simulated institutions are:
      - client_1: Commercial / Salaried Prime Retail Bank
      - client_3: Regional / High-Leverage Retail Bank
      - client_2: Retail / Consumer Durable NBFC (Mid-tier residual)
    """

    CLIENT_1_ID = "client_1"
    CLIENT_2_ID = "client_2"
    CLIENT_3_ID = "client_3"

    @staticmethod
    def compute_client_masks(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Computes deterministic boolean masks for client_1, client_2, and client_3.

        Audited Rule Specifications:
        1. client_1 (Commercial Prime):
           - NAME_INCOME_TYPE in ['Commercial associate', 'Working']
           - AMT_INCOME_TOTAL >= 135,000
           - LOAN_TO_INCOME_RATIO < 3.5
           - EXT_SOURCE_2 >= 0.40
           (Note: NaN values in EXT_SOURCE_2 evaluate to False)

        2. client_3 (Regional / High-Risk):
           For applicants not assigned to client_1:
           - LOAN_TO_INCOME_RATIO >= 4.0, OR
           - BUREAU_DEBT_TO_CREDIT_RATIO >= 0.40, OR
           - (EXT_SOURCE_2 < 0.35 and EXT_SOURCE_3 < 0.35)
           (Note: NaN values in numeric comparisons evaluate to False)

        3. client_2 (Consumer Durable NBFC):
           - All remaining applicants (~b1_mask & ~b3_mask)
        """
        # Client 1: Commercial / Salaried Prime Retail Bank
        b1_mask = (
            df["NAME_INCOME_TYPE"].isin(["Commercial associate", "Working"])
            & (df["AMT_INCOME_TOTAL"] >= 135000)
            & (df["LOAN_TO_INCOME_RATIO"] < 3.5)
            & (df["EXT_SOURCE_2"] >= 0.40)
        ).fillna(False)

        # Client 3: Regional / High-Risk Segment
        ext_risk = (df["EXT_SOURCE_2"] < 0.35) & (df["EXT_SOURCE_3"] < 0.35)
        b3_condition = (
            (df["LOAN_TO_INCOME_RATIO"] >= 4.0)
            | (df["BUREAU_DEBT_TO_CREDIT_RATIO"] >= 0.40)
            | ext_risk
        ).fillna(False)
        b3_mask = (~b1_mask) & b3_condition

        # Client 2: Consumer Durable NBFC (Residual mid-tier)
        b2_mask = (~b1_mask) & (~b3_mask)

        return b1_mask, b2_mask, b3_mask

    @classmethod
    def partition_dataframe(
        cls, df_private: pd.DataFrame
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[str, Any]]]:
        """
        Partitions the private loan DataFrame into three disjoint client DataFrames.
        Enforces complete, deterministic, and mutually exclusive assignment.

        Returns:
            client_dfs: Dict mapping 'client_1', 'client_2', 'client_3' to respective DataFrames.
            partition_stats: Dict of summary statistics for each client partition.
        """
        if "SK_ID_CURR" not in df_private.columns:
            raise ValueError("Input DataFrame missing required identifier column 'SK_ID_CURR'.")

        n_total = len(df_private)
        unique_ids = df_private["SK_ID_CURR"].nunique()
        if unique_ids != n_total:
            raise ValueError(f"Input contains duplicate SK_ID_CURR: {n_total} rows, {unique_ids} unique.")

        b1_mask, b2_mask, b3_mask = cls.compute_client_masks(df_private)

        # Invariant: Mutually exclusive and exhaustive
        overlap_12 = (b1_mask & b2_mask).sum()
        overlap_13 = (b1_mask & b3_mask).sum()
        overlap_23 = (b2_mask & b3_mask).sum()
        if overlap_12 > 0 or overlap_13 > 0 or overlap_23 > 0:
            raise RuntimeError(
                f"Client mask overlap detected: 1-2={overlap_12}, 1-3={overlap_13}, 2-3={overlap_23}"
            )

        total_assigned = b1_mask.sum() + b2_mask.sum() + b3_mask.sum()
        if total_assigned != n_total:
            raise RuntimeError(
                f"Partitioning is not exhaustive: assigned {total_assigned} of {n_total} rows."
            )

        client_dfs = {
            cls.CLIENT_1_ID: df_private[b1_mask].copy().reset_index(drop=True),
            cls.CLIENT_2_ID: df_private[b2_mask].copy().reset_index(drop=True),
            cls.CLIENT_3_ID: df_private[b3_mask].copy().reset_index(drop=True),
        }

        partition_stats: Dict[str, Dict[str, Any]] = {}
        has_target = "TARGET" in df_private.columns

        for cid, cdf in client_dfs.items():
            stats: Dict[str, Any] = {
                "count": len(cdf),
                "proportion": float(len(cdf) / n_total),
                "mean_income": float(cdf["AMT_INCOME_TOTAL"].mean()),
                "median_income": float(cdf["AMT_INCOME_TOTAL"].median()),
                "mean_credit": float(cdf["AMT_CREDIT"].mean()),
                "median_credit": float(cdf["AMT_CREDIT"].median()),
                "mean_lti": float(cdf["LOAN_TO_INCOME_RATIO"].mean()),
                "median_lti": float(cdf["LOAN_TO_INCOME_RATIO"].median()),
                "mean_ext_source_2": float(cdf["EXT_SOURCE_2"].mean()),
                "mean_bureau_debt_ratio": float(cdf["BUREAU_DEBT_TO_CREDIT_RATIO"].mean()),
            }
            if has_target:
                pos = int(cdf["TARGET"].sum())
                neg = int((cdf["TARGET"] == 0).sum())
                stats["positives"] = pos
                stats["negatives"] = neg
                stats["default_rate"] = float(pos / len(cdf))

            partition_stats[cid] = stats

        return client_dfs, partition_stats
